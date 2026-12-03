import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

# Set random seed
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

base_dir = os.path.dirname(os.path.abspath(__file__))
fig_dir = os.path.join(base_dir, "figures")
os.makedirs(fig_dir, exist_ok=True)

print("Loading engineered dataset...")
df = pd.read_csv(os.path.join(base_dir, "dataset_engineered.csv"))
print(f"Loaded shape: {df.shape}")

# Define feature groups
categorical_features = [
    'GENDER', 'RACE', 'home_lang_grouped', 'qual_grouped', 'UGPG', 'SUBJ', 'semester'
]

numeric_features = [
    'age', 'QUINTILE', 'MATRICPOINTS', 'FUNDINGTOTALPAID',
    'school_math_mark', 'school_english_mark', 'school_physsci_mark',
    'school_accounting_mark', 'school_lifeorientation_mark',
    'lms_total_clicks', 'lms_file_downloads', 'lms_quiz_attempts', 'lms_activities_completed'
]

binary_features = [
    'residence_flag', 'nsfas_flag', 'bursary_flag', 'loan_flag', 'scholarship_flag', 'has_lms_records'
]

all_features = categorical_features + numeric_features + binary_features

X = df[all_features].copy()
y = df['target'].copy()
groups = df['ANONSTUDNO'].copy()
years = df['YEAR'].copy()
nsfas = df['nsfas_flag'].copy()

# Step 6: 80/20 GroupShuffleSplit by student
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
train_idx, test_idx = next(gss.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
groups_train, groups_test = groups.iloc[train_idx], groups.iloc[test_idx]
years_test = years.iloc[test_idx]
nsfas_test = nsfas.iloc[test_idx]

print("\n=== STEP 6: TRAIN / TEST SPLIT SUMMARY ===")
print(f"Train set: {len(X_train)} samples, {groups_train.nunique()} unique students")
print(f"Test set:  {len(X_test)} samples, {groups_test.nunique()} unique students")
train_students = set(groups_train.unique())
test_students = set(groups_test.unique())
overlap = train_students.intersection(test_students)
print(f"Student overlap between Train and Test: {len(overlap)} (Must be 0)")
print(f"Train target distribution:\n{y_train.value_counts(normalize=True).to_dict()}")
print(f"Test target distribution:\n{y_test.value_counts(normalize=True).to_dict()}")

# Step 5: ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), numeric_features),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
            ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), categorical_features),
        ('bin', Pipeline([
            ('imputer', SimpleImputer(strategy='constant', fill_value=0))
        ]), binary_features)
    ]
)

# Fit preprocessor on X_train to extract transformed feature names
preprocessor.fit(X_train)
cat_encoder = preprocessor.named_transformers_['cat'].named_steps['encoder']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_features).tolist()
transformed_feature_names = numeric_features + cat_feature_names + binary_features

print(f"\nTotal preprocessed feature dimension: {len(transformed_feature_names)}")

# Calculate scale_pos_weight for XGBoost
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

# Cross-Validation setup: 5-fold StratifiedGroupKFold on train
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Step 7 & 8: Define Model Configurations (Class Weights vs SMOTE)
model_configs = {
    # 1. Baseline: Logistic Regression (Class Weights)
    'LogReg (Class Weights)': {
        'pipeline': Pipeline([
            ('prep', preprocessor),
            ('clf', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE))
        ]),
        'params': {
            'clf__C': [0.1, 1.0, 10.0]
        }
    },
    # 2. Logistic Regression (SMOTE)
    'LogReg (SMOTE)': {
        'pipeline': ImbPipeline([
            ('prep', preprocessor),
            ('smote', SMOTE(random_state=RANDOM_STATE)),
            ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
        ]),
        'params': {
            'clf__C': [0.1, 1.0, 10.0]
        }
    },
    # 3. Random Forest (Class Weights)
    'Random Forest (Class Weights)': {
        'pipeline': Pipeline([
            ('prep', preprocessor),
            ('clf', RandomForestClassifier(class_weight='balanced', random_state=RANDOM_STATE, n_jobs=-1))
        ]),
        'params': {
            'clf__n_estimators': [100, 200],
            'clf__max_depth': [10, 15],
            'clf__min_samples_split': [10]
        }
    },
    # 4. Random Forest (SMOTE)
    'Random Forest (SMOTE)': {
        'pipeline': ImbPipeline([
            ('prep', preprocessor),
            ('smote', SMOTE(random_state=RANDOM_STATE)),
            ('clf', RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))
        ]),
        'params': {
            'clf__n_estimators': [100, 200],
            'clf__max_depth': [10, 15],
            'clf__min_samples_split': [10]
        }
    },
    # 5. XGBoost (scale_pos_weight)
    'XGBoost (Class Weights)': {
        'pipeline': Pipeline([
            ('prep', preprocessor),
            ('clf', XGBClassifier(
                scale_pos_weight=scale_pos_weight,
                eval_metric='logloss',
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),
        'params': {
            'clf__n_estimators': [100, 200],
            'clf__max_depth': [4, 6],
            'clf__learning_rate': [0.05, 0.1]
        }
    },
    # 6. XGBoost (SMOTE)
    'XGBoost (SMOTE)': {
        'pipeline': ImbPipeline([
            ('prep', preprocessor),
            ('smote', SMOTE(random_state=RANDOM_STATE)),
            ('clf', XGBClassifier(
                eval_metric='logloss',
                random_state=RANDOM_STATE,
                n_jobs=-1
            ))
        ]),
        'params': {
            'clf__n_estimators': [100, 200],
            'clf__max_depth': [4, 6],
            'clf__learning_rate': [0.05, 0.1]
        }
    }
}

results_list = []
best_models = {}
test_predictions = {}
test_probabilities = {}

print("\n=== STEP 8: MODEL TRAINING & GRID SEARCH CV (5-Fold StratifiedGroupKFold) ===")
for name, config in model_configs.items():
    print(f"\n--- Training {name} ---")
    grid = GridSearchCV(
        estimator=config['pipeline'],
        param_grid=config['params'],
        cv=cv,
        scoring='f1',
        n_jobs=-1,
        refit=True
    )
    
    grid.fit(X_train, y_train, groups=groups_train)
    
    best_estimator = grid.best_estimator_
    best_models[name] = best_estimator
    print(f"Best CV F1: {grid.best_score_:.4f} with params: {grid.best_params_}")
    
    # Train performance
    y_train_pred = best_estimator.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    
    # Step 9: Held-out Test Evaluation
    y_test_pred = best_estimator.predict(X_test)
    y_test_prob = best_estimator.predict_proba(X_test)[:, 1]
    
    test_predictions[name] = y_test_pred
    test_probabilities[name] = y_test_prob
    
    test_acc = accuracy_score(y_test, y_test_pred)
    test_prec = precision_score(y_test, y_test_pred, zero_division=0)
    test_rec = recall_score(y_test, y_test_pred)
    test_f1 = f1_score(y_test, y_test_pred)
    test_auc = roc_auc_score(y_test, y_test_prob)
    
    # PR-AUC
    prec_pts, rec_pts, _ = precision_recall_curve(y_test, y_test_prob)
    test_pr_auc = auc(rec_pts, prec_pts)
    
    # Check guardrails: Accuracy > 98% or Train-Test gap > 10%
    acc_flag = test_acc > 0.98
    train_test_gap = abs(train_acc - test_acc)
    gap_flag = train_test_gap > 0.10
    
    leakage_overfit_warning = []
    if acc_flag:
        leakage_overfit_warning.append("Accuracy > 98% (Potential Leakage)")
    if gap_flag:
        leakage_overfit_warning.append(f"Train-Test Gap {train_test_gap*100:.1f}% > 10% (Overfitting)")
    warning_str = "; ".join(leakage_overfit_warning) if leakage_overfit_warning else "Normal"
    
    results_list.append({
        'Model': name,
        'Best CV F1': round(grid.best_score_, 4),
        'Train Acc': round(train_acc, 4),
        'Test Acc': round(test_acc, 4),
        'Precision': round(test_prec, 4),
        'Recall': round(test_rec, 4),
        'F1-Score': round(test_f1, 4),
        'ROC-AUC': round(test_auc, 4),
        'PR-AUC': round(test_pr_auc, 4),
        'Train-Test Gap': round(train_test_gap, 4),
        'Status Flag': warning_str
    })
    
    print(f"Test Acc: {test_acc:.4f} | Prec: {test_prec:.4f} | Rec: {test_rec:.4f} | F1: {test_f1:.4f} | ROC-AUC: {test_auc:.4f} | PR-AUC: {test_pr_auc:.4f}")
    print(f"Confusion Matrix:\n{confusion_matrix(y_test, y_test_pred)}")

df_results = pd.DataFrame(results_list)
csv_results_path = os.path.join(base_dir, "model_comparison_results.csv")
df_results.to_csv(csv_results_path, index=False)
print(f"\nSaved model comparison results table to {csv_results_path}!")
print(df_results.to_string(index=False))

# Identify Best Model by Test F1-Score
best_model_name = df_results.sort_values(by='F1-Score', ascending=False).iloc[0]['Model']
best_pipeline = best_models[best_model_name]
print(f"\n>>> Best Performing Model: {best_model_name} <<<")

# Step 12: Save Final Best Model Pipeline
joblib_path = os.path.join(base_dir, "best_dropout_pipeline.joblib")
joblib.dump(best_pipeline, joblib_path)
print(f"Saved best pipeline to {joblib_path}!")

# Plot ROC Curves and PR Curves
plt.figure(figsize=(14, 6))

plt.subplot(1, 2, 1)
for name, probs in test_probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    roc_score = roc_auc_score(y_test, probs)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_score:.3f})")
plt.plot([0, 1], [0, 1], 'k--', label="Random Chance (0.50)")
plt.xlabel("False Positive Rate", fontsize=11)
plt.ylabel("True Positive Rate (Recall)", fontsize=11)
plt.title("ROC Curves Comparison (Test Set)", fontsize=13, fontweight='bold')
plt.legend(loc='lower right', fontsize=9)
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
for name, probs in test_probabilities.items():
    prec_pts, rec_pts, _ = precision_recall_curve(y_test, probs)
    pr_score = auc(rec_pts, prec_pts)
    plt.plot(rec_pts, prec_pts, label=f"{name} (PR-AUC = {pr_score:.3f})")
baseline_pr = y_test.mean()
plt.axhline(baseline_pr, color='k', linestyle='--', label=f"Baseline ({baseline_pr:.3f})")
plt.xlabel("Recall", fontsize=11)
plt.ylabel("Precision", fontsize=11)
plt.title("Precision-Recall Curves Comparison (Test Set)", fontsize=13, fontweight='bold')
plt.legend(loc='upper right', fontsize=9)
plt.grid(True, alpha=0.3)

plt.tight_layout()
roc_pr_path = os.path.join(fig_dir, "roc_pr_curves.png")
plt.savefig(roc_pr_path, dpi=300)
plt.close()
print(f"Saved ROC & PR curves to {roc_pr_path}!")

# Confusion Matrix for Best Model
cm = confusion_matrix(y_test, test_predictions[best_model_name])
plt.figure(figsize=(6, 5))
plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
plt.title(f"Confusion Matrix: {best_model_name}", fontsize=12, fontweight='bold')
plt.colorbar()
tick_marks = np.arange(2)
plt.xticks(tick_marks, ['Pass (0)', 'Non-completion (1)'], fontsize=10)
plt.yticks(tick_marks, ['Pass (0)', 'Non-completion (1)'], fontsize=10)

thresh = cm.max() / 2.
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, format(cm[i, j], 'd'),
                 horizontalalignment="center",
                 color="white" if cm[i, j] > thresh else "black",
                 fontsize=12, fontweight='bold')
plt.ylabel('True Outcome', fontsize=11)
plt.xlabel('Predicted Outcome', fontsize=11)
plt.tight_layout()
cm_path = os.path.join(fig_dir, "confusion_matrix.png")
plt.savefig(cm_path, dpi=300)
plt.close()
print(f"Saved Confusion Matrix to {cm_path}!")

# Step 10: SHAP Analysis for Best Model
print("\n=== STEP 10: SHAP INTERPRETATION ===")
# Extract classifier and transformed test set
clf_step = best_pipeline.named_steps['clf']
prep_step = best_pipeline.named_steps['prep']
X_test_trans = prep_step.transform(X_test)

# Use TreeExplainer if Tree model, or LinearExplainer if Logistic Regression
if isinstance(clf_step, (RandomForestClassifier, XGBClassifier)):
    explainer = shap.TreeExplainer(clf_step)
    shap_sample_size = min(2000, len(X_test_trans))
    sample_indices = np.random.choice(len(X_test_trans), shap_sample_size, replace=False)
    X_shap_sample = X_test_trans[sample_indices]
    shap_values = explainer.shap_values(X_shap_sample)
    
    # Handle binary classification output shape
    if isinstance(shap_values, list) and len(shap_values) == 2:
        shap_vals_target = shap_values[1]
    elif len(shap_values.shape) == 3:
        shap_vals_target = shap_values[:, :, 1]
    else:
        shap_vals_target = shap_values
else:
    explainer = shap.LinearExplainer(clf_step, X_test_trans)
    shap_sample_size = min(2000, len(X_test_trans))
    sample_indices = np.random.choice(len(X_test_trans), shap_sample_size, replace=False)
    X_shap_sample = X_test_trans[sample_indices]
    shap_vals_target = explainer.shap_values(X_shap_sample)

# Calculate mean absolute SHAP values per feature
mean_abs_shap = np.mean(np.abs(shap_vals_target), axis=0)
feature_importance_df = pd.DataFrame({
    'Feature': transformed_feature_names,
    'Mean_Abs_SHAP': mean_abs_shap
}).sort_values(by='Mean_Abs_SHAP', ascending=False)

top_10_features = feature_importance_df.head(10)
print("\nTop 10 Drivers of Course Dropout-Risk (SHAP):")
print(top_10_features.to_string(index=False))

# Save SHAP Summary Plot
plt.figure(figsize=(10, 8))
shap.summary_plot(
    shap_vals_target,
    X_shap_sample,
    feature_names=transformed_feature_names,
    max_display=12,
    show=False
)
plt.title(f"SHAP Summary Plot: Top Drivers of Dropout Risk ({best_model_name})", fontsize=12, fontweight='bold', pad=15)
plt.tight_layout()
shap_path = os.path.join(fig_dir, "shap_summary.png")
plt.savefig(shap_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved SHAP summary plot to {shap_path}!")

# Step 11: Robustness Subgroup Analysis
print("\n=== STEP 11: ROBUSTNESS SUBGROUP ANALYSIS ===")
robustness_subgroups = {
    'Pre-COVID (2014-2019)': years_test <= 2019,
    'COVID Era (2020-2021)': years_test >= 2020,
    'NSFAS-Funded': nsfas_test == 1,
    'Non-NSFAS': nsfas_test == 0
}

robustness_results = []
for sub_name, mask in robustness_subgroups.items():
    X_sub = X_test[mask]
    y_sub = y_test[mask]
    if len(y_sub) > 0 and len(np.unique(y_sub)) > 1:
        y_sub_pred = best_pipeline.predict(X_sub)
        y_sub_prob = best_pipeline.predict_proba(X_sub)[:, 1]
        
        prec_pts, rec_pts, _ = precision_recall_curve(y_sub, y_sub_prob)
        pr_score = auc(rec_pts, prec_pts)
        
        robustness_results.append({
            'Subgroup': sub_name,
            'Sample Size': len(y_sub),
            'Positive Rate': f"{(y_sub==1).mean()*100:.1f}%",
            'Accuracy': round(accuracy_score(y_sub, y_sub_pred), 4),
            'Precision': round(precision_score(y_sub, y_sub_pred, zero_division=0), 4),
            'Recall': round(recall_score(y_sub, y_sub_pred), 4),
            'F1-Score': round(f1_score(y_sub, y_sub_pred), 4),
            'ROC-AUC': round(roc_auc_score(y_sub, y_sub_prob), 4),
            'PR-AUC': round(pr_score, 4)
        })

df_robustness = pd.DataFrame(robustness_results)
robust_csv_path = os.path.join(base_dir, "robustness_results.csv")
df_robustness.to_csv(robust_csv_path, index=False)
print(f"\nSaved robustness results to {robust_csv_path}!")
print(df_robustness.to_string(index=False))

print("\nAll Steps 5 to 12 completed successfully!")
