# Student Dropout-Risk Early Warning Classification Model
### BICT Honours Research Project | University of KwaZulu-Natal (UKZN) Dataset

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/SHAP-Explainable%20AI-red.svg)](https://shap.readthedocs.io/)
[![CRISP-DM](https://img.shields.io/badge/Methodology-CRISP--DM-lightgrey.svg)]()

---

## 1. Executive Summary & Research Background

Tertiary student attrition presents a persistent systemic challenge in South African higher education. Disproportionately high dropout rates during early undergraduate years impede national socio-economic transformation, strain national funding schemes (such as the **National Student Financial Aid Scheme - NSFAS**), and hinder student progression into the ICT workforce.

This research project develops a reproducible, leakage-free, early-warning classification pipeline to predict **course-level student non-completion (a proxy for academic dropout and deregistration)** within the Information Systems & Technology (ISTN) curriculum at the University of KwaZulu-Natal (UKZN). 

### Methodological Foundation
* **Framework**: Cross-Industry Standard Process for Data Mining (**CRISP-DM**).
* **Early-Warning Constraint**: Predictions rely exclusively on pre-entry attributes, demographic context, funding status, and early-semester Learning Management System (Moodle LMS) engagement data available within the first 2 to 4 weeks of the semester. No late-semester grades, test marks, or post-registration outcome data are utilized.
* **Dataset**: Raghavjee et al. (2026), *Data* 11(1), CC BY 4.0.

---

## 2. Dataset Architecture & Entity Linking

The project integrates four discrete data streams linked on the anonymized student identifier `ANONSTUDNO`:

```
               +-------------------------------------------------------+
               |        DS1: Student Registrations (2014-2021)         |
               |       42,841 registrations x 59 columns               |
               | (Demographics, Funding, Qual, Enrolment, Target)     |
               +---------------------------+---------------------------+
                                           |
                    +----------------------+----------------------+
                    |                      |                      |
                    v                      v                      v
+-----------------------+ +--------------------+ +-----------------------+
|  DS2: Matric Results  | |    DS3: LMS Logs   | | DS4: Activity Record  |
| 112,732 rows x 12 col | | 36 Module logfiles | | 20 Module summaries   |
| (Grade 11-12 marks)   | | (Clicks, Quizzes,  | | (Moodle items marked  |
| Linked on:            | |  File downloads)   | |  completed)           |
| ANONSTUDNO            | | Linked on:         | | Linked on:            |
|                       | | ANONSTUDNO + YEAR  | | ANONSTUDNO + YEAR     |
|                       | | + SUBJ             | | + SUBJ                |
+-----------------------+ +--------------------+ +-----------------------+
```

### Dataset Breakdown
1. **DS1: Demographic, Academic & Registration Records (`ISTN TL Modules 2014-2021 - ANONYMIZED.xlsx`)**
   * **Scope**: 42,841 rows across 8 academic years (2014–2021) and 14,896 unique students.
   * **Granularity**: One record per student-course registration (`ANONSTUDNO`, `SUBJ`, `YEAR`, `BC`).
2. **DS2: School-Leaving Matric Results (`ISTN TL Modules 2014-2021 Matric Data - ANONYMISED.xlsx`)**
   * **Scope**: 112,732 records representing 225 high school subjects across 14,887 students (99.9% coverage of DS1).
   * **Key Subjects Extracted**: Mathematics, English (Home and First Additional), Physical Sciences, Accounting, and Life Orientation.
3. **DS3: Moodle LMS Access Logs (`2018 LMS` – `2021 LMS`)**
   * **Scope**: 36 core undergraduate module log files (ISTN101, ISTN102, ISTN103, ISTN2IP, ISTN211, ISTN212, ISTN3AS, ISTN3SA, ISTN3SI, ISTN3ND).
   * **Behavioral Metrics**: Interaction event counts (`lms_total_clicks`), resource/folder access (`lms_file_downloads`), and quiz attempts (`lms_quiz_attempts`).
4. **DS4: Moodle Activity Completion Records (`2019 LMS` – `2021 LMS`)**
   * **Behavioral Metrics**: Verified itemized completion checkpoints (`lms_activities_completed`).

---

## 3. Target Variable Definition

Course non-completion was formulated as a binary outcome ($y \in \{0, 1\}$) from DS1:

$$\text{Target} = \begin{cases} 1 & \text{if } \text{SUBJCANCDATE is present (Course Dropped / Cancelled)} \\ & \quad \text{OR } \text{SUBJERES } \in \{\text{F, FX, FA, FR, F/, FI, FW, F@, FB, F:}\} \text{ (Course Failed)} \\ 0 & \text{if } \text{SUBJERES } \in \{\text{P, PM, PF, P:, PA, CR}\} \text{ and } \text{SUBJCANCDATE is null (Completed / Passed)} \end{cases}$$

### Target Audit & Data Sanitation
* **Clean Validated Cohort ($N = 40,945$)**:
  * **Target = 0 (Completed / Passed)**: **31,506** (76.95%)
  * **Target = 1 (Non-completion / Dropout risk)**: **9,439** (23.05%)
    * *Cancellations / Withdrawals*: 4,791 records (top reasons: Student Withdrawal, Curriculum Change, Administrative Drop, Financial Exclusion).
    * *Academic Failures*: 4,648 records (without cancellation).
* **Excluded Censored Data (1,896 records, 4.4%)**:
  * Records with no cancellation date and null final mark/result.
  * **Empirical Audit**: 1,851 of these 1,896 records belonged to 2021 Semester 2 modules that were actively in progress when data extraction took place. These were omitted to prevent label contamination.

---

## 4. Leakage Prevention & Privacy Protocol

Strict adherence to predictive integrity required the elimination of post-registration events and sensitive personal identifiers. **27 raw columns were explicitly excised**:

| Column Name | Category | Reason for Exclusion |
| :--- | :--- | :--- |
| `M_YMARK`, `M_EMARK`, `M_FMARK`, `M_ERES` | **Target Leakage** | Main exam and continuous assessment marks compiled late in the term. |
| `S_YMARK`, `S_EMARK`, `S_FMARK`, `S_ERES` | **Target Leakage** | Supplementary assessment results occurring after initial semester completion. |
| `SUBJFMARK`, `SUBJERES` | **Target Leakage** | Final composite course marks and outcome codes that define the target. |
| `SUBJCANCDATE`, `SUBJCANCREASON(D)` | **Target Leakage** | Cancellation dates and administrative reasons used to construct the target. |
| `BIRTHDATE` | **Privacy / PII** | Direct personally identifiable date; replaced by derived non-identifying `age`. |
| `ADDRPCODE`, `AREA` | **Privacy / Geo** | Granular residential location presenting student re-identification risks. |
| `SECONDARYSCHOOL(CODE)` | **Privacy / Identity** | High school names/codes; socioeconomic context captured via `QUINTILE`. |
| `RELIGIONCODE`, `RELIGIONDESC` | **Privacy / Ethics** | Sensitive demographic attribute unethical for academic predictive modeling. |
| `MARITALSTATUS` | **Privacy / Ethics** | Personal demographic status unrelated to academic capability. |
| `QUALDESC`, `SUBJDESC` | **Redundancy** | Verbose strings redundant with standardized codes `QUAL` and `SUBJ`. |
| `MATRICTYPE`, `MATRICDATE` | **Redundancy** | Administrative certificate descriptors redundant with `MATRICPOINTS` and `age`. |
| `RESBLD(NAME)`, `RESBLDOWNER` | **Granular Admin** | Granular building IDs abstracted into binary `residence_flag`. |
| `INCLSTATSYN`, `SUPPREG` | **Admin / Post-exam** | Institutional stats flags and post-semester supplementary registrations. |

---

## 5. Feature Engineering Dictionary

The engineered feature space contains **26 clean predictor variables**:

### Demographic & Pre-Entry Features
* `age` (*Numeric*): Student age at registration year ($2014 - 2021$).
* `GENDER` (*Categorical*): Female (F), Male (M).
* `RACE` (*Categorical*): African (A), Coloured (C), Indian (I), White (W), Unknown.
* `home_lang_grouped` (*Categorical*): English, IsiZulu, Afrikaans, Other.
* `QUINTILE` (*Numeric, 1–5*): National quintile ranking of feeder high school (1 = most impoverished, 5 = wealthiest).
* `MATRICPOINTS` (*Numeric, 15–48*): UKZN admission merit points computed from NSC matric subjects.

### Accommodation & Financial Aid Features
* `residence_flag` (*Binary, 0/1*): 1 = Living in university residence; 0 = Off-campus commuter.
* `nsfas_flag` (*Binary, 0/1*): 1 = Recipient of NSFAS loan or bursary; 0 = Non-recipient.
* `bursary_flag`, `loan_flag`, `scholarship_flag` (*Binary, 0/1*): Institutional/external financial support.
* `FUNDINGTOTALPAID` (*Numeric*): Total monetary financial aid disbursed (in ZAR).

### Curricular Context Features
* `qual_grouped` (*Categorical*): Degree program (e.g., B-COM, BSCSIT, BCOF-G, etc.).
* `UGPG` (*Categorical*): Undergraduate (UG) vs Postgraduate (PG).
* `SUBJ` (*Categorical*): ISTN course code (e.g., ISTN101, ISTN102, ISTN211, etc.).
* `semester` (*Categorical*): 1 = Semester 1, 2 = Semester 2, 0 = Year-long.

### High School Prior Attainment (DS2)
* `school_math_mark` (*Numeric, 0–100%*): NSC Mathematics matric achievement.
* `school_english_mark` (*Numeric, 0–100%*): NSC English matric achievement.
* `school_physsci_mark` (*Numeric, 0–100%*): NSC Physical Sciences matric achievement.
* `school_accounting_mark` (*Numeric, 0–100%*): NSC Accounting matric achievement.
* `school_lifeorientation_mark` (*Numeric, 0–100%*): NSC Life Orientation achievement.

### Early LMS Behavioral Engagement (DS3 & DS4)
* `lms_total_clicks` (*Numeric*): Cumulative interaction volume on Moodle course page.
* `lms_file_downloads` (*Numeric*): Lecture slides, notes, and resource folder downloads.
* `lms_quiz_attempts` (*Numeric*): Early diagnostic and formative quiz attempts.
* `lms_activities_completed` (*Numeric*): Completed Moodle activity checkpoints.
* `has_lms_records` (*Binary, 0/1*): 1 if course was Moodle-tracked; 0 if untracked (historical 2014-2017).

---

## 6. Machine Learning Architecture & Preprocessing

The end-to-end training and inference pipeline is implemented using scikit-learn and imbalanced-learn pipelines:

```
[Raw Features] 
       |
       +---> [Numeric] -----> SimpleImputer(median) -----> StandardScaler() -----+
       |                                                                          |
       +---> [Categorical] -> SimpleImputer('Missing') --> OneHotEncoder() -------+---> [Transformed Space: 98 Cols]
       |                                                                          |              |
       +---> [Binary] ------> SimpleImputer(0) -----------------------------------+              v
                                                                                   +-> [SMOTE / Class Weight]
                                                                                                 |
                                                                                                 v
                                                                                   [Classifier: LogReg / RF / XGB]
```

### Preprocessing Protocol
1. **Numeric Pipeline**: Missing values imputed via feature median; transformed via standard z-score normalization (`StandardScaler`).
2. **Categorical Pipeline**: Missing values tagged as `'Missing'`; encoded via `OneHotEncoder(handle_unknown='ignore')`.
3. **Binary Pipeline**: Missing values filled with zero.

### Validation & Split Strategy
* **Split Ratio**: 80% Train ($N = 32,838$), 20% Held-Out Test ($N = 8,107$).
* **Group Shuffle Split**: Partitioned strictly by student (`GroupShuffleSplit(n_splits=1, test_size=0.20, groups=ANONSTUDNO)`). **Zero students overlap between train and test**, ensuring realistic evaluation on unseen students.
* **Internal Cross-Validation**: 5-Fold `StratifiedGroupKFold` applied strictly to the training split, optimizing for the minority class **F1-Score**.

---

## 7. Model Performance & Evaluation

Six configurations spanning three model families and two imbalance-handling paradigms (Cost-Sensitive Class Weights vs SMOTE) were benchmarked on the held-out test cohort ($N = 8,107$):

| Model Architecture | Imbalance Paradigm | Best CV F1 | Train Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Train-Test Gap | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression (Baseline)** | Class Weights | 0.5030 | 0.6757 | 0.6724 | 0.3926 | **0.7231** | 0.5089 | 0.7592 | 0.4789 | 0.34% | Valid |
| **Logistic Regression** | SMOTE | 0.5059 | 0.6810 | 0.6782 | 0.3974 | 0.7183 | 0.5117 | 0.7581 | 0.4813 | 0.28% | Valid |
| **Random Forest** | Class Weights | 0.5036 | 0.7632 | 0.6813 | 0.3992 | 0.7089 | 0.5108 | 0.7704 | 0.5212 | 8.20% | Valid |
| **Random Forest** | SMOTE | 0.4925 | 0.8072 | 0.7376 | 0.4523 | 0.5575 | 0.4994 | 0.7665 | 0.5096 | 6.96% | Valid |
| **XGBoost (Champion)** | **Class Weights** | **0.5238** | **0.7574** | **0.7032** | **0.4213** | **0.7078** | **0.5282** | **0.7838** | **0.5562** | **5.42%** | **Valid** |
| **XGBoost** | SMOTE | 0.4766 | 0.7307 | 0.7181 | 0.4224 | 0.5465 | 0.4765 | 0.7444 | 0.4736 | 1.26% | Valid |

### Overfitting & Leakage Guardrails
* **Leakage Verification**: The champion test accuracy is **70.32%**, comfortably distant from the 98% suspicion ceiling.
* **Generalization Gap**: The difference between training and test accuracy is **5.42%**, well within the 10% acceptable tolerance.

### Confusion Matrix (XGBoost Champion)
```
                  Predicted Negative (Pass)    Predicted Positive (Dropout)
Actual Pass (0)             4,354                         1,850
Actual Dropout (1)            556                         1,347
```
* **True Positive Rate (Recall / Sensitivity)**: **70.78%** (successfully detects >7 out of 10 students at risk).
* **True Negative Rate (Specificity)**: **70.18%** (avoids over-burdening academic support advisors with false alarms).

---

## 8. Explainable AI: SHAP Interpretation

Model interpretability was extracted via **TreeSHAP** on the test cohort. The top 10 feature drivers ranked by Mean Absolute SHAP impact:

| Rank | Feature | Mean \|SHAP\| | Primary Theoretical Pillar | Direction of Effect on Dropout Risk |
| :---: | :--- | :---: | :--- | :--- |
| **1** | `lms_total_clicks` | **0.4182** | **Early Behavioral Engagement** | **Strong Negative Correlation**: Low early LMS activity is the #1 leading indicator of non-completion. |
| **2** | `MATRICPOINTS` | **0.1953** | **School Attainment & Quality** | **Negative Correlation**: High matric merit points provide strong resilience against early attrition. |
| **3** | `SUBJ_ISTN102` | **0.1567** | **Curricular Gatekeeper** | **Positive Correlation**: First-year introductory programming exhibits high innate failure rates. |
| **4** | `QUINTILE` | **0.1454** | **Socioeconomic School Context** | **Negative Correlation**: Feeder high school quintile (1–3 vs 4–5) reflects resource disparities. |
| **5** | `home_lang_grouped_English` | **0.1443** | **Language & Sociolinguistics** | **Negative Correlation**: English home language aligns with the primary medium of university instruction. |
| **6** | `lms_file_downloads` | **0.1344** | **Early Behavioral Engagement** | **Negative Correlation**: Early retrieval of learning artifacts correlates with persistent academic study. |
| **7** | `home_lang_grouped_IsiZulu` | **0.1240** | **Language & Sociolinguistics** | **Positive Correlation**: Captures first-generation and rural second-language instruction hurdles. |
| **8** | `FUNDINGTOTALPAID` | **0.1168** | **Financial Security & Retention**| **Negative Correlation**: Sufficient financial allocation buffers against administrative de-registration. |
| **9** | `has_lms_records` | **0.1122** | **Institutional Platform Shift** | Reflects adoption of online Moodle infrastructure in later cohorts. |
| **10** | `qual_grouped_BSCSIT` | **0.0898** | **Program Demands** | Specific qualification requirements and technical computing curriculum loads. |

---

## 9. Robustness & Subgroup Analyses

To verify algorithmic fairness and stability against historical shocks, the champion pipeline was stress-tested across four critical sub-cohorts:

| Sub-Cohort | Test Subsample ($N$) | Non-Completion Rate | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pre-COVID (2014–2019)** | 6,879 | 26.3% | 0.6665 | 0.4218 | 0.7195 | 0.5318 | 0.7583 | 0.5610 |
| **COVID Era (2020–2021)** | 1,228 | 7.5% | 0.9088 | 0.4074 | 0.4783 | 0.4400 | **0.8290** | 0.4341 |
| **NSFAS-Funded** | 3,225 | 22.6% | 0.6816 | 0.3933 | **0.7531** | 0.5167 | **0.7940** | 0.5665 |
| **Non-NSFAS** | 4,882 | 24.0% | 0.7175 | 0.4431 | 0.6797 | 0.5365 | 0.7788 | 0.5546 |

### Subgroup Insights
1. **COVID-19 Assessment Concessions**: During 2020–2021, UKZN transitioned to Emergency Remote Teaching with open-book assessments and relaxed exclusion policies, causing non-completion to plummet from 26.3% to 7.5%. Despite this severe distribution shift, the model retained excellent ranking discrimination (**ROC-AUC = 0.8290**).
2. **Equity for Funded Students**: The model proved exceptionally sensitive for economically disadvantaged students, achieving **75.31% recall on NSFAS students**, ensuring that vulnerable students receive timely academic mentoring before aid withdrawal.

---

## 10. Repository Manifest & Saved Artifacts

```
student_dropout_model/
│
├── figures/
│   ├── roc_pr_curves.png          # Comparison of ROC and Precision-Recall curves
│   ├── confusion_matrix.png       # Confusion matrix of best XGBoost pipeline
│   └── shap_summary.png           # TreeSHAP beeswarm summary plot of top 12 drivers
│
├── 01_build_dataset.py            # Data cleaning, leakage removal & feature engineering (from raw DS1-DS4)
├── 02_train_evaluate_models.py    # 5-fold StratifiedGroupKFold training, SHAP & subgroup robustness
├── dataset_engineered.csv         # Clean engineered dataset (40,945 rows x 29 cols)
├── model_comparison_results.csv   # Comprehensive test-set benchmark table across 6 models
├── robustness_results.csv         # Robustness subgroup metrics across historical & funding cohorts
├── best_dropout_pipeline.joblib   # Fully serialized champion pipeline (ColumnTransformer + XGBoost)
├── .gitignore
└── README.md                      # Academic documentation and research report
```

---

## 11. Reproducibility & Execution Instructions

### Prerequisites
* Python 3.10, 3.11, or 3.14
* Recommended virtual environment or package manager: `pip`

```bash
# Install core dependencies
pip install pandas numpy scikit-learn imbalanced-learn xgboost shap matplotlib openpyxl joblib
```

### Inference Example
To load the production pipeline and generate dropout-risk scores for new incoming student registrations:

```python
import joblib
import pandas as pd

# Load serialized model pipeline
pipeline = joblib.load("best_dropout_pipeline.joblib")

# Load new incoming registration data (early in semester)
new_students = pd.read_csv("dataset_engineered.csv").head(5)

# Predict probability of non-completion
risk_probabilities = pipeline.predict_proba(new_students)[:, 1]
risk_decisions = pipeline.predict(new_students)

for i, (prob, dec) in enumerate(zip(risk_probabilities, risk_decisions)):
    print(f"Student Registration {i+1}: Risk Score = {prob:.2%}, Early Warning Flag = {dec}")
```

---

## 12. Research Limitations

1. **Single Institution and Discipline**: Data originates strictly from the Information Systems & Technology discipline within a single South African university (UKZN). Direct transferability to other disciplines (e.g., humanities, engineering) requires cross-institutional calibration.
2. **Derived Course-Level Proxy**: Non-completion at the course level serves as an operational proxy for overall university dropout. A student dropping or failing one module may still persist in their broader degree qualification.
3. **Class Imbalance & Threshold Tuning**: Non-completion represents ~23% of cases. Default probability thresholds (0.50) were used with cost-sensitive weighting; operational deployment should calibrate decision thresholds based on institutional intervention budgets.
4. **COVID-19 Policy Shock**: The sudden transition to emergency remote learning in 2020–2021 altered grading standards and student engagement patterns, creating distinct temporal cohorts.

---

## 13. Citation & Acknowledgments

If utilizing this methodology or code for further research, please cite:
* **Dataset**: Raghavjee, R., et al. (2026). *A comprehensive multi-source student dataset for academic analytics in higher education*. Data, 11(1). CC BY 4.0.
* **Methodology**: Cross-Industry Standard Process for Data Mining (CRISP-DM) framework adapted for South African Higher Education Early Warning Systems.
