import os
import re
import pandas as pd

output_dir = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(output_dir, "Dataset V1 - Raw Data (1)", "Dataset V1 - Raw Data")

print("Step 3: Loading DS1...")
ds1_path = os.path.join(base_dir, "ISTN TL Modules 2014-2021 - ANONYMIZED.xlsx")
df_ds1 = pd.read_excel(ds1_path, sheet_name=0)

# Define Target
fail_codes = ['F', 'FX', 'FA', 'FR', 'F/', 'FI', 'FW', 'F@', 'FB', 'F:']
pass_codes = ['P', 'PM', 'PF', 'P:', 'PA', 'CR']

is_cancelled = df_ds1['SUBJCANCDATE'].notnull()
is_fail = df_ds1['SUBJERES'].isin(fail_codes)
is_pass = df_ds1['SUBJERES'].isin(pass_codes)
is_valid = is_cancelled | is_fail | is_pass

print(f"Total DS1 rows: {len(df_ds1)}")
df_valid = df_ds1[is_valid].copy()
print(f"Valid cohort rows (excluding 1,896 unfinalized 2021 S2): {len(df_valid)}")

df_valid['target'] = (df_valid['SUBJCANCDATE'].notnull() | df_valid['SUBJERES'].isin(fail_codes)).astype(int)

# 1. Feature Engineering from DS1
# Age at registration year
df_valid['age'] = df_valid['YEAR'] - df_valid['BIRTHDATE'].dt.year

# Residence flag (RESYN: non-null means residence, null means off-campus)
df_valid['residence_flag'] = df_valid['RESYN'].notnull().astype(int)

# Funding flags
df_valid['nsfas_flag'] = (
    (df_valid['NSFASBURSARYYN'] == 'Y') | (df_valid['NSFASLOANYN'] == 'Y')
).astype(int)
df_valid['bursary_flag'] = (df_valid['BURSARYYN'] == 'Y').astype(int)
df_valid['loan_flag'] = (
    (df_valid['COUNCILLOANYN'] == 'Y') | (df_valid['NSFALOANYN'] == 'Y')
).astype(int)
df_valid['scholarship_flag'] = (
    (df_valid['SCHOLARSHIPYN'] == 'Y') | (df_valid['HIGHERDEGREEREMISSIONYN'] == 'Y')
).astype(int)

# Group rare home languages (keep top languages, group others)
top_langs = df_valid['HOMELANGDESC'].value_counts().head(5).index.tolist()
df_valid['home_lang_grouped'] = df_valid['HOMELANGDESC'].apply(lambda x: x if x in top_langs else 'Other')

# Qualification group (top qualifications)
top_quals = df_valid['QUAL'].value_counts().head(10).index.tolist()
df_valid['qual_grouped'] = df_valid['QUAL'].apply(lambda x: x if x in top_quals else 'Other')

# Block code (Semester)
df_valid['semester'] = df_valid['BC'].astype(str)

print("Step 3: Loading DS2 (School / Matric Results)...")
ds2_path = os.path.join(base_dir, "ISTN TL Modules 2014-2021 Matric Data - ANONYMISED.xlsx")
df_ds2 = pd.read_excel(ds2_path, sheet_name=0)

# Filter key subjects and take maximum matric percentage per student
def get_subj_marks(subj_codes, new_col_name):
    sub_df = df_ds2[df_ds2['SUBJECT'].isin(subj_codes) & df_ds2['MATRICPERC'].notnull()]
    # aggregate max mark per student if multiple records
    return sub_df.groupby('ANONSTUDNO')['MATRICPERC'].max().rename(new_col_name)

math_marks = get_subj_marks(['MATHN', 'MATH'], 'school_math_mark')
eng_marks = get_subj_marks(['ENGHN', 'ENG1N', 'ENGHL', 'ENGFA'], 'school_english_mark')
psci_marks = get_subj_marks(['PSCI', 'PSCIN'], 'school_physsci_mark')
acct_marks = get_subj_marks(['ACCTN', 'ACC', 'ACCN'], 'school_accounting_mark')
lo_marks = get_subj_marks(['LIFEO', 'LO'], 'school_lifeorientation_mark')

df_school = pd.concat([math_marks, eng_marks, psci_marks, acct_marks, lo_marks], axis=1).reset_index()
print(f"DS2 Aggregated school marks shape: {df_school.shape}")

# Merge school marks into df_valid
df_valid = df_valid.merge(df_school, on='ANONSTUDNO', how='left')
print(f"After merging DS2, shape: {df_valid.shape}")

print("Step 3: Loading DS3 & DS4 (LMS logs and activities)...")
log_dfs = []
act_dfs = []

for year in [2018, 2019, 2020, 2021]:
    ydir = os.path.join(base_dir, f"{year} LMS")
    for f in os.listdir(ydir):
        fpath = os.path.join(ydir, f)
        match = re.search(r'(?:Logs|Activity Completion)\s+(?:ISTN)?([0-9A-Z]{3,5})\s+(\d{4})', f)
        if not match:
            continue
        mod_code = match.group(1)
        full_mod = mod_code if mod_code.startswith("ISTN") else f"ISTN{mod_code}"
        file_year = int(match.group(2))
        
        if "Log" in f and f.endswith(".xlsx"):
            try:
                xl = pd.ExcelFile(fpath)
                sname = [s for s in xl.sheet_names if "Summary" in s or s.lower() in ["sheet2", "sheet3"]][0]
                df_s = pd.read_excel(fpath, sheet_name=sname)
                
                if df_s.iloc[0].astype(str).str.contains("total clicks").any():
                    new_cols = df_s.iloc[0].values
                    df_s = df_s.iloc[1:].copy()
                    stud_col = df_s.columns[0]
                    stud_ids = df_s[stud_col].astype(str).str.strip()
                    clicks_idx = [i for i, v in enumerate(new_cols) if "total clicks" in str(v).lower()]
                    quiz_idx = [i for i, v in enumerate(new_cols) if "quiz" in str(v).lower()]
                    file_idx = [i for i, v in enumerate(new_cols) if str(v).lower() in ["file", "folder"]]
                    
                    c_vals = pd.to_numeric(df_s.iloc[:, clicks_idx[0]], errors='coerce').fillna(0) if clicks_idx else 0
                    q_vals = pd.to_numeric(df_s.iloc[:, quiz_idx[0]], errors='coerce').fillna(0) if quiz_idx else 0
                    f_vals = 0
                    for fi in file_idx:
                        f_vals = f_vals + pd.to_numeric(df_s.iloc[:, fi], errors='coerce').fillna(0)
                        
                    temp = pd.DataFrame({
                        'ANONSTUDNO': stud_ids,
                        'YEAR': file_year,
                        'SUBJ': full_mod,
                        'lms_total_clicks': c_vals,
                        'lms_file_downloads': f_vals,
                        'lms_quiz_attempts': q_vals
                    })
                    temp = temp[temp['ANONSTUDNO'].str.startswith("STUD")].copy()
                    log_dfs.append(temp)
                else:
                    stud_col = None
                    for c in df_s.columns[:3]:
                        if df_s[c].astype(str).str.startswith("STUD").sum() > 0:
                            stud_col = c
                            break
                    if stud_col:
                        stud_ids = df_s[stud_col].astype(str).str.strip()
                        clicks_col = [c for c in df_s.columns if "total clicks" in str(c).lower()]
                        quiz_col = [c for c in df_s.columns if "quiz" in str(c).lower()]
                        file_cols = [c for c in df_s.columns if str(c).lower() in ["file", "folder"]]
                        
                        c_vals = pd.to_numeric(df_s[clicks_col[0]], errors='coerce').fillna(0) if clicks_col else 0
                        q_vals = pd.to_numeric(df_s[quiz_col[0]], errors='coerce').fillna(0) if quiz_col else 0
                        f_vals = 0
                        for fc in file_cols:
                            f_vals = f_vals + pd.to_numeric(df_s[fc], errors='coerce').fillna(0)
                            
                        temp = pd.DataFrame({
                            'ANONSTUDNO': stud_ids,
                            'YEAR': file_year,
                            'SUBJ': full_mod,
                            'lms_total_clicks': c_vals,
                            'lms_file_downloads': f_vals,
                            'lms_quiz_attempts': q_vals
                        })
                        temp = temp[temp['ANONSTUDNO'].str.startswith("STUD")].copy()
                        log_dfs.append(temp)
            except Exception as e:
                print(f"Error {f}: {e}")
                
        elif "Activity" in f and f.endswith(".xlsx"):
            try:
                xl = pd.ExcelFile(fpath)
                sname = [s for s in xl.sheet_names if "Summary" in s]
                if sname:
                    df_a = pd.read_excel(fpath, sheet_name=sname[0])
                    stud_col = None
                    for c in df_a.columns[:3]:
                        if df_a[c].astype(str).str.startswith("STUD").sum() > 0:
                            stud_col = c
                            break
                    comp_col = [c for c in df_a.columns if "completed" in str(c).lower() and "%" not in str(c) and "not" not in str(c).lower()]
                    if stud_col and comp_col:
                        stud_ids = df_a[stud_col].astype(str).str.strip()
                        comp_vals = pd.to_numeric(df_a[comp_col[0]], errors='coerce').fillna(0)
                        temp = pd.DataFrame({
                            'ANONSTUDNO': stud_ids,
                            'YEAR': file_year,
                            'SUBJ': full_mod,
                            'lms_activities_completed': comp_vals
                        })
                        temp = temp[temp['ANONSTUDNO'].str.startswith("STUD")].copy()
                        act_dfs.append(temp)
            except Exception as e:
                print(f"Error {f}: {e}")

all_logs = pd.concat(log_dfs, ignore_index=True).drop_duplicates(subset=['ANONSTUDNO', 'YEAR', 'SUBJ'])
all_acts = pd.concat(act_dfs, ignore_index=True).drop_duplicates(subset=['ANONSTUDNO', 'YEAR', 'SUBJ'])

df_lms = all_logs.merge(all_acts, on=['ANONSTUDNO', 'YEAR', 'SUBJ'], how='outer')
df_lms['has_lms_records'] = 1

# Merge LMS features into df_valid
df_valid = df_valid.merge(df_lms, on=['ANONSTUDNO', 'YEAR', 'SUBJ'], how='left')

# For rows without LMS logs, fill engagement with 0 and has_lms_records with 0
df_valid['has_lms_records'] = df_valid['has_lms_records'].fillna(0).astype(int)
for col in ['lms_total_clicks', 'lms_file_downloads', 'lms_quiz_attempts', 'lms_activities_completed']:
    df_valid[col] = df_valid[col].fillna(0)

print(f"Dataset after merging LMS: {df_valid.shape}")
print("LMS record presence in valid cohort:")
print(df_valid['has_lms_records'].value_counts())

# Select Final Features and Target
selected_cols = [
    'ANONSTUDNO', # ID for GroupShuffleSplit
    'YEAR',       # for temporal robustness evaluation
    'target',     # target
    # Demographics
    'age',
    'GENDER',
    'RACE',
    'home_lang_grouped',
    'QUINTILE',
    'MATRICPOINTS',
    'residence_flag',
    # Funding
    'nsfas_flag',
    'bursary_flag',
    'loan_flag',
    'scholarship_flag',
    'FUNDINGTOTALPAID',
    # Academic & Course Context
    'qual_grouped',
    'UGPG',
    'SUBJ',
    'semester',
    # School subject marks (DS2)
    'school_math_mark',
    'school_english_mark',
    'school_physsci_mark',
    'school_accounting_mark',
    'school_lifeorientation_mark',
    # LMS engagement (DS3 & DS4)
    'lms_total_clicks',
    'lms_file_downloads',
    'lms_quiz_attempts',
    'lms_activities_completed',
    'has_lms_records'
]

df_model = df_valid[selected_cols].copy()
save_path = os.path.join(output_dir, "dataset_engineered.csv")
df_model.to_csv(save_path, index=False)
print(f"Engineered dataset saved successfully to {save_path} with shape {df_model.shape}!")
