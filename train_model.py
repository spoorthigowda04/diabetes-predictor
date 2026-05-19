# ── IMPORTS ───────────────────────────────────────────────────────────────
import pandas as pd
import numpy as np
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import shap

# ── STEP 1: LOAD ──────────────────────────────────────────────────────────
print("Loading diabetes.csv...")
df = pd.read_csv('diabetes.csv')
print(f"Shape: {df.shape}")
print(df.head(3))

# ── STEP 2: FIX MISSING VALUES ────────────────────────────────────────────
print("\nFixing zero values...")
cols_to_fix = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
for col in cols_to_fix:
    count = (df[col] == 0).sum()
    df[col] = df[col].replace(0, np.nan)
    df[col] = df[col].fillna(df[col].mean())
    print(f"  {col}: fixed {count} zeros → replaced with mean")

# ── STEP 3: SPLIT FEATURES AND LABEL ──────────────────────────────────────
feature_cols = [
    'Pregnancies', 'Glucose', 'BloodPressure',
    'SkinThickness', 'Insulin', 'BMI',
    'DiabetesPedigreeFunction', 'Age'
]

X = df[feature_cols].values   # all measurements
y = df['Outcome'].values       # 0 = no diabetes, 1 = diabetes

print(f"\nNon-diabetic: {(y==0).sum()} | Diabetic: {(y==1).sum()}")

# ── STEP 4: TRAIN / TEST SPLIT ────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 80% train, 20% test
    random_state=42,    # same split every time
    stratify=y          # keep same ratio in both splits
)
print(f"\nTrain rows: {X_train.shape[0]}")
print(f"Test rows:  {X_test.shape[0]}")

# ── STEP 5: SCALE ─────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)  # learn + apply
X_test  = scaler.transform(X_test)       # only apply (never relearn!)
print("\nScaling done")

# ── STEP 6: SMOTE ─────────────────────────────────────────────────────────
print("\nApplying SMOTE...")
print(f"  Before → Non-diabetic: {(y_train==0).sum()} | Diabetic: {(y_train==1).sum()}")
smote = SMOTE(random_state=42)
X_train, y_train = smote.fit_resample(X_train, y_train)
print(f"  After  → Non-diabetic: {(y_train==0).sum()} | Diabetic: {(y_train==1).sum()}")

# ── STEP 7: TRAIN 3 MODELS ────────────────────────────────────────────────
print("\nTraining models...")

lr = LogisticRegression(max_iter=1000, random_state=42)
lr.fit(X_train, y_train)
print("  ✓ Logistic Regression done")

rf = RandomForestClassifier(n_estimators=200, max_depth=8,
                             random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
print("  ✓ Random Forest done")

xgb = XGBClassifier(n_estimators=300, max_depth=6,
                     learning_rate=0.05, subsample=0.8,
                     colsample_bytree=0.8, eval_metric='logloss',
                     random_state=42, verbosity=0)
xgb.fit(X_train, y_train)
print("  ✓ XGBoost done")

# ── STEP 8: EVALUATE ──────────────────────────────────────────────────────
print("\n========================================")
print(f"{'Model':<22} {'Accuracy':>9} {'F1':>8} {'AUC':>8}")
print("========================================")

results = {}
for name, model in [('Logistic Regression', lr),
                     ('Random Forest',       rf),
                     ('XGBoost',             xgb)]:
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    acc = round(accuracy_score(y_test, preds) * 100, 1)
    f1  = round(f1_score(y_test, preds) * 100, 1)
    auc = round(roc_auc_score(y_test, probs), 3)
    results[name] = {'accuracy': acc, 'f1': f1, 'auc': auc}
    print(f"{name:<22} {acc:>8}% {f1:>7}% {auc:>8}")

# ── STEP 9: SHAP EXPLAINER ────────────────────────────────────────────────
print("\nBuilding SHAP explainer on XGBoost...")
explainer = shap.TreeExplainer(xgb)
print("  ✓ SHAP ready")

# ── STEP 10: SAVE EVERYTHING ──────────────────────────────────────────────
os.makedirs('models', exist_ok=True)

artifact = {
    'scaler':       scaler,
    'lr':           lr,
    'rf':           rf,
    'xgb':          xgb,
    'explainer':    explainer,
    'feature_cols': feature_cols,
    'results':      results
}

with open('models/diabetes.pkl', 'wb') as f:
    pickle.dump(artifact, f)

print("\n  ✓ Saved → models/diabetes.pkl")
print("\n✅ All done! Now run: streamlit run app.py")