import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ── 1. Load ───────────────────────────────────────────────────────────────────
df = pd.read_csv('data/german_credit.csv', index_col=0)
print(f"✔ Loaded {len(df)} records | Columns: {df.columns.tolist()}\n")

# ── 2. Generate Risk Labels ───────────────────────────────────────────────────
# The original German Credit dataset has ~70% good / 30% bad.
# We recreate labels with a heuristic risk scorer.
SAVINGS_RISK  = {'little': 3, 'moderate': 2, 'quite rich': 1, 'rich': 0, 'NA': 2, 'unknown': 2}
CHECKING_RISK = {'little': 3, 'moderate': 2, 'rich': 0, 'NA': 2, 'unknown': 2}

def compute_risk_score(row):
    score = 0
    score += SAVINGS_RISK.get(str(row['Saving accounts']), 2)
    score += CHECKING_RISK.get(str(row['Checking account']), 2)
    score += min(row['Credit amount'] / 5000 * 3, 3)   # high amount → risky
    score += min(row['Duration'] / 20, 3)               # long term   → risky
    if row['Age'] < 25:   score += 1.5                  # young       → slightly riskier
    elif row['Age'] < 30: score += 0.5
    if row['Housing'] == 'rent': score += 1             # renting     → riskier
    return score

np.random.seed(42)
df['_score'] = df.apply(compute_risk_score, axis=1)
threshold = df['_score'].quantile(0.70)
df['Risk'] = (df['_score'] >= threshold).map({True: 'bad', False: 'good'})
df.drop(columns=['_score'], inplace=True)

print("Risk label distribution:")
print(df['Risk'].value_counts().to_string(), "\n")

# ── 3. Feature Engineering ────────────────────────────────────────────────────
FEATURE_COLS = [
    'Age', 'Sex', 'Job', 'Housing',
    'Saving accounts', 'Checking account',
    'Credit amount', 'Duration', 'Purpose'
]
CAT_COLS = ['Sex', 'Housing', 'Saving accounts', 'Checking account', 'Purpose']

df_enc = df[FEATURE_COLS].copy()
encoders = {}
for col in CAT_COLS:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df_enc[col].fillna('unknown').astype(str))
    encoders[col] = le

X = df_enc.values
y_le = LabelEncoder()
y = y_le.fit_transform(df['Risk'])        # good=0, bad=1

# ── 4. Train / Evaluate ───────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=8,
    min_samples_split=5,
    random_state=42,
    class_weight='balanced'
)
rf.fit(X_train, y_train)

y_pred = rf.predict(X_test)
print("── Model Evaluation (20% hold-out) ──────────────────────────────────────")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}\n")
print(classification_report(y_test, y_pred, target_names=['good', 'bad']))

print("── Feature Importances ──────────────────────────────────────────────────")
imp = pd.Series(rf.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
for feat, val in imp.items():
    bar = '█' * int(val * 40)
    print(f"  {feat:<22} {val:.4f}  {bar}")
print()

# ── 5. Predict Full Dataset & Save ───────────────────────────────────────────
y_all   = rf.predict(X)
probas  = rf.predict_proba(X)
lmap    = dict(enumerate(y_le.classes_))

df_out = df.drop(columns=['Risk']).copy()
df_out['Predicted_Risk']     = [lmap[p] for p in y_all]
df_out['Risk_Confidence_%']  = (np.max(probas, axis=1) * 100).round(1)

out_path = 'data/german_credit_predicted.csv'
df_out.to_csv(out_path)

print(f"✔ Saved → '{out_path}'")
print(f"  New columns: Predicted_Risk, Risk_Confidence_%")
print(f"\nPrediction Summary:")
print(df_out['Predicted_Risk'].value_counts().to_string())
print(f"\nSample output (first 10 rows):")
print(df_out[['Age', 'Credit amount', 'Duration',
              'Predicted_Risk', 'Risk_Confidence_%']].head(10).to_string())
