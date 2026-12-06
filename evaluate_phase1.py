"""
    Phase 1 evaluation: trains both models on a stratified train/validation
    split of the mini dataset and reports F1 and ROC-AUC on the validation set.

    Split settings match the autograder tests (test_size=0.3, random_state=42,
    stratify=y), so the numbers here match what the tests check.

    Run from the repo root:
        python evaluate_phase1.py
"""

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, roc_auc_score
from student_project import load_data, preprocess_data, train_gb_pipeline, RandomForest

df = load_data()
data = preprocess_data(df)

X = data.drop(columns=["at_risk"])
y = data["at_risk"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("Train:", X_train.shape, "class counts:", y_train.value_counts().to_dict())
print("Val:  ", X_val.shape, "class counts:", y_val.value_counts().to_dict())

dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy_f1 = f1_score(y_val, dummy.predict(X_val), zero_division=0)

gb = train_gb_pipeline(X_train, y_train)
gb_f1 = f1_score(y_val, gb.predict(X_val), zero_division=0)
gb_auc = roc_auc_score(y_val, gb.predict_proba(X_val)[:, 1])

print(f"Dummy              F1={dummy_f1:.2f}")
print(f"Gradient Boosting  F1={gb_f1:.2f}  ROC-AUC={gb_auc:.2f}")

rf = RandomForest(n_estimators=5, max_depth=4, sample_size=min(64, len(X_train)), random_state=42)
rf.fit(X_train.values, y_train.values)
rf_f1 = f1_score(y_val, rf.predict(X_val.values), zero_division=0)
rf_auc = roc_auc_score(y_val, rf.predict_proba(X_val.values)[:, 1])

print(f"Random Forest      F1={rf_f1:.2f}  ROC-AUC={rf_auc:.2f}")