import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from student_project import load_data

FULL_DATA = ROOT / "datasets" / "student-mat.csv"


def load_full_data():
    """Load the full dataset (395 students), not the mini one."""
    return load_data(FULL_DATA)

def make_folds(y, n_splits=5, n_repeats=5, seed=42):
    """5 stratified folds, repeated with 5 different shuffles = 25 (train_idx, test_idx) rounds."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return list(rskf.split(np.zeros(len(y)), y))

class FoldPreprocessor:
    """Learns preprocessing settings from training rows only, so test rows never influence them."""

    def fit(self, df):
        X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
        self.cat_cols = X.select_dtypes(exclude="number").columns.tolist()
        self.num_cols = X.select_dtypes(include="number").columns.tolist()
        self.medians = X[self.num_cols].median()
        self.modes = X[self.cat_cols].mode().iloc[0]
        self.mins = X[self.num_cols].min()
        self.maxs = X[self.num_cols].max()
        X = X.fillna(self.medians).fillna(self.modes)
        self.columns = pd.get_dummies(X, columns=self.cat_cols, dtype=int).columns.tolist()
        return self

    def transform(self, df):
        X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
        X = X.fillna(self.medians).fillna(self.modes)
        X = pd.get_dummies(X, columns=self.cat_cols, dtype=int)
        X = X.reindex(columns=self.columns, fill_value=0)
        for col in self.num_cols:
            spread = self.maxs[col] - self.mins[col]
            if spread > 0:
                X[col] = (X[col] - self.mins[col]) / spread
            else:
                X[col] = 0.0
        return X
    
def cross_validate(df, fit_fn, folds):
    """Train and score a model on every fold. Returns arrays of F1 and ROC-AUC, one per fold."""
    y = (df["G3"] < 10).astype(int).values
    f1s, aucs = [], []
    for train_idx, test_idx in folds:
        pre = FoldPreprocessor().fit(df.iloc[train_idx])
        X_train = pre.transform(df.iloc[train_idx])
        X_test = pre.transform(df.iloc[test_idx])
        model = fit_fn(X_train, y[train_idx])
        f1s.append(f1_score(y[test_idx], model.predict(X_test), zero_division=0))
        aucs.append(roc_auc_score(y[test_idx], model.predict_proba(X_test)[:, 1]))
    return np.array(f1s), np.array(aucs)

def train_rf(X_train, y_train):
    """Phase 1 from-scratch Random Forest, with the same settings used in Phase 1."""
    from student_project import RandomForest
    rf = RandomForest(n_estimators=5, max_depth=4, sample_size=64, random_state=42)
    return rf.fit(X_train, y_train)

def compare_models(df, models, folds, baseline=None):
    """Run every model through the same folds. If baseline is given, also report how often each model beat it."""
    rows = []
    scores = {}
    for name, fit_fn in models.items():
        f1s, aucs = cross_validate(df, fit_fn, folds)
        scores[name] = (f1s, aucs)
        row = {"model": name,
               "F1_mean": f1s.mean(), "F1_std": f1s.std(),
               "AUC_mean": aucs.mean(), "AUC_std": aucs.std()}
        if baseline is not None:
            base_f1s, base_aucs = scores[baseline]
            row["F1_win_rate"] = (f1s > base_f1s).mean()
            row["AUC_win_rate"] = (aucs > base_aucs).mean()
        rows.append(row)
    return pd.DataFrame(rows).round(3)

if __name__ == "__main__":
    from student_project import train_gb_pipeline
    df = load_full_data()
    y = (df["G3"] < 10).astype(int).values
    folds = make_folds(y)
    models = {
        "Gradient Boosting": train_gb_pipeline,
        "Random Forest": train_rf,
    }
    results = compare_models(df, models, folds)
    print(results.to_string(index=False))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    results.to_csv(out_dir / "baseline.csv", index=False)
    print("Saved to", out_dir / "baseline.csv")