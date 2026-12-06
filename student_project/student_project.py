# student_project/student_project.py
"""
CS5100 Phase 1: Student Success Prediction.

Loads and preprocesses the UCI student-mat dataset, trains a scikit-learn
Gradient Boosting pipeline, and implements a Random Forest from scratch
(bootstrapping + majority vote) to predict at_risk = (G3 < 10).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter

# -------------------------
# Section A: Data Loading
# -------------------------
def load_data(path=None):
    """
        Load the student dataset.

        - If path is given: load that file.
        - If path is None, use the first file that exists, in this order:
            1. student-mat-mini.csv in repo root
            2. datasets/student-mat-mini.csv
            3. datasets/student-mat.csv
            4. student-mat.csv in repo root
        - The separator is auto-detected, because the full UCI file uses ';'
        and the mini file uses ','.
        - Return: pandas.DataFrame
    """
    # raise NotImplementedError(
    #     "load_data() is not implemented. Please load 'student-mat-mini.csv' (repo root) "
    #     "or 'datasets/student-mat-mini.csv' and return a pandas DataFrame. "
    #     "See scripts/generate_mini_dataset.py for generating the mini CSV."
    # )
    
    if path is None:
        root = Path(__file__).resolve().parents[1]
        candidates = [
            root / "student-mat-mini.csv",
            root / "datasets" / "student-mat-mini.csv",
            root / "datasets" / "student-mat.csv",
            root / "student-mat.csv",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError("No student dataset found in repo root or datasets/.")

    return pd.read_csv(path, sep=None, engine="python")


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
        Return summary statistics of the dataset as a dictionary:
        {"mean_G3": average final grade, "median_absences": median absences}
    """
    # raise NotImplementedError("summary_stats() not implemented. Compute mean_G3 and median_absences.")
    df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
    }


def compute_correlations():
    """
        Return a DataFrame of pairwise correlations between all numeric columns.
        Text columns are skipped.
    """
    # raise NotImplementedError("compute_correlations() not implemented. Return df.corr(numeric_only=True).")
    df = load_data()
    return df.corr(numeric_only=True)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    # raise NotImplementedError("preprocess_data(df) not implemented. See docstring for expected contract.")
    df = df.copy()
    y = (df["G3"] < 10).astype(int)
    X = df.drop(columns=["G1", "G2", "G3", "at_risk"], errors="ignore")
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_cols = X.select_dtypes(include="number").columns.tolist()
    for col in num_cols:
        X[col] = X[col].fillna(X[col].median())

    for col in cat_cols:
        X[col] = X[col].fillna(X[col].mode()[0])

    X = pd.get_dummies(X, columns=cat_cols, dtype=int)
    for col in num_cols:
        col_min = X[col].min()
        col_max = X[col].max()
        if col_max > col_min:
            X[col] = (X[col] - col_min) / (col_max - col_min)
        else:
            X[col] = 0.0

    X["at_risk"] = y
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline 
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
        Build and fit a sklearn Pipeline:
        ("preprocessor", ColumnTransformer) -> ("classifier", GradientBoostingClassifier)

        The input is expected to be already preprocessed by preprocess_data().
        The preprocessor only imputes missing numeric values (median) as a
        safeguard; columns are selected by dtype, so it also works when column
        names are plain integers.

        Returns the fitted pipeline (supports .predict and .predict_proba).
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer, make_column_selector
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import MinMaxScaler
    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    # model = Pipeline([("classifier", GradientBoostingClassifier())])
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    # raise NotImplementedError(
    #     "train_gb_pipeline() not implemented. Build a pipeline with a 'preprocessor' step and fit it."
    # )
    preprocessor = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), make_column_selector(dtype_include=np.number)),
    ])
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(random_state=42)),
    ])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) 
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
            Binary decision tree built with Gini impurity.
            max_depth: maximum number of question levels (None = no limit).
            The fitted tree is stored in self.tree as nested dictionaries.
        """
        self.max_depth = max_depth
        self.tree = None

    @staticmethod
    def _gini(y):
        """Return the Gini impurity of a group of labels (0 = pure, 0.5 = evenly mixed for 2 classes)."""
        if len(y) == 0:
            return 0.0
        _, counts = np.unique(y, return_counts=True)
        p = counts / len(y)
        return 1.0 - np.sum(p ** 2)
    
    def _best_split(self, X, y):
        """
            Try every column and every distinct value in it as a threshold.
            Return (feature, threshold) of the split with the lowest weighted Gini,
            or (None, None) if no split improves on the current group.
        """
        best_feature, best_threshold = None, None
        best_score = self._gini(y)
        n = len(y)

        for feature in range(X.shape[1]):
            for threshold in np.unique(X[:, feature]):
                left = X[:, feature] <= threshold
                right = ~left
                if left.sum() == 0 or right.sum() == 0:
                    continue
                score = (left.sum() / n) * self._gini(y[left]) + (right.sum() / n) * self._gini(y[right])
                if score < best_score:
                    best_feature, best_threshold, best_score = feature, threshold, score

        return best_feature, best_threshold

    def _build(self, X, y, depth):
        """
            Recursively build the tree. Returns a leaf {"leaf": True, "value": label}
            when max_depth is reached or no split helps; otherwise a node with
            "feature", "threshold", and "left"/"right" subtrees.
        """
        majority = Counter(y.tolist()).most_common(1)[0][0]

        if self.max_depth is not None and depth >= self.max_depth:
            return {"leaf": True, "value": majority}

        feature, threshold = self._best_split(X, y)
        if feature is None:
            return {"leaf": True, "value": majority}

        left = X[:, feature] <= threshold
        return {
            "leaf": False,
            "feature": feature,
            "threshold": float(threshold),
            "left": self._build(X[left], y[left], depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        }
    
    def fit(self, X, y):
        """Build the tree from training data X (rows = students) and labels y."""
        # raise NotImplementedError("DecisionTree.fit not implemented (student task)")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.tree = self._build(X, y, depth=0)
        return self

    def predict(self, X):
        """Return one predicted label per row of X."""
        # raise NotImplementedError("DecisionTree.predict not implemented (student task)")
        X = np.asarray(X, dtype=float)
        answers = []
        for row in X:
            answers.append(self._predict_one(row))
        return np.array(answers)
    
    def _predict_one(self, row):
        """Walk one row down the tree, following the questions, until a leaf; return its label."""
        node = self.tree
        while not node["leaf"]:
            if row[node["feature"]] <= node["threshold"]:
                node = node["left"]
            else:
                node = node["right"]
        return node["value"]


class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
            Random Forest (bagging) built from scratch on DecisionTree.
            n_estimators: number of trees
            max_depth: max depth of each tree
            sample_size: rows drawn per tree (None = same as training size)
            random_state: seed for reproducible bootstrap samples
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """
            Train n_estimators trees, each on a bootstrap sample
            (rows drawn at random with replacement). Trees are stored in self.trees.
        """
        # raise NotImplementedError("RandomForest.fit not implemented (student task)")
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = len(X)
        size = self.sample_size if self.sample_size is not None else n
        rng = np.random.default_rng(self.random_state)

        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n, size=size, replace=True)
            tree = DecisionTree(max_depth=self.max_depth)
            tree.fit(X[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X):
        """Majority vote across all trees for each row. Ties go to 1 (at risk)."""
        # raise NotImplementedError("RandomForest.predict not implemented (student task)")
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])

        final = []
        for i in range(X.shape[0]):
            votes = all_preds[:, i]
            count_1 = np.sum(votes == 1)
            count_0 = np.sum(votes == 0)
            final.append(1 if count_1 >= count_0 else 0)
        return np.array(final)
    
    def predict_proba(self, X):
        """
            Return an array of shape (n_rows, 2): column 0 = fraction of trees
            voting 0, column 1 = fraction voting 1. Used as the score for ROC-AUC.
        """
        X = np.asarray(X, dtype=float)
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        p1 = all_preds.mean(axis=0)
        return np.column_stack([1 - p1, p1])
