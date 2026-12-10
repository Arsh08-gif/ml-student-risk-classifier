from harness import *
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from student_project import train_gb_pipeline


def train_knn(X_train, y_train):
    """k-Nearest Neighbours: predicts by majority vote of the 15 most similar training students."""
    return KNeighborsClassifier(n_neighbors=15).fit(X_train, y_train)


class SelectedModel:
    """A trained model plus the list of columns it was trained on. Always feeds it only those columns."""

    def __init__(self, model, columns):
        self.model = model
        self.columns = columns

    def predict(self, X):
        return self.model.predict(X[self.columns])

    def predict_proba(self, X):
        return self.model.predict_proba(X[self.columns])


def with_importance_selection(fit_fn, k):
    """Wraps any training function so it first keeps only the k most important features."""
    def fit(X_train, y_train):
        ranker = GradientBoostingClassifier(random_state=42).fit(X_train, y_train)
        order = np.argsort(ranker.feature_importances_)[::-1]
        columns = X_train.columns[order[:k]]
        return SelectedModel(fit_fn(X_train[columns], y_train), columns)
    return fit

def with_filter_selection(fit_fn, k):
    """Wraps a training function so it first keeps the k features with the highest ANOVA F-score."""
    def fit(X_train, y_train):
        selector = SelectKBest(f_classif, k=k).fit(X_train, y_train)
        columns = X_train.columns[selector.get_support()]
        return SelectedModel(fit_fn(X_train[columns], y_train), columns)
    return fit

if __name__ == "__main__":
    df = load_full_data()
    y = (df["G3"] < 10).astype(int).values
    folds = make_folds(y)
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)

    for name, fit_fn in [("kNN", train_knn), ("GB", train_gb_pipeline), ("RF", train_rf)]:
        models = {f"{name} (all 56)": fit_fn}
        for k in [5, 10, 20]:
            models[f"{name} importance k={k}"] = with_importance_selection(fit_fn, k)
            models[f"{name} filter k={k}"] = with_filter_selection(fit_fn, k)
        results = compare_models(df, models, folds, baseline=f"{name} (all 56)")
        print(results.to_string(index=False), "\n")
        results.to_csv(out_dir / f"feature_selection_{name}.csv", index=False)