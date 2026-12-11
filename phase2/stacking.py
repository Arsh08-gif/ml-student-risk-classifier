from feature_selection import *
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

BASE_MODELS = {
    "RF": train_rf,
    "GB": train_gb_pipeline,
    "kNN": with_filter_selection(train_knn, 5),
}


def out_of_fold_probs(X, y, base_models, n_splits=5):
    """For every training row, get each base model's at-risk probability from a model that never saw that row."""
    oof = np.zeros((len(y), len(base_models)))
    inner = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    for tr, va in inner.split(X, y):
        for j, fit_fn in enumerate(base_models.values()):
            model = fit_fn(X.iloc[tr], y[tr])
            oof[va, j] = model.predict_proba(X.iloc[va])[:, 1]
    return oof

class StackedModel:
    """Base models produce probabilities; the meta-model combines them into the final prediction."""

    def __init__(self, base_models, meta):
        self.base_models = base_models
        self.meta = meta

    def _base_probs(self, X):
        return np.column_stack([m.predict_proba(X)[:, 1] for m in self.base_models])

    def predict_proba(self, X):
        return self.meta.predict_proba(self._base_probs(X))

    def predict(self, X):
        return self.meta.predict(self._base_probs(X))


def train_stack(X_train, y_train):
    """Train the meta-model on out-of-fold probabilities, then refit base models on all training rows."""
    oof = out_of_fold_probs(X_train, y_train, BASE_MODELS)
    meta = LogisticRegression(class_weight="balanced").fit(oof, y_train)
    fitted = [fit_fn(X_train, y_train) for fit_fn in BASE_MODELS.values()]
    return StackedModel(fitted, meta)

class AverageModel:
    """Ensemble without learning: final probability = plain average of the base models' probabilities."""

    def __init__(self, models):
        self.models = models

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.models], axis=0)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_average(X_train, y_train):
    return AverageModel([fit_fn(X_train, y_train) for fit_fn in BASE_MODELS.values()])

if __name__ == "__main__":
    df = load_full_data()
    y = (df["G3"] < 10).astype(int).values
    folds = make_folds(y)
    models = {
        "GB (Phase 1)": train_gb_pipeline,
        "RF (Phase 1)": train_rf,
        "kNN filter k=5": BASE_MODELS["kNN"],
        "Simple average": train_average,
        "Stacking": train_stack,
    }
    results = compare_models(df, models, folds, baseline="GB (Phase 1)")
    print(results.to_string(index=False))
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(exist_ok=True)
    results.to_csv(out_dir / "stacking.csv", index=False)