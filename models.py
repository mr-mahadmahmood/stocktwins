"""The prediction models and their accuracy tests (used by the Model lab page)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report, mean_absolute_error,
                             mean_squared_error, precision_recall_fscore_support, r2_score)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.decomposition import PCA
from sklearn.svm import SVC

# Models marked "co-movement" read each company's daily (market-adjusted) returns.
# The others read the 9 behaviour measures.
MODELS = ["Logistic regression (co-movement)", "SVM (co-movement)", "k-NN (co-movement)",
          "Gradient boosting (co-movement)", "k-NN (9 measures)", "Random forest (co-movement)",
          "k-means (co-movement)", "Baseline"]


def uses_comovement(name):
    return "co-movement" in name


class SectorProfile(BaseEstimator, TransformerMixin):
    """Turn a company's daily returns into 11 numbers: its correlation with each
    sector's average daily return.

    The sector averages are built only from the training companies. While training,
    each company is left out of its own sector's average, so it cannot see itself.
    """

    def fit(self, X, y):
        self.fit_transform(X, y)
        return self

    @staticmethod
    def _standardise(rows):
        rows = np.asarray(rows, dtype=float)
        rows = rows - rows.mean(axis=1, keepdims=True)
        return rows / rows.std(axis=1, keepdims=True)

    def fit_transform(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        self.sectors_ = np.unique(y)
        self.sums_ = np.array([X[y == s].sum(axis=0) for s in self.sectors_])
        self.counts_ = np.array([(y == s).sum() for s in self.sectors_])
        means = self.sums_ / self.counts_[:, None]
        out = self._standardise(X) @ self._standardise(means).T / X.shape[1]
        for i, s in enumerate(y):            # leave each company out of its own sector
            j = np.searchsorted(self.sectors_, s)
            if self.counts_[j] > 1:
                others = (self.sums_[j] - X[i]) / (self.counts_[j] - 1)
                out[i, j] = np.corrcoef(X[i], others)[0, 1]
        return out

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        means = self.sums_ / self.counts_[:, None]
        return self._standardise(X) @ self._standardise(means).T / X.shape[1]


class KMeansSectorClassifier(BaseEstimator, ClassifierMixin):
    """k-means turned into a classifier, on co-movement.

    Each company's market-adjusted daily moves are standardised, squeezed to 10
    patterns with PCA and scaled to length 1, then grouped by k-means. k-means itself
    never sees the sectors. After grouping the training companies, each group is
    labelled with its most common sector, and a new company gets the label of the
    group it falls into. PCA and k-means are fitted on training companies only.
    """

    def __init__(self, n_clusters=11):
        self.n_clusters = n_clusters

    @staticmethod
    def _rows(X):
        X = np.asarray(X, dtype=float)
        X = X - X.mean(axis=1, keepdims=True)
        return X / X.std(axis=1, keepdims=True)

    def fit(self, X, y):
        y = np.asarray(y)
        rows = self._rows(X)
        self.pca_ = PCA(n_components=10, random_state=42).fit(rows)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=30, random_state=42)
        self.kmeans_.fit(normalize(self.pca_.transform(rows)))
        self.classes_ = np.unique(y)
        self.sector_of_ = pd.Series(y).groupby(self.kmeans_.labels_).agg(lambda s: s.mode()[0]).to_dict()
        return self

    def transform(self, X):
        return normalize(self.pca_.transform(self._rows(X)))

    def predict(self, X):
        groups = self.kmeans_.predict(self.transform(X))
        return np.array([self.sector_of_[g] for g in groups])


def build_model(name, n_neighbors=5, weights="distance", n_clusters=11):
    if name == "Logistic regression (co-movement)":
        return make_pipeline(SectorProfile(), StandardScaler(), LogisticRegression(C=10, max_iter=5000))
    if name == "SVM (co-movement)":
        return make_pipeline(SectorProfile(), StandardScaler(), SVC(C=1, kernel="linear", random_state=42))
    if name == "Gradient boosting (co-movement)":
        return make_pipeline(SectorProfile(), HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.08, random_state=42))
    if name == "k-NN (co-movement)":
        return make_pipeline(SectorProfile(), KNeighborsClassifier(
            n_neighbors=n_neighbors, weights=weights, metric="cosine"))
    if name == "k-NN (9 measures)":
        return make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights))
    if name == "k-means (co-movement)":
        return KMeansSectorClassifier(n_clusters=n_clusters)
    if name == "Random forest (co-movement)":
        return make_pipeline(SectorProfile(), RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=42))
    return DummyClassifier(strategy="most_frequent")


def cross_validate_model(model, X, y, folds=5):
    """5-fold cross-validation: every company is predicted by a model that never saw it.

    Returns the out-of-fold predictions, the accuracy of each fold, and the accuracy
    on the training data itself (to show overfitting).
    """
    X, y = np.asarray(X), np.asarray(y)
    predictions = np.empty(len(y), dtype=object)
    fold_accuracy = []
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    for train, test in splitter.split(X, y):
        fitted = clone(model).fit(X[train], y[train])
        predictions[test] = fitted.predict(X[test])
        fold_accuracy.append(accuracy_score(y[test], predictions[test]))
    train_accuracy = accuracy_score(y, clone(model).fit(X, y).predict(X))
    return predictions, fold_accuracy, train_accuracy


def scores(y, predictions):
    macro = precision_recall_fscore_support(y, predictions, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y, predictions, average="weighted", zero_division=0)
    return {
        "Accuracy": accuracy_score(y, predictions),
        "Balanced accuracy": balanced_accuracy_score(y, predictions),
        "Precision (macro)": macro[0],
        "Recall (macro)": macro[1],
        "F1 score (macro)": macro[2],
        "Precision (weighted)": weighted[0],
        "Recall (weighted)": weighted[1],
        "F1 score (weighted)": weighted[2],
    }


def per_sector(y, predictions):
    report = classification_report(y, predictions, output_dict=True, zero_division=0)
    rows = {k: v for k, v in report.items() if k not in ("accuracy", "macro avg", "weighted avg")}
    table = pd.DataFrame(rows).T
    table["support"] = table["support"].astype(int)
    return table.rename(columns={"f1-score": "f1"})


# ---------------------------------------------------------------- regression: forecast 2025 risk
REG_MODELS = ["Linear regression", "Ridge regression", "Random forest regressor",
              "Naive guess (risk of the last 6 months)", "Baseline (average risk)"]


def build_regressor(name):
    if name == "Linear regression":
        return make_pipeline(StandardScaler(), LinearRegression())
    if name == "Ridge regression":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "Random forest regressor":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=42)
    return None


def cross_validate_regression(name, X, y, folds=5):
    """5-fold cross-validation over companies. X holds 2019-2024 behaviour, y the real 2025 risk."""
    X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    if name.startswith("Naive"):
        return X[:, -1].copy(), r2_score(y, X[:, -1])      # last column = volatility of the last 6 months
    predictions = np.empty(len(y))
    for train, test in KFold(n_splits=folds, shuffle=True, random_state=42).split(X):
        if name.startswith("Baseline"):
            predictions[test] = y[train].mean()
        else:
            predictions[test] = clone(build_regressor(name)).fit(X[train], y[train]).predict(X[test])
    if name.startswith("Baseline"):
        return predictions, 0.0
    train_r2 = r2_score(y, clone(build_regressor(name)).fit(X, y).predict(X))
    return predictions, train_r2


def regression_scores(y, predictions):
    mse = mean_squared_error(y, predictions)
    return {"R²": r2_score(y, predictions), "MSE": mse, "RMSE": float(np.sqrt(mse)),
            "MAE": mean_absolute_error(y, predictions)}
