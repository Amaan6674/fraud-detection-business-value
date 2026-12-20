"""The three classifiers (no resampling), built fresh for every fold."""

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C


def build(name: str):
    if name == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(**C.LR_PARAMS))
    if name == "rf":
        return RandomForestClassifier(**C.RF_PARAMS)
    if name == "gb":
        return HistGradientBoostingClassifier(**C.GB_PARAMS)
    raise ValueError(name)


def fit_predict(name, X_train, y_train, X_val, X_test):
    """Train one model and return fraud probabilities on validation and test."""
    model = build(name).fit(X_train, y_train)
    return model.predict_proba(X_val)[:, 1], model.predict_proba(X_test)[:, 1]
