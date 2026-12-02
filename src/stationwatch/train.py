"""Build, fit and score models. Only the validation rows are used here."""

from dataclasses import asdict, replace

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from stationwatch.data import features_and_label, fingerprint
from stationwatch.tracking import log_run

CHOOSE_ON = "valid_f1"


def build_model(cfg):
    """Make an unfitted model from the settings in the Config."""
    if cfg.model_type == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=cfg.logreg_c, max_iter=1000, random_state=cfg.seed),
        )
    return RandomForestClassifier(
        n_estimators=cfg.forest_n_estimators,
        max_depth=cfg.forest_max_depth,
        random_state=cfg.seed,
        n_jobs=1,
    )


def build_baseline():
    """The most-common-label baseline: it always answers the majority class."""
    return DummyClassifier(strategy="most_frequent")


def score_model(model, df, threshold, prefix):
    """Score a fitted model on the rows in df. Keys start with the prefix."""
    x, y = features_and_label(df)
    proba = model.predict_proba(x)[:, 1]
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        f"{prefix}_f1": float(f1_score(y, pred, zero_division=0)),
        f"{prefix}_precision": float(precision_score(y, pred, zero_division=0)),
        f"{prefix}_recall": float(recall_score(y, pred, zero_division=0)),
        f"{prefix}_accuracy": float(accuracy_score(y, pred)),
        f"{prefix}_avg_precision": float(average_precision_score(y, proba)),
        f"{prefix}_missed": int(fn),
        f"{prefix}_false_alarms": int(fp),
        f"{prefix}_caught": int(tp),
    }


def fit_model(cfg, train):
    """Fit a new model from the Config on the training rows."""
    x, y = features_and_label(train)
    model = build_model(cfg)
    model.fit(x, y)
    return model


def run_experiment(cfg, train, valid, log=True):
    """Fit on train, score on valid, and (optionally) write the run to the log."""
    model = fit_model(cfg, train)
    metrics = score_model(model, valid, cfg.threshold, "valid")
    if log:
        log_run(cfg.runs_dir, asdict(cfg), fingerprint(train), metrics)
    return model, metrics


def run_baseline(cfg, train, valid, log=True):
    """Score the most-common-label baseline on the same validation rows."""
    x, y = features_and_label(train)
    model = build_baseline().fit(x, y)
    metrics = score_model(model, valid, cfg.threshold, "valid")
    if log:
        settings = {**asdict(cfg), "model_type": "baseline"}
        log_run(cfg.runs_dir, settings, fingerprint(train), metrics)
    return metrics


SWEEP = [
    {"model_type": "logreg", "logreg_c": 0.01},
    {"model_type": "logreg", "logreg_c": 0.1},
    {"model_type": "logreg", "logreg_c": 1.0},
    {"model_type": "logreg", "logreg_c": 10.0},
    {"model_type": "forest", "forest_n_estimators": 100, "forest_max_depth": 4},
    {"model_type": "forest", "forest_n_estimators": 200, "forest_max_depth": 6},
    {"model_type": "forest", "forest_n_estimators": 200, "forest_max_depth": 8},
    {"model_type": "forest", "forest_n_estimators": 300, "forest_max_depth": 12},
]


def run_sweep(cfg, train, valid):
    """Run the baseline and every setting in SWEEP, logging each run."""
    run_baseline(cfg, train, valid)
    for settings in SWEEP:
        run_experiment(replace(cfg, **settings), train, valid)
