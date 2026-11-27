"""Classical baseline: handcrafted features -> standardisation -> SVM / MLP.

Hyper-parameters are chosen by *leave-speakers-out* cross-validation (GroupKFold on
actor ID) so the selection never rewards memorising a speaker's voice.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import SEED


def _candidates():
    return {
        "svm": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", SVC(kernel="rbf", class_weight="balanced", random_state=SEED))]),
            {"clf__C": [1, 3, 10, 30], "clf__gamma": ["scale", 0.003, 0.001]},
        ),
        "mlp": (
            Pipeline([("scaler", StandardScaler()),
                      ("clf", MLPClassifier(hidden_layer_sizes=(256, 128), early_stopping=True,
                                            max_iter=600, random_state=SEED))]),
            {"clf__alpha": [1e-3, 1e-2, 1e-1, 1.0]},
        ),
    }


def train_classical(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5, verbose=True):
    """Grid-search each candidate with speaker-grouped CV; refit the best with probabilities."""
    cv = GroupKFold(n_splits=n_splits)
    results = {}
    best_name, best_search = None, None
    for name, (pipe, grid) in _candidates().items():
        search = GridSearchCV(pipe, grid, cv=cv, scoring="balanced_accuracy", n_jobs=-1)
        search.fit(X, y, groups=groups)
        results[name] = {"cv_uar": float(search.best_score_), "best_params": search.best_params_}
        if verbose:
            print(f"  [{name}] speaker-CV UAR = {search.best_score_:.3f}  params={search.best_params_}")
        if best_search is None or search.best_score_ > best_search.best_score_:
            best_name, best_search = name, search

    model = best_search.best_estimator_
    if best_name == "svm":                     # Platt scaling for calibrated probabilities
        model.set_params(clf__probability=True)
    model.fit(X, y)
    return model, best_name, results
