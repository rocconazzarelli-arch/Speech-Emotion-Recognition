"""Speaker-independent 6-fold cross-validation on RAVDESS.

Fold k tests actors 4k+1 .. 4k+4 (2 male, 2 female). Every speaker is tested exactly once, by a
model that never heard them. Models:

  svm          206 handcrafted features -> RBF-SVM (hyper-parameters by inner GroupKFold)
  cnn          the from-scratch CNN v2 (noise augmentation); early stopping on 2 actors of the
               next fold, so the test actors are never used for model selection
  wavlm        frozen WavLM Base+  -> layer-weighted MLP head, RAVDESS training actors only
  wav2vec2     frozen wav2vec 2.0  -> layer-weighted MLP head, RAVDESS training actors only

Results are merged into reports/kfold/results.json so models can be run in separate processes.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from . import corpora, data
from .config import REPORTS_DIR
from .evaluate import compute_metrics

FOLDS = [tuple(range(4 * k + 1, 4 * k + 5)) for k in range(6)]
OUT = REPORTS_DIR / "kfold"


def fold_masks(actors: np.ndarray, k: int):
    test = np.isin(actors, FOLDS[k])
    val = np.isin(actors, FOLDS[(k + 1) % 6][:2])          # 1 male + 1 female, CNN early stopping only
    return test, val, ~test & ~val


def _load():
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "results.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _update(name, value):
    """Read-modify-write under an exclusive lock, so parallel runs never drop each other's results."""
    import fcntl
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        res = _load()
        res[name] = value
        (OUT / "results.json").write_text(json.dumps(res, indent=1))
        fcntl.flock(lock, fcntl.LOCK_UN)


def summarize(res: dict) -> pd.DataFrame:
    rows = []
    for name, r in res.items():
        u = np.array([f["uar"] for f in r["folds"]])
        a = np.array([f["accuracy"] for f in r["folds"]])
        rows.append({"model": name, "UAR mean": u.mean(), "UAR std": u.std(ddof=1), "UAR min": u.min(),
                     "UAR max": u.max(), "accuracy mean": a.mean(), "folds": len(u)})
    return pd.DataFrame(rows).sort_values("UAR mean", ascending=False)


def run(models=("svm", "wavlm", "wav2vec2", "cnn"), cnn_epochs: int = 80):
    df = data.build_index()
    y, actors = df.label.to_numpy(), df.actor.to_numpy()
    res = {}

    feats = {}
    if "svm" in models or "cnn" in models:
        feats["hand"], feats["mel"] = data.load_features(df)
    for enc in ("wavlm", "wav2vec2"):
        if any(m.startswith(enc) for m in models):
            from .pretrained import extract_corpus
            feats[enc] = extract_corpus(corpora.ravdess_index(), enc, "ravdess")
    for name in models:
        print(f"\n=== {name}: 6 speaker-independent folds ===", flush=True)
        folds, pooled_true, pooled_proba = [], [], []
        for k in range(6):
            t0 = time.time()
            te, va, tr = fold_masks(actors, k)
            trval = tr | va
            if name == "svm":
                from .models.classical import train_classical
                model, kind, _ = train_classical(feats["hand"][trval], y[trval], actors[trval], verbose=False)
                proba = model.predict_proba(feats["hand"][te])
            elif name == "cnn":
                from .models import cnn as C
                frames = data.eval_frames()
                model, norm, hist = C.train_cnn(feats["mel"][tr], y[tr], feats["mel"][va], y[va],
                                                frames=frames, epochs=cnn_epochs, verbose=False)
                s = (feats["mel"].shape[2] - frames) // 2
                x = (feats["mel"][te][:, :, s:s + frames] - norm["mean"]) / norm["std"]
                proba = C.predict_proba(model, x, next(model.parameters()).device)
            elif name in ("wavlm", "wav2vec2"):
                from .pretrained import SSLClassifier
                clf = SSLClassifier().fit(feats[name][trval], y[trval])
                proba = clf.predict_proba(feats[name][te])
            else:
                raise ValueError(name)
            m = compute_metrics(y[te], proba)
            folds.append({"fold": k + 1, "test_actors": list(FOLDS[k]), "uar": m["uar"],
                          "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                          "confusion_matrix": m["confusion_matrix"]})
            pooled_true.append(y[te]); pooled_proba.append(proba)
            print(f"  fold {k+1} (actors {FOLDS[k]}): UAR {m['uar']:.3f}  acc {m['accuracy']:.3f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
        pooled = compute_metrics(np.concatenate(pooled_true), np.concatenate(pooled_proba))
        _update(name, {"folds": folds, "pooled": {k: pooled[k] for k in ("uar", "accuracy", "macro_f1",
                                                                          "confusion_matrix", "per_class")}})
        u = np.array([f["uar"] for f in folds])
        print(f"  => UAR {u.mean():.3f} +- {u.std(ddof=1):.3f}", flush=True)

    print("\n" + summarize(_load()).round(3).to_string(index=False))
    return res
