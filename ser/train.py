"""End-to-end training + held-out evaluation on unseen speakers.

Split (speaker independent):  train = actors 1-18 | val = 19-20 | test = 21-24
  * classical model: hyper-parameters by GroupKFold CV over actors 1-20, then refit on 1-20
  * CNN: trained on 1-18, early-stopped on 19-20
  * both evaluated once on actors 21-24, plus an ensemble (average of probabilities)
"""
from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pandas as pd
import torch

from . import data
from .config import EMOTIONS, MODELS_DIR, REPORTS_DIR
from .evaluate import compute_metrics, plot_confusion, plot_history
from .models import cnn as cnn_mod
from .models.classical import train_classical


def _breakdown(df_test, proba):
    """UAR per gender and per intensity - checks the model is not biased to a subgroup."""
    out = {}
    for col in ("gender", "intensity"):
        for val in sorted(df_test[col].unique()):
            m = (df_test[col] == val).to_numpy()
            out[f"{col}={val}"] = compute_metrics(df_test.label.to_numpy()[m], proba[m])["uar"]
    return out


NOISE_SNRS_DB = (None, 30, 20, 10)     # None = clean


def noise_robustness(df_test, model_names=("classical", "cnn", "ensemble"), seed=0, models_dir=MODELS_DIR):
    """UAR on the test speakers after adding white noise at fixed signal-to-noise ratios.

    SNR (dB) = 10 log10(P_speech / P_noise), with P_speech measured on the trimmed speech.
    Every model goes through the full inference path (prepare -> features -> model), as in
    deployment.
    """
    from sklearn.metrics import balanced_accuracy_score

    from . import audio
    from .predict import EmotionPredictor

    rng = np.random.default_rng(seed)
    raws = [audio.load_audio(p) for p in df_test.path]
    y_true = df_test.label.to_numpy()
    out = {}
    for name in model_names:
        try:
            pred = EmotionPredictor(name, models_dir=models_dir)
        except FileNotFoundError:
            continue
        out[name] = {}
        for snr in NOISE_SNRS_DB:
            waves = []
            for raw in raws:
                if snr is None:
                    waves.append(raw); continue
                p_speech = float(np.mean(audio.trim_silence(raw) ** 2))
                sigma = np.sqrt(p_speech / 10 ** (snr / 10))
                waves.append(raw + rng.normal(0, sigma, len(raw)).astype(np.float32))
            proba = pred.predict_segments(waves)
            out[name]["clean" if snr is None else f"{snr} dB"] = float(balanced_accuracy_score(y_true, proba.argmax(1)))
    return out


def _load_saved_proba(name, hand_te, mel_te, frames):
    """Test probabilities of a model trained in an earlier run (so a partial retrain keeps all rows)."""
    if name == "classical" and (MODELS_DIR / "classical.joblib").exists():
        return joblib.load(MODELS_DIR / "classical.joblib")["pipeline"].predict_proba(hand_te)
    if name == "cnn" and (MODELS_DIR / "cnn.pt").exists():
        ckpt = torch.load(MODELS_DIR / "cnn.pt", map_location="cpu", weights_only=False)
        model = cnn_mod.EmotionCNN(ckpt["norm"]["n_classes"]); model.load_state_dict(ckpt["state_dict"])
        device = cnn_mod.get_device(); model.to(device)
        start = (mel_te.shape[2] - frames) // 2
        x = (mel_te[:, :, start:start + frames] - ckpt["norm"]["mean"]) / ckpt["norm"]["std"]
        return cnn_mod.predict_proba(model, x, device)
    return None


def run_training(which=("classical", "cnn"), epochs: int = 80):
    MODELS_DIR.mkdir(parents=True, exist_ok=True); REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = data.build_index()
    print(f"RAVDESS: {len(df)} clips, {df.actor.nunique()} actors | split sizes: "
          f"{df.split.value_counts().to_dict()}")
    hand, mel = data.load_features(df)
    y, actors = df.label.to_numpy(), df.actor.to_numpy()
    tr, va, te = (df.split == s for s in ("train", "val", "test"))
    tr, va, te = tr.to_numpy(), va.to_numpy(), te.to_numpy()
    trval = tr | va
    df_test = df[te].reset_index(drop=True)

    metrics, test_proba = {}, {}

    if "classical" in which:
        print("\n== Classical model (handcrafted features) ==")
        t0 = time.time()
        model, kind, cv = train_classical(hand[trval], y[trval], actors[trval])
        joblib.dump({"pipeline": model, "kind": kind, "emotions": EMOTIONS}, MODELS_DIR / "classical.joblib")
        test_proba["classical"] = model.predict_proba(hand[te])
        metrics["classical"] = {**compute_metrics(y[te], test_proba["classical"]), "model": kind,
                                "cv": cv, "train_seconds": round(time.time() - t0, 1)}

    if "cnn" in which:
        print("\n== CNN on log-mel spectrograms ==")
        t0 = time.time()
        frames = data.eval_frames()
        model, norm, history = cnn_mod.train_cnn(mel[tr], y[tr], mel[va], y[va], frames=frames,
                                                 n_classes=len(EMOTIONS), epochs=epochs)
        torch.save({"state_dict": model.state_dict(), "norm": norm, "emotions": EMOTIONS},
                   MODELS_DIR / "cnn.pt")
        device = next(model.parameters()).device
        start = (mel.shape[2] - frames) // 2
        x_te = (mel[te][:, :, start:start + frames] - norm["mean"]) / norm["std"]
        test_proba["cnn"] = cnn_mod.predict_proba(model, x_te, device)
        metrics["cnn"] = {**compute_metrics(y[te], test_proba["cnn"]),
                          "best_val_uar": max(h["val_uar"] for h in history),
                          "epochs_run": len(history), "train_seconds": round(time.time() - t0, 1)}
        plot_history(history, REPORTS_DIR / "cnn_training_curve.png")
        pd.DataFrame(history).to_csv(REPORTS_DIR / "cnn_history.csv", index=False)

    prev_path = REPORTS_DIR / "metrics.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {}
    for name in ("classical", "cnn"):
        if name not in test_proba:
            p = _load_saved_proba(name, hand[te], mel[te], data.eval_frames())
            if p is not None:
                print(f"(re-using the saved {name} model from an earlier run)")
                test_proba[name] = p
                keep = {k: v for k, v in prev.get(name, {}).items()
                        if k in ("model", "cv", "train_seconds", "best_val_uar", "epochs_run")}
                metrics[name] = {**compute_metrics(y[te], p), **keep}

    if len(test_proba) == 2:
        test_proba["ensemble"] = (test_proba["classical"] + test_proba["cnn"]) / 2
        metrics["ensemble"] = compute_metrics(y[te], test_proba["ensemble"])

    # ---- reports -------------------------------------------------------------
    pred_df = df_test[["path", "actor", "gender", "intensity", "emotion"]].copy()
    for name, p in test_proba.items():
        metrics[name]["subgroup_uar"] = _breakdown(df_test, p)
        plot_confusion(metrics[name]["confusion_matrix"],
                       f"{name} - test speakers 21-24 (UAR {metrics[name]['uar']:.2f})",
                       REPORTS_DIR / f"confusion_{name}.png")
        pred_df[f"pred_{name}"] = [EMOTIONS[i] for i in p.argmax(1)]
    pred_df.to_csv(REPORTS_DIR / "test_predictions.csv", index=False)

    print("\nEvaluating robustness to background noise ...")
    robust = noise_robustness(df_test, tuple(test_proba))
    for name, r in robust.items():
        metrics[name]["noise_uar"] = r

    with open(REPORTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("\n== Test set: 4 unseen speakers, 240 clips, 8 emotions (chance = 12.5%) ==")
    print(f"{'model':<10} {'accuracy':>9} {'UAR':>7} {'macro-F1':>9}")
    for name, m in metrics.items():
        print(f"{name:<10} {m['accuracy']:>9.3f} {m['uar']:>7.3f} {m['macro_f1']:>9.3f}")
    print("\n== UAR with added white noise (signal-to-noise ratio) ==")
    print(f"{'model':<10} " + " ".join(f"{k:>8}" for k in next(iter(robust.values()))))
    for name, r in robust.items():
        print(f"{name:<10} " + " ".join(f"{v:>8.3f}" for v in r.values()))
    print(f"\nReports written to {REPORTS_DIR}")
    return metrics
