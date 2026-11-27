"""Metrics and plots. UAR (unweighted average recall = balanced accuracy) is the
standard headline metric in speech emotion recognition because it is not inflated
by class imbalance."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from .config import EMOTIONS


def compute_metrics(y_true, proba, labels=EMOTIONS) -> dict:
    y_pred = np.asarray(proba).argmax(1)
    idx = list(range(len(labels)))
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "uar": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=idx, zero_division=0)),
        "per_class": classification_report(y_true, y_pred, labels=idx, target_names=labels,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=idx).tolist(),
    }


def plot_confusion(cm, title, path, labels=EMOTIONS):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_history(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(ep, [h["train_loss"] for h in history], label="train loss", color="tab:blue")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("train loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [h["val_uar"] for h in history], label="val UAR", color="tab:orange")
    ax2.set_ylabel("validation UAR (unseen speakers)")
    fig.legend(loc="upper center", ncol=2); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
