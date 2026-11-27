"""Inference on arbitrary recordings (any length) with the trained models.

Each model carries its own emotion list:
  * models trained on the combined dataset -> the 7 unified emotions (ser.combined.UNIFIED_EMOTIONS)
  * the original RAVDESS models            -> the 8 RAVDESS emotions (ser.config.EMOTIONS)
"""
from __future__ import annotations

import threading
from pathlib import Path

import joblib
import numpy as np
import torch

from . import audio, features
from .config import CLIP_SECONDS, EMOTIONS, MODELS_DIR, NEGATIVE_EMOTIONS, SAMPLE_RATE
from .models import cnn as cnn_mod

MODELS = {
    "wavlm":        ("wavlm_combined.pt", "WavLM Base+ (pretrained) + noise-augmented head, trained on all corpora, 7 emotions"),
    "cnn_combined": ("cnn_combined.pt",   "CNN from scratch, trained on all corpora, 7 emotions"),
    "cnn":          ("cnn.pt",            "CNN v2 from scratch, RAVDESS only, 8 emotions"),
    "ensemble":     (None,                "CNN v2 + SVM average, RAVDESS only, 8 emotions"),
    "classical":    ("classical.joblib",  "SVM on handcrafted features, RAVDESS only, 8 emotions"),
}
MODEL_CHOICES = tuple(MODELS)
DEFAULT_MODEL = "wavlm"

# user-supplied labels (e.g. in --label-column) -> model vocabulary
LABEL_SYNONYMS = {"anger": "angry", "joy": "happy", "happiness": "happy", "sadness": "sad", "fear": "fearful",
                  "surprise": "surprised", "neutrality": "neutral", "disgusted": "disgust"}


def available_models(models_dir: Path = MODELS_DIR):
    out = []
    for name, (f, _) in MODELS.items():
        files = ["cnn.pt", "classical.joblib"] if f is None else [f]
        if all((Path(models_dir) / x).exists() for x in files):
            out.append(name)
    return out


def default_model(models_dir: Path = MODELS_DIR):
    avail = available_models(models_dir)
    return DEFAULT_MODEL if DEFAULT_MODEL in avail else (avail[0] if avail else DEFAULT_MODEL)


def _load_cnn(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = cnn_mod.EmotionCNN(ckpt["norm"]["n_classes"])
    net.load_state_dict(ckpt["state_dict"])
    return net.to(device).eval(), ckpt["norm"], list(ckpt.get("emotions", EMOTIONS))


class EmotionPredictor:
    def __init__(self, model: str | None = None, models_dir: Path = MODELS_DIR, device=None):
        model = model or default_model(models_dir)
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODEL_CHOICES}")
        self.model_name, self.description = model, MODELS[model][1]
        self.classical = self.cnn = self.ssl_head = None
        self._lock = threading.Lock()       # the UI, batch runs and live sessions may share one predictor
        md = Path(models_dir)

        def need(f):
            if not (md / f).exists():
                raise FileNotFoundError(f"{md / f} missing - train it first (see README).")
            return md / f

        if model == "wavlm":
            from .pretrained import SSLClassifier, SSLEncoder
            path = need("wavlm_combined.pt")
            self.ssl_head = SSLClassifier.load(path)
            self.ssl_encoder = SSLEncoder(self.ssl_head.encoder_name, device=device)
            self.emotions = list(torch.load(path, map_location="cpu", weights_only=False).get("emotions", EMOTIONS))
        elif model in ("cnn", "cnn_combined"):
            self.device = device or cnn_mod.get_device()
            self.cnn, self.norm, self.emotions = _load_cnn(need(MODELS[model][0]), self.device)
        else:                                                      # classical / ensemble: RAVDESS 8 classes
            self.classical = joblib.load(need("classical.joblib"))["pipeline"]
            assert list(self.classical.classes_) == list(range(len(EMOTIONS)))
            self.emotions = list(EMOTIONS)
            if model == "ensemble":
                self.device = device or cnn_mod.get_device()
                self.cnn, self.norm, _ = _load_cnn(need("cnn.pt"), self.device)

    def predict_segments(self, segments: list[np.ndarray]) -> np.ndarray:
        """Class probabilities (n_segments, n_emotions) for a list of raw waveforms."""
        with self._lock:
            return self._predict_segments(segments)

    def _predict_segments(self, segments: list[np.ndarray]) -> np.ndarray:
        if self.ssl_head is not None:                      # the encoder applies audio.prepare itself
            return self.ssl_head.predict_proba(np.stack([self.ssl_encoder.embed(s) for s in segments]))
        prepared = [audio.prepare(s) for s in segments]
        probs = []
        if self.classical is not None:
            probs.append(self.classical.predict_proba(np.stack([features.handcrafted(p) for p in prepared])))
        if self.cnn is not None:
            n = int(CLIP_SECONDS * SAMPLE_RATE)
            M = np.stack([features.log_mel(audio.fix_length(p, n)) for p in prepared])
            probs.append(cnn_mod.predict_proba(self.cnn, (M - self.norm["mean"]) / self.norm["std"], self.device))
        return np.mean(probs, axis=0)

    def predict_waveform(self, y: np.ndarray, sr: int = SAMPLE_RATE):
        """Returns (aggregated probabilities, list of per-segment dicts)."""
        segs = audio.segment(y, sr)
        P = self.predict_segments([s for _, _, s in segs])
        timeline = [{"start_s": round(a, 2), "end_s": round(b, 2),
                     "predicted_emotion": self.emotions[int(p.argmax())], "confidence": float(p.max()),
                     **{f"prob_{e}": float(v) for e, v in zip(self.emotions, p)}}
                    for (a, b, _), p in zip(segs, P)]
        return P.mean(axis=0), timeline

    def predict_file(self, path) -> dict:
        y = audio.load_audio(path)
        probs, timeline = self.predict_waveform(y)
        return {"duration_s": round(len(y) / SAMPLE_RATE, 2), "n_segments": len(timeline),
                **summarize(probs, self.emotions), "timeline": timeline}

    def normalize_label(self, label) -> str | None:
        """Map a user-supplied emotion label onto this model's vocabulary (None if impossible)."""
        lab = str(label).strip().lower()
        lab = LABEL_SYNONYMS.get(lab, lab)
        if lab == "calm" and "calm" not in self.emotions:
            lab = "neutral"
        return lab if lab in self.emotions else None


def summarize(probs: np.ndarray, emotions=EMOTIONS) -> dict:
    i = int(np.argmax(probs))
    return {
        "predicted_emotion": emotions[i],
        "confidence": round(float(probs[i]), 4),
        "negative_affect": round(float(sum(p for e, p in zip(emotions, probs) if e in NEGATIVE_EMOTIONS)), 4),
        **{f"prob_{e}": round(float(p), 4) for e, p in zip(emotions, probs)},
    }
