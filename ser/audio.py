"""Audio loading and pre-processing shared by training and inference.

Training and inference MUST go through the same `prepare()` so that the models see
identically processed signals.
"""
from __future__ import annotations

import librosa
import numpy as np

from .config import CLIP_SECONDS, SAMPLE_RATE, SEGMENT_HOP_SECONDS, TRIM_TOP_DB


def load_audio(path, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any supported audio file as mono float32 at `sr`."""
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y.astype(np.float32)


def peak_normalize(y: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    return y / peak if peak > 1e-6 else y


def trim_silence(y: np.ndarray, top_db: float = TRIM_TOP_DB, sr: int = SAMPLE_RATE) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    # Keep the original if trimming leaves almost nothing (e.g. very quiet clip).
    return trimmed if len(trimmed) >= int(0.25 * sr) else y


def prepare(y: np.ndarray) -> np.ndarray:
    """Normalise loudness and strip leading/trailing silence."""
    return trim_silence(peak_normalize(y))


def fix_length(y: np.ndarray, n_samples: int, offset: int | None = None) -> np.ndarray:
    """Center-pad or crop `y` to exactly `n_samples` (crop at `offset` if given)."""
    if len(y) >= n_samples:
        start = (len(y) - n_samples) // 2 if offset is None else offset
        return y[start:start + n_samples]
    pad = n_samples - len(y)
    left = pad // 2
    return np.pad(y, (left, pad - left))


def segment(y: np.ndarray, sr: int = SAMPLE_RATE, win_s: float = CLIP_SECONDS,
            hop_s: float = SEGMENT_HOP_SECONDS, silence_db: float = 35.0):
    """Split a (possibly long) recording into overlapping analysis windows.

    Free speech from patients can last minutes; the models were trained on ~3 s
    utterances, so we classify overlapping windows and aggregate. Windows that are
    much quieter than the loudest one (pauses, silence) are skipped.

    Returns a list of (start_s, end_s, samples).
    """
    win, hop = int(win_s * sr), int(hop_s * sr)
    if len(y) <= int(1.5 * win):
        return [(0.0, len(y) / sr, y)]

    starts = list(range(0, len(y) - win + 1, hop))
    if starts[-1] + win < len(y):           # cover the tail
        starts.append(len(y) - win)
    windows = [(s, y[s:s + win]) for s in starts]

    rms_db = np.array([20 * np.log10(np.sqrt(np.mean(w ** 2)) + 1e-10) for _, w in windows])
    keep = rms_db >= rms_db.max() - silence_db
    out = [(s / sr, (s + win) / sr, w) for (s, w), k in zip(windows, keep) if k]
    return out or [(0.0, len(y) / sr, y)]
