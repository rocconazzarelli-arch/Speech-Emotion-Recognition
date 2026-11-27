"""RAVDESS download, indexing, speaker-independent splitting and feature caching."""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import audio, features
from .config import (CACHE_DIR, CLIP_SECONDS, EMOTIONS, HOP_LENGTH, RAVDESS_EMOTION_CODES, RAVDESS_URL,
                     RAW_DIR, SAMPLE_RATE, TEST_ACTORS, TRAIN_PAD_SECONDS, VAL_ACTORS)


def download_ravdess(raw_dir: Path = RAW_DIR) -> Path:
    """Download the RAVDESS speech subset (~200 MB) from Zenodo if missing."""
    if raw_dir.exists() and any(raw_dir.rglob("*.wav")):
        print(f"RAVDESS already present at {raw_dir}")
        return raw_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir.parent / "ravdess_speech.zip"
    print(f"Downloading RAVDESS from {RAVDESS_URL} ...")
    urllib.request.urlretrieve(RAVDESS_URL, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(raw_dir)
    zip_path.unlink()
    print(f"Extracted {len(list(raw_dir.rglob('*.wav')))} files to {raw_dir}")
    return raw_dir


def parse_ravdess_name(path: Path) -> dict:
    """03-01-06-01-02-01-12.wav -> modality-channel-emotion-intensity-statement-repetition-actor."""
    _, _, emo, intensity, statement, rep, actor = path.stem.split("-")
    actor = int(actor)
    return {
        "path": str(path),
        "emotion": RAVDESS_EMOTION_CODES[emo],
        "label": EMOTIONS.index(RAVDESS_EMOTION_CODES[emo]),
        "intensity": "strong" if intensity == "02" else "normal",
        "statement": int(statement),
        "repetition": int(rep),
        "actor": actor,
        "gender": "male" if actor % 2 else "female",
    }


def build_index(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    files = sorted(p for p in raw_dir.rglob("*.wav") if p.stem.count("-") == 6)
    if not files:
        raise FileNotFoundError(f"No RAVDESS wav files in {raw_dir}. Run `python -m ser download`.")
    df = pd.DataFrame([parse_ravdess_name(p) for p in files])
    df["split"] = np.select(
        [df.actor.isin(TEST_ACTORS), df.actor.isin(VAL_ACTORS)], ["test", "val"], default="train"
    )
    return df


def _extract_one(path: str):
    y = audio.prepare(audio.load_audio(path))
    hand = features.handcrafted(y)
    mel = features.log_mel(audio.fix_length(y, int(TRAIN_PAD_SECONDS * SAMPLE_RATE)))
    return hand, mel


def load_features(df: pd.DataFrame, cache_name: str = "ravdess_features.npz", n_jobs: int = -1):
    """Compute (or load cached) handcrafted vectors and log-mel spectrograms for every file."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / cache_name
    if cache.exists():
        try:
            z = np.load(cache, allow_pickle=False)
            if list(z["paths"]) == list(df.path):
                return z["handcrafted"], z["mel"]
        except ValueError:          # cache written in an old/incompatible format -> rebuild it
            pass
    print(f"Extracting features for {len(df)} files (cached afterwards) ...")
    results = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_extract_one)(p) for p in df.path)
    hand = np.stack([r[0] for r in results])
    mel = np.stack([r[1] for r in results])
    np.savez_compressed(cache, handcrafted=hand, mel=mel, paths=np.array(df.path, dtype=str))
    return hand, mel


def eval_frames() -> int:
    """Number of spectrogram frames in one CLIP_SECONDS model input."""
    return 1 + int(CLIP_SECONDS * SAMPLE_RATE) // HOP_LENGTH
