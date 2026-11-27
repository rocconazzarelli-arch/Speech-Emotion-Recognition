"""Build the standardised, merged multi-corpus SER dataset:  data/combined/

    python -m ser build-combined

1. UNIFIED EMOTION CLASSES (7)
   neutral, happy, sad, angry, fearful, disgust, surprised
   - the six "basic emotions" + neutral: the only classes shared by (almost) every corpus.
   - RAVDESS 'calm' -> neutral (calm is low-arousal neutral; standard practice when merging corpora).
   - IEMOCAP 'excited' -> happy (standard IEMOCAP practice).
   - No counterpart -> sample excluded: EmoDB boredom, IEMOCAP frustration/other,
     MSP-Podcast contempt/other.

2. STANDARD INPUT (every sample, whatever its source)
   - WAV, PCM 16-bit, mono, 16 000 Hz
   - leading/trailing silence trimmed (30 dB below peak), peak-normalised
     (= exactly what ser.audio.prepare() feeds the models)
   - samples shorter than 0.5 s after trimming are excluded (no usable speech), and samples longer
     than 30 s (segmentation errors, e.g. one 305 s MELD "utterance")

3. STANDARD METADATA  (data/combined/metadata.csv, one row per sample)
   sample_id, file, corpus, language, speaker_id, gender, emotion, label, original_label,
   elicitation, duration_s, split, source_path

4. SPLITS: speaker-independent wherever the corpus allows it
   - official splits where they exist (Emozionalmente, MELD, MSP-Podcast)
   - RAVDESS actors 21-24 test, 19-20 dev (same as all earlier experiments)
   - otherwise speakers are assigned to train / dev / test (~70 / 15 / 15 %, seeded, gender-balanced)
   - MELD's official split is by dialogue, so its main cast appears in all splits (noted in the datasheet)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from . import audio, corpora
from .config import DATA_DIR, ROOT, SAMPLE_RATE, SEED

UNIFIED_EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
TO_UNIFIED = {e: e for e in UNIFIED_EMOTIONS} | {"calm": "neutral"}
COMBINED_DIR = DATA_DIR / "combined"
MIN_SECONDS = 0.5
MAX_SECONDS = 30.0      # longer 'utterances' are segmentation errors (one MELD clip is 305 s)


def _speaker_split(df: pd.DataFrame, test_frac=0.15, dev_frac=0.15, seed=SEED) -> pd.Series:
    """Assign whole speakers to splits, separately per gender so every split is gender-balanced."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, g in df.groupby("gender"):
        spk = sorted(g.speaker.unique())
        rng.shuffle(spk)
        n = len(spk)
        n_te = max(1, round(n * test_frac)) if n >= 3 else 0
        n_dv = max(1, round(n * dev_frac)) if n >= 4 else 0
        for i, s in enumerate(spk):
            out[s] = "test" if i < n_te else ("dev" if i < n_te + n_dv else "train")
    return df.speaker.map(out)


def assign_splits(df: pd.DataFrame) -> pd.Series:
    split = df.split.copy()
    for corpus, idx in df.groupby("corpus").groups.items():
        sub = df.loc[idx]
        if corpus == "ravdess":
            split.loc[idx] = np.select([sub.actor >= 21, sub.actor.isin([19, 20])], ["test", "dev"], "train")
        elif corpus == "tess":            # only 2 speakers: one for training, one for testing
            split.loc[idx] = np.where(sub.speaker == "tess_YAF", "test", "train")
        elif corpus in ("cremad", "emodb"):
            split.loc[idx] = _speaker_split(sub)
        # emozionalmente, meld, iemocap, savee, msppodcast keep their official / fixed splits
    return split


def collect(corpus_names=tuple(corpora.LOADERS)) -> pd.DataFrame:
    df = corpora.build_all(corpus_names)
    df["emotion_unified"] = df.emotion.map(lambda e: TO_UNIFIED.get(e) if isinstance(e, str) else None)
    excluded = df[df.emotion_unified.isna()]
    if len(excluded):
        print("excluded (no unified class):",
              excluded.groupby(["corpus", "original_label"]).size().to_dict())
    df = df[df.emotion_unified.notna()].copy()
    df["split"] = assign_splits(df)
    df["sample_id"] = [f"{c}_{Path(p).stem}" for c, p in zip(df.corpus, df.path)]
    dup = df.sample_id.duplicated(keep=False)
    if dup.any():                                   # e.g. MELD dialogue ids repeat across splits
        df.loc[dup, "sample_id"] = [f"{c}_{s}_{Path(p).stem}" for c, s, p in
                                    zip(df.corpus[dup], df.split[dup], df.path[dup])]
    return df.reset_index(drop=True)


def _standardise(src: str, dst: str):
    """Read any source file -> standard WAV. Returns duration in seconds, or None if excluded."""
    d = Path(dst)
    if d.exists():
        return sf.info(str(d)).duration
    try:
        y = audio.prepare(audio.load_audio(src, SAMPLE_RATE))
    except Exception:
        return None
    if len(y) < MIN_SECONDS * SAMPLE_RATE or len(y) > MAX_SECONDS * SAMPLE_RATE:
        return None
    d.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(d), np.clip(y, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    return len(y) / SAMPLE_RATE


def build(corpus_names=tuple(corpora.LOADERS), n_jobs: int = -1) -> pd.DataFrame:
    df = collect(corpus_names)
    print(f"standardising {len(df)} samples from {df.corpus.nunique()} corpora -> {COMBINED_DIR} ...", flush=True)
    files = [f"audio/{c}/{sid}.wav" for c, sid in zip(df.corpus, df.sample_id)]
    durs = Parallel(n_jobs=n_jobs, batch_size=64)(
        delayed(_standardise)(src, str(COMBINED_DIR / f)) for src, f in zip(df.path, files))
    df["file"] = files
    df["duration_s"] = durs
    bad = df.duration_s.isna()
    if bad.any():
        print(f"excluded {bad.sum()} unreadable, <{MIN_SECONDS}s or >{MAX_SECONDS:.0f}s samples:",
              df[bad].corpus.value_counts().to_dict())
    df = df[~bad].copy()
    meta = pd.DataFrame({
        "sample_id": df.sample_id, "file": df.file, "corpus": df.corpus, "language": df.language,
        "speaker_id": df.speaker, "gender": df.gender, "emotion": df.emotion_unified,
        "label": df.emotion_unified.map(UNIFIED_EMOTIONS.index), "original_label": df.original_label,
        "elicitation": df.elicitation, "duration_s": df.duration_s.round(3), "split": df.split,
        "source_path": [str(Path(p).resolve().relative_to(ROOT)) if str(p).startswith(str(ROOT)) else p
                        for p in df.path],
    })
    COMBINED_DIR.mkdir(parents=True, exist_ok=True)
    meta.to_csv(COMBINED_DIR / "metadata.csv", index=False)
    write_datasheet(meta)
    print(f"combined dataset: {len(meta)} samples, {meta.duration_s.sum()/3600:.1f} h -> {COMBINED_DIR}")
    return meta


def load_metadata() -> pd.DataFrame:
    meta = pd.read_csv(COMBINED_DIR / "metadata.csv")
    meta["path"] = [str(COMBINED_DIR / f) for f in meta.file]
    return meta


def write_datasheet(meta: pd.DataFrame):
    by_emo = pd.crosstab(meta.corpus, meta.emotion).reindex(columns=UNIFIED_EMOTIONS, fill_value=0)
    by_emo["total"] = by_emo.sum(1)
    by_split = pd.crosstab(meta.corpus, meta.split).reindex(columns=["train", "dev", "test"], fill_value=0)
    info = meta.groupby("corpus").agg(language=("language", "first"), speakers=("speaker_id", "nunique"),
                                      hours=("duration_s", lambda s: round(s.sum() / 3600, 2)),
                                      elicitation=("elicitation", "first"))
    totals = by_emo.sum().to_frame("all corpora").T
    lines = [
        "# Combined SER dataset - datasheet", "",
        "Generated by `python -m ser build-combined` (code: `ser/combined.py`, loaders: `ser/corpora.py`).", "",
        "## Standard input", "",
        "Every sample: WAV, PCM 16-bit, mono, 16 kHz; leading/trailing silence trimmed (30 dB below peak);",
        f"peak-normalised; samples shorter than {MIN_SECONDS} s after trimming or longer than {MAX_SECONDS:.0f} s",
        "(segmentation errors) excluded.", "",
        "## Unified emotion classes", "",
        "`" + "`, `".join(UNIFIED_EMOTIONS) + "`", "",
        "RAVDESS calm → neutral; TESS pleasant surprise → surprised; MELD/Emozionalmente joy → happy;",
        "IEMOCAP excited → happy. Excluded: EmoDB boredom, IEMOCAP frustration/other, MSP-Podcast contempt/other.", "",
        "## Corpora", "", info.to_markdown(), "",
        "## Samples per emotion", "", pd.concat([by_emo, totals]).to_markdown(), "",
        "## Samples per split (speaker-independent except MELD)", "", by_split.to_markdown(), "",
        "## Notes", "",
        "- RAVDESS test = actors 21-24, dev = 19-20 (same split as all earlier experiments).",
        "- TESS has only 2 speakers: the younger speaker (YAF) is the test set, the older (OAF) is training.",
        "- MELD uses its official dialogue-level split; the main *Friends* cast appears in every split, so",
        "  MELD test results are **not** speaker-independent. Its labels were assigned with video and text,",
        "  so some utterances carry little audible emotion.",
        "- Licensed corpora (IEMOCAP, MSP-Podcast, SAVEE) are added automatically when their files are placed",
        "  in `data/raw/<corpus>/` (layouts in `ser/corpora.py`) and the build is re-run.",
    ]
    (COMBINED_DIR / "DATASHEET.md").write_text("\n".join(lines) + "\n")
    (COMBINED_DIR / "summary.json").write_text(json.dumps(
        {"samples": int(len(meta)), "hours": round(float(meta.duration_s.sum() / 3600), 2),
         "corpora": by_emo["total"].to_dict(), "emotions": by_emo[UNIFIED_EMOTIONS].sum().to_dict(),
         "splits": meta.split.value_counts().to_dict()}, indent=1))
