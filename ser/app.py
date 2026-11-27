"""Batch application: dataset of recordings in -> dataset of emotion predictions out.

Accepted inputs
  * a folder        -> every audio file inside it (recursively)
  * a CSV / XLSX    -> one row per recording; a column holds the audio path
                       (relative paths are resolved against the table's folder).
                       All original columns (patient id, visit date, ...) are kept.
  * a single audio file

Output (CSV, XLSX or JSON, by extension): the input rows plus
  duration_s, n_segments, predicted_emotion, confidence, negative_affect,
  prob_<emotion> for the 8 emotions, status, error
Optionally a second table with the per-window emotion timeline of each recording.
If the input has ground-truth labels (--label-column), accuracy / UAR are reported.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import AUDIO_EXTENSIONS
from .evaluate import compute_metrics
from .predict import EmotionPredictor

PATH_COLUMN_GUESSES = ("path", "audio_path", "filepath", "file_path", "file", "filename", "audio", "wav")


def _read_table(path: Path) -> pd.DataFrame:
    return pd.read_excel(path) if path.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(path)


def collect_inputs(input_path, path_column: str | None = None) -> pd.DataFrame:
    """Return a DataFrame with the original columns plus `_audio_path` (absolute)."""
    p = Path(input_path).expanduser().resolve()
    if p.is_dir():
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXTENSIONS)
        if not files:
            raise ValueError(f"No audio files ({', '.join(AUDIO_EXTENSIONS)}) found in {p}")
        return pd.DataFrame({"file": [str(f.relative_to(p)) for f in files],
                             "_audio_path": [str(f) for f in files]})
    if p.suffix.lower() in AUDIO_EXTENSIONS:
        return pd.DataFrame({"file": [p.name], "_audio_path": [str(p)]})
    if p.suffix.lower() in (".csv", ".xlsx", ".xls"):
        df = _read_table(p)
        col = path_column or next((c for c in df.columns if c.lower() in PATH_COLUMN_GUESSES), None)
        if col is None or col not in df.columns:
            raise ValueError(f"Could not find the audio-path column in {p.name}; pass --path-column. "
                             f"Columns: {list(df.columns)}")
        df["_audio_path"] = [str(Path(v) if Path(v).is_absolute() else (p.parent / v).resolve())
                             for v in df[col].astype(str)]
        return df
    raise ValueError(f"Unsupported input {p}: give a folder, an audio file, or a .csv/.xlsx table")


def write_table(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".xlsx":
        df.to_excel(path, index=False)
    elif ext == ".json":
        df.to_json(path, orient="records", indent=2)
    else:
        df.to_csv(path, index=False)


def run(input_path, output_path, model=None, segments_output=None, path_column=None,
        label_column=None, predictor: EmotionPredictor | None = None, progress=None):
    """Process a whole dataset. Returns (results_df, timeline_df, metrics_or_None)."""
    df = collect_inputs(input_path, path_column)
    predictor = predictor or EmotionPredictor(model)
    rows, timeline_rows = [], []
    for i, path in enumerate(df["_audio_path"]):
        try:
            res = predictor.predict_file(path)
            for seg in res.pop("timeline"):
                timeline_rows.append({"row": i, "_audio_path": path, **seg})
            rows.append({**res, "status": "ok", "error": ""})
        except Exception as exc:                     # keep going on unreadable / corrupt files
            detail = str(exc).strip() or "could not decode audio (unsupported format or corrupt file)"
            rows.append({"status": "error", "error": f"{type(exc).__name__}: {detail}"})
        if progress:
            progress(i + 1, len(df), path)

    out = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    timeline = pd.DataFrame(timeline_rows)

    metrics = None
    if label_column:
        emos = predictor.emotions
        norm = out[label_column].map(predictor.normalize_label)      # e.g. calm->neutral, joy->happy
        ok = (out.status == "ok") & norm.notna()
        if ok.any():
            y_true = norm[ok].map(emos.index).to_numpy()
            proba = out.loc[ok, [f"prob_{e}" for e in emos]].to_numpy()
            metrics = compute_metrics(y_true, proba, labels=emos)

    public = out.drop(columns=["_audio_path"])
    if output_path:
        write_table(public, output_path)
        if metrics:
            Path(output_path).with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    if segments_output and len(timeline):
        # every input column (patient id, visit, path, ...) + input_row -> each segment is traceable
        meta = df.drop(columns=["_audio_path"]).loc[timeline.row].reset_index(drop=True)
        seg = timeline.drop(columns=["_audio_path"]).rename(columns={"row": "input_row"}).reset_index(drop=True)
        write_table(pd.concat([meta, seg], axis=1), segments_output)
    return public, timeline, metrics


def print_summary(results: pd.DataFrame, metrics=None):
    ok = results[results.status == "ok"]
    print(f"\nProcessed {len(results)} recordings: {len(ok)} ok, {len(results) - len(ok)} errors")
    if len(ok):
        dist = ok.predicted_emotion.value_counts()
        print("Predicted emotion distribution:")
        for emo, n in dist.items():
            print(f"  {emo:<10} {n:>5}  {'#' * int(40 * n / dist.max())}")
        print(f"Mean confidence {ok.confidence.mean():.2f} | mean negative-affect score "
              f"{ok.negative_affect.mean():.2f}")
    if metrics:
        print(f"Against provided labels: accuracy {metrics['accuracy']:.3f}  UAR {metrics['uar']:.3f}  "
              f"macro-F1 {metrics['macro_f1']:.3f}")
