"""How accurate is the LIVE recogniser, compared with classifying each recording as a whole?

Held-out test utterances (speakers never seen in training) are played back to back through the streaming
recogniser as if they came from a laptop microphone: 44.1 kHz, quiet (-26 dBFS peak), faint room noise
(35 dB SNR), a pause between utterances. Each live event is labelled with the utterance being spoken at that
moment, so the scores measure what the user sees on screen.

    python scripts/eval_live.py                      # default live settings vs offline
    python scripts/eval_live.py --variants all       # compare several live configurations
    python scripts/eval_live.py --per-class 6        # quicker run

Reported per corpus (UAR = balanced accuracy over the emotions present):
  offline      one prediction per whole utterance (the batch app; the reference)
  live/event   every live output while the utterance is being spoken
  live/utt     the live outputs of an utterance averaged (what the session summary reflects)
Results -> reports/live/eval_live.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ser import audio                                   # noqa: E402
from ser.combined import load_metadata                  # noqa: E402
from ser.config import REPORTS_DIR, SAMPLE_RATE         # noqa: E402
from ser.predict import EmotionPredictor                # noqa: E402
from ser.streaming import StreamingEmotionRecognizer    # noqa: E402

MIC_SR = 44100
VARIANTS = {   # name -> StreamingEmotionRecognizer keyword arguments
    "default": {},
    "window2s": {"utterance": False, "window_s": 2.0, "smoothing": 0.4},            # the first live version
    "window2s_raw": {"utterance": False, "window_s": 2.0, "smoothing": 0.0},
    "window3s": {"utterance": False, "window_s": 3.0, "smoothing": 0.4},
    "utterance_raw": {"utterance": True, "smoothing": 0.0},                         # = default
    "utterance_s04": {"utterance": True, "smoothing": 0.4},
    "utterance_max3": {"utterance": True, "smoothing": 0.4, "max_utterance_s": 3.0},
}


def uar(y, p, labels):
    present = sorted(set(y))
    return float(np.mean([np.mean([pp == c for yy, pp in zip(y, p) if yy == c]) for c in present])) if y else float("nan")


def make_stream(clips, gap_s, rng):
    """Concatenate utterances at the microphone rate with pauses, quiet level and room noise."""
    parts, spans, t = [], [], 0.0
    for y in clips:
        y = resample_poly(y, 441, 160).astype(np.float32)
        y = y / (np.abs(y).max() + 1e-9) * 10 ** (-26 / 20) * rng.uniform(0.6, 1.4)
        gap = np.zeros(int(gap_s * rng.uniform(0.7, 1.3) * MIC_SR), np.float32)
        spans.append((t, t + len(y) / MIC_SR))
        parts += [y, gap]
        t += (len(y) + len(gap)) / MIC_SR
    s = np.concatenate(parts)
    speech_p = np.mean(np.concatenate([p for p in parts[::2]]) ** 2)
    s += rng.normal(0, np.sqrt(speech_p / 10 ** (35 / 10)), len(s)).astype(np.float32)
    return s, spans


def run(per_class, variant_names, gap_s, hop_s, seed=0):
    meta = load_metadata()
    test = meta[(meta.split == "test") & meta.corpus.isin(["ravdess", "emozionalmente", "cremad", "tess", "meld"])]
    test = test[(test.duration_s >= 1.0) & (test.duration_s <= 8.0)]
    sample = (test.groupby(["corpus", "emotion"], group_keys=False)
                  .apply(lambda g: g.sample(min(per_class, len(g)), random_state=seed)))
    pred = EmotionPredictor("wavlm")
    emos = pred.emotions
    results = {}
    for corpus, g in sample.groupby("corpus"):
        g = g.sample(frac=1, random_state=seed)                  # shuffle: emotions change from one utterance to the next
        clips = [audio.load_audio(p) for p in g.path]
        labels = list(g.emotion)
        off = [emos[int(pred.predict_segments([c])[0].argmax())] for c in clips]
        res = {"n_utterances": len(clips), "offline_uar": uar(labels, off, emos)}
        stream, spans = make_stream(clips, gap_s, np.random.default_rng(seed))
        for name in variant_names:
            kw = {"hop_s": hop_s, **VARIANTS[name]}
            rec = StreamingEmotionRecognizer(pred, input_sr=MIC_SR, **kw)
            t0, evs = time.time(), []
            n = int(0.1 * MIC_SR)
            for s in range(0, len(stream), n):
                evs += rec.feed(stream[s:s + n])
            ev_y, ev_p, utt_y, utt_p, silent = [], [], [], [], 0
            for (a, b), lab in zip(spans, labels):
                inside = [e for e in evs if a + 0.3 <= e["t"] <= b + 0.15]
                emo = [e for e in inside if e["type"] == "emotion"]
                silent += len(inside) - len(emo)
                ev_y += [lab] * len(emo); ev_p += [e["emotion"] for e in emo]
                if emo:
                    P = np.mean([[e["probs"][k] for k in emos] for e in emo], axis=0)
                    utt_y.append(lab); utt_p.append(emos[int(P.argmax())])
            res[name] = {"event_uar": uar(ev_y, ev_p, emos), "utt_uar": uar(utt_y, utt_p, emos),
                         "events": len(ev_y), "silence_during_speech": silent,
                         "utterances_with_output": f"{len(utt_y)}/{len(labels)}", "seconds": round(time.time() - t0, 1)}
            print(f"{corpus:<15} {name:<14} offline {res['offline_uar']:.3f}  live/event {res[name]['event_uar']:.3f}"
                  f"  live/utt {res[name]['utt_uar']:.3f}  ({len(ev_y)} events, {silent} silence-in-speech)", flush=True)
        results[corpus] = res
    mean = {k: float(np.mean([r[k] if k == "offline_uar" else r[k.split(':')[0]][k.split(':')[1]]
                              for r in results.values()]))
            for k in ["offline_uar"] + [f"{v}:{m}" for v in variant_names for m in ("event_uar", "utt_uar")]}
    print("MEAN", json.dumps({k: round(v, 3) for k, v in mean.items()}))
    return {"settings": {"per_class": per_class, "gap_s": gap_s, "hop_s": hop_s, "mic_sr": MIC_SR,
                         "level_dbfs": -26, "noise_snr_db": 35}, "variants": {v: VARIANTS[v] for v in variant_names},
            "per_corpus": results, "mean": mean}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=12, help="utterances per emotion and corpus")
    ap.add_argument("--variants", nargs="+", default=["default"], help=f"any of {list(VARIANTS)} or 'all'")
    ap.add_argument("--gap", type=float, default=0.8, help="pause between utterances (s)")
    ap.add_argument("--hop", type=float, default=0.5, help="hop used for the evaluation (s)")
    ap.add_argument("-o", "--output", default=str(REPORTS_DIR / "live" / "eval_live.json"))
    a = ap.parse_args()
    names = list(VARIANTS) if a.variants == ["all"] else a.variants
    out = run(a.per_class, names, a.gap, a.hop)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(out, indent=2))
    print("written", a.output)
