"""Command line interface.

    python -m ser download
    python -m ser train  [--model all|classical|cnn] [--epochs 80]
    python -m ser predict INPUT -o OUTPUT.csv [--model cnn|ensemble|classical]
                          [--segments TIMELINE.csv] [--path-column COL] [--label-column COL]
    python -m ser stream  FILE [--realtime] [--window 2] [--hop 0.25]   # live recognition, simulated
    python -m ser ui      # web interface (Streamlit), including live microphone recognition
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ser", description="Speech Emotion Recognition toolkit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("download", help="download the RAVDESS speech corpus")

    t = sub.add_parser("train", help="train + evaluate models on RAVDESS")
    t.add_argument("--model", choices=["all", "classical", "cnn"], default="all")
    t.add_argument("--epochs", type=int, default=80)

    p = sub.add_parser("predict", help="dataset in -> predictions dataset out")
    p.add_argument("input", help="folder of audio, a .csv/.xlsx listing audio paths, or one audio file")
    p.add_argument("-o", "--output", default="predictions.csv", help=".csv, .xlsx or .json")
    p.add_argument("--model", choices=["wavlm", "cnn_combined", "cnn", "ensemble", "classical"], default=None,
                   help="default: wavlm (pretrained WavLM + head trained on all corpora, 7 emotions) if trained; "
                        "cnn_combined = CNN from scratch on all corpora; cnn/ensemble/classical = RAVDESS-only "
                        "models with 8 emotions")
    p.add_argument("--segments", help="also write the per-window emotion timeline here")
    p.add_argument("--path-column", help="column holding audio paths (auto-detected otherwise)")
    p.add_argument("--label-column", help="column with true emotions, to score the model on your data")

    k = sub.add_parser("kfold", help="speaker-independent 6-fold cross-validation on RAVDESS")
    k.add_argument("--models", nargs="+", default=["svm", "wavlm", "wav2vec2", "cnn"],
                   choices=["svm", "cnn", "wavlm", "wav2vec2"])
    k.add_argument("--cnn-epochs", type=int, default=80)

    b = sub.add_parser("build-combined", help="standardise and merge all available corpora into data/combined/")
    b.add_argument("--corpora", nargs="+", default=None, help="subset of corpora (default: all available)")

    mc = sub.add_parser("multicorpus", help="train + evaluate on the combined dataset (7 unified emotions)")
    mc.add_argument("model", choices=["wavlm", "cnn"])
    mc.add_argument("--epochs", type=int, default=25, help="CNN only")
    mc.add_argument("--noise-aug", action="store_true",
                    help="WavLM only: also train on noisy copies and compare robustness")

    s = sub.add_parser("stream", help="live emotion recognition on a recording played as a stream")
    s.add_argument("input", help="audio file, fed to the live recogniser in 100 ms chunks")
    s.add_argument("--model", choices=["wavlm", "cnn_combined", "cnn", "ensemble", "classical"], default=None)
    s.add_argument("--window", type=float, default=2.0, help="seconds of context per instant (default 2)")
    s.add_argument("--hop", type=float, default=0.25, help="seconds between outputs (default 0.25)")
    s.add_argument("--smoothing", type=float, default=0.0, help="0 = none (default), 0.9 = very steady")
    s.add_argument("--fixed-window", action="store_true",
                   help="classify the last --window seconds instead of the current utterance (less accurate)")
    s.add_argument("--realtime", action="store_true", help="pace the stream at real speed")
    s.add_argument("-o", "--output", help="write every live event to this .csv/.xlsx/.json")

    sub.add_parser("ui", help="launch the web interface")

    args = ap.parse_args(argv)
    if args.cmd == "download":
        from .data import download_ravdess
        download_ravdess()
    elif args.cmd == "train":
        from .train import run_training
        which = ("classical", "cnn") if args.model == "all" else (args.model,)
        run_training(which, epochs=args.epochs)
    elif args.cmd == "predict":
        from .app import print_summary, run

        def progress(i, n, path):
            print(f"\r[{i}/{n}] {Path(path).name[:60]:<60}", end="", flush=True)

        results, _, metrics = run(args.input, args.output, args.model, args.segments,
                                  args.path_column, args.label_column, progress=progress)
        print_summary(results, metrics)
        print(f"Predictions written to {args.output}" + (f", timeline to {args.segments}" if args.segments else ""))
    elif args.cmd == "kfold":
        from .kfold import run
        run(tuple(args.models), cnn_epochs=args.cnn_epochs)
    elif args.cmd == "build-combined":
        from .combined import build
        from .corpora import LOADERS
        build(tuple(args.corpora or LOADERS))
    elif args.cmd == "multicorpus":
        from . import multicorpus
        if args.model == "cnn":
            multicorpus.run_cnn(epochs=args.epochs)
        elif args.noise_aug:
            multicorpus.run_wavlm_noiseaug()
        else:
            multicorpus.run_wavlm()
    elif args.cmd == "stream":
        import pandas as pd
        from .app import write_table
        from .audio import load_audio
        from .config import SAMPLE_RATE
        from .predict import EmotionPredictor
        from .streaming import simulate_stream
        pred = EmotionPredictor(args.model)
        rows = []
        for ev in simulate_stream(pred, load_audio(args.input), SAMPLE_RATE, realtime=args.realtime,
                                  window_s=args.window, hop_s=args.hop, smoothing=args.smoothing,
                                  utterance=not args.fixed_window):
            if ev["type"] == "emotion":
                print(f"{ev['t']:7.2f} s  {ev['emotion']:<10} {ev['confidence']:.2f}  "
                      f"{'#' * int(30 * ev['confidence'])}   ({ev['latency_ms']:.0f} ms)", flush=True)
            else:
                print(f"{ev['t']:7.2f} s  ·· silence", flush=True)
            rows.append({k: v for k, v in ev.items() if k not in ("probs", "raw_probs")}
                        | {f"prob_{e}": v for e, v in ev.get("probs", {}).items()})
        if args.output:
            write_table(pd.DataFrame(rows), args.output)
            print(f"Live events written to {args.output}")
    elif args.cmd == "ui":
        app = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"
        sys.exit(subprocess.call([sys.executable, "-m", "streamlit", "run", str(app),
                                  "--server.address", "127.0.0.1"],     # local machine only
                                 cwd=app.parent.parent))                # picks up .streamlit/config.toml


if __name__ == "__main__":
    main()
