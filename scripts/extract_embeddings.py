"""Extract (and cache) pretrained-encoder embeddings for one or more corpora.

    python scripts/extract_embeddings.py --encoders wavlm wav2vec2 --corpora ravdess
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ser import corpora  # noqa: E402
from ser.pretrained import extract_corpus  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--encoders", nargs="+", default=["wavlm"])
ap.add_argument("--corpora", nargs="+", default=["ravdess"])
args = ap.parse_args()

fns = {"ravdess": corpora.ravdess_index, "cremad": corpora.cremad_index,
       "emozionalmente": corpora.emozionalmente_index}
for c in args.corpora:
    df = fns[c]()
    for e in args.encoders:
        emb = extract_corpus(df, e, c)
        print(f"{c} / {e}: {emb.shape}", flush=True)
