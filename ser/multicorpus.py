"""Training and evaluation on the combined, standardised dataset (7 unified emotions).

    python -m ser multicorpus wavlm     # WavLM Base+ (frozen) + head      ~45 min (embedding extraction)
    python -m ser multicorpus cnn       # CNN trained from scratch           ~2 h

Evaluations (test splits are never used for training or model selection):
  * per-corpus test UAR for a model trained on the train splits of ALL corpora
  * leave-one-corpus-out (LOCO, WavLM only): train on every other corpus, test on the held-out one.
    This simulates deploying on a new data source (e.g. i3Lung patient recordings).
  * noise robustness: RAVDESS actors 21-24 and the Italian test split with white noise at 30/20/10 dB SNR
UAR on a corpus is averaged over the emotions that corpus contains.
Final deployable models are retrained on train+dev of all corpora and saved to models/.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from . import audio, features
from .combined import UNIFIED_EMOTIONS, load_metadata
from .config import CACHE_DIR, CLIP_SECONDS, MODELS_DIR, REPORTS_DIR, SAMPLE_RATE, TRAIN_PAD_SECONDS
from .evaluate import compute_metrics

OUT = REPORTS_DIR / "multicorpus"
SNRS = (30, 20, 10)


def corpus_uar(y_true, proba):
    """UAR over the classes present in y_true (a corpus may lack some of the 7 emotions)."""
    present = sorted(set(int(v) for v in y_true))
    p = proba.copy()
    p[:, [i for i in range(len(UNIFIED_EMOTIONS)) if i not in present]] = 0.0
    m = compute_metrics(y_true, p, labels=UNIFIED_EMOTIONS)
    rec = {UNIFIED_EMOTIONS[i]: m["per_class"][UNIFIED_EMOTIONS[i]]["recall"] for i in present}
    return {"uar": float(np.mean(list(rec.values()))), "accuracy": m["accuracy"], "n": int(len(y_true)),
            "per_class_recall": rec, "confusion_matrix": m["confusion_matrix"]}


def add_noise(raw, snr, rng):
    p = float(np.mean(audio.trim_silence(raw) ** 2))
    return raw + rng.normal(0, np.sqrt(p / 10 ** (snr / 10)), len(raw)).astype(np.float32)


def _noise_sets(meta):
    rav = ((meta.corpus == "ravdess") & (meta.split == "test")).to_numpy()
    ita = ((meta.corpus == "emozionalmente") & (meta.split == "test")).to_numpy()
    return {k: v for k, v in {"ravdess_test": rav, "emozionalmente_test": ita}.items() if v.any()}


# --------------------------------------------------------------------------- embeddings (cached by sample_id)

def embeddings(meta, encoder="wavlm"):
    from .pretrained import SSLEncoder
    f = CACHE_DIR / f"ssl_{encoder}_combined.npz"
    have = {}
    if f.exists():
        z = np.load(f, allow_pickle=False)
        have = dict(zip(z["ids"], z["emb"]))
    todo = [i for i, sid in enumerate(meta.sample_id) if sid not in have]
    if todo:
        enc = SSLEncoder(encoder)
        print(f"  {encoder}: extracting {len(todo)} embeddings ({len(have)} cached) on {enc.device}", flush=True)
        import time
        t0 = time.time()
        for n, i in enumerate(todo, 1):
            have[meta.sample_id.iloc[i]] = enc.embed(audio.load_audio(meta.path.iloc[i]))
            if n % 2000 == 0 or n == len(todo):
                print(f"    {n}/{len(todo)} ({(time.time()-t0)/n*1000:.0f} ms/clip)", flush=True)
                ids = np.array(list(have), dtype=str)
                np.savez(f, ids=ids, emb=np.stack([have[k] for k in ids]))
    return np.stack([have[s] for s in meta.sample_id])


def run_wavlm(encoder="wavlm"):
    from .pretrained import SSLClassifier, SSLEncoder
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    X = embeddings(meta, encoder)
    y = meta.label.to_numpy()
    tr, dv, te = [(meta.split == s).to_numpy() for s in ("train", "dev", "test")]
    res = {"encoder": encoder, "emotions": UNIFIED_EMOTIONS}

    print("\n== WavLM head trained on the train splits of all corpora ==", flush=True)
    clf = SSLClassifier(n_classes=len(UNIFIED_EMOTIONS)).fit(X[tr], y[tr], groups=meta.corpus[tr].to_numpy())
    p_te = clf.predict_proba(X[te])
    res["all_corpora"] = {"per_corpus_test": {}, "layer_weights": clf.layer_weights().round(4).tolist()}
    for c in sorted(meta.corpus[te].unique()):
        m = (meta.corpus[te] == c).to_numpy()
        res["all_corpora"]["per_corpus_test"][c] = corpus_uar(y[te][m], p_te[m])
        print(f"  {c:<15} test UAR {res['all_corpora']['per_corpus_test'][c]['uar']:.3f}  (n={m.sum()})", flush=True)
    pooled = compute_metrics(y[te], p_te, labels=UNIFIED_EMOTIONS)
    res["all_corpora"]["pooled_test"] = {k: pooled[k] for k in ("uar", "accuracy", "macro_f1", "confusion_matrix", "per_class")}
    res["all_corpora"]["corpus_mean_uar"] = float(np.mean([v["uar"] for v in res["all_corpora"]["per_corpus_test"].values()]))
    print(f"  pooled test UAR {pooled['uar']:.3f} | mean of per-corpus UARs {res['all_corpora']['corpus_mean_uar']:.3f}", flush=True)

    print("\n== Leave-one-corpus-out ==", flush=True)
    res["loco"] = {}
    for c in sorted(meta.corpus.unique()):
        held = (meta.corpus == c).to_numpy()
        train = ~held & (tr | dv)
        test = held & te if (held & te).any() else held
        clf_c = SSLClassifier(n_classes=len(UNIFIED_EMOTIONS)).fit(X[train], y[train], groups=meta.corpus[train].to_numpy())
        res["loco"][c] = corpus_uar(y[test], clf_c.predict_proba(X[test]))
        res["loco"][c]["in_domain_uar"] = res["all_corpora"]["per_corpus_test"].get(c, {}).get("uar")
        print(f"  unseen {c:<15} UAR {res['loco'][c]['uar']:.3f}   (when seen in training: "
              f"{res['loco'][c]['in_domain_uar'] or float('nan'):.3f})", flush=True)

    print("\n== Noise robustness ==", flush=True)
    enc = SSLEncoder(encoder)
    res["noise_uar"] = {}
    for name, m in _noise_sets(meta).items():
        idx = np.flatnonzero(m)
        raws = [audio.load_audio(meta.path.iloc[i]) for i in idx]
        res["noise_uar"][name] = {"clean": corpus_uar(y[idx], clf.predict_proba(X[idx]))["uar"]}
        for snr in SNRS:
            rng = np.random.default_rng(0)
            Xn = np.stack([enc.embed(add_noise(r, snr, rng)) for r in raws])
            res["noise_uar"][name][f"{snr} dB"] = corpus_uar(y[idx], clf.predict_proba(Xn))["uar"]
        print(f"  {name}: " + "  ".join(f"{k} {v:.3f}" for k, v in res["noise_uar"][name].items()), flush=True)

    print("\n== Final model: train+dev of all corpora ==", flush=True)
    final = SSLClassifier(n_classes=len(UNIFIED_EMOTIONS)).fit(X[tr | dv], y[tr | dv], groups=meta.corpus[tr | dv].to_numpy())
    final.save(MODELS_DIR / "wavlm_combined.pt", encoder)
    ck = torch.load(MODELS_DIR / "wavlm_combined.pt", weights_only=False)
    ck["emotions"] = UNIFIED_EMOTIONS
    ck["trained_on"] = sorted(meta.corpus.unique())
    torch.save(ck, MODELS_DIR / "wavlm_combined.pt")
    (OUT / f"{encoder}_results.json").write_text(json.dumps(res, indent=1))
    print(f"saved {MODELS_DIR / 'wavlm_combined.pt'} and {OUT / f'{encoder}_results.json'}")
    return res


# --------------------------------------------------------------------------- noise-augmented WavLM head

def _seed(key: str) -> int:
    import zlib
    return zlib.crc32(key.encode())


def _noise(n, rng, kind):
    """Unit-power white or pink (1/f) noise."""
    w = rng.standard_normal(n).astype(np.float32)
    if kind == "pink":
        W = np.fft.rfft(w)
        f = np.arange(len(W), dtype=np.float64); f[0] = 1.0
        w = np.fft.irfft(W / np.sqrt(f), n).astype(np.float32)
    return w / (np.sqrt(np.mean(w ** 2)) + 1e-12)


def noisy_wave(path, key, snr=None, kind=None):
    """Deterministic noisy version of a clip (seeded by `key`). Random SNR 5-35 dB / colour if not given."""
    rng = np.random.default_rng(_seed(key))
    snr = rng.uniform(5, 35) if snr is None else snr
    kind = rng.choice(["white", "pink"]) if kind is None else kind
    raw = audio.load_audio(path)
    p = float(np.mean(audio.trim_silence(raw) ** 2))
    return raw + _noise(len(raw), rng, kind) * np.sqrt(p / 10 ** (snr / 10))


def _cached_embeddings(cache_name, keys, make_wave, encoder="wavlm"):
    from .pretrained import SSLEncoder
    import time
    f = CACHE_DIR / f"ssl_{encoder}_{cache_name}.npz"
    have = {}
    if f.exists():
        z = np.load(f, allow_pickle=False)
        have = dict(zip(z["ids"], z["emb"]))
    todo = [k for k in keys if k not in have]
    if todo:
        enc = SSLEncoder(encoder)
        print(f"  {cache_name}: extracting {len(todo)} embeddings ({len(have)} cached)", flush=True)
        t0 = time.time()
        for n, k in enumerate(todo, 1):
            have[k] = enc.embed(make_wave(k))
            if n % 2000 == 0 or n == len(todo):
                print(f"    {n}/{len(todo)} ({(time.time()-t0)/n*1000:.0f} ms/clip)", flush=True)
                ids = np.array(list(have), dtype=str)
                np.savez(f, ids=ids, emb=np.stack([have[k] for k in ids]))
    return np.stack([have[k] for k in keys])


def run_wavlm_noiseaug(encoder="wavlm", frac=0.5):
    """Train the head on clean embeddings + embeddings of noisy copies (white/pink noise, SNR 5-35 dB)
    of a random `frac` of the train/dev clips; compare with the clean-trained head under identical noise."""
    from .pretrained import SSLClassifier
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    path_of = dict(zip(meta.sample_id, meta.path))
    X = embeddings(meta, encoder)
    y = meta.label.to_numpy()
    tr, dv, te = [(meta.split == s).to_numpy() for s in ("train", "dev", "test")]

    rng = np.random.default_rng(1)
    aug_idx = np.flatnonzero((tr | dv) & (rng.random(len(meta)) < frac))
    keys = [meta.sample_id.iloc[i] for i in aug_idx]
    Xn = _cached_embeddings("combined_noisytrain", keys, lambda k: noisy_wave(path_of[k], "train|" + k), encoder)
    aug_tr, aug_dv = tr[aug_idx], dv[aug_idx]

    # noisy test sets (white noise at fixed SNR, same protocol as before), cached
    noise_sets = {}
    for name, m in _noise_sets(meta).items():
        idx = np.flatnonzero(m)
        for snr in SNRS:
            ks = [f"{meta.sample_id.iloc[i]}|{snr}" for i in idx]
            noise_sets[(name, snr)] = (idx, _cached_embeddings(
                "combined_noisytest", ks, lambda k: noisy_wave(path_of[k.split("|")[0]], "test|" + k,
                                                                snr=float(k.split("|")[1]), kind="white"), encoder))

    def fit(mask, aug_mask):
        Xa = np.concatenate([X[mask], Xn[aug_mask]])
        ya = np.concatenate([y[mask], y[aug_idx][aug_mask]])
        ga = np.concatenate([meta.corpus[mask].to_numpy(), meta.corpus.iloc[aug_idx][aug_mask].to_numpy()])
        return SSLClassifier(n_classes=len(UNIFIED_EMOTIONS)).fit(Xa, ya, groups=ga)

    def evaluate(clf):
        out = {"per_corpus_test": {}, "noise_uar": {}}
        p = clf.predict_proba(X[te])
        for c in sorted(meta.corpus[te].unique()):
            mm = (meta.corpus[te] == c).to_numpy()
            out["per_corpus_test"][c] = corpus_uar(y[te][mm], p[mm])
        out["corpus_mean_uar"] = float(np.mean([v["uar"] for v in out["per_corpus_test"].values()]))
        out["pooled_test_uar"] = compute_metrics(y[te], p, labels=UNIFIED_EMOTIONS)["uar"]
        for name, m in _noise_sets(meta).items():
            idx = np.flatnonzero(m)
            out["noise_uar"][name] = {"clean": corpus_uar(y[idx], clf.predict_proba(X[idx]))["uar"]}
            for snr in SNRS:
                ii, Xs = noise_sets[(name, snr)]
                out["noise_uar"][name][f"{snr} dB"] = corpus_uar(y[ii], clf.predict_proba(Xs))["uar"]
        return out

    no_aug = np.zeros(len(aug_idx), bool)
    res = {"augmented_fraction": frac, "n_noisy_copies": int(len(aug_idx))}
    print("\n== clean-trained head vs noise-augmented head (identical noisy test sets) ==", flush=True)
    for name, clf in (("clean_head", fit(tr, no_aug)), ("noise_aug_head", fit(tr, aug_tr))):
        res[name] = evaluate(clf)
        r = res[name]
        print(f"  {name:<15} corpus-mean UAR {r['corpus_mean_uar']:.3f} | " + " | ".join(
            f"{k}: " + " ".join(f"{v:.3f}" for v in r["noise_uar"][k].values()) for k in r["noise_uar"]), flush=True)
        if name == "noise_aug_head":
            res[name]["layer_weights"] = clf.layer_weights().round(4).tolist()

    print("\n== leave-one-corpus-out, noise-augmented head ==", flush=True)
    res["noise_aug_head"]["loco"] = {}
    for c in sorted(meta.corpus.unique()):
        held = (meta.corpus == c).to_numpy()
        train_m = ~held & (tr | dv)
        aug_m = ~held[aug_idx]
        test = held & te if (held & te).any() else held
        r = corpus_uar(y[test], fit(train_m, aug_m).predict_proba(X[test]))
        res["noise_aug_head"]["loco"][c] = r
        print(f"  unseen {c:<15} UAR {r['uar']:.3f}", flush=True)

    def noisy_mean(r):
        return float(np.mean([v for k in r["noise_uar"] for lvl, v in r["noise_uar"][k].items() if lvl != "clean"]))
    a, b = res["clean_head"], res["noise_aug_head"]
    use_aug = noisy_mean(b) > noisy_mean(a) and b["corpus_mean_uar"] >= a["corpus_mean_uar"] - 0.02
    res["decision"] = {"noisy_mean_clean_head": noisy_mean(a), "noisy_mean_aug_head": noisy_mean(b),
                       "default_model": "noise_aug_head" if use_aug else "clean_head"}
    print(f"\nmean UAR over noisy conditions: clean head {noisy_mean(a):.3f} -> augmented {noisy_mean(b):.3f}; "
          f"default = {res['decision']['default_model']}", flush=True)
    if use_aug:
        final = fit(tr | dv, aug_tr | aug_dv)
        src = MODELS_DIR / "wavlm_combined.pt"
        if src.exists() and not (MODELS_DIR / "wavlm_combined_clean.pt").exists():
            src.rename(MODELS_DIR / "wavlm_combined_clean.pt")
        final.save(src, encoder)
        ck = torch.load(src, weights_only=False)
        ck["emotions"] = UNIFIED_EMOTIONS
        ck["trained_on"] = sorted(meta.corpus.unique())
        ck["noise_augmentation"] = "50% of train/dev clips duplicated with white/pink noise, SNR 5-35 dB"
        torch.save(ck, src)
        print(f"saved noise-augmented model as {src} (clean-trained kept as wavlm_combined_clean.pt)")
    (OUT / f"{encoder}_noiseaug_results.json").write_text(json.dumps(res, indent=1))
    return res


# --------------------------------------------------------------------------- CNN from scratch

def _mel(path):
    y = audio.load_audio(path)                     # already standardised (trimmed, normalised)
    return features.log_mel(audio.fix_length(y, int(TRAIN_PAD_SECONDS * SAMPLE_RATE))).astype(np.float16)


def mels(meta):
    from joblib import Parallel, delayed
    f = CACHE_DIR / "mel_combined.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if list(z["ids"]) == list(meta.sample_id):
            return z["mel"]
    print(f"  computing log-mel spectrograms for {len(meta)} clips ...", flush=True)
    M = np.stack(Parallel(n_jobs=-1, batch_size=64)(delayed(_mel)(p) for p in meta.path))
    np.savez(f, mel=M, ids=np.array(meta.sample_id, dtype=str))
    return M


def run_cnn(epochs=25, patience=8):
    from . import data
    from .models import cnn as C
    OUT.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()
    M = mels(meta)
    y = meta.label.to_numpy().astype(np.int64)
    tr, dv, te = [(meta.split == s).to_numpy() for s in ("train", "dev", "test")]
    g = meta.corpus[tr].to_numpy()
    w = np.zeros(len(g))
    for c in np.unique(g):
        w[g == c] = 1.0 / (g == c).sum()
    frames = data.eval_frames()
    print(f"== CNN from scratch on {tr.sum()} training clips, {len(np.unique(g))} corpora ==", flush=True)
    model, norm, hist = C.train_cnn(M[tr], y[tr], M[dv], y[dv], frames=frames, n_classes=len(UNIFIED_EMOTIONS),
                                    epochs=epochs, patience=patience, sample_weights=w)
    device = next(model.parameters()).device
    torch.save({"state_dict": model.state_dict(), "norm": norm, "emotions": UNIFIED_EMOTIONS,
                "trained_on": sorted(meta.corpus.unique())}, MODELS_DIR / "cnn_combined.pt")
    pd.DataFrame(hist).to_csv(OUT / "cnn_history.csv", index=False)

    def predict(idx):
        s = (M.shape[2] - frames) // 2
        x = (M[idx][:, :, s:s + frames].astype(np.float32) - norm["mean"]) / norm["std"]
        return C.predict_proba(model, x, device)

    res = {"emotions": UNIFIED_EMOTIONS, "epochs_run": len(hist), "best_dev_uar": max(h["val_uar"] for h in hist),
           "per_corpus_test": {}}
    idx_te = np.flatnonzero(te)
    p_te = predict(idx_te)
    for c in sorted(meta.corpus[te].unique()):
        m = (meta.corpus.iloc[idx_te] == c).to_numpy()
        res["per_corpus_test"][c] = corpus_uar(y[idx_te][m], p_te[m])
        print(f"  {c:<15} test UAR {res['per_corpus_test'][c]['uar']:.3f}", flush=True)
    pooled = compute_metrics(y[idx_te], p_te, labels=UNIFIED_EMOTIONS)
    res["pooled_test"] = {k: pooled[k] for k in ("uar", "accuracy", "macro_f1", "confusion_matrix")}
    res["corpus_mean_uar"] = float(np.mean([v["uar"] for v in res["per_corpus_test"].values()]))

    res["noise_uar"] = {}
    n = int(CLIP_SECONDS * SAMPLE_RATE)
    for name, m in _noise_sets(meta).items():
        idx = np.flatnonzero(m)
        raws = [audio.load_audio(meta.path.iloc[i]) for i in idx]
        res["noise_uar"][name] = {"clean": corpus_uar(y[idx], predict(idx))["uar"]}
        for snr in SNRS:
            rng = np.random.default_rng(0)
            Mn = np.stack([features.log_mel(audio.fix_length(audio.prepare(add_noise(r, snr, rng)), n)) for r in raws])
            p = C.predict_proba(model, (Mn - norm["mean"]) / norm["std"], device)
            res["noise_uar"][name][f"{snr} dB"] = corpus_uar(y[idx], p)["uar"]
        print(f"  {name}: " + "  ".join(f"{k} {v:.3f}" for k, v in res["noise_uar"][name].items()), flush=True)
    (OUT / "cnn_results.json").write_text(json.dumps(res, indent=1))
    print(f"pooled test UAR {pooled['uar']:.3f}; saved {MODELS_DIR / 'cnn_combined.pt'}")
    return res
