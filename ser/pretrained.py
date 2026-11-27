"""Pretrained self-supervised speech encoders (WavLM, wav2vec 2.0) + a small trainable head.

Transfer learning recipe (as in the SUPERB benchmark):
  1. Run a *frozen* encoder pretrained on thousands of hours of unlabelled speech.
  2. Keep every layer's output, averaged over time  ->  (13 layers x 768) per clip.
  3. Train only a light head: a learned softmax weighting of the 13 layers, then an MLP.
     Different layers encode different things (low layers: acoustics/prosody, high layers:
     phonetics/words), so letting the head choose the mix works better than any single layer.

Encoders (no emotion labels were used to pretrain them):
  * WavLM Base+     microsoft/wavlm-base-plus  - 94k h of English speech, trained with noisy /
                    overlapped-speech augmentation (should be robust to background noise)
  * wav2vec 2.0 Base facebook/wav2vec2-base     - 960 h of LibriSpeech read English
"""
from __future__ import annotations

import os
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
# transformers otherwise starts a background thread that asks the Hub to convert .bin weights to safetensors
# (useless here, and it fails noisily when the computer is offline)
os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import audio
from .config import CACHE_DIR, SAMPLE_RATE, SEED

ENCODERS = {
    "wavlm": "microsoft/wavlm-base-plus",
    "wav2vec2": "facebook/wav2vec2-base",
}
MAX_SECONDS = 8.0   # longer inputs are centre-cropped for embedding extraction (clips are ~2-4 s)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class SSLEncoder:
    """Frozen pretrained encoder -> time-averaged hidden states of every layer."""

    def __init__(self, name: str = "wavlm", device=None):
        from transformers import AutoFeatureExtractor, AutoModel
        self.name, self.repo = name, ENCODERS[name]
        self.device = device or get_device()
        try:        # the local Hugging Face cache first: works offline and does not wait on the network
            self.fe = AutoFeatureExtractor.from_pretrained(self.repo, local_files_only=True)
            model = AutoModel.from_pretrained(self.repo, local_files_only=True)
        except OSError:                                                   # first run: download (~380 MB)
            self.fe = AutoFeatureExtractor.from_pretrained(self.repo)
            model = AutoModel.from_pretrained(self.repo)
        self.model = model.to(self.device).eval()
        self.n_layers = self.model.config.num_hidden_layers + 1      # + the CNN feature projection
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def embed(self, y: np.ndarray) -> np.ndarray:
        """y: raw 16 kHz waveform -> (n_layers, dim) float16."""
        y = audio.prepare(y)
        y = audio.fix_length(y, int(MAX_SECONDS * SAMPLE_RATE)) if len(y) > MAX_SECONDS * SAMPLE_RATE else y
        if len(y) < SAMPLE_RATE // 2:                                     # very short -> pad to 0.5 s
            y = audio.fix_length(y, SAMPLE_RATE // 2)
        x = self.fe(y, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(self.device)
        out = self.model(x, output_hidden_states=True)
        H = torch.stack(out.hidden_states)[:, 0]                          # (layers, frames, dim)
        return H.mean(dim=1).float().cpu().numpy().astype(np.float16)

    def embed_many(self, waves, verbose_every=0):
        out, t0 = [], time.time()
        for i, y in enumerate(waves, 1):
            out.append(self.embed(y))
            if verbose_every and i % verbose_every == 0:
                print(f"    {self.name}: {i}/{len(waves)}  ({(time.time()-t0)/i*1000:.0f} ms/clip)", flush=True)
        return np.stack(out)


def extract_corpus(df, encoder_name: str, cache_name: str, verbose_every: int = 500):
    """Embeddings for every row of `df` (column `path`), cached in data/cache/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"ssl_{encoder_name}_{cache_name}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if list(z["paths"]) == list(df.path):
            return z["emb"]
    enc = SSLEncoder(encoder_name)
    print(f"  extracting {encoder_name} embeddings for {len(df)} clips ({cache_name}) on {enc.device} ...", flush=True)
    out, t0 = [], time.time()
    for i, p in enumerate(df.path, 1):
        out.append(enc.embed(audio.load_audio(p)))
        if verbose_every and i % verbose_every == 0:
            print(f"    {i}/{len(df)}  ({(time.time()-t0)/i*1000:.0f} ms/clip)", flush=True)
    emb = np.stack(out)
    np.savez_compressed(cache, emb=emb, paths=np.array(df.path, dtype=str))
    return emb


# --------------------------------------------------------------------------- head

class LayerWeightedMLP(nn.Module):
    """Softmax-weighted sum of the encoder layers -> MLP -> emotion logits."""

    def __init__(self, n_layers: int, dim: int, n_classes: int = 8, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.net = nn.Sequential(nn.Dropout(0.1), nn.Linear(dim, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, n_classes))

    def layer_weights(self):
        return F.softmax(self.layer_logits, dim=0)

    def forward(self, x):                      # x: (B, layers, dim), standardised
        h = (self.layer_weights()[None, :, None] * x).sum(dim=1)
        return self.net(h)


class SSLClassifier:
    """Standardisation + LayerWeightedMLP, trained on precomputed embeddings."""

    def __init__(self, n_classes=8, epochs=60, batch_size=64, lr=1e-3, weight_decay=1e-2,
                 label_smoothing=0.1, group_balance=True, seed=SEED):
        self.n_classes, self.epochs, self.bs, self.lr, self.wd = n_classes, epochs, batch_size, lr, weight_decay
        self.ls, self.group_balance, self.seed = label_smoothing, group_balance, seed

    def fit(self, X, y, groups=None):
        """X: (N, layers, dim). groups (e.g. corpus name): each group gets equal total sampling weight."""
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        X = X.astype(np.float32)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-5
        Xt = torch.from_numpy((X - self.mean) / self.std)
        yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
        counts = np.bincount(y, minlength=self.n_classes).astype(np.float64)
        cw = np.where(counts > 0, counts.sum() / (self.n_classes * np.maximum(counts, 1)), 0.0)
        self.model = LayerWeightedMLP(X.shape[1], X.shape[2], self.n_classes)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32), label_smoothing=self.ls)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        steps = max(1, len(X) // self.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, epochs=self.epochs, steps_per_epoch=steps)
        if groups is not None and self.group_balance:
            g = np.asarray(groups); w = np.zeros(len(g))
            for v in np.unique(g):
                w[g == v] = 1.0 / (g == v).sum()
            p = w / w.sum()
        else:
            p = None
        self.model.train()
        for _ in range(self.epochs):
            idx = np.random.choice(len(X), size=steps * self.bs, replace=p is not None, p=p) if p is not None \
                else np.random.permutation(len(X))[:steps * self.bs]
            for b in range(steps):
                j = idx[b * self.bs:(b + 1) * self.bs]
                opt.zero_grad()
                loss = crit(self.model(Xt[j]), yt[j])
                loss.backward(); opt.step(); sched.step()
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        x = torch.from_numpy(((X.astype(np.float32) - self.mean) / self.std))
        return F.softmax(self.model(x), dim=1).numpy()

    def layer_weights(self):
        return self.model.layer_weights().detach().numpy()

    def save(self, path, encoder_name):
        torch.save({"state_dict": self.model.state_dict(), "mean": self.mean, "std": self.std,
                    "n_classes": self.n_classes, "encoder": encoder_name,
                    "n_layers": self.mean.shape[0], "dim": self.mean.shape[1]}, path)

    @classmethod
    def load(cls, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(n_classes=ck["n_classes"])
        obj.mean, obj.std = ck["mean"], ck["std"]
        obj.model = LayerWeightedMLP(ck["n_layers"], ck["dim"], ck["n_classes"])
        obj.model.load_state_dict(ck["state_dict"]); obj.model.eval()
        obj.encoder_name = ck["encoder"]
        return obj
