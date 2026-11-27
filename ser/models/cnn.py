"""Deep model: a 2-D CNN on log-mel spectrograms, trained from scratch.

Architecture
    4 x [Conv3x3-BN-ReLU -> Conv3x3-BN-ReLU -> MaxPool2 -> Dropout]   (32, 64, 128, 256 ch)
    -> average over frequency -> [mean ; max] pooling over time -> Dropout -> Linear(8)

Regularisation for a small dataset (~1k clips): random time cropping, simulated background
noise, SpecAugment (frequency + time masking), random gain, label smoothing, weight decay,
early stopping on a held-out set of *unseen speakers*.
"""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset

from ..config import SEED


class ConvBlock(nn.Module):
    def __init__(self, c_in, c_out, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2), nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class EmotionCNN(nn.Module):
    def __init__(self, n_classes: int = 8, channels=(32, 64, 128, 256), dropout: float = 0.2):
        super().__init__()
        blocks, c_in = [], 1
        for c in channels:
            blocks.append(ConvBlock(c_in, c, dropout))
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(0.4), nn.Linear(2 * c_in, n_classes))

    def forward(self, x):                         # x: (B, 1, mels, frames)
        h = self.features(x).mean(dim=2)          # (B, C, T')
        h = torch.cat([h.mean(dim=2), h.amax(dim=2)], dim=1)
        return self.head(h)


# --------------------------------------------------------------------------- data

def add_noise_floor(m_db, level_range=(-65.0, -20.0), tilt_range=(-12.0, 0.0), jitter_db=3.0):
    """Simulate additive background noise directly on a log-mel spectrogram (dB re. clip peak).

    Signal and noise *powers* add, so in dB:   L' = 10 log10( 10^(L/10) + 10^(N/10) ),
    then the result is re-referenced to its new peak and floored at -80 dB, exactly like
    `features.log_mel`. White noise is flat in a Slaney-normalised mel spectrogram; a
    negative tilt across bands approximates pink / low-frequency-heavy room noise.
    Without this the CNN learns that silence is a perfect -80 dB floor (true only for studio
    audio) and fails on real recordings that contain any hiss.
    """
    n_mels, T = m_db.shape
    level = np.random.uniform(*level_range)
    tilt = np.random.uniform(*tilt_range)
    N = level + np.linspace(0.0, tilt, n_mels)[:, None] + np.random.normal(0.0, jitter_db, (n_mels, T))
    out = 10.0 * np.log10(10.0 ** (m_db / 10.0) + 10.0 ** (N / 10.0))
    out -= out.max()
    return np.maximum(out, -80.0).astype(np.float32)


class MelDataset(Dataset):
    def __init__(self, mels, labels, frames, mean, std, train: bool, noise_prob: float = 0.7):
        self.mels, self.labels = mels, labels
        self.frames, self.mean, self.std, self.train = frames, mean, std, train
        self.noise_prob = noise_prob

    def __len__(self):
        return len(self.mels)

    def __getitem__(self, i):
        m = self.mels[i].astype(np.float32)
        T = m.shape[1]
        if T > self.frames:
            start = np.random.randint(0, T - self.frames + 1) if self.train else (T - self.frames) // 2
            m = m[:, start:start + self.frames]
        if self.train and np.random.rand() < self.noise_prob:
            m = add_noise_floor(m)
        x = (m - self.mean) / self.std
        if self.train:
            x = spec_augment(x)
        return torch.from_numpy(np.ascontiguousarray(x[None], dtype=np.float32)), int(self.labels[i])


def spec_augment(x, n_freq=2, f_width=8, n_time=2, t_width=25):
    x = x.copy()
    n_mels, T = x.shape
    for _ in range(n_freq):
        w = np.random.randint(0, f_width + 1); f0 = np.random.randint(0, n_mels - w + 1)
        x[f0:f0 + w, :] = 0.0
    for _ in range(n_time):
        w = np.random.randint(0, t_width + 1); t0 = np.random.randint(0, T - w + 1)
        x[:, t0:t0 + w] = 0.0
    return x + np.random.uniform(-0.3, 0.3)       # random gain shift (in normalised dB units)


# --------------------------------------------------------------------------- training

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed=SEED):
    np.random.seed(seed); torch.manual_seed(seed)


@torch.no_grad()
def predict_proba(model, x: np.ndarray, device, batch_size=64) -> np.ndarray:
    """x: normalised spectrograms (N, mels, frames) -> class probabilities (N, C)."""
    model.eval()
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size, None], dtype=np.float32)).to(device)
        out.append(F.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(out)


def _mean_std(arr, chunk=512):
    """Global mean/std in float64, chunk by chunk (works for large float16 arrays)."""
    s = s2 = n = 0.0
    for i in range(0, len(arr), chunk):
        a = arr[i:i + chunk].astype(np.float64)
        s += a.sum(); s2 += (a ** 2).sum(); n += a.size
    m = s / n
    return float(m), float(np.sqrt(s2 / n - m * m))


def train_cnn(train_mels, train_y, val_mels, val_y, frames: int, n_classes: int = 8,
              epochs: int = 80, patience: int = 20, batch_size: int = 32, lr: float = 1e-3,
              device=None, verbose=True, sample_weights=None):
    """sample_weights: optional per-example sampling weights (e.g. to balance several corpora)."""
    seed_everything()
    device = device or get_device()
    mean, std = _mean_std(train_mels)

    ds = MelDataset(train_mels, train_y, frames, mean, std, train=True)
    if sample_weights is not None:
        from torch.utils.data import WeightedRandomSampler
        sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double),
                                        num_samples=len(ds), replacement=True)
        train_dl = DataLoader(ds, batch_size=batch_size, sampler=sampler, drop_last=True)
    else:
        train_dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_ds = MelDataset(val_mels, val_y, frames, mean, std, train=False)
    val_x = np.stack([val_ds[i][0][0].numpy() for i in range(len(val_ds))])

    model = EmotionCNN(n_classes).to(device)
    counts = np.bincount(train_y, minlength=n_classes)
    weights = torch.tensor(counts.sum() / (n_classes * counts), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs, steps_per_epoch=len(train_dl))

    history, best_uar, best_state, bad = [], -1.0, None, 0
    n_params = sum(p.numel() for p in model.parameters())
    if verbose:
        print(f"  EmotionCNN: {n_params/1e6:.2f}M parameters, device={device}")
    for epoch in range(1, epochs + 1):
        t0 = time.time(); model.train(); total = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward(); opt.step(); sched.step()
            total += loss.item() * len(xb)
        val_proba = predict_proba(model, val_x, device)
        val_uar = balanced_accuracy_score(val_y, val_proba.argmax(1))
        history.append({"epoch": epoch, "train_loss": total / len(train_dl.dataset), "val_uar": val_uar})
        if val_uar > best_uar:
            best_uar, best_state, bad = val_uar, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if verbose and (epoch % 5 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}  loss {history[-1]['train_loss']:.3f}  val UAR {val_uar:.3f}"
                  f"  (best {best_uar:.3f})  {time.time()-t0:.1f}s")
        if bad >= patience:
            if verbose:
                print(f"  early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return model, {"mean": mean, "std": std, "frames": frames, "n_classes": n_classes}, history
