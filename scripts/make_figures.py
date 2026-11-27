"""Figures explaining the CNN pipeline  ->  reports/figures/

    python scripts/make_figures.py

Figures 1-7 need only the data; 8-9 (what the trained network computes) and the
training-curve panel of figure 6 need `python -m ser train` to have been run.
"""
import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ser import audio, data, features  # noqa: E402
from ser.config import (CLIP_SECONDS, EMOTIONS, FMAX, FMIN, HOP_LENGTH, MODELS_DIR,  # noqa: E402
                        REPORTS_DIR, SAMPLE_RATE, TRAIN_PAD_SECONDS, TRIM_TOP_DB)
from ser.models import cnn as cnn_mod  # noqa: E402

FIG = REPORTS_DIR / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
                     "figure.titlesize": 12, "savefig.bbox": "tight"})
SR, N_CLIP, N_PAD = SAMPLE_RATE, int(CLIP_SECONDS * SAMPLE_RATE), int(TRAIN_PAD_SECONDS * SAMPLE_RATE)
CHANNELS = (32, 64, 128, 256)
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#718096"

df = data.build_index()


def clip(actor, emotion, statement=1, rep=1):
    inten = "normal" if emotion == "neutral" else "strong"
    r = df[(df.actor == actor) & (df.emotion == emotion) & (df.statement == statement)
           & (df.repetition == rep) & (df.intensity == inten)]
    return r.path.iloc[0]


def specshow(ax, M, **kw):
    kw = {"cmap": "magma", "vmin": -80, "vmax": 0, **kw}
    return librosa.display.specshow(M, sr=SR, hop_length=HOP_LENGTH, x_axis="time", y_axis="mel",
                                    fmin=FMIN, fmax=FMAX, ax=ax, **kw)


def receptive_fields():
    """Receptive field (in frames / mel bins) after each block: 2 x conv3x3 then maxpool2."""
    r, j, out = 1, 1, []
    for _ in CHANNELS:
        r += 2 * 2 * j          # two 3x3 convs
        r += j; j *= 2          # 2x2 max-pool
        out.append(r)
    return out, j


def save(fig, name):
    fig.savefig(FIG / name); plt.close(fig); print("  wrote", name)


# ----------------------------------------------------------------------------- 0
def _grid(ax, A, cmap, vmin, vmax, title, fmt="{:d}"):
    ax.imshow(A, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    for (r, c), v in np.ndenumerate(A):
        rel = (v - vmin) / (vmax - vmin)
        ax.text(c, r, fmt.format(v), ha="center", va="center", fontsize=7.5,
                color="white" if (cmap == "magma" and rel < 0.6) or (cmap == "inferno" and rel < 0.6)
                or (cmap == "coolwarm" and abs(rel - 0.5) > 0.35) else "black")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def fig0_convolution():
    """Worked numeric example: conv 3x3 -> ReLU -> max-pool 2x2 on a toy spectrogram."""
    X = np.ones((8, 8), dtype=int)
    np.fill_diagonal(X, 8)                                   # bright line rising in pitch over time
    k_up = np.full((3, 3), -1); np.fill_diagonal(k_up, 2)    # rising-line detector
    k_down = np.full((3, 3), -1); k_down[[0, 1, 2], [2, 1, 0]] = 2   # falling-line detector

    def conv(A, K):
        return np.array([[int((A[r:r + 3, c:c + 3] * K).sum()) for c in range(6)] for r in range(6)])

    def pool(A):
        return A.reshape(3, 2, 3, 2).max(axis=(1, 3))

    fig, axes = plt.subplots(2, 5, figsize=(16, 7.4), gridspec_kw={"width_ratios": [8, 3, 6, 6, 3]})
    rows = [("A: rising-pitch detector", k_up,
             "window x kernel, summed:  3 x (8 x 2)  +  6 x (1 x -1)  =  48 - 6  =  42   -> strong match"),
            ("B: falling-pitch detector", k_down,
             "window x kernel, summed:  8 x (-1 + 2 - 1)  +  background x 0  =  0   -> no match")]
    for i, (name, K, calc) in enumerate(rows):
        Y = conv(X, K); R = np.maximum(Y, 0); P = pool(R)
        ax = axes[i]
        _grid(ax[0], X, "magma", 0, 9, "(1) Input: toy spectrogram 8x8\n(bright = loud; line = rising pitch)")
        ax[0].add_patch(Rectangle((1.5, 1.5), 3, 3, fill=False, ec="cyan", lw=2.5))
        ax[0].set_xlabel("time ->")
        ax[0].set_ylabel(f"Channel {name}\nfrequency ->", fontsize=10)
        _grid(ax[1], K, "coolwarm", -2.5, 2.5, f"(2) Kernel {name[0]}\n(3x3 learned weights)")
        _grid(ax[2], Y, "coolwarm", -42, 42, "(3) Convolution output 6x6\n(kernel slid over every position)")
        ax[2].add_patch(Rectangle((1.5, 1.5), 1, 1, fill=False, ec="cyan", lw=2.5))
        _grid(ax[3], R, "inferno", 0, 42, "(4) ReLU: negatives -> 0")
        _grid(ax[4], P, "inferno", 0, 42, "(5) Max-pool 2x2\nkeep the max of each 2x2")
        ax[2].text(2.5, -1.6, calc, ha="center", va="top", fontsize=9, family="monospace",
                   bbox=dict(fc="#edf2f7", ec="0.7"))
    fig.suptitle("Figure 0 - How one convolution layer works (toy numbers). Each channel is a pattern detector:\n"
                 "kernel A lights up along the rising line (42), kernel B barely reacts (<= 14). "
                 "The real network learns 32-256 such kernels per block from data.", y=1.0)
    fig.text(0.5, 0.005, "Kernels sum to 0, so a flat background gives 0. The real model uses padding "
             "(output keeps the input size) and its kernels look across all input channels (3 x 3 x C_in).",
             ha="center", fontsize=8.5, color=GREY)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=4)
    save(fig, "fig0_convolution_mechanics.png")


# ----------------------------------------------------------------------------- 1
def fig1_input(path):
    raw = audio.load_audio(path)
    _, (a, b) = librosa.effects.trim(audio.peak_normalize(raw), top_db=TRIM_TOP_DB)
    y = audio.prepare(raw)
    fixed = audio.fix_length(y, N_CLIP)
    M = features.log_mel(fixed)

    fig, ax = plt.subplots(3, 1, figsize=(9, 7.5), gridspec_kw={"height_ratios": [1, 1, 1.7]})
    t = np.arange(len(raw)) / SR
    ax[0].plot(t, raw, lw=0.4, color="0.25")
    ax[0].axvspan(0, a / SR, color=ORANGE, alpha=0.2, label="silence removed")
    ax[0].axvspan(b / SR, len(raw) / SR, color=ORANGE, alpha=0.2)
    ax[0].set(title="(a) Raw recording, resampled to 16 kHz mono", xlabel="time (s)", xlim=(0, t[-1]))
    ax[0].legend(loc="upper right")

    pad = max(N_CLIP - len(y), 0); left = pad // 2
    ax[1].plot(np.arange(N_CLIP) / SR, fixed, lw=0.4, color=BLUE)
    if pad:
        ax[1].axvspan(0, left / SR, color=GREY, alpha=0.2, label="zero padding")
        ax[1].axvspan((left + len(y)) / SR, CLIP_SECONDS, color=GREY, alpha=0.2)
        ax[1].legend(loc="upper right")
    ax[1].set(title="(b) Peak-normalised, silence-trimmed, centre-padded to exactly 3 s",
              xlabel="time (s)", xlim=(0, CLIP_SECONDS), ylim=(-1.05, 1.05))

    img = specshow(ax[2], M)
    fig.colorbar(img, ax=ax[2], format="%+.0f dB", pad=0.01)
    ax[2].set_title(f"(c) Log-mel spectrogram = CNN input: 64 mel bands x {M.shape[1]} frames (10 ms hop)")
    fig.suptitle("Figure 1 - From waveform to model input")
    fig.tight_layout()
    save(fig, "fig1_input_pipeline.png")


# ----------------------------------------------------------------------------- 2
def fig2_emotions(actor=12):
    fig, axes = plt.subplots(2, 4, figsize=(14, 6), sharex=True, sharey=True)
    for ax, emo in zip(axes.flat, EMOTIONS):
        y = audio.fix_length(audio.prepare(audio.load_audio(clip(actor, emo))), N_CLIP)
        specshow(ax, features.log_mel(y))
        f0, _, _ = librosa.pyin(y, fmin=65, fmax=600, sr=SR, frame_length=1024, hop_length=HOP_LENGTH)
        ax.plot(librosa.times_like(f0, sr=SR, hop_length=HOP_LENGTH), f0, color="cyan", lw=1.8)
        ax.set_title(emo, fontweight="bold")
        ax.label_outer()
    fig.suptitle(f'Figure 2 - Same sentence ("Kids are talking by the door"), same speaker (actor {actor}), '
                 'eight emotions.  Cyan line = pitch (F0)')
    fig.tight_layout()
    save(fig, "fig2_emotions_spectrograms.png")


# ----------------------------------------------------------------------------- 3
def fig3_architecture():
    fig, ax = plt.subplots(figsize=(15, 5.2))
    ax.set_xlim(0, 21.5); ax.set_ylim(-2.6, 3.4); ax.axis("off")
    shapes = [(1, 64, 301)] + [(c, 64 >> (i + 1), 301 >> (i + 1)) for i, c in enumerate(CHANNELS)]
    names = ["Input"] + [f"Block {i}" for i in range(1, 5)]
    params = ["", "9.6 k", "55.6 k", "221.7 k", "885.8 k"]
    S, x, y0 = 3.0, 0.3, -0.3
    cmap = plt.get_cmap("Blues")
    for k, ((c, f, t), name, p) in enumerate(zip(shapes, names, params)):
        w, h = max(t / 301 * S, 0.12), max(f / 64 * S, 0.12)
        layers = 1 if c == 1 else int(np.log2(c / 16))
        for L in range(layers - 1, -1, -1):
            ax.add_patch(Rectangle((x + 0.09 * L, y0 + 0.09 * L), w, h, fc=cmap(0.3 + 0.12 * k),
                                   ec="0.2", lw=0.8))
        cx = x + (w + 0.09 * (layers - 1)) / 2
        ax.text(cx, 3.05, name, ha="center", fontweight="bold")
        ax.text(cx, -0.75, f"{c} x {f} x {t}", ha="center", family="monospace")
        if p:
            ax.text(cx, -1.1, f"{p} params", ha="center", color=GREY, fontsize=8)
        x_end = x + w + 0.09 * (layers - 1)
        if k < 4:
            ax.annotate("", xy=(x_end + 1.25, 0.6), xytext=(x_end + 0.15, 0.6),
                        arrowprops=dict(arrowstyle="->", lw=1.5))
            ax.text(x_end + 0.7, 0.85, "conv\nblock", ha="center", fontsize=8)
        x = x_end + 1.4

    head = [("mean over\nfrequency", "256 x 18"), ("[mean ; max]\nover time", "512"),
            ("Dropout 0.4\nLinear 512->8", "8 logits"), ("softmax", "8 emotion\nprobabilities")]
    for i, (txt, shape) in enumerate(head):
        bx = x + i * 2.05
        ax.add_patch(FancyBboxPatch((bx, -0.1), 1.6, 1.4, boxstyle="round,pad=0.05",
                                    fc="#fbd38d" if i < 3 else "#c6f6d5", ec="0.2"))
        ax.text(bx + 0.8, 0.6, txt, ha="center", va="center", fontsize=8.5)
        ax.text(bx + 0.8, -0.75, shape, ha="center", va="top", family="monospace", fontsize=8.5)
        if i < 3:
            ax.annotate("", xy=(bx + 2.0, 0.6), xytext=(bx + 1.65, 0.6), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(x + 4.1, 3.05, "Classification head (4.1 k params)", ha="center", fontweight="bold")

    ax.add_patch(FancyBboxPatch((0.3, -2.45), 15.0, 0.75, boxstyle="round,pad=0.05", fc="#edf2f7", ec="0.6"))
    ax.text(7.8, -2.07, "conv block  =  Conv 3x3 -> BatchNorm -> ReLU -> Conv 3x3 -> BatchNorm -> ReLU "
            "-> MaxPool 2x2 -> Dropout 0.2", ha="center", va="center", family="monospace", fontsize=8)
    ax.text(21.3, -2.07, "Total 1.18 M parameters\nshape = channels x mel bands x frames",
            ha="right", va="center", fontsize=8.5, color=GREY)
    ax.set_title("Figure 3 - EmotionCNN architecture (tensor sizes drawn to scale; stacked sheets = more channels)",
                 fontsize=12)
    save(fig, "fig3_cnn_architecture.png")


# ----------------------------------------------------------------------------- 4
def fig4_receptive_field(path):
    M = features.log_mel(audio.fix_length(audio.prepare(audio.load_audio(path)), N_CLIP))
    rfs, stride = receptive_fields()
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.imshow(M, origin="lower", aspect="auto", cmap="magma", extent=[0, M.shape[1], 0, 64], vmin=-80, vmax=0)
    cx, cy = 150, 32
    colors = ["#9ae6b4", "#63b3ed", "#f6ad55", "#fc8181"]
    for i, (r, col) in enumerate(zip(rfs, colors)):
        h = min(r, 64)
        ax.add_patch(Rectangle((cx - r / 2, cy - h / 2), r, h, fill=False, ec=col, lw=2.2,
                               label=f"after block {i+1}: {r} frames = {r*10} ms"))
    for k in range(18):
        ax.plot(stride * k + stride / 2, 66, marker="v", color=BLUE, ms=5, clip_on=False)
    ax.text(301, 69, "18 output time steps after block 4 (one every 160 ms)", ha="right", color=BLUE, fontsize=8)
    ax.set(xlim=(0, 301), ylim=(0, 64), xlabel="frame (10 ms each)", ylabel="mel band")
    ax.legend(loc="lower right", fontsize=8, framealpha=0.9)
    ax.set_title("Figure 4 - Receptive field: the patch of input one unit 'sees' grows with depth "
                 "(block 4 sees ~0.76 s and all frequencies)", pad=38)
    save(fig, "fig4_receptive_field.png")


# ----------------------------------------------------------------------------- 5
def fig5_augmentation(path, mean, std):
    M = features.log_mel(audio.fix_length(audio.prepare(audio.load_audio(path)), N_PAD))
    frames = data.eval_frames()
    fig, ax = plt.subplots(1, 4, figsize=(20, 3.8), gridspec_kw={"width_ratios": [351, 301, 301, 301]})
    ax[0].imshow(M, origin="lower", aspect="auto", cmap="magma", vmin=-80, vmax=0)
    for s, ls in [(8, "--"), (44, ":")]:
        ax[0].add_patch(Rectangle((s, 0.5), frames, 63, fill=False, ec="cyan", lw=2, ls=ls))
    ax[0].set_title("(a) Training clip padded to 3.5 s;\ntwo possible random 3 s crops (cyan)")

    start = 30
    x = (M[:, start:start + frames] - mean) / std
    kw = dict(origin="lower", aspect="auto", cmap="viridis", vmin=-2.5, vmax=2.5)
    ax[1].imshow(x, **kw); ax[1].set_title("(b) One random 3 s crop, globally normalised\n"
                                           "(at test time: the centre crop, no augmentation)")

    np.random.seed(5)
    noisy_db = cnn_mod.add_noise_floor(M[:, start:start + frames], level_range=(-35, -35), tilt_range=(-8, -8))
    xn = (noisy_db - mean) / std
    ax[2].imshow(xn, **kw)
    ax[2].set_title("(c) + simulated background noise (here -35 dB)\n"
                    "L' = 10 log10(10^(L/10) + 10^(N/10))")

    np.random.seed(7)
    xa = cnn_mod.spec_augment(xn)
    ax[3].imshow(xa, **kw)
    const_rows = np.where(np.ptp(xa, axis=1) < 1e-6)[0]
    const_cols = np.where(np.ptp(xa, axis=0) < 1e-6)[0]
    for idx, horiz in [(const_rows, True), (const_cols, False)]:
        if len(idx):
            groups = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
            for g in groups:
                if horiz:
                    ax[3].add_patch(Rectangle((0, g[0] - .5), frames, len(g), fill=False, ec="red", lw=1.8))
                else:
                    ax[3].add_patch(Rectangle((g[0] - .5, 0), len(g), 64, fill=False, ec="red", lw=1.8))
    ax[3].set_title("(d) + SpecAugment: frequency & time masks (red)\nand random gain")
    for a in ax:
        a.set_xlabel("frame"); a.set_ylabel("mel band")
    fig.suptitle("Figure 5 - Data augmentation: every epoch the network sees a different version of each clip",
                 y=1.04)
    fig.tight_layout()
    save(fig, "fig5_augmentation.png")


# ----------------------------------------------------------------------------- 6
def fig6_training(epochs=80, steps=33):
    opt = torch.optim.AdamW(torch.nn.Linear(1, 1).parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=epochs, steps_per_epoch=steps)
    lrs = []
    for _ in range(epochs * steps):
        lrs.append(opt.param_groups[0]["lr"]); opt.step(); sched.step()
    hist_path = REPORTS_DIR / "cnn_history.csv"
    has_hist = hist_path.exists()
    fig, ax = plt.subplots(2 if has_hist else 1, 1, figsize=(9, 6.5 if has_hist else 3.2), sharex=True,
                           squeeze=False)
    ax = ax[:, 0]
    ax[0].plot(np.arange(len(lrs)) / steps, lrs, color=BLUE)
    ax[0].axvspan(0, 0.3 * epochs, color=ORANGE, alpha=0.12, label="warm-up (30 %)")
    ax[0].set(ylabel="learning rate", title="(a) OneCycle schedule: warm-up, then cosine annealing")
    ax[0].legend()
    if has_hist:
        h = pd.read_csv(hist_path)
        best = h.loc[h.val_uar.idxmax()]
        ax[1].plot(h.epoch, h.train_loss, color=BLUE, label="training loss")
        ax[1].set_ylabel("training loss", color=BLUE)
        a2 = ax[1].twinx()
        a2.plot(h.epoch, h.val_uar, color=ORANGE, label="validation UAR (unseen speakers)")
        a2.axhline(1 / 8, color=GREY, ls=":", lw=1); a2.text(1, 1 / 8 + 0.01, "chance", color=GREY, fontsize=8)
        a2.scatter([best.epoch], [best.val_uar], color="red", zorder=5,
                   label=f"best checkpoint: epoch {int(best.epoch)}, UAR {best.val_uar:.2f}")
        a2.set_ylabel("validation UAR", color=ORANGE); a2.set_ylim(0, 1)
        ax[1].set(xlabel="epoch", title="(b) Actual training run")
        l1, n1 = ax[1].get_legend_handles_labels(); l2, n2 = a2.get_legend_handles_labels()
        ax[1].legend(l1 + l2, n1 + n2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)
    else:
        ax[0].set_xlabel("epoch")
    fig.suptitle("Figure 6 - Optimisation")
    fig.tight_layout()
    save(fig, "fig6_training.png")


# ----------------------------------------------------------------------------- 7
def fig7_loss(train_labels):
    counts = np.bincount(train_labels, minlength=8)
    weights = counts.sum() / (8 * counts)
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
    bars = ax[0].bar(EMOTIONS, counts, color=[ORANGE if e == "neutral" else BLUE for e in EMOTIONS])
    for b, w in zip(bars, weights):
        ax[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 3, f"w={w:.2f}", ha="center", fontsize=8)
    ax[0].set(ylabel="training clips", ylim=(0, counts.max() * 1.2),
              title="(a) Class imbalance -> loss weights (neutral counts ~2x)")
    ax[0].tick_params(axis="x", rotation=30)

    true = EMOTIONS.index("sad")
    onehot = np.eye(8)[true]
    smooth = 0.9 * onehot + 0.1 / 8
    xs = np.arange(8)
    ax[1].bar(xs - 0.2, onehot, 0.4, label="one-hot target", color=GREY)
    ax[1].bar(xs + 0.2, smooth, 0.4, label="smoothed target (eps = 0.1)", color=BLUE)
    for xi, v in zip(xs, smooth):
        ax[1].text(xi + 0.2, v + 0.02, f"{v:.4f}".rstrip("0"), ha="center", fontsize=7, color=BLUE)
    ax[1].set_ylim(0, 1.12)
    ax[1].set_xticks(xs, EMOTIONS, rotation=30)
    ax[1].set(ylabel="target probability", title='(b) Label smoothing, example true class = "sad"')
    ax[1].legend()
    fig.suptitle("Figure 7 - Loss function: weighted cross-entropy with label smoothing", y=1.03)
    fig.tight_layout()
    save(fig, "fig7_loss.png")


# ----------------------------------------------------------------------------- 8 & 9
def load_model():
    ckpt = torch.load(MODELS_DIR / "cnn.pt", map_location="cpu", weights_only=False)
    model = cnn_mod.EmotionCNN(ckpt["norm"]["n_classes"]); model.load_state_dict(ckpt["state_dict"]); model.eval()
    return model, ckpt["norm"]


def run_with_hooks(model, x):
    acts = {}
    hooks = [blk.register_forward_hook(lambda m, i, o, k=k: acts.__setitem__(k, o[0].detach().numpy()))
             for k, blk in enumerate(model.features)]
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(x[None, None].astype(np.float32))), 1)[0].numpy()
    for h in hooks:
        h.remove()
    return acts, probs


def fig8_feature_maps(path, emotion, model, norm):
    M = features.log_mel(audio.fix_length(audio.prepare(audio.load_audio(path)), N_CLIP))
    x = (M - norm["mean"]) / norm["std"]
    acts, probs = run_with_hooks(model, x)
    fig = plt.figure(figsize=(14, 11))
    gs = fig.add_gridspec(5, 4, height_ratios=[1.3, 1, 1, 1, 1], hspace=0.55, wspace=0.15)
    a0 = fig.add_subplot(gs[0, :])
    a0.imshow(x, origin="lower", aspect="auto", cmap="viridis")
    a0.set_title(f"Input: normalised log-mel spectrogram (true emotion: {emotion}; "
                 f"CNN predicts {EMOTIONS[int(probs.argmax())]} with p = {probs.max():.2f})")
    for b in range(4):
        A = acts[b]                                  # (C, F, T)
        top = np.argsort(A.mean(axis=(1, 2)))[::-1][:4]
        for j, c in enumerate(top):
            a = fig.add_subplot(gs[b + 1, j])
            a.imshow(A[c], origin="lower", aspect="auto", cmap="inferno")
            a.set_xticks([]); a.set_yticks([])
            a.set_title(f"block {b+1}, channel {c}  ({A.shape[1]}x{A.shape[2]})", fontsize=8)
    fig.suptitle("Figure 8 - Feature maps: the 4 most active channels after each block. Early blocks keep "
                 "fine time-frequency detail;\ndeep blocks are coarse, abstract detectors.", y=0.98)
    save(fig, "fig8_feature_maps.png")


def fig9_pooling_head(path, emotion, model, norm):
    M = features.log_mel(audio.fix_length(audio.prepare(audio.load_audio(path)), N_CLIP))
    acts, probs = run_with_hooks(model, (M - norm["mean"]) / norm["std"])
    H = acts[3].mean(axis=1)                         # (256, 18) after mean over frequency
    order = np.argsort(H.mean(1))[::-1]
    H = H[order]
    fig, ax = plt.subplots(1, 4, figsize=(14, 5), gridspec_kw={"width_ratios": [9, 0.7, 0.7, 4]})
    im = ax[0].imshow(H, aspect="auto", cmap="inferno", extent=[0, 3, 256, 0])
    ax[0].set(xlabel="time (s)", ylabel="channel (sorted by mean)",
              title="(a) Block-4 output averaged over frequency\n256 channels x 18 time steps")
    for k, (vec, name) in enumerate([(H.mean(1), "mean\nover time"), (H.max(1), "max\nover time")]):
        ax[k + 1].imshow(vec[:, None], aspect="auto", cmap="inferno", vmin=H.min(), vmax=H.max())
        ax[k + 1].set_xticks([]); ax[k + 1].set_yticks([]); ax[k + 1].set_title(f"(b) {name}", fontsize=9)
    cols = ["#e53e3e" if e == emotion else BLUE for e in EMOTIONS]
    ax[3].barh(EMOTIONS[::-1], probs[::-1], color=cols[::-1])
    ax[3].set(xlim=(0, 1), xlabel="probability", title="(c) [mean ; max] = 512 numbers\n-> Linear -> softmax")
    for i, p in enumerate(probs[::-1]):
        ax[3].text(p + 0.01, i, f"{p:.2f}", va="center", fontsize=8)
    fig.colorbar(im, ax=ax[0], fraction=0.03)
    fig.suptitle(f"Figure 9 - Classification head on a test-speaker clip (true emotion in red: {emotion})", y=1.02)
    fig.tight_layout()
    save(fig, "fig9_pooling_head.png")


def fig10_walkthrough(model, norm, actor=22, emotions=("angry", "sad")):
    """End-to-end: two clips of one unseen speaker through every stage of the trained CNN."""
    from matplotlib.patches import ConnectionPatch
    runs = []
    for emo in emotions:
        y = audio.fix_length(audio.prepare(audio.load_audio(clip(actor, emo))), N_CLIP)
        x = (features.log_mel(y) - norm["mean"]) / norm["std"]
        acts, probs = run_with_hooks(model, x)
        runs.append((emo, y, x, acts, probs))
    # same channel per block for both rows, so the rows are directly comparable
    chans = [int(np.argmax(sum(r[3][b].mean(axis=(1, 2)) for r in runs))) for b in range(4)]

    fig, axes = plt.subplots(len(runs), 7, figsize=(21, 3.4 * len(runs)),
                             gridspec_kw={"width_ratios": [2.2, 2.2, 1.9, 1.5, 1.2, 1.0, 1.7]})
    titles = ["(1) waveform 3 s", "(2) log-mel input\n1 x 64 x 301"] + \
             [f"({b+3}) block {b+1}, channel {chans[b]}\n{CHANNELS[b]} x {64 >> (b+1)} x {301 >> (b+1)}"
              for b in range(4)] + ["(7) head -> softmax\n8 probabilities"]
    for i, (emo, y, x, acts, probs) in enumerate(runs):
        ax = axes[i]
        ax[0].plot(np.arange(len(y)) / SR, y, lw=0.3, color=BLUE); ax[0].set_ylim(-1.05, 1.05)
        ax[0].set_ylabel(f"true: {emo}", fontsize=12, fontweight="bold")
        ax[1].imshow(x, origin="lower", aspect="auto", cmap="viridis", vmin=-2.5, vmax=2.5)
        for b in range(4):
            A = acts[b][chans[b]]
            vmax = max(r[3][b][chans[b]].max() for r in runs)        # shared colour scale across rows
            ax[b + 2].imshow(A, origin="lower", aspect="auto", cmap="inferno", vmin=0, vmax=vmax)
        cols = ["#e53e3e" if e == emo else BLUE for e in EMOTIONS]
        ax[6].barh(EMOTIONS[::-1], probs[::-1], color=cols[::-1]); ax[6].set_xlim(0, 1)
        ax[6].tick_params(axis="y", labelsize=8)
        for a in ax[:6]:
            a.set_xticks([]); a.set_yticks([])
        for k in range(6):
            fig.add_artist(ConnectionPatch((1.0, 0.5), (0.0, 0.5), "axes fraction", "axes fraction",
                                           axesA=ax[k], axesB=ax[k + 1], arrowstyle="-|>", lw=1.5,
                                           color="0.3", mutation_scale=14))
        if i == 0:
            for a, t in zip(ax, titles):
                a.set_title(t, fontsize=9)
        pred = EMOTIONS[int(probs.argmax())]
        ax[6].set_xlabel(f"predicted: {pred} ({probs.max():.2f})", color="green" if pred == emo else "red")
    fig.suptitle(f"Figure 10 - The CNN at work on two clips from an unseen test speaker (actor {actor}). "
                 "Same sentence; only the emotion differs.\nMaps get smaller and more abstract left to right; "
                 "the same detector channel responds differently to the two emotions.", y=1.03)
    fig.tight_layout(w_pad=2.5)
    save(fig, "fig10_end_to_end.png")


def fig11_noise_robustness():
    """UAR vs. SNR before (v1) and after (v2) noise augmentation."""
    import json
    v1p, v2p = REPORTS_DIR / "noise_robustness_v1.json", REPORTS_DIR / "metrics.json"
    if not (v1p.exists() and v2p.exists()):
        print("  (figure 11 skipped: robustness results missing)"); return
    v1 = json.loads(v1p.read_text())
    v2 = {k: m["noise_uar"] for k, m in json.loads(v2p.read_text()).items() if "noise_uar" in m}
    if "cnn" not in v1 or "cnn" not in v2:
        print("  (figure 11 skipped: CNN robustness missing)"); return
    levels = list(v2["cnn"])
    xs = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(xs, [v1["cnn"][l] for l in levels], "o--", color=GREY, label="CNN v1 (no noise augmentation)")
    ax.plot(xs, [v2["cnn"][l] for l in levels], "o-", color=BLUE, lw=2.2, label="CNN v2 (noise augmentation)")
    if "classical" in v2:
        ax.plot(xs, [v2["classical"][l] for l in levels], "s:", color=ORANGE, label="SVM (handcrafted features)")
    for x, l in zip(xs, levels):
        a, b = v2["cnn"][l], v1["cnn"][l]          # higher value labelled above, lower below
        ax.annotate(f"{a:.2f}", (x, a), textcoords="offset points", xytext=(0, 8 if a >= b else -14),
                    ha="center", color=BLUE, fontsize=8)
        ax.annotate(f"{b:.2f}", (x, b), textcoords="offset points", xytext=(0, 8 if b > a else -14),
                    ha="center", color=GREY, fontsize=8)
    ax.axhline(1 / 8, color=GREY, ls=":", lw=1); ax.text(xs[-1], 1 / 8 + 0.015, "chance", ha="right", color=GREY, fontsize=8)
    ax.set_xticks(xs, ["clean"] + [f"SNR {l}" for l in levels[1:]])
    ax.set(ylim=(0, 1.0), ylabel="UAR on 4 unseen speakers", xlabel="added white noise (lower SNR = noisier)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Figure 11 - Robustness to background noise: UAR vs. signal-to-noise ratio")
    save(fig, "fig11_noise_robustness.png")


KFOLD_NAMES = {"wavlm": "WavLM + head\n(pretrained)", "wav2vec2": "wav2vec 2.0 + head\n(pretrained)",
               "cnn": "CNN v2\n(from scratch)", "svm": "SVM\n(handcrafted)"}


def fig12_kfold():
    """Speaker-independent 6-fold CV: mean +- std UAR per model, every fold shown."""
    import json
    f = REPORTS_DIR / "kfold" / "results.json"
    if not f.exists():
        print("  (figure 12 skipped: run `python -m ser kfold`)"); return
    res = json.loads(f.read_text())
    names = sorted(res, key=lambda n: -np.mean([x["uar"] for x in res[n]["folds"]]))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    for i, n in enumerate(names):
        u = np.array([x["uar"] for x in res[n]["folds"]])
        col = BLUE if n.startswith("wav") else (ORANGE if n == "cnn" else GREY)
        ax.bar(i, u.mean(), color=col, alpha=0.85, width=0.62)
        ax.errorbar(i, u.mean(), yerr=u.std(ddof=1), color="0.15", capsize=6, lw=1.4)
        ax.scatter(i + np.linspace(-0.18, 0.18, len(u)), u, color="0.15", s=14, zorder=5)
        top = max(u.max(), u.mean() + u.std(ddof=1))
        ax.text(i, top + 0.03, f"{u.mean():.3f}\n\u00b1 {u.std(ddof=1):.3f}", ha="center", va="bottom", fontsize=8.5)
    ax.axhline(1 / 8, color=GREY, ls=":", lw=1); ax.text(-0.45, 1 / 8 + 0.012, "chance (1/8)", ha="left", color=GREY, fontsize=8,
                                                  bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_xticks(range(len(names)), [KFOLD_NAMES.get(n, n) for n in names], fontsize=8.5)
    ax.set(ylim=(0, 1), ylabel="UAR (each dot = one fold of 4 unseen speakers)")
    ax.set_title("Figure 12 - RAVDESS speaker-independent 6-fold cross-validation (all 24 speakers tested once)")
    save(fig, "fig12_kfold.png")


CORPUS_NAMES = {"ravdess": "RAVDESS\n(EN, acted)", "cremad": "CREMA-D\n(EN, acted)", "tess": "TESS\n(EN, acted)",
                "emodb": "EmoDB\n(DE, acted)", "emozionalmente": "Emozionalmente\n(IT, crowd)",
                "meld": "MELD\n(EN, TV dialogue)", "iemocap": "IEMOCAP", "msppodcast": "MSP-Podcast", "savee": "SAVEE"}


def _mc(name):
    import json
    f = REPORTS_DIR / "multicorpus" / f"{name}_results.json"
    return json.loads(f.read_text()) if f.exists() else None


def _wavlm_default():
    """Results of the WavLM head the app uses: the noise-augmented one if it was selected, else the clean one.
    Returns a dict with per_corpus_test, loco, layer_weights and a label, or None."""
    r, a = _mc("wavlm"), _mc("wavlm_noiseaug")
    if a and a.get("decision", {}).get("default_model") == "noise_aug_head" and "loco" in a["noise_aug_head"]:
        h = a["noise_aug_head"]
        return {"per_corpus_test": h["per_corpus_test"], "loco": h["loco"], "layer_weights": h["layer_weights"],
                "label": "WavLM (noise-augmented head)"}
    if r:
        return {"per_corpus_test": r["all_corpora"]["per_corpus_test"], "loco": r["loco"],
                "layer_weights": r["all_corpora"]["layer_weights"], "label": "WavLM"}
    return None


def fig13_multicorpus():
    """Per-corpus test UAR: corpus seen in training vs. never seen (leave-one-corpus-out)."""
    r, c = _wavlm_default(), _mc("cnn")
    if r is None:
        print("  (figure 13 skipped: run `python -m ser multicorpus wavlm`)"); return
    corp = list(r["per_corpus_test"])
    xs = np.arange(len(corp)); w = 0.27
    fig, ax = plt.subplots(figsize=(11, 4.8))
    bars = [(f"{r['label']}, corpus seen in training", [r["per_corpus_test"][k]["uar"] for k in corp], BLUE),
            (f"{r['label']}, corpus never seen (leave-one-corpus-out)", [r["loco"][k]["uar"] for k in corp], "#90cdf4")]
    if c:
        bars.insert(1, ("CNN from scratch, corpus seen", [c["per_corpus_test"].get(k, {}).get("uar", np.nan) for k in corp], ORANGE))
    for j, (lab, vals, col) in enumerate(bars):
        off = (j - (len(bars) - 1) / 2) * w
        ax.bar(xs + off, vals, w * 0.92, color=col, label=lab)
        for x, v in zip(xs + off, vals):
            if np.isfinite(v):
                ax.text(x, v + 0.012, f"{v:.2f}", ha="center", fontsize=7.5)
    if "emozionalmente" in corp:
        i = corp.index("emozionalmente")
        ax.plot([i - 0.45, i + 0.45], [0.66, 0.66], color="red", ls="--", lw=1.3)
        ax.text(i, 0.68, "humans 0.66", color="red", ha="center", fontsize=8)
    ax.set_xticks(xs, [CORPUS_NAMES.get(k, k) for k in corp], fontsize=8.5)
    ax.set(ylim=(0, 1.08), ylabel="test UAR (unseen speakers)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    ax.set_title("Figure 13 - Combined dataset: per-corpus test UAR, and generalisation to a corpus never seen in training")
    save(fig, "fig13_multicorpus.png")


def fig14_layer_weights():
    """Which WavLM layers the trained head relies on."""
    r = _wavlm_default()
    if r is None:
        return
    wts = np.array(r["layer_weights"])
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    ax.bar(range(len(wts)), wts, color=BLUE)
    ax.axhline(1 / len(wts), color=GREY, ls=":", lw=1)
    ax.text(len(wts) - 0.5, 1 / len(wts) + 0.003, "uniform", ha="right", color=GREY, fontsize=8)
    ax.set_xticks(range(len(wts)), ["CNN\nout"] + [str(i) for i in range(1, len(wts))])
    ax.set(xlabel="WavLM layer (0 = convolutional front-end, 12 = top transformer layer)", ylabel="learned weight")
    ax.set_title("Figure 14 - Where is emotion in WavLM? Learned layer weights of the classifier head")
    save(fig, "fig14_layer_weights.png")


def fig15_noise_combined():
    """Noise robustness of the combined-data models on English (RAVDESS) and Italian test speakers."""
    r, a, c = _mc("wavlm"), _mc("wavlm_noiseaug"), _mc("cnn")
    if r is None:
        return
    if a:   # clean vs noise-augmented head, evaluated on the same cached noisy test sets
        curves = [("WavLM, head trained on clean audio", a["clean_head"]["noise_uar"], "#90cdf4", "o--"),
                  ("WavLM, noise-augmented head", a["noise_aug_head"]["noise_uar"], BLUE, "o-")]
    else:
        curves = [("WavLM + head", r["noise_uar"], BLUE, "o-")]
    if c:
        curves.append(("CNN from scratch (noise-augmented)", c.get("noise_uar", {}), ORANGE, "s--"))
    sets = list(r["noise_uar"])
    fig, axes = plt.subplots(1, len(sets), figsize=(6 * len(sets), 4.2), squeeze=False, sharey=True)
    for ax, name in zip(axes[0], sets):
        lv = list(r["noise_uar"][name])
        xs = np.arange(len(lv))
        for lab, nu, col, sty in curves:
            if name not in nu:
                continue
            vals = [nu[name][l] for l in lv]
            ax.plot(xs, vals, sty, color=col, lw=2.2 if col == BLUE else 1.6, label=lab)
            # dark blue above, CNN below, clean-trained head to the left: labels never collide
            off, ha = {BLUE: ((0, 8), "center"), ORANGE: ((0, -14), "center")}.get(col, ((-9, -3), "right"))
            for x, v in zip(xs, vals):
                ax.annotate(f"{v:.2f}", (x, v), textcoords="offset points", xytext=off, ha=ha,
                            color=col if col != "#90cdf4" else "#3182ce", fontsize=7.5)
        ax.axhline(1 / 7, color=GREY, ls=":", lw=1)
        ax.text(len(lv) - 1, 1 / 7 + 0.015, "chance (1/7)", ha="right", color=GREY, fontsize=7.5)
        ax.set_xticks(xs, ["clean"] + [f"SNR {l}" for l in lv[1:]])
        ax.set_xlim(-0.45, len(lv) - 0.7)
        ax.set(title={"ravdess_test": "RAVDESS test speakers (English)",
                      "emozionalmente_test": "Emozionalmente test speakers (Italian)"}.get(name, name), ylim=(0, 1))
        ax.legend(fontsize=7.5, loc="lower left")
    axes[0][0].set_ylabel("UAR (7 emotions)")
    fig.suptitle("Figure 15 - Robustness to white background noise, models trained on the combined dataset", y=1.02)
    fig.tight_layout()
    save(fig, "fig15_noise_combined.png")


if __name__ == "__main__":
    example = clip(12, "angry")
    fig0_convolution()
    fig1_input(example)
    fig2_emotions(actor=12)
    fig3_architecture()
    fig4_receptive_field(example)

    tr = (df.split == "train").to_numpy()
    _, mel = data.load_features(df)
    mean, std = float(mel[tr].mean()), float(mel[tr].std())
    fig5_augmentation(example, mean, std)
    fig6_training()
    fig7_loss(df.label.to_numpy()[tr])

    if (MODELS_DIR / "cnn.pt").exists():
        model, norm = load_model()
        test_clip, test_emo = clip(22, "sad"), "sad"           # unseen test speaker
        fig8_feature_maps(test_clip, test_emo, model, norm)
        fig9_pooling_head(test_clip, test_emo, model, norm)
        fig10_walkthrough(model, norm)
        fig11_noise_robustness()
    else:
        print("  (figures 8-11 skipped: train the CNN first)")
    fig12_kfold()
    fig13_multicorpus()
    fig14_layer_weights()
    fig15_noise_combined()
    print(f"Figures in {FIG}")
