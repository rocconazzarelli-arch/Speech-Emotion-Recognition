"""Draw the desktop-app icon as a macOS iconset (used by both desktop apps).

Flat and quiet, two colours only: a beige tile and one dark-brown line, the same pair as the live widget
(app/live_widget.html). The line is a voice waveform drawn in a single stroke with round caps and joins. No gradients, no glow, no shadow. Rendered with numpy at 2x and downsampled.

    python scripts/make_app_icon.py out.iconset   # then: iconutil -c icns out.iconset
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1] if len(sys.argv) > 1 else "icon.iconset")
out.mkdir(parents=True, exist_ok=True)

N = 2048                      # supersampled canvas (final master is 1024)
C, R = 0.5, 440 / 1024        # 880 px body centred on a 1024 canvas (a little fuller than Apple's 824 grid)
PX = 1 / (R * N)              # one canvas pixel in tile units

BEIGE, BROWN = "#EADFC9", "#3B2F27"


def rgb(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


def aa(d):
    """Anti-aliased coverage of a signed distance (<0 inside)."""
    return np.clip(-d / (1.2 * PX) + 0.5, 0, 1)


def seg_dist(ax, ay, bx, by):
    """Distance from every pixel to the segment a-b."""
    dx, dy = bx - ax, by - ay
    t = np.clip(((U - ax) * dx + (V - ay) * dy) / (dx * dx + dy * dy), 0, 1)
    return np.hypot(U - ax - t * dx, V - ay - t * dy)


p = ((np.arange(N) + 0.5) / N).astype(np.float32)
u1 = (p - C) / R                                     # tile coords: x right, y up, the tile spans [-1, 1]
U, V = np.meshgrid(u1, -u1)

# ---- tile: macOS rounded square (corner radius 185/824) -----------------------------------------------------
RC = 185 / 412
qx, qy = np.maximum(np.abs(U) - (1 - RC), 0), np.maximum(np.abs(V) - (1 - RC), 0)
sdf = np.sqrt(qx ** 2 + qy ** 2) + np.minimum(np.maximum(np.abs(U), np.abs(V)) - (1 - RC), 0) - RC
tile = aa(sdf)

# ---- the mark: one waveform stroke, centred -----------------------------------------------------------------
WAVE = [(-0.62, -0.15), (-0.36, 0.13), (-0.12, -0.29), (0.14, 0.29), (0.40, -0.23), (0.62, -0.01)]
STROKE = 0.090                                          # half-width: thick, like a felt-tip line
d = np.full_like(U, np.inf)
for (ax, ay), (bx, by) in zip(WAVE[:-1], WAVE[1:]):
    d = np.minimum(d, seg_dist(ax, ay, bx, by))
mark = aa(d - STROKE)

img = rgb(BEIGE) * (1 - mark[..., None]) + rgb(BROWN) * mark[..., None]
edge = np.exp(-(sdf / (2.2 * PX)) ** 2) * 0.55                    # hairline edge, so the tile holds on light backgrounds
img = img * (1 - edge[..., None]) + rgb("#CDBEA2") * edge[..., None]

# ---- composite (flat: no shadow) ---------------------------------------------------------------------------
rgba = np.dstack([img * tile[..., None], tile])
big = Image.fromarray((rgba * 255 + 0.5).astype(np.uint8), "RGBA").convert("RGBa")
im = big.resize((1024, 1024), Image.LANCZOS)

for sz in (16, 32, 128, 256, 512):
    for scale, name in ((1, f"icon_{sz}x{sz}.png"), (2, f"icon_{sz}x{sz}@2x.png")):
        im.resize((sz * scale, sz * scale), Image.LANCZOS).convert("RGBA").save(out / name)
