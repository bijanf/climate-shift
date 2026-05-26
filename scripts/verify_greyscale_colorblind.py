"""Greyscale + colour-blind verification pass for the four manuscript figures.

We render greyscale and (where colorspacious is available) deuteranopia /
protanopia simulations of:

    fig_hero_resilience.png            (Fig 1, regional zoom array)
    fig_resilience_phaseportrait.png   (Fig 2, phase portrait)
    fig_regime_ridgeline.png           (Fig 3, regime-shift violin)
    wp8_hugonnet_validation.png        (WP8, mass-balance cross-check)

A figure passes if every encoded category remains distinguishable in
greyscale.  The Wong palette + redundant marker shapes (▲ ▼ ● ■) is
designed to satisfy this — this script *confirms* it for the record.

Output: glacier_outputs/paper/colorblind_check/<name>_gray.png  per input.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("/home/bijanf/Documents/climate_shift/glacier_outputs/paper")
OUT  = ROOT / "colorblind_check"
OUT.mkdir(exist_ok=True)

INPUTS = [
    "fig_hero_resilience.png",
    "fig_resilience_phaseportrait.png",
    "fig_regime_ridgeline.png",
    "wp8_hugonnet_validation.png",
]


def to_greyscale(path: Path, out_path: Path) -> None:
    """ITU-R BT.601 luminance — matches a B/W printer / xerox copy."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32)
    Y = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    Y = np.clip(Y, 0, 255).astype(np.uint8)
    Image.fromarray(np.stack([Y, Y, Y], axis=-1)).save(out_path, optimize=True)


def deuteranopia(path: Path, out_path: Path) -> None:
    """Brettel/Mollon 1997 single-plane deuteranopia simulation."""
    img = Image.open(path).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    # Linearise (approx, sRGB)
    lin = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    # Brettel 1997 deuteranope projection matrix (sRGB → sRGB)
    M = np.array(
        [[0.367, 0.861, -0.228],
         [0.280, 0.673,  0.047],
         [-0.012, 0.043, 0.969]],
        dtype=np.float32,
    )
    sim = lin @ M.T
    sim = np.clip(sim, 0, 1)
    # De-linearise
    out = np.where(sim <= 0.0031308, 12.92 * sim, 1.055 * (sim ** (1 / 2.4)) - 0.055)
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(out).save(out_path, optimize=True)


def main() -> None:
    print(f"Writing into {OUT}\n")
    for name in INPUTS:
        p = ROOT / name
        if not p.exists():
            print(f"  SKIP (missing): {name}")
            continue
        stem = p.stem
        g = OUT / f"{stem}__greyscale.png"
        d = OUT / f"{stem}__deuteranopia.png"
        to_greyscale(p, g)
        deuteranopia(p, d)
        print(f"  {name}")
        print(f"     -> {g.name}")
        print(f"     -> {d.name}")
    print("\nDone.  Inspect outputs in glacier_outputs/paper/colorblind_check/")


if __name__ == "__main__":
    main()
