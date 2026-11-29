# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Make the README's figure: a TG-FROG and an SD-FROG trace of the same pulse.

A 3 fs transform-limited pulse at 260 nm through 10 um of fused silica, collected
through a 1 mm window in each layout, on a 256-point transverse grid (enough momentum
span for the self-diffraction signal across the pulse's band). The traces are cached
next to this script, so re-plotting does not re-run them (delete the .npz to recompute).

Run from the repository root:

    uv run --no-sync python docs/scripts/readme_figure.py
"""

import sys
from dataclasses import replace
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.constants import c

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from tgfrog_window_series import make_config

from pnps.geometry import signal_centre
from pnps.scan import run_scan

HERE = Path(__file__).resolve().parent
CACHE = HERE / "readme_traces.npz"
OUT = HERE.parent / "_static" / "readme-traces.png"
TAUS = np.linspace(-10e-15, 10e-15, 41)
ZSAVE = np.array([0.0, 10e-6])

#: One-hue sequential ramp, light to dark (blue, near zero recedes to the surface).
RAMP = ["#ffffff", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95",
        "#0d366b"]  # fmt: skip


def trace(geometry: str, workdir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Run one layout and return (omega, trace[tau, omega]) at the last plane."""
    base = make_config(full=False)
    x, y = signal_centre(geometry, base.mask_diam, base.mask_spacing)
    window = replace(base.windows[2], holex=x, holey=y)  # the 1 mm window
    cfg = replace(
        base, geometry=geometry, windows=(window,), tau_fwhm=3e-15,
        thickness=10e-6, n_transverse=256,
    )  # fmt: skip
    path = run_scan(
        cfg, TAUS, f"readme_{geometry}", ZSAVE, 0.5e-6, out_dir=workdir,
        backend="auto",
    )  # fmt: skip
    with h5py.File(path, "r") as f:
        return np.asarray(f["grid/ω"]), np.asarray(f["Iω_win"])[:, -1, :]


def main() -> None:
    if not CACHE.exists():
        workdir = HERE / "_runs"
        workdir.mkdir(exist_ok=True)
        omega, tg = trace("tg", workdir)
        _, sd = trace("sd", workdir)
        np.savez(CACHE, omega=omega, tg=tg, sd=sd, taus=TAUS)
    data = np.load(CACHE)
    # Positive frequencies only, ascending: the axis also holds bins at or below zero.
    order = np.argsort(data["omega"])
    order = order[data["omega"][order] > 0]
    lam = 2 * np.pi * c / data["omega"][order] * 1e9
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    mpl.rcParams.update({"font.size": 10, "axes.edgecolor": "#5f5e5a",
                         "axes.labelcolor": "#2c2c2a", "xtick.color": "#5f5e5a",
                         "ytick.color": "#5f5e5a"})  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True, facecolor="white")
    for ax, key, title in zip(axes, ("tg", "sd"), ("TG-FROG", "SD-FROG"), strict=True):
        t = data[key][:, order]
        image = ax.pcolormesh(
            data["taus"] * 1e15,
            lam,
            (t / t.max()).T,
            cmap=cmap,
            shading="nearest",
            vmin=0,
            vmax=1,
            rasterized=True,
        )
        ax.set_title(title, color="#2c2c2a")
        ax.set_xlabel("delay (fs)")
        ax.set_ylim(215, 315)
        ax.set_facecolor("white")
    axes[0].set_ylabel("wavelength (nm)")
    bar = fig.colorbar(image, ax=axes, shrink=0.9, pad=0.02)
    bar.set_label("intensity (normalised)")
    bar.outline.set_visible(False)
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
