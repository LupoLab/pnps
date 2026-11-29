# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""How accurately each collection window integrates the signal: a reference by padding.

A collection window is a disc in momentum that spans few momentum bins at the smallest
diameters, so the quadrature that renders it carries an error of its own. This script
measures that error against a reference that samples the momentum plane ``p`` times
more finely.

The reference works on the nonlinear part of the field, ``N = E - exp(L z) E(0)``
(:func:`pnps.simulate.visit_nonlinear`), which is everything the Kerr polarisation
generated. ``N`` is driven by products of focal fields, so it is compact in real space,
and its spectrum is band-limited: embedding ``N(x, y)`` in a box ``p`` times larger
(zero-padding in real space) gives the exact samples of the same spectrum on a ``p``
times finer momentum grid. The input arms are never padded: they are removed by the
subtraction, and inside a signal window behind compact input holes ``N`` is the field
itself. On the fine grid each window is the hard disc, rendered as the exact pixel-area
fraction, and the observables are those of :func:`pnps.extraction.extract_observables`
(flux-weighted collected energy, and the on-axis spectrum paired with its magnetic
closure).

At padding 1 with the windows' own rendering the reference reproduces the run's host
reduction; the script checks that first. The real-space compactness the method rests
on is reported per plane as the share of ``|N|^2`` in the outer tenth of the box.

Output: one ``.npz`` per delay with, for each chosen plane, the run's windowed spectra
and the references at each padding, over the frequencies of the band.

Run (a minute on the test grid; minutes per delay at the production shape):

    uv run python examples/window_accuracy.py examples/runs/test_grid.toml \
        --taus 0 3e-15 --planes 5e-6 --pads 4 8 --out window_accuracy
"""

import argparse
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import scipy.fft
from scipy.constants import c

from pnps.beams import chromatic_mask, quadrature_holediam
from pnps.bridge import Bridge, bridge_tables, build_bridge
from pnps.exact_windows import ExactWindows, wrap_share
from pnps.extraction import WindowSpec
from pnps.flux import axial_admittance
from pnps.observables import Observation
from pnps.pulse import energy_prefactor
from pnps.reduce_numba import Reducer
from pnps.reference import OperatorTables
from pnps.runfile import load_run
from pnps.setup import Setup, build_setup
from pnps.simulate import visit_nonlinear

#: Supersampling of the hard disc's pixel-area rendering on the fine grid.
SUBSAMPLES = 4

#: FFT threads: the cores this process may run on (a Slurm allocation is smaller than
#: the node, which os.cpu_count reports).
WORKERS = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else -1


def reference_integrals(
    nonlinear: np.ndarray,
    setup: Setup,
    k2: np.ndarray,
    bins: np.ndarray,
    windows: tuple[WindowSpec, ...],
    pad: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate each window over ``N`` sampled ``pad`` times more finely.

    Parameters
    ----------
    nonlinear : numpy.ndarray
        The nonlinear part of the field, ``(n, n, nt)``.
    setup : Setup
        The configuration, for its grids.
    k2 : numpy.ndarray
        The material wavenumber squared of the run's operator, ``(nt,)``.
    bins : numpy.ndarray
        The frequency bins to integrate.
    windows : tuple of WindowSpec
        Resolved windows, all of one rendering, as quadrature weights.
    pad : int
        The refinement of the momentum grid.

    Returns
    -------
    tuple of numpy.ndarray
        The collected energy and the on-axis spectrum, ``(n_windows, len(bins))``,
        in the run's units.
    """
    n = setup.sgrid.n
    big = pad * n
    dx = setup.sgrid.delta_x
    kx = 2 * np.pi * scipy.fft.fftfreq(big, dx)
    order = np.argsort(kx)  # sorted axis: a window may straddle k = 0
    kx_sorted = kx[order]
    # The run's centre pixel (index n/2) moves to the fine grid's centre (big/2), so
    # the on-axis sign (-1)^(i + j) of the fine grid is the run's own convention.
    offset = big // 2 - n // 2
    sign_axis = (-1.0) ** np.arange(big)[order]
    win_energy = np.zeros((len(windows), len(bins)))
    win_axis = np.zeros((len(windows), len(bins)))
    for j, b in enumerate(bins):
        omega = setup.tgrid.omega[b : b + 1]
        if pad == 1:
            fine = nonlinear[:, :, b]
        else:
            real = np.asarray(scipy.fft.ifft2(nonlinear[:, :, b], workers=WORKERS))
            padded = np.zeros((big, big), dtype=complex)
            padded[offset : offset + n, offset : offset + n] = real
            fine = np.asarray(scipy.fft.fft2(padded, workers=WORKERS))
        fine = fine[np.ix_(order, order)]
        for iw, w in enumerate(windows):
            param = float(w.apod_param or 0.0)
            diam = quadrature_holediam(w.holediam, w.apod, param)
            # Crop to the disc's bounding box at this frequency (with an edge margin).
            scale = omega[0] / (c * w.zmask)
            reach = (diam / 2) * scale + 6 * (kx[1] - kx[0]) + 2 * param * scale
            ys = np.flatnonzero(np.abs(kx_sorted - w.holey * scale) <= reach)
            xs = np.flatnonzero(np.abs(kx_sorted - w.holex * scale) <= reach)
            ky_c, kx_c = kx_sorted[ys], kx_sorted[xs]
            weight = chromatic_mask(
                ky_c, kx_c, omega, w.holex, w.holey, diam, w.zmask, w.apod, param
            )[:, :, 0]
            field = fine[np.ix_(ys, xs)]
            kperp2 = ky_c[:, None] ** 2 + kx_c[None, :] ** 2
            y = axial_admittance(
                k2[b : b + 1][None, None, :], kperp2[:, :, None], omega
            )[:, :, 0]
            sign = sign_axis[ys][:, None] * sign_axis[xs][None, :]
            win_energy[iw, j] = float(np.sum(weight * np.real(y) * np.abs(field) ** 2))
            amp = np.sum(sign * weight * field) / big**2
            closure = np.sum(sign * weight * np.conj(y) * field) / big**2
            win_axis[iw, j] = float(np.real(amp * np.conj(closure)))
    # Zero-padding keeps the samples' magnitude, so a sum over the fine grid counts
    # each coarse sample pad^2 times; the on-axis amplitude, a mean over the grid,
    # needs no factor.
    return win_energy / pad**2, win_axis


def edge_share(nonlinear: np.ndarray, bins: np.ndarray) -> float:
    """Return the share of ``|N|^2`` in real space in the outer tenth of the box.

    Parameters
    ----------
    nonlinear : numpy.ndarray
        The nonlinear part, ``(n, n, nt)``.
    bins : numpy.ndarray
        The frequency bins to include.

    Returns
    -------
    float
        Energy in the outer tenth over the total, summed over ``bins``.
    """
    real = np.asarray(
        scipy.fft.ifft2(nonlinear[:, :, bins], axes=(0, 1), workers=WORKERS)
    )
    n = real.shape[0]
    r = np.abs(np.arange(n) - n // 2)
    outer = (r[:, None] > 0.4 * n) | (r[None, :] > 0.4 * n)
    power = np.abs(real) ** 2
    return float(power[outer].sum() / power.sum())


@dataclass(frozen=True)
class Study:
    """What one delay point's measurement needs, built once per run."""

    setup: Setup
    bridge: Bridge
    tables: OperatorTables
    reducer: Reducer
    bins: np.ndarray
    hard: tuple[WindowSpec, ...]
    pads: tuple[int, ...]
    exact: ExactWindows
    #: The positions in ``bins`` at which the padded references are computed (they
    #: cost a padded transform per bin); the others are recorded as NaN.
    ref_index: np.ndarray


def check_padding_one(study: Study, nonlinear: np.ndarray, obs: Observation) -> float:
    """Return how far the padding-1 reference is from the run's host reduction.

    Parameters
    ----------
    study : Study
        The measurement.
    nonlinear : numpy.ndarray
        The plane's nonlinear part.
    obs : Observation
        The run's reduction of it.

    Returns
    -------
    float
        The largest difference over either observable, over its peak.
    """
    s = study
    own = reference_integrals(
        nonlinear, s.setup, s.tables.k2, s.bins, s.setup.windows, 1
    )
    return max(
        float(
            np.max(np.abs(mine - theirs[:, s.bins])) / np.max(np.abs(theirs[:, s.bins]))
        )
        for mine, theirs in zip(
            own, (obs.i_omega_win, obs.i_omega_reimaged), strict=True
        )
    )


def measure_delay(study: Study, tau: float) -> dict[str, np.ndarray]:
    """Measure every chosen plane of one delay point.

    Parameters
    ----------
    study : Study
        The measurement.
    tau : float
        The delay, s.

    Returns
    -------
    dict of numpy.ndarray
        The run's spectra and the references per padding, stacked over the planes.

    Raises
    ------
    RuntimeError
        If the padding-1 reference does not reproduce the run's host reduction.
    """
    record: dict[str, list[np.ndarray]] = {}

    def visit(z: float, _field: np.ndarray, nonlinear: np.ndarray) -> None:
        obs = study.reducer.reduce(np.ascontiguousarray(nonlinear))
        # The self-check: the run's own windows at padding 1 are its host reduction,
        # to summation rounding.
        check = check_padding_one(study, nonlinear, obs)
        if check > 1e-10:
            raise RuntimeError(f"padding-1 reference differs by {check:.2e}")
        share = edge_share(nonlinear, study.bins)
        rows = {
            "z": np.array(z),
            "edge_share": np.array(share),
            "run_win": obs.i_omega_win[:, study.bins],
            "run_axis": obs.i_omega_reimaged[:, study.bins],
        }
        for pad in study.pads:
            energy, axis = reference_integrals(
                nonlinear, study.setup, study.tables.k2,
                study.bins[study.ref_index], study.hard, pad,
            )  # fmt: skip
            full = np.full((2, len(study.hard), len(study.bins)), np.nan)
            full[0][:, study.ref_index], full[1][:, study.ref_index] = energy, axis
            rows[f"ref{pad}_win"], rows[f"ref{pad}_axis"] = full
        # The exact hard-disc integrals on the run's own grid, and what they cost.
        start = time.perf_counter()
        energy, axis = study.exact.reduce(nonlinear)
        rows["exact_seconds"] = np.array(time.perf_counter() - start)
        rows["exact_win"], rows["exact_axis"] = (
            energy[:, study.bins],
            axis[:, study.bins],
        )
        rows["wrap_share"] = np.array(wrap_share(nonlinear))
        for key, value in rows.items():
            record.setdefault(key, []).append(value)
        print(
            f"tau {tau * 1e15:+.1f} fs, z {z * 1e6:.2f} um: edge share {share:.2e}, "
            f"check {check:.1e}",
            flush=True,
        )

    visit_nonlinear(study.bridge, tau, visit)
    return {key: np.array(values) for key, values in record.items()}


def report(out: Path, target: float = 3e-5) -> dict[str, Any]:
    """Print and return each window's quadrature error from a finished study.

    The truth is the exact hard disc where the study recorded it, otherwise the finest
    padded reference. Errors are over the trace's peak: the truth's largest value over
    the delays and the band, per plane and window. The frequency-only part is what one
    gain per frequency, fitted over the delays, absorbs; the rest depends on delay.

    Parameters
    ----------
    out : pathlib.Path
        The study's output directory.
    target : float
        The accuracy asked for, over the trace's peak.

    Returns
    -------
    dict
        Per observable, the tables printed: for each plane and window the maximum and
        rms error, and the same after the per-frequency gain.
    """
    data = [np.load(path) for path in sorted(out.glob("tau*.npz"))]
    keys = data[0].files
    pads = sorted(
        int(k[3:-4]) for k in keys if k.startswith("ref") and k.endswith("_win")
    )
    truth_name = "exact" if "exact_win" in keys else f"ref{pads[-1]}"
    z, diam = data[0]["z"], data[0]["diam"]
    taus = [float(x["tau"]) for x in data]
    print(
        f"{len(data)} delays {[round(t * 1e15, 2) for t in taus]} fs; "
        f"truth: {truth_name}"
    )
    if "wrap_share" in keys:
        print(
            "largest share of N beyond half the box: "
            f"{max(float(np.max(x['wrap_share'])) for x in data):.2e}"
        )
    if "exact_seconds" in keys:
        print(
            "exact quadrature: "
            f"{np.mean([x['exact_seconds'] for x in data]):.1f} s per plane"
        )
    summary: dict[str, Any] = {"truth": truth_name, "taus": taus}
    for obs in ("win", "axis"):
        truth = np.array([x[f"{truth_name}_{obs}"] for x in data])  # (tau, z, w, nu)
        peak = np.max(np.abs(truth), axis=(0, 3))
        rows = []
        for name in ["run", *[f"ref{p}" for p in pads if f"ref{p}" != truth_name]]:
            got = np.array([x[f"{name}_{obs}"] for x in data])
            err = (got - truth) / peak[None, :, :, None]
            # One gain per frequency (and plane and window), fitted over the delays. A
            # reference computed at a subset of bins is NaN at the others, and the
            # statistics below skip them.
            gain = np.sum(got * truth, axis=0) / np.maximum(
                np.sum(truth**2, axis=0), 1e-300
            )
            rest = (got - gain[None] * truth) / peak[None, :, :, None]
            for iz in range(len(z)):
                for iw in range(len(diam)):
                    e, r = err[:, iz, iw], rest[:, iz, iw]
                    rows.append({
                        "rendering": name, "z_um": float(z[iz] * 1e6),
                        "diam_mm": float(diam[iw] * 1e3),
                        "max": float(np.nanmax(np.abs(e))),
                        "rms": float(np.sqrt(np.nanmean(e**2))),
                        "max_after_gain": float(np.nanmax(np.abs(r))),
                        "rms_after_gain": float(np.sqrt(np.nanmean(r**2))),
                    })  # fmt: skip
        print(
            f"\n{obs}: error over the trace peak "
            "(max / rms; after a per-frequency gain)"
        )
        for row in rows:
            flag = "" if row["max"] < target else "  above target"
            print(
                f"  {row['rendering']:6s} z {row['z_um']:5.1f} um  "
                f"D {row['diam_mm']:4.2f} mm  "
                f"{row['max']:.1e} / {row['rms']:.1e};  {row['max_after_gain']:.1e} / "
                f"{row['rms_after_gain']:.1e}{flag}"
            )
        summary[obs] = rows
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("run", type=Path, nargs="?", help="a pnps run file (TOML)")
    parser.add_argument("--taus", type=float, nargs="+")
    parser.add_argument("--planes", type=float, nargs="+", help="m")
    parser.add_argument("--report", type=Path, help="summarise a finished study")
    parser.add_argument("--pads", type=int, nargs="*", default=[4, 8])
    parser.add_argument(
        "--ref-bins", type=int, default=None,
        help="compute the padded references at this many evenly spaced bins only",
    )  # fmt: skip
    parser.add_argument("--h", type=float, default=None, help="step, m (run file's)")
    parser.add_argument("--band", type=float, nargs=2, default=[190e-9, 400e-9])
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--out", type=Path, default=Path("window_accuracy"))
    args = parser.parse_args()
    if args.report is not None:
        summary = report(args.report)
        (args.report / "report.json").write_text(json.dumps(summary, indent=1))
        return
    if args.run is None or not args.taus or not args.planes:
        parser.error("a run file, --taus and --planes are needed to measure")

    run = load_run(args.run)
    setup = build_setup(run.config)
    h = args.h if args.h is not None else run.scan.h_target
    zsave = np.array(sorted(set(args.planes)))
    omega = setup.tgrid.omega
    lam = 2 * np.pi * c / np.where(omega > 0, omega, np.inf)
    bins = np.flatnonzero((lam > args.band[0]) & (lam < args.band[1]))
    hard = tuple(
        replace(w, apod="area", apod_param=float(SUBSAMPLES), weighting="quadrature")
        for w in setup.windows
    )
    args.out.mkdir(parents=True, exist_ok=True)
    prefactor = energy_prefactor(setup.tgrid, setup.sgrid)
    with build_bridge(setup, zsave, h, backend=args.backend, reduction="host") as b:
        tables = bridge_tables(b)
        reducer = Reducer(
            tables, setup.sgrid.kx, setup.windows, prefactor, False, setup.signal_region
        )
        start = time.perf_counter()
        exact = ExactWindows(setup.sgrid, omega, tables.k2, setup.windows, bins)
        build = time.perf_counter() - start
        print(f"exact masks built in {build:.1f} s", flush=True)
        ref_index = (
            np.arange(len(bins))
            if args.ref_bins is None
            else np.unique(np.linspace(0, len(bins) - 1, args.ref_bins).astype(int))
        )
        study = Study(
            setup, b, tables, reducer, bins, hard, tuple(args.pads), exact, ref_index
        )
        for tau in args.taus:
            start = time.perf_counter()
            arrays: dict[str, Any] = measure_delay(study, tau)
            arrays.update(
                omega=omega[bins],
                tau=tau,
                h=h,
                diam=np.array([w.holediam for w in setup.windows]),
                exact_build_seconds=build,
            )
            path = args.out / f"tau{tau * 1e15:+.2f}fs.npz"
            np.savez(path, **arrays)
            print(f"wrote {path} in {time.perf_counter() - start:.0f} s", flush=True)
    meta = {"run": str(args.run), "h": h, "pads": args.pads, "band": args.band}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
