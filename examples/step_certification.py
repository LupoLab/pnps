# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Certify the propagation step on the signal: Richardson orders per window and plane.

The step calibration of :mod:`pnps.calibrate` compares runs at h and h/2 through the
collection windows. A window whose edge is not compact also collects light from the
input arms, whose own error then enters the comparison. This script separates the two:
at every save plane it reduces, through each window rendering,

- the whole field ``E``,
- its linear part ``exp(L z) E(0)``, which the interaction picture propagates without
  truncation error (so it must not change with h at all),
- and its nonlinear part ``N``, everything the Kerr polarisation generated
  (:func:`pnps.simulate.visit_nonlinear`),

and reports, for each, the largest change of every windowed spectrum between successive
steps, over the trace's peak, with the observed order of the march. The renderings are
the run's own windows and tanh amplitude filters of the same diameters.

Output: an ``.npz`` per delay with every reduced spectrum, and a printed summary.

Run (seconds on the test grid; about an hour per delay at the production shape on one
16-core NUMA domain):

    uv run python examples/step_certification.py examples/runs/test_grid.toml \
        --taus 0 --steps 0.3125e-6 0.15625e-6 0.078125e-6 --out step_certification
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from pnps.bridge import bridge_tables, build_bridge
from pnps.extraction import WindowSpec
from pnps.pulse import energy_prefactor
from pnps.reduce_numba import Reducer
from pnps.runfile import load_run
from pnps.setup import Setup, build_setup
from pnps.simulate import visit_nonlinear

PARTS = ("full", "linear", "nonlinear")
OBSERVABLES = ("i_omega_win", "i_omega_reimaged")


def summarise(
    spectra: dict[str, np.ndarray], steps: list[float], z: np.ndarray
) -> None:
    """Print the worst change per part, rendering and observable, with its order.

    Parameters
    ----------
    spectra : dict of numpy.ndarray
        ``"<rendering>/<part>/<observable>"`` to ``(n_h, n_z, n_windows, nt)``.
    steps : list of float
        The step of each run, m, decreasing.
    z : numpy.ndarray
        The save positions, m.
    """
    for key in sorted(spectra):
        rendering, part, obs = key.split("/")
        full = spectra[f"{rendering}/full/{obs}"]
        # The trace's peak: the finest run's whole field, per plane and window.
        peak = np.max(np.abs(full[-1]), axis=-1)
        peak = np.where(peak > 0, peak, np.inf)
        diffs = np.max(np.abs(np.diff(spectra[key], axis=0)), axis=-1) / peak
        worst = (
            np.max(diffs[:, 1:], axis=(1, 2))
            if len(z) > 1
            else np.max(diffs, axis=(1, 2))
        )
        ratios = np.log2(worst[:-1] / np.where(worst[1:] > 0, worst[1:], np.nan))
        orders = ratios / np.log2(np.array(steps[:-2]) / np.array(steps[1:-1]))
        print(
            f"{rendering:6s} {part:9s} {obs:16s} D: "
            + " ".join(f"{d:.2e}" for d in worst)
            + "   orders: "
            + " ".join(f"{o:.2f}" for o in orders)
        )


def report(out: Path, target: float = 3e-5) -> dict[str, Any]:
    """Print and return the step table of a finished study.

    For the run's windows, each part, each plane and window: the largest change of each
    windowed spectrum between successive steps over the trace's peak (the finest run's
    whole field, its largest value over the delays and the band), the observed orders,
    and the largest step whose change stays below ``target`` everywhere.

    Parameters
    ----------
    out : pathlib.Path
        The study's output directory.
    target : float
        The accuracy asked for, over the trace's peak.

    Returns
    -------
    dict
        The tables printed.
    """
    data = [np.load(path) for path in sorted(out.glob("tau*.npz"))]
    steps = [float(h) for h in data[0]["steps"]]
    z = data[0]["z"]
    taus = [float(x["tau"]) for x in data]
    print(
        f"{len(data)} delays {[round(t * 1e15, 2) for t in taus]} fs; steps {steps} m"
    )
    alias = max(float(np.max(x["alias_fraction"])) for x in data)
    print(f"largest alias_fraction: {alias:.2e}")
    seconds = np.mean([x["seconds"] for x in data], axis=0)
    print(
        "seconds per delay point and step: " + ", ".join(f"{s_:.0f}" for s_ in seconds)
    )
    summary: dict[str, Any] = {"steps": steps, "taus": taus, "alias_fraction": alias}
    for obs in OBSERVABLES:
        full = np.array([x[f"run__full__{obs}"] for x in data])  # (tau, h, z, w, nu)
        peak = np.max(np.abs(full[:, -1]), axis=(0, 3))  # (z, w)
        peak = np.where(peak > 0, peak, np.inf)
        for part in PARTS:
            spectra = np.array([x[f"run__{part}__{obs}"] for x in data])
            change = (
                np.max(np.abs(np.diff(spectra, axis=1)), axis=(0, 4)) / peak
            )  # (h-1, z, w)
            worst = np.max(change, axis=(1, 2))
            with np.errstate(divide="ignore", invalid="ignore"):
                orders = np.log2(worst[:-1] / worst[1:]) / np.log2(
                    np.array(steps[:-2]) / np.array(steps[1:-1])
                )
            ok = [h for h, d in zip(steps[:-1], worst, strict=True) if d < target]
            print(
                f"{obs:16s} {part:9s} worst change: "
                + " ".join(f"{d:.1e}" for d in worst)
                + "  orders: "
                + " ".join(f"{o:.2f}" for o in orders)
                + f"  largest step under {target:.0e}: "
                + f"{max(ok) * 1e6 if ok else None} um"
            )
            summary[f"{obs}/{part}"] = {
                "worst": worst.tolist(), "orders": orders.tolist(),
                "per_plane_window": change.tolist(),
            }  # fmt: skip
        # Per window and plane, the whole field: where the step is limited.
        change = np.max(np.abs(np.diff(full, axis=1)), axis=(0, 4)) / peak
        print(f"  {obs} whole field, per window (max over planes) for each step pair:")
        for iw in range(change.shape[2]):
            print(
                f"    window {iw}: "
                + " ".join(f"{d:.1e}" for d in np.max(change[:, :, iw], axis=1))
            )
        print(f"  {obs} whole field, per plane (max over windows) for each step pair:")
        for iz in range(len(z)):
            print(
                f"    z {z[iz] * 1e6:5.1f} um: "
                + " ".join(f"{d:.1e}" for d in np.max(change[:, iz, :], axis=1))
            )
    return summary


def reduce_run(
    setup: Setup,
    renderings: dict[str, tuple[WindowSpec, ...]],
    tau: float,
    h: float,
    out: dict[str, np.ndarray],
) -> None:
    """Run one delay at one step and reduce every part through every rendering.

    Parameters
    ----------
    setup : Setup
        The configuration.
    renderings : dict of tuple of WindowSpec
        Resolved windows per rendering name.
    tau : float
        The delay, s.
    h : float
        The step, m.
    out : dict of numpy.ndarray
        Filled in place: ``"<rendering>/<part>/<observable>"`` to ``(n_z, n_windows,
        nt)``, and ``"alias_fraction"`` to ``(n_z,)``.
    """
    zsave = out["z"]
    prefactor = energy_prefactor(setup.tgrid, setup.sgrid)
    with build_bridge(setup, zsave, h, backend=BACKEND, reduction="host") as bridge:
        tables = bridge_tables(bridge)
        reducers = {
            name: Reducer(
                tables, setup.sgrid.kx, windows, prefactor, False, setup.signal_region
            )
            for name, windows in renderings.items()
        }
        planes = iter(range(len(zsave)))

        def visit(_z: float, field: np.ndarray, nonlinear: np.ndarray) -> None:
            iz = next(planes)
            parts = {
                "full": np.ascontiguousarray(field),
                "linear": field - nonlinear,
                "nonlinear": nonlinear,
            }
            for name, reducer in reducers.items():
                for part, values in parts.items():
                    if not np.any(values):  # N at the entrance: all zero
                        continue
                    obs = reducer.reduce(values)
                    for o in OBSERVABLES:
                        out[f"{name}/{part}/{o}"][iz] = getattr(obs, o)
                    if name == "run" and part == "full":
                        out["alias_fraction"][iz] = obs.alias_fraction

        visit_nonlinear(bridge, tau, visit)


#: The solprop backend, set from the command line.
BACKEND = "auto"


def main() -> None:
    global BACKEND  # noqa: PLW0603 - a script's one setting, read by reduce_run
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("run", type=Path, nargs="?", help="a pnps run file (TOML)")
    parser.add_argument("--taus", type=float, nargs="+")
    parser.add_argument("--steps", type=float, nargs="+", help="m")
    parser.add_argument("--report", type=Path, help="summarise a finished study")
    parser.add_argument("--zsave", type=float, nargs="+", default=None)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--out", type=Path, default=Path("step_certification"))
    args = parser.parse_args()
    if args.report is not None:
        summary = report(args.report)
        (args.report / "report.json").write_text(json.dumps(summary, indent=1))
        return
    if args.run is None or not args.taus or not args.steps:
        parser.error("a run file, --taus and --steps are needed to measure")
    BACKEND = args.backend

    run = load_run(args.run)
    setup = build_setup(run.config)
    zsave = np.array(args.zsave) if args.zsave else np.asarray(run.scan.zsave)
    steps = sorted(args.steps, reverse=True)
    tanh = tuple(
        replace(w, apod="tanh", apod_param=None, weighting="amplitude")
        for w in run.config.windows
    )
    renderings = {
        "run": setup.windows,
        "tanh": build_setup(replace(run.config, windows=tanh)).windows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    n_z, n_w, nt = len(zsave), len(setup.windows), setup.tgrid.nt
    for tau in args.taus:
        runs = []
        timings = []
        for h in steps:
            out: dict[str, np.ndarray] = {
                f"{r}/{p}/{o}": np.zeros((n_z, n_w, nt))
                for r in renderings
                for p in PARTS
                for o in OBSERVABLES
            }
            out["z"], out["alias_fraction"] = zsave, np.zeros(n_z)
            start = time.perf_counter()
            reduce_run(setup, renderings, tau, h, out)
            timings.append(time.perf_counter() - start)
            runs.append(out)
            print(f"tau {tau * 1e15:+.1f} fs, h {h * 1e6:.4g} um: {timings[-1]:.0f} s")
        spectra = {
            key: np.array([r[key] for r in runs]) for key in runs[0] if "/" in key
        }
        alias = np.array([r["alias_fraction"] for r in runs])
        arrays: dict[str, Any] = {k.replace("/", "__"): v for k, v in spectra.items()}
        arrays.update(
            steps=np.array(steps), z=zsave, tau=tau, alias_fraction=alias,
            seconds=np.array(timings),
        )  # fmt: skip
        path = args.out / f"tau{tau * 1e15:+.2f}fs.npz"
        np.savez(path, **arrays)
        print(f"wrote {path}; alias_fraction max {alias.max():.2e}")
        summarise(spectra, steps, zsave)
    meta = {"run": str(args.run), "steps": steps, "zsave": list(map(float, zsave))}
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
