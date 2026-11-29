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
    parser.add_argument("run", type=Path, help="a pnps run file (TOML)")
    parser.add_argument("--taus", type=float, nargs="+", required=True)
    parser.add_argument("--steps", type=float, nargs="+", required=True, help="m")
    parser.add_argument("--zsave", type=float, nargs="+", default=None)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--out", type=Path, default=Path("step_certification"))
    args = parser.parse_args()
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
