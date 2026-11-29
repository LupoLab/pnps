# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Certify the production configuration before a real scan.

Runs, on the production configuration of the window-series example:

1. the Richardson step calibration at tau = 0 (worst case: maximum beam
   overlap) and one large delay, over a halving sequence of step targets,
   with the observed convergence order (about 4 for the default low-storage
   RK4IP march, 5 for ``stepper="dopri5"``, once the steps are in the
   asymptotic regime);
2. the invariance battery: the trace observables must be insensitive to the
   absorber strength (gamma_max x0.5 / x2) and to enlarging the time window
   — if they are not, the absorbers or the window are shaping the physics
   and the configuration must not be trusted.

Intended for a large host (a few tens of propagation runs at production
size). Read the printed table, pick the largest h with D comfortably below
your accuracy target (e.g. D <= 5e-4 for 1e-3 trace fidelity), and use it as
the scan's ``h_target``. ``--backend`` picks the solprop backend.

Run with:

    uv run python examples/calibrate_production.py [--backend B]
"""

import argparse
import logging
from dataclasses import replace

import numpy as np
from tgfrog_window_series import ZSAVE, make_config

from pnps.calibrate import convergence_order, richardson_metric
from pnps.setup import build_setup
from pnps.simulate import simulate_delay_point

H_LIST = [2.0e-6, 1.0e-6, 0.5e-6]
TAU_LARGE = 20.0e-15


def observable_shift(res_a: dict, res_b: dict) -> float:
    """Worst peak-normalised change of any trace observable between two runs."""
    worst = 0.0
    for key in ("i_omega_win", "i_omega_reimaged", "i_omega_full"):
        a, b = res_a[key], res_b[key]
        peak = np.max(b, axis=-1, keepdims=True)
        worst = max(
            worst, float(np.max(np.abs(a - b) / np.where(peak > 0, peak, np.inf)))
        )
    return worst


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto", help="solprop backend")
    backend = parser.parse_args().backend
    config = make_config(full=True)
    setup = build_setup(config)

    print("== Richardson calibration, tau = 0 ==")
    metrics, orders = convergence_order(setup, 0.0, ZSAVE, H_LIST, backend=backend)
    for h, d in zip(H_LIST, metrics, strict=True):
        print(f"  h = {h * 1e6:5.2f} um : D(h) = {d:.3e}")
    print(f"  observed orders: {np.round(orders, 2)} (expect ~5)")

    print(f"== Spot check at tau = {TAU_LARGE * 1e15:.0f} fs ==")
    d_large = richardson_metric(setup, TAU_LARGE, ZSAVE, H_LIST[-1], backend=backend)
    print(f"  D({H_LIST[-1] * 1e6:.2f} um) = {d_large:.3e}")

    h_ref = H_LIST[-1]
    reference = simulate_delay_point(setup, 0.0, ZSAVE, h_target=h_ref, backend=backend)
    print("== Invariance battery (worst observable shift vs reference) ==")
    for label, cfg in [
        ("gamma_max x 0.5", replace(config, gamma_max=config.gamma_max / 2)),
        ("gamma_max x 2.0", replace(config, gamma_max=config.gamma_max * 2)),
        ("trange + 30%", replace(config, trange=config.trange * 1.3)),
    ]:
        varied = simulate_delay_point(
            build_setup(cfg), 0.0, ZSAVE, h_target=h_ref, backend=backend
        )
        if varied["i_omega_win"].shape == reference["i_omega_win"].shape:
            shift = observable_shift(varied, reference)
            print(f"  {label:15s}: {shift:.3e}")
        else:
            # A changed trange changes nt and therefore the bin spacing of
            # the unnormalised-FFT units: integrated spectra must be
            # compared as densities (sum x d_omega, i.e. sum / nt at equal
            # delta_t), or the nt ratio masquerades as a physics shift.
            a = varied["i_omega_win"].sum(axis=-1) / varied["i_omega_win"].shape[-1]
            b = (
                reference["i_omega_win"].sum(axis=-1)
                / reference["i_omega_win"].shape[-1]
            )
            print(f"  {label:15s}: {float(np.max(np.abs(a / b - 1))):.3e} (integrated)")


if __name__ == "__main__":
    main()
