# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Inject a pulse from a file into the window-series instrument.

Writes a chirped, off-centre Gaussian to a source file in the layout
``pnps.input_pulse`` reads (an ascending one-sided ``rfft`` axis of absolute angular
frequency, the spectrum stored as the DFT of a centred field array), prepares it as the
manual describes (docs/input-pulses.md) and runs a smoke scan with it. It prints the
centring shift, which undoes the source's offset (plus the small move of the intensity
peak its chirp causes), and the chirp of the input truth the scan file records, which
must be the source's.

Run with:

    uv run python examples/injected_pulse.py [--backend B]
"""

import argparse
import logging
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import c
from tgfrog_window_series import make_config

from pnps.input_pulse import centre_pulse, load_input_pulse, normalise_peak
from pnps.pulse import fit_spectral_chirp, taylor_phase
from pnps.scan import run_scan

LAM0 = 260e-9
TAU_FWHM = 2e-15
GDD = 1.0e-30  # s^2
TOD = 0.5e-45  # s^3
OFFSET = 5e-15  # where the pulse peaks on the source's own time axis, s


def write_source(path: Path) -> None:
    """Write a chirped Gaussian at ``OFFSET`` in the source-file layout."""
    n_bins, window = 6145, 2.0e-12  # a 2 ps source window, up to about 98 nm
    omega = np.arange(n_bins) * (2 * np.pi / window)
    sigma_t = TAU_FWHM / (2 * np.sqrt(2 * np.log(2)))
    amplitude = np.exp(-((omega - 2 * np.pi * c / LAM0) ** 2) * sigma_t**2)
    phase = taylor_phase(omega, LAM0, gdd=GDD, tod=TOD) + omega * OFFSET
    # The stored spectrum is the DFT of the centred field array: the extra (-1)^j.
    ramp = (-1.0) ** np.arange(n_bins)
    with h5py.File(path, "w") as f:
        f["ω"] = omega
        f["Eω"] = amplitude * np.exp(-1j * phase) * ramp


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", default="auto", help="solprop backend")
    args = parser.parse_args()

    source = Path("injected_source.h5")
    write_source(source)
    pulse = load_input_pulse(source)
    pulse, shift = centre_pulse(pulse)
    pulse = normalise_peak(pulse)
    # The chirp moves the intensity peak a little off the offset itself.
    print(
        f"centring shift {shift * 1e15:+.4f} fs (source offset {OFFSET * 1e15:.1f} fs)"
    )

    cfg = replace(make_config(full=False), input_pulse=pulse)
    path = run_scan(
        cfg,
        np.linspace(-6e-15, 6e-15, 3),
        scan_name="injected_smoke",
        zsave=np.array([0.0, 20e-6, 40e-6]),
        h_target=0.5e-6,
        backend=args.backend,
    )
    with h5py.File(path, "r") as f:
        omega = np.asarray(f["grid/ω"])
        e_in = np.asarray(f["grid/Eω_re"]) + 1j * np.asarray(f["grid/Eω_im"])
    gdd, tod = fit_spectral_chirp(omega, e_in, LAM0)
    print(f"input truth: GDD {gdd * 1e30:.4f} fs^2 (source {GDD * 1e30:.4f}), "
          f"TOD {tod * 1e45:.4f} fs^3 (source {TOD * 1e45:.4f})")  # fmt: skip
    print(f"scan written to {path}")


if __name__ == "__main__":
    main()
