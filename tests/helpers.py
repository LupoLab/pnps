# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Shared test helpers: the tiny configuration, the test backend and a source pulse.

The tiny grids here are far below production resolution — they are chosen so that
both sides of every comparison share the same discretisation, which is all the
correctness tests need. Full-size validation lives in :mod:`pnps.calibrate`.

The solprop backend the propagating tests run on is ``native`` unless
``PNPS_TEST_BACKEND`` names another (``numpy_ref``, solprop's reference).
"""

import os
from dataclasses import replace

import numpy as np
from scipy.constants import c

from pnps.beams import HE11Beam
from pnps.extraction import WindowSpec
from pnps.flux import axial_admittance
from pnps.geometry import signal_centre
from pnps.input_pulse import InputPulse
from pnps.materials import silica_k2
from pnps.pulse import energy_prefactor, taylor_phase
from pnps.setup import Config

D_HOLE = 1.0e-3  # boxcar hole-centre offset used across the tests

#: The solprop backend the propagating tests use.
TEST_BACKEND = os.environ.get("PNPS_TEST_BACKEND", "native")

_BASE_CONFIG = Config(
    lam0=260e-9,
    tau_fwhm=1e-15,
    energy=1e-8,
    thickness=5e-6,
    mask_diam=1e-3,
    mask_spacing=1e-3,
    beam=HE11Beam(a=125e-6, f_coll=5.0, f_foc=0.1),
    windows=(
        WindowSpec(holex=-D_HOLE, holey=-D_HOLE, holediam=1e-3, zmask=0.1),
        WindowSpec(holex=-D_HOLE, holey=-D_HOLE, holediam=2e-3, zmask=0.1),
    ),
    lam_lims=(143e-9, 600e-9),
    trange=40e-15,
    r_max=91.5e-6,
    n_transverse=64,
    time_headroom=15e-15,
    # The tiny grid is a quarter of what the sizing rule asks for, so its launch
    # already puts 7.8e-4 of its energy at the transverse edge, which solprop's
    # monitor reports; the tests that need the monitor turn it back on.
    transverse_monitor=False,
)


def tiny_config(**overrides) -> Config:
    """Small TG configuration usable for end-to-end runs in ~seconds."""
    return replace(_BASE_CONFIG, **overrides)


#: Where the tiny configuration's self-diffraction signal appears: ``-3s/2`` on x.
SD_SIGNAL = signal_centre("sd", _BASE_CONFIG.mask_diam, _BASE_CONFIG.mask_spacing)


def sd_config(**overrides) -> Config:
    """The tiny configuration in the self-diffraction layout.

    The windows move to the signal, and the transverse grid widens to 96 samples:
    the signal sits at three times the boxcar's hole offset, which on 64 samples
    leaves the grid's momentum span below about 200 nm.
    """
    windows = tuple(
        replace(w, holex=SD_SIGNAL[0], holey=SD_SIGNAL[1]) for w in _BASE_CONFIG.windows
    )
    base = {"geometry": "sd", "windows": windows, "n_transverse": 96}
    return replace(_BASE_CONFIG, **(base | overrides))


# A source grid fine enough that its time window (2 ps) dwarfs any pulse used
# here, and long enough in frequency (up to 1.93e16 rad/s, i.e. 98 nm) to
# cover the whole simulation axis with room to spare — otherwise the source's
# own top bin truncates the pulse's blue wing and the comparisons below
# measure that truncation instead of the resampling.
SOURCE_BINS = 6145
SOURCE_DELTA_OMEGA = 2 * np.pi / 2.0e-12


def analytic_source(
    tau_fwhm: float = 2e-15,
    lam0: float = 260e-9,
    gdd: float = 0.0,
    tod: float = 0.0,
    t_offset: float = 0.0,
) -> InputPulse:
    """A Gaussian pulse written in the source-file convention.

    Built directly in the frequency domain on the one-sided source axis: a
    Gaussian of intensity FWHM ``tau_fwhm`` about ``lam0``, with the
    requested Taylor phase (applied as ``exp(-1j phi)``, the package
    convention) and a linear phase placing its peak at ``t_offset`` on the
    source's own centred time axis. The extra ``(-1)^j`` is the storage ramp:
    the file holds the DFT of the field *array*, whose centred-time transform
    is that times ``(-1)^j``.
    """
    omega = np.arange(SOURCE_BINS) * SOURCE_DELTA_OMEGA
    omega_c = 2 * np.pi * c / lam0
    sigma_t = tau_fwhm / (2 * np.sqrt(2 * np.log(2)))
    amplitude = np.exp(-((omega - omega_c) ** 2) * sigma_t**2)
    phase = taylor_phase(omega, lam0, gdd=gdd, tod=tod) + omega * t_offset
    ramp = (-1.0) ** np.arange(SOURCE_BINS)
    return InputPulse(omega=omega, e_omega=amplitude * np.exp(-1j * phase) * ramp)


def setup_admittance(setup) -> np.ndarray:
    """The slab's axial admittance at every element of a setup's grid, ``(n, n, nt)``.

    The measure's weight (:mod:`pnps.flux`), from this package's own index: the
    independent counterpart of what the former and the reducer evaluate per element.
    """
    k2 = silica_k2(setup.tgrid, absorption=setup.cfg.absorption)
    kx = setup.sgrid.kx
    kperp2 = kx[:, None] ** 2 + kx[None, :] ** 2
    return axial_admittance(
        k2[None, None, :], kperp2[:, :, None], setup.tgrid.omega[None, None, :]
    )


def measured_energy(e: np.ndarray, setup) -> float:
    """The energy of a state under its setup's measure, in J."""
    weight = np.real(setup_admittance(setup))
    return energy_prefactor(setup.tgrid, setup.sgrid) * float(
        np.sum(weight * np.abs(e) ** 2)
    )


def medium(setup) -> dict:
    """The slab keyword of the reference rendering: ``k2``."""
    return {"k2": silica_k2(setup.tgrid, absorption=setup.cfg.absorption)}
