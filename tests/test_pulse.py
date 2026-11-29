# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Input pulse: duration, chirp sign and fit, band filter, energy functionals."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.grids import space_grid, time_grid
from pnps.pulse import (
    energy_spectral,
    energy_time,
    fit_spectral_chirp,
    gaussian_pulse_spectrum,
    intensity_fwhm,
    planck_taper,
)


def test_gaussian_pulse_duration_and_position():
    tg = time_grid(260e-9, (143e-9, 600e-9), 60e-15)
    intensity = np.abs(np.fft.ifft(gaussian_pulse_spectrum(tg, 2e-15))) ** 2
    # Peaks at the centre sample (t = 0).
    assert int(np.argmax(intensity)) == tg.nt // 2
    # For a Gaussian the FWHM follows exactly from the second moment, which
    # is grid-converged (threshold-crossing estimates are not).
    std = np.sqrt(np.sum(tg.t**2 * intensity) / np.sum(intensity))
    assert_allclose(np.sqrt(8 * np.log(2)) * std, 2e-15, rtol=1e-3)


def test_gdd_broadens_pulse():
    tg = time_grid(260e-9, (143e-9, 600e-9), 60e-15)
    flat = np.abs(np.fft.ifft(gaussian_pulse_spectrum(tg, 1e-15))) ** 2
    chirped = np.abs(np.fft.ifft(gaussian_pulse_spectrum(tg, 1e-15, gdd=5e-30))) ** 2
    assert intensity_fwhm(tg.t, chirped) > 3 * intensity_fwhm(tg.t, flat)


def test_planck_taper_limits_and_flat_top():
    x = np.linspace(-2.0, 2.0, 2001)
    w = planck_taper(x, -1.5, -1.0, 1.0, 1.5)
    assert np.all(w[x <= -1.5] == 0.0)
    assert np.all(w[x >= 1.5] == 0.0)
    assert np.all(w[(x >= -1.0) & (x <= 1.0)] == 1.0)
    assert np.all((w >= 0) & (w <= 1))


def test_energy_functionals_parseval():
    tg = time_grid(260e-9, (143e-9, 600e-9), 30e-15)
    sg = space_grid(50e-6, 16)
    rng = np.random.default_rng(0)
    et = rng.normal(size=(16, 16, tg.nt)) + 1j * rng.normal(size=(16, 16, tg.nt))
    e_spec = np.fft.fftn(et, axes=(0, 1, 2))
    assert_allclose(
        float(energy_time(et, tg, sg)),
        float(energy_spectral(e_spec, tg, sg)),
        rtol=1e-12,
    )


def test_intensity_fwhm_matches_the_gaussian_analytic_width():
    t = np.linspace(-5e-15, 5e-15, 4001)
    width = 2 * np.sqrt(2 * np.log(2)) * 1e-15
    assert_allclose(intensity_fwhm(t, np.exp(-(t**2) / (2 * 1e-30))), width, rtol=1e-6)


def test_intensity_fwhm_rejects_unmeasurable_profiles():
    t = np.linspace(-1.0, 1.0, 101)
    with pytest.raises(ValueError, match="not positive"):
        intensity_fwhm(t, np.zeros_like(t))
    # A profile still above half maximum at the edge has no crossing on grid.
    with pytest.raises(ValueError, match="end of the time axis"):
        intensity_fwhm(t, np.ones_like(t))


def test_fit_spectral_chirp_recovers_the_applied_phase():
    tg = time_grid(260e-9, (143e-9, 600e-9), 60e-15)
    for gdd, tod in ((4e-30, 0.0), (0.0, -5e-45), (-2e-30, 3e-45)):
        spectrum = gaussian_pulse_spectrum(tg, 2e-15, gdd=gdd, tod=tod)
        fitted_gdd, fitted_tod = fit_spectral_chirp(tg.omega, spectrum, 260e-9)
        assert_allclose(fitted_gdd, gdd, atol=1e-33)
        assert_allclose(fitted_tod, tod, atol=1e-48)


def test_fit_spectral_chirp_sees_the_sign_of_a_conjugation():
    """Conjugating the stored field must negate the reported chirp."""
    tg = time_grid(260e-9, (143e-9, 600e-9), 60e-15)
    spectrum = gaussian_pulse_spectrum(tg, 2e-15, gdd=4e-30, tod=-5e-45)
    gdd, tod = fit_spectral_chirp(tg.omega, spectrum, 260e-9)
    flipped = fit_spectral_chirp(tg.omega, np.conj(spectrum), 260e-9)
    assert_allclose(flipped, (-gdd, -tod), rtol=1e-6)


def test_fit_spectral_chirp_needs_enough_bins():
    tg = time_grid(260e-9, (143e-9, 600e-9), 60e-15)
    spectrum = np.zeros(tg.nt, dtype=complex)
    spectrum[:3] = 1.0
    with pytest.raises(ValueError, match="needs four"):
        fit_spectral_chirp(tg.omega, spectrum, 260e-9)
