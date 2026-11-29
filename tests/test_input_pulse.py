# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Injected input pulse: grid validation, preparation, and exact resampling.

The convention test that anchors everything is
``test_injected_gaussian_matches_analytic_spectrum``: a Gaussian written to a
file in the source convention, loaded and injected, must reproduce the
package's own :func:`pnps.pulse.gaussian_pulse_spectrum` — which fixes the
Fourier sign, the storage ramp, the time origin and the resampling all at
once.
"""

import inspect
from dataclasses import replace

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from pnps.exceptions import PulseError
from pnps.grids import TimeGrid, time_grid
from pnps.input_pulse import (
    InputPulse,
    centre_pulse,
    injected_spectrum,
    load_input_pulse,
    normalise_peak,
    peak_time,
    spectral_window,
)
from pnps.io_h5 import temporal_truth
from pnps.pulse import (
    fit_spectral_chirp,
    gaussian_pulse_spectrum,
    intensity_fwhm,
    resample_spectrum,
)
from tests.helpers import SOURCE_BINS, SOURCE_DELTA_OMEGA, analytic_source


def target_grid() -> TimeGrid:
    """A simulation grid the source band comfortably contains."""
    return time_grid(260e-9, (143e-9, 600e-9), 60e-15)


def write_source(path, pulse: InputPulse, omega_key="ω", field_key="Eω") -> None:
    """Write a pulse to an HDF5 file the way a source file stores one."""
    with h5py.File(path, "w") as f:
        f[omega_key] = pulse.omega
        f[field_key] = pulse.e_omega


def _unchecked_pulse(**fields) -> InputPulse:
    """Build an InputPulse past the test session's type hook, as a user's call does.

    The hook checks the field shapes before ``__post_init__`` runs, so a malformed
    pulse would otherwise never reach the package's own refusal.
    """
    pulse = object.__new__(InputPulse)
    inspect.unwrap(InputPulse.__init__)(pulse, **fields)
    return pulse


def test_input_pulse_rejects_malformed_grids():
    omega = np.arange(16) * SOURCE_DELTA_OMEGA
    field = np.ones(16, dtype=complex)
    with pytest.raises(ValueError, match="16 samples, e_omega has 8"):
        _unchecked_pulse(omega=omega, e_omega=field[:8])
    with pytest.raises(ValueError, match=">= 8 samples"):
        InputPulse(omega=omega[:4], e_omega=field[:4])
    with pytest.raises(ValueError, match="ascending"):
        InputPulse(omega=omega[::-1], e_omega=field)
    stretched = omega.copy()
    stretched[8:] += 0.5 * SOURCE_DELTA_OMEGA
    with pytest.raises(ValueError, match="uniformly spaced"):
        InputPulse(omega=stretched, e_omega=field)
    with pytest.raises(ValueError, match="integer multiple"):
        InputPulse(omega=omega + 0.5 * SOURCE_DELTA_OMEGA, e_omega=field)


def test_input_pulse_implied_time_grid():
    pulse = analytic_source()
    # A one-sided axis of M bins implies 2*(M-1) time samples, and a time
    # window fixed by the frequency spacing alone.
    assert pulse.n_bins == SOURCE_BINS
    assert pulse.n_time == 2 * (SOURCE_BINS - 1)
    assert_allclose(pulse.n_time * pulse.delta_t, 2.0e-12, rtol=1e-12)


def test_input_pulse_offset_axis_keeps_the_same_time_grid():
    """An axis missing its red bins is still a run of bins of the same axis.

    The implied time grid is fixed by the spacing and by the *top* bin, so
    dropping low-frequency samples leaves it untouched and ``padded`` puts
    the samples back at their own bin positions.
    """
    pulse = analytic_source()
    keep = slice(1000, None)
    partial = InputPulse(omega=pulse.omega[keep], e_omega=pulse.e_omega[keep])
    assert partial.n_time == pulse.n_time
    assert_allclose(partial.delta_t, pulse.delta_t, rtol=1e-15)
    assert_allclose(partial.padded()[1000:SOURCE_BINS], partial.e_omega)
    assert np.all(partial.padded()[:1000] == 0.0)


def test_load_input_pulse_round_trip(tmp_path):
    pulse = analytic_source()
    path = tmp_path / "source.h5"
    write_source(path, pulse)
    loaded = load_input_pulse(path)
    assert_allclose(loaded.omega, pulse.omega)
    assert_allclose(loaded.e_omega, pulse.e_omega)
    assert loaded.source == "source.h5"
    assert len(loaded.md5) == 32
    assert loaded.history == ("load(ω, Eω)",)


def test_load_input_pulse_rejects_real_and_missing_datasets(tmp_path):
    pulse = analytic_source()
    path = tmp_path / "real.h5"
    with h5py.File(path, "w") as f:
        f["ω"] = pulse.omega
        f["Eω"] = np.abs(pulse.e_omega)
        f.create_group("group")
    with pytest.raises(TypeError, match="not complex"):
        load_input_pulse(path)
    with pytest.raises(TypeError, match="not a dataset"):
        load_input_pulse(path, e_omega_key="group")


def test_peak_time_finds_the_offset_it_was_given():
    offset = 37.5e-15
    pulse = analytic_source(t_offset=offset)
    assert_allclose(peak_time(pulse), offset, atol=1e-18)


def test_centre_pulse_moves_the_peak_to_zero():
    pulse = analytic_source(t_offset=-123.4e-15)
    centred, shift = centre_pulse(pulse)
    assert_allclose(shift, -123.4e-15, atol=1e-18)
    assert_allclose(peak_time(centred), 0.0, atol=1e-18)
    assert centred.tshift == shift
    assert "centre" in centred.history[-1]
    # The source is untouched: preparation is a chain of pure functions.
    assert_allclose(peak_time(pulse), -123.4e-15, atol=1e-18)


def test_centre_pulse_is_blind_to_the_storage_ramp():
    """Reading the storage ramp wrongly costs a half-window, which centring undoes.

    The ramp is a shift by half the source window; the peak search then finds
    a peak half a window away, and the two shifts cancel exactly. That is why
    the loader need not know which convention a file used.
    """
    pulse = analytic_source(t_offset=11e-15)
    flipped = replace(
        pulse, e_omega=pulse.e_omega * (-1.0) ** np.arange(len(pulse.e_omega))
    )
    centred_a, shift_a = centre_pulse(pulse)
    centred_b, shift_b = centre_pulse(flipped)
    window = pulse.n_time * pulse.delta_t
    assert_allclose(abs(shift_b - shift_a), window / 2, rtol=1e-12)
    peak = np.abs(centred_a.e_omega).max()
    assert_allclose(centred_b.e_omega, centred_a.e_omega, atol=1e-14 * peak)
    grid = target_grid()
    injected_a = injected_spectrum(grid, centred_a)
    assert_allclose(
        injected_spectrum(grid, centred_b),
        injected_a,
        atol=1e-12 * np.abs(injected_a).max(),
    )


def test_normalise_peak_records_the_factor():
    pulse = analytic_source()
    scaled = replace(pulse, e_omega=pulse.e_omega * 1234.5)
    normalised = normalise_peak(scaled)
    assert_allclose(np.abs(normalised.e_omega).max(), 1.0)
    assert_allclose(normalised.norm, 1234.5 * np.abs(pulse.e_omega).max(), rtol=1e-12)
    with pytest.raises(ValueError, match="identically zero"):
        normalise_peak(replace(pulse, e_omega=np.zeros_like(pulse.e_omega)))


def test_spectral_window_shape_and_validation():
    pulse = analytic_source()
    windowed = spectral_window(pulse, 200e-9, 400e-9)
    lam = np.full_like(pulse.omega, np.inf)
    lam[pulse.omega > 0] = 2 * np.pi * c / pulse.omega[pulse.omega > 0]
    ratio = np.abs(windowed.e_omega) / np.maximum(np.abs(pulse.e_omega), 1e-300)
    assert ratio[np.argmin(np.abs(lam - 260e-9))] > 0.999  # unity inside
    assert ratio[np.argmin(np.abs(lam - 800e-9))] < 1e-3  # rejected outside
    assert ratio[np.argmin(np.abs(lam - 150e-9))] < 1e-3
    assert "tanh_window" in windowed.history[-1]
    with pytest.raises(ValueError, match="lam_min < lam_max"):
        spectral_window(pulse, 400e-9, 200e-9)
    with pytest.raises(ValueError, match="positive"):
        spectral_window(pulse, 200e-9, 400e-9, wfrac_blue=0.0)


def test_support_is_the_non_zero_band():
    pulse = analytic_source()
    masked = pulse.e_omega.copy()
    masked[:100] = 0.0
    masked[3000:] = 0.0
    trimmed = replace(pulse, e_omega=masked)
    assert trimmed.support == (pulse.omega[100], pulse.omega[2999])
    with pytest.raises(ValueError, match="identically zero"):
        _ = replace(pulse, e_omega=np.zeros_like(pulse.e_omega)).support


def test_injected_gaussian_matches_analytic_spectrum():
    """The whole chain against the package's own analytic pulse.

    A Gaussian written in the source convention, loaded, centred and injected
    must equal ``gaussian_pulse_spectrum`` on the simulation grid up to one
    *real* scale. This pins the Fourier sign convention, the storage ramp at
    both ends, the time origin and the resampling simultaneously: get any of
    them wrong and the two differ by a phase, a reflection or a whole window.

    The amplitudes are held to 1e-9 — the level at which the source axis
    truncates this pulse's spectral wing. The phase is held to 1e-6 because
    the peak-time estimate leaves a residual of order 1e-21 s, and a carrier
    of 1e16 rad/s turns that into a few microradians; the residual as a
    *time* offset is checked by ``test_centre_pulse_moves_the_peak_to_zero``.
    """
    grid = target_grid()
    pulse, _ = centre_pulse(analytic_source(tau_fwhm=2e-15, t_offset=17e-15))
    injected = injected_spectrum(grid, pulse)
    analytic = gaussian_pulse_spectrum(grid, 2e-15)
    scale = np.vdot(injected, analytic) / np.vdot(injected, injected)
    peak = float(np.abs(analytic).max())
    assert abs(np.angle(scale)) < 1e-4
    assert_allclose(np.abs(injected) * abs(scale), np.abs(analytic), atol=1e-9 * peak)
    assert_allclose(injected * scale, analytic, atol=1e-6 * peak)
    # A conjugated or wrongly-ramped field returns a chirp; this one has none.
    gdd, tod = fit_spectral_chirp(grid.omega, injected, 260e-9)
    assert abs(gdd) < 1e-40 and abs(tod) < 1e-55


def test_injected_chirped_pulse_keeps_the_sign_of_its_phase():
    """A conjugation, or a ramp applied the wrong way, negates the chirp.

    Compared through the fit rather than pointwise, because centring a
    chirped pulse on its *intensity* peak removes a linear phase that the
    analytic reference has not had removed — and a linear phase is exactly
    what the fit is blind to.
    """
    grid = target_grid()
    gdd, tod = 5e-30, -3e-45
    pulse, _ = centre_pulse(analytic_source(tau_fwhm=2e-15, gdd=gdd, tod=tod))
    fitted_gdd, fitted_tod = fit_spectral_chirp(
        grid.omega, injected_spectrum(grid, pulse), 260e-9
    )
    assert_allclose(fitted_gdd, gdd, rtol=2e-3)
    assert_allclose(fitted_tod, tod, rtol=2e-3)
    reference_gdd, reference_tod = fit_spectral_chirp(
        grid.omega, gaussian_pulse_spectrum(grid, 2e-15, gdd=gdd, tod=tod), 260e-9
    )
    assert_allclose(fitted_gdd, reference_gdd, rtol=2e-3)
    assert_allclose(fitted_tod, reference_tod, rtol=2e-3)


def test_injected_spectrum_is_centred_in_the_time_window():
    grid = target_grid()
    pulse, _ = centre_pulse(analytic_source(t_offset=-88e-15))
    _, oversampled = temporal_truth(injected_spectrum(grid, pulse))
    assert int(np.argmax(oversampled)) == len(oversampled) // 2


def test_injected_spectrum_zeroes_outside_the_source_support():
    grid = target_grid()
    pulse, _ = centre_pulse(analytic_source())
    trimmed = replace(pulse, e_omega=np.where(pulse.omega > 8e15, 0.0, pulse.e_omega))
    injected = injected_spectrum(grid, trimmed)
    assert np.all(injected[grid.omega > trimmed.support[1]] == 0.0)
    assert np.any(injected[grid.omega <= trimmed.support[1]] != 0.0)


def test_injected_spectrum_refuses_an_uncentred_pulse():
    """A field injected at the window edge must be refused, not run silently."""
    grid = target_grid()
    with pytest.raises(ValueError, match="Run centre_pulse first"):
        injected_spectrum(grid, analytic_source(t_offset=400e-15))
    # Well inside the window it is accepted, centred or not: a deliberate
    # offset within the scan's own headroom is a legitimate configuration.
    assert np.any(injected_spectrum(grid, analytic_source(t_offset=5e-15)))


def test_injected_spectrum_rejects_a_disjoint_band():
    grid = target_grid()
    # The grid reaches 130 nm on the blue side (2 pi c / 1.45e16 rad/s); a
    # source defined only above 2e16 rad/s has nothing to give it.
    omega = np.arange(64) * 1e15
    disjoint = InputPulse(omega=omega, e_omega=np.where(omega > 2e16, 1.0 + 0j, 0.0))
    assert grid.omega.max() < 2e16
    with pytest.raises(ValueError, match="does not overlap"):
        injected_spectrum(grid, disjoint)


def test_resampling_conserves_energy_and_duration():
    """Item 3 of the injected-pulse contract, on a well-contained pulse.

    With the simulation window long enough to hold the source period there is
    nothing to wrap, so the exact interpolation must preserve both the
    spectral energy and the duration the amplitude alone implies.
    """
    grid = time_grid(260e-9, (143e-9, 600e-9), 2.0e-12)
    pulse, _ = centre_pulse(analytic_source(tau_fwhm=2e-15))
    injected = injected_spectrum(grid, pulse)
    delta_omega = 2 * np.pi / (grid.nt * grid.delta_t)
    ratio = float(np.sum(np.abs(injected) ** 2) * delta_omega) / pulse.energy
    assert abs(ratio - 1.0) < 1e-9
    _, oversampled = temporal_truth(np.abs(injected) * (-1.0) ** np.arange(grid.nt))
    axis = (np.arange(len(oversampled)) - len(oversampled) / 2) * grid.delta_t / 8
    assert_allclose(intensity_fwhm(axis, oversampled), 2e-15, rtol=1e-3)


def test_resample_spectrum_reproduces_grid_samples():
    rng = np.random.default_rng(20260902)
    values = rng.normal(size=64) + 1j * rng.normal(size=64)
    spectrum = np.fft.fft(values)
    omega = 3.0 + 2 * np.pi * np.fft.fftfreq(64, 0.5)
    assert_allclose(resample_spectrum(spectrum, 3.0, 0.5, omega), spectrum, atol=1e-12)


def test_resample_spectrum_is_exact_between_samples():
    """Interpolating a band-limited signal is exact, not approximate.

    A signal made of three low-order harmonics is reproduced at arbitrary
    frequencies to machine precision, where linear interpolation of the same
    samples errs at the percent level.
    """
    n = 32
    lags = np.rint(np.fft.fftfreq(n, 1.0 / n))
    coeffs = np.zeros(n, dtype=complex)
    for lag, amplitude in ((0, 1.0), (3, 0.4 - 0.2j), (-2, 0.1j)):
        coeffs[np.flatnonzero(lags == lag)[0]] = amplitude
    spectrum = np.fft.fft(coeffs)  # its own DFT pair, exactly band-limited

    def exact(omega: np.ndarray) -> np.ndarray:
        return np.exp(-1j * np.outer(omega, lags)) @ coeffs

    omega = np.linspace(0.0, 2 * np.pi, 137)
    assert_allclose(resample_spectrum(spectrum, 0.0, 1.0, omega), exact(omega),
                    atol=1e-12)  # fmt: skip


def test_input_pulse_refuses_a_two_dimensional_axis():
    omega = np.arange(8.0).reshape(2, 4) * SOURCE_DELTA_OMEGA
    with pytest.raises(PulseError, match="1-D"):
        _unchecked_pulse(omega=omega, e_omega=np.ones((2, 4), dtype=complex))


def test_input_pulse_refuses_negative_frequencies():
    omega = (np.arange(8.0) - 3.0) * SOURCE_DELTA_OMEGA
    with pytest.raises(PulseError, match="non-negative"):
        InputPulse(omega=omega, e_omega=np.ones(8, dtype=complex))
