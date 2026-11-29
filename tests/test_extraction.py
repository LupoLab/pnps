# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The NumPy reference reduction: re-imaging identity, quadrant selection, weighting."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from pnps.beams import chromatic_mask, rcos_edge_default
from pnps.exceptions import ReductionError
from pnps.extraction import WindowSpec, extract_observables
from pnps.observables import check_windows_share_a_mask
from pnps.simulate import delayed_input


def _random_state(n, nt, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, n, nt)) + 1j * rng.normal(size=(n, n, nt))


def _axes(n, nt):
    kx = 2 * np.pi * np.fft.fftfreq(n, 1e-6)
    omega0 = 2 * np.pi * c / 260e-9
    # Narrow spectral span so every bin is strictly positive (the mask
    # correctly darkens non-positive frequencies, which a reference without
    # that guard would miss).
    omega = omega0 + 2 * np.pi * np.fft.fftfreq(nt, 2e-15)
    return kx, omega


def test_reimaged_equals_centre_pixel_of_ifft2():
    n, nt = 8, 6
    e = _random_state(n, nt)
    kx, omega = _axes(n, nt)
    windows = (WindowSpec(0.0, 0.0, 1.0, 0.1, apod="hard", apod_param=0.0),)
    _, i_reimaged, _ = extract_observables(e, kx, kx, omega, windows)
    # Reference: the real-space centre pixel of the 2-D inverse FFT.
    mask_e = e  # the huge hard hole passes everything
    centre = np.fft.ifft2(mask_e, axes=(0, 1))[n // 2, n // 2, :]
    assert_allclose(i_reimaged[0], np.abs(centre) ** 2, rtol=1e-12)


def test_quadrant_spectrum_selects_negative_k_quadrant():
    n, nt = 8, 4
    kx, omega = _axes(n, nt)
    windows = (WindowSpec(0.0, 0.0, 1.0, 0.1, apod="hard", apod_param=0.0),)
    # Put power only at (ky < 0, kx < 0): FFT-ordered second half of each axis.
    e = np.zeros((n, n, nt), dtype=complex)
    e[n // 2 :, n // 2 :, :] = 2.0
    _, _, i_full = extract_observables(e, kx, kx, omega, windows)
    assert_allclose(i_full, 4.0 * (n // 2) ** 2 * np.ones(nt))
    # Power anywhere else contributes nothing.
    e2 = np.zeros((n, n, nt), dtype=complex)
    e2[: n // 2, :, :] = 7.0
    _, _, i_full2 = extract_observables(e2, kx, kx, omega, windows)
    assert_allclose(i_full2, np.zeros(nt))


def test_unresolved_apod_param_raises():
    n, nt = 4, 4
    kx, omega = _axes(n, nt)
    with pytest.raises(ValueError, match="resolved"):
        extract_observables(
            _random_state(n, nt), kx, kx, omega, (WindowSpec(0.0, 0.0, 1e-3, 0.1),)
        )


def test_window_transmission_bounded_by_unity(tiny_setup):
    # 0 <= W <= 1 everywhere, so any windowed spectrum is bounded by the
    # spectrum through a window that passes everything.
    s = tiny_setup
    e = delayed_input(s, 0.0)
    kx = s.sgrid.kx
    omega = s.tgrid.omega
    # A metre-wide hole of the instrument's own profile: transmission is 1.0
    # everywhere in fp64. Extraction takes one profile per call (the windows
    # are holes in one mask), so the bound must share it rather than being a
    # separate "hard" aperture.
    everything = replace(s.windows[0], holediam=1.0)
    i_win, _, _ = extract_observables(e, kx, kx, omega, (everything, *s.windows))
    total = i_win[0]
    for j in range(1, i_win.shape[0]):
        assert np.all(i_win[j] <= total * (1 + 1e-12))


def _window_grid(n=192, delta_x=4e-6, nt=1):
    """A grid on which a 1 mm collection hole spans ~15 momentum bins."""
    kx = 2 * np.pi * np.fft.fftfreq(n, delta_x)
    omega = np.array([2 * np.pi * c / 260e-9] * nt)
    delta_k = float(kx[1] - kx[0])
    factor = 0.1 * c / float(omega[0])  # k -> mask-plane position
    return kx, omega, delta_k, factor


def test_quadrature_weighting_reproduces_the_nominal_aperture():
    # Against a flat field the collected energy is just the enclosed area.
    # The quadrature weight returns the nominal hole area; the amplitude
    # filter, which enters squared, badly under-counts it.
    kx, omega, delta_k, factor = _window_grid()
    diam = 1e-3
    e = np.ones((len(kx), len(kx), len(omega)), dtype=complex)
    exact = np.pi * (diam / 2 / factor) ** 2 / delta_k**2
    width = 2 * delta_k * factor
    common = {
        "holex": 0.0,
        "holey": 0.0,
        "holediam": diam,
        "zmask": 0.1,
        "apod": "rcos",
    }
    quad = WindowSpec(**common, apod_param=width, weighting="quadrature")
    amp = WindowSpec(**common, apod_param=width, weighting="amplitude")
    i_quad, _, _ = extract_observables(e, kx, kx, omega, (quad,))
    i_amp, _, _ = extract_observables(e, kx, kx, omega, (amp,))
    assert abs(float(i_quad[0, 0]) / exact - 1) < 2e-3
    assert float(i_amp[0, 0]) / exact < 0.95  # the squared profile loses area


def test_quadrature_weighting_is_exactly_zero_outside_a_compact_window():
    # The raised cosine has compact support, so field outside the hole plus
    # its edge contributes exactly nothing — no tail can reach an input arm.
    kx, omega, delta_k, factor = _window_grid()
    diam, width = 1e-3, 2 * delta_k * factor
    window = WindowSpec(0.0, 0.0, diam, 0.1, "rcos", width, "quadrature")
    radius = np.hypot(kx[:, None], kx[None, :]) * factor
    outside = (radius > diam / 2 + 2 * width)[:, :, None]
    e = np.where(outside, 3.0 + 4.0j, 0.0) * np.ones((1, 1, len(omega)))
    i_win, i_reimaged, _ = extract_observables(e, kx, kx, omega, (window,))
    assert float(np.sum(np.abs(e) ** 2)) > 0.0  # the field is not empty
    assert float(i_win[0, 0]) == 0.0
    assert float(i_reimaged[0, 0]) == 0.0


def test_the_default_window_is_a_raised_cosine_quadrature_weight(tiny_setup):
    # The instrument's collection holes are hard: by default the edge is a
    # compact raised cosine two momentum bins wide, used as a quadrature weight.
    w = tiny_setup.windows[0]
    assert (w.apod, w.weighting) == ("rcos", "quadrature")
    assert w.apod_param == pytest.approx(
        rcos_edge_default(tiny_setup.tgrid, tiny_setup.sgrid, w.zmask), rel=1e-15
    )


def test_amplitude_weighting_is_the_filter_formula(tiny_setup):
    # An amplitude filter enters the collected energy squared, sum |W E|^2, and the
    # re-imaged amplitude once.
    s = tiny_setup
    e = delayed_input(s, 0.0)
    kx = s.sgrid.kx
    omega = s.tgrid.omega
    w = replace(s.windows[0], weighting="amplitude")
    i_win, i_reimaged, _ = extract_observables(e, kx, kx, omega, (w,))
    mask = chromatic_mask(
        kx, kx, omega, w.holex, w.holey, w.holediam, w.zmask, w.apod, w.apod_param
    )
    we = mask * e
    n = s.sgrid.n
    sign = (-1.0) ** (np.arange(n)[:, None] + np.arange(n)[None, :])
    assert_allclose(i_win[0], np.sum(np.abs(we) ** 2, axis=(0, 1)), rtol=1e-12)
    centre = np.sum(sign[:, :, None] * we, axis=(0, 1)) / n**2
    assert_allclose(i_reimaged[0], np.abs(centre) ** 2, rtol=1e-12)


def test_quadrature_weighting_rejects_a_non_antisymmetric_profile():
    kx, omega, _, _ = _window_grid(n=8)
    window = WindowSpec(0.0, 0.0, 1e-3, 0.1, "supergauss", 16.0, "quadrature")
    e = np.ones((8, 8, len(omega)), dtype=complex)
    with pytest.raises(ValueError, match="antisymmetric"):
        extract_observables(e, kx, kx, omega, (window,))


def test_extract_observables_rejects_mixed_window_profiles(tiny_setup):
    # One physical mask, one edge rendering: mixing profiles in a single
    # reduction is a configuration error, not something to average over.
    s = tiny_setup
    kx = s.sgrid.kx
    omega = s.tgrid.omega
    e = _random_state(s.sgrid.n, s.tgrid.nt)
    odd = replace(s.windows[0], apod="tanh", apod_param=1e-5)
    with pytest.raises(ValueError, match="one edge profile"):
        extract_observables(e, kx, kx, omega, (s.windows[0], odd))
    with pytest.raises(ValueError, match="one edge profile"):
        extract_observables(
            e,
            kx,
            kx,
            omega,
            (s.windows[0], replace(s.windows[1], weighting="amplitude")),
        )


@pytest.mark.parametrize("weighting", ["amplitude", "quadrature"])
def test_extract_observables_windows_carry_no_cross_talk(tiny_setup, weighting):
    # Reducing several windows together must be exactly equivalent to reducing
    # them one at a time, in order.
    s = tiny_setup
    kx = s.sgrid.kx
    omega = s.tgrid.omega
    e = _random_state(s.sgrid.n, s.tgrid.nt)
    windows = tuple(
        replace(w, apod="rcos", apod_param=2e-5, weighting=weighting) for w in s.windows
    )
    i_win, i_re, i_full = extract_observables(e, kx, kx, omega, windows)
    for j, w in enumerate(windows):
        one_win, one_re, one_full = extract_observables(e, kx, kx, omega, (w,))
        assert np.array_equal(i_win[j], one_win[0])
        assert np.array_equal(i_re[j], one_re[0])
        assert np.array_equal(i_full, one_full)


def test_windows_with_an_unresolved_edge_are_refused():
    window = WindowSpec(holex=-1e-3, holey=-1e-3, holediam=1e-3, zmask=0.1)
    assert window.apod_param is None
    with pytest.raises(ReductionError, match="apod_param must be resolved"):
        check_windows_share_a_mask((window,))
