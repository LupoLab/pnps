# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Exact hard-disc windows: against adaptive quadrature of an analytic field."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c
from scipy.integrate import dblquad

from pnps.beams import chromatic_mask
from pnps.bridge import bridge_tables, build_bridge
from pnps.exact_windows import (
    ExactWindows,
    disc_transform,
    exact_window_spectra,
    nyquist_reach,
    wrap_share,
)
from pnps.exceptions import WindowOverlapWarning
from pnps.extraction import WindowSpec
from pnps.flux import axial_admittance
from pnps.grids import space_grid
from pnps.setup import build_setup
from pnps.simulate import visit_nonlinear
from tests.helpers import D_HOLE, TEST_BACKEND, tiny_config

N_GLASS = 1.5
ZMASK = 0.1


@pytest.fixture(scope="module")
def grid():
    return space_grid(91.5e-6, 64)


def _gaussian_state(grid, omega, centre, sigma):
    """A Gaussian spectrum about ``centre``, placed at the box's centre in real space.

    The phase (-1)^(i + j) moves the field from the box's corner to its centre (index
    n/2), as the instrument's beams are placed. Its real-space width is 1/sigma.
    """
    kx = grid.kx
    ky, kxx = np.meshgrid(kx, kx, indexing="ij")
    profile = np.exp(-((kxx - centre[0]) ** 2 + (ky - centre[1]) ** 2) / (2 * sigma**2))
    n = grid.n
    sign = (-1.0) ** (np.arange(n)[:, None] + np.arange(n)[None, :])
    state = np.zeros((n, n, len(omega)), dtype=complex)
    state[:, :, 0] = profile * sign
    return state, profile


def _window(omega, radius, centre):
    """The window whose disc at ``omega`` has this radius and centre in momentum."""
    scale = omega / (c * ZMASK)
    return WindowSpec(
        holex=centre[0] / scale,
        holey=centre[1] / scale,
        holediam=2 * radius / scale,
        zmask=ZMASK,
    )


def _disc_integral(func, radius, centre):
    """Integrate ``func(kx, ky)`` over the disc, in polar coordinates about its centre.

    The tolerance is relative, 1e-12, below the 1e-13 the tests ask only because the
    integrands are smooth Gaussians, which the adaptive rule meets to about 1e-15.
    """
    return dblquad(
        lambda r, theta: (
            r * func(centre[0] + r * np.cos(theta), centre[1] + r * np.sin(theta))
        ),
        0.0,
        2 * np.pi,
        0.0,
        radius,
        epsabs=0.0,
        epsrel=1e-12,
    )[0]


@pytest.mark.parametrize("lam", [190e-9, 260e-9, 400e-9])
def test_the_disc_integrals_are_exact_for_a_compact_field(grid, lam):
    omega = np.array([2 * np.pi * c / lam])
    k2 = np.array([(N_GLASS * omega[0] / c) ** 2 + 0j])
    dk = float(grid.kx[1] - grid.kx[0])
    # Four bins wide: the Gaussian is below 1e-17 at the edge of the k grid, so the
    # sampled spectrum is the continuous one, and 1/(37.7 dx) wide in real space.
    sigma = 4 * dk
    field_centre = (-4.0 * dk, 2.0 * dk)
    # A disc of five bins, off the field's centre and between grid samples: the
    # rendering error on the grid is then a few percent.
    radius, centre = 5.3 * dk, (-1.6 * dk, 0.7 * dk)
    state, _ = _gaussian_state(grid, omega, field_centre, sigma)
    window = _window(omega[0], radius, centre)
    energy, axis = exact_window_spectra(state, grid, omega, k2, (window,))

    def gauss(kx, ky):
        return np.exp(
            -((kx - field_centre[0]) ** 2 + (ky - field_centre[1]) ** 2)
            / (2 * sigma**2)
        )

    def eta(kx, ky):
        return c * np.sqrt(np.real(k2[0]) - kx**2 - ky**2) / omega[0]

    want_energy = _disc_integral(
        lambda x, y: eta(x, y) * gauss(x, y) ** 2, radius, centre
    )
    # The grid sums are integrals over the pixel area; the on-axis amplitude is a mean
    # over the n^2 samples, and its magnetic closure carries the real admittance.
    n = grid.n
    amplitude = _disc_integral(gauss, radius, centre) / (dk**2 * n**2)
    closure = _disc_integral(lambda x, y: eta(x, y) * gauss(x, y), radius, centre) / (
        dk**2 * n**2
    )
    # Exact up to the rounding of the n^2-term sums (measured 1e-15). A wider Gaussian
    # (six bins) reaches 2e-5 of its peak at the grid's edge, is no longer the sampled
    # field, and departs by 1e-9: the method is exact for what the grid represents.
    assert_allclose(energy[0, 0], want_energy / dk**2, rtol=1e-13)
    assert_allclose(axis[0, 0], amplitude * closure, rtol=1e-13)


def test_one_set_of_masks_reduces_every_plane(grid):
    # The masks depend on the grid and the windows only: built once, they give each
    # plane what a fresh build gives it.
    omega = np.array([4e15, 5e15])
    k2 = (N_GLASS * omega / c) ** 2 + 0j
    dk = float(grid.kx[1] - grid.kx[0])
    windows = (_window(omega[0], 4.4 * dk, (dk, 0.3 * dk)),)
    exact = ExactWindows(grid, omega, k2, windows)
    assert exact.masks.shape == (2, 1, grid.n, grid.n)
    for field_centre in [(0.0, 0.0), (2 * dk, -dk)]:
        state, _ = _gaussian_state(grid, omega, field_centre, 4 * dk)
        state[:, :, 1] = state[:, :, 0]
        got = exact.reduce(state)
        want = exact_window_spectra(state, grid, omega, k2, windows)
        for g, w in zip(got, want, strict=True):
            assert_allclose(g, w, rtol=1e-15)


def test_only_the_asked_bins_are_integrated(grid):
    omega = np.array([3e15, 4e15, 5e15])
    k2 = (N_GLASS * omega / c) ** 2 + 0j
    dk = float(grid.kx[1] - grid.kx[0])
    state, _ = _gaussian_state(grid, omega, (0.0, 0.0), 6 * dk)
    state[:, :, 1] = state[:, :, 0]
    window = _window(omega[0], 4 * dk, (0.0, 0.0))
    energy, axis = exact_window_spectra(
        state, grid, omega, k2, (window,), bins=np.array([1])
    )
    assert energy[0, 1] > 0.0 and axis[0, 1] > 0.0
    assert np.all(energy[0, [0, 2]] == 0.0) and np.all(axis[0, [0, 2]] == 0.0)


def test_a_zero_field_collects_nothing(grid):
    omega = np.array([5e15])
    k2 = (N_GLASS * omega / c) ** 2 + 0j
    state = np.zeros((grid.n, grid.n, 1), dtype=complex)
    window = _window(omega[0], 1e5, (0.0, 0.0))
    energy, axis = exact_window_spectra(state, grid, omega, k2, (window,))
    assert np.all(energy == 0.0) and np.all(axis == 0.0)
    assert wrap_share(state) == 0.0


def test_an_achromatic_window_keeps_one_disc(grid):
    # Frozen at the first frequency's wavelength, the window at the second frequency is
    # the chromatic window scaled to the same disc in momentum.
    omega = np.array([4e15, 6e15])
    k2 = (N_GLASS * omega / c) ** 2 + 0j
    dk = float(grid.kx[1] - grid.kx[0])
    state, _ = _gaussian_state(grid, omega, (0.0, 0.0), 4 * dk)
    state[:, :, 1] = state[:, :, 0]
    frozen = replace(
        _window(omega[0], 4.2 * dk, (dk, -0.5 * dk)),
        achromatic_wavelength=2 * np.pi * c / omega[0],
    )
    same_disc = _window(omega[1], 4.2 * dk, (dk, -0.5 * dk))
    got = exact_window_spectra(state, grid, omega, k2, (frozen,), bins=np.array([1]))
    want = exact_window_spectra(
        state, grid, omega, k2, (same_disc,), bins=np.array([1])
    )
    for g, w in zip(got, want, strict=True):
        assert_allclose(g[0, 1], w[0, 1], rtol=1e-14)


def test_the_wrap_share_sees_a_field_at_the_box_edge(grid):
    omega = np.array([5e15])
    dk = float(grid.kx[1] - grid.kx[0])
    centred, profile = _gaussian_state(grid, omega, (0.0, 0.0), 6 * dk)
    assert wrap_share(centred) < 1e-12
    # Without the centring phase the same field sits at the box's corner.
    corner = centred.copy()
    corner[:, :, 0] = profile
    assert wrap_share(corner) > 0.5


def test_the_disc_transform_is_its_area_at_zero_and_falls_as_a_jinc():
    area = disc_transform(3.0, (0.5, -0.2), np.array(0.0), np.array(0.0))
    assert_allclose(area, np.pi * 9.0)
    # The first zero of J1 at R |r| = 3.8317 makes the transform vanish there.
    r = 3.8317059702 / 3.0
    assert abs(disc_transform(3.0, (0.0, 0.0), np.array(r), np.array(0.0))) < 1e-9


def _padded_energy(nonlinear, setup, k2, window, b, pad):
    """The collected energy of one bin through the hard disc on a pad-times finer grid.

    Zero-padding the real-space field samples its spectrum ``pad`` times more finely;
    the disc is rendered there as its exact pixel-area fraction (4 x 4 supersampled).
    """
    sgrid, omega = setup.sgrid, setup.tgrid.omega
    n = sgrid.n
    big = pad * n
    real = np.fft.ifft2(nonlinear[:, :, b])
    padded = np.zeros((big, big), dtype=complex)
    offset = big // 2 - n // 2
    padded[offset : offset + n, offset : offset + n] = real
    fine = np.fft.fft2(padded)
    kx = 2 * np.pi * np.fft.fftfreq(big, sgrid.delta_x)
    order = np.argsort(kx)
    kx, fine = kx[order], fine[np.ix_(order, order)]
    disc = chromatic_mask(
        kx, kx, omega[b : b + 1], window.holex, window.holey, window.holediam,
        window.zmask, "area", 4.0,
    )[:, :, 0]  # fmt: skip
    kperp2 = kx[:, None] ** 2 + kx[None, :] ** 2
    eta = np.real(
        axial_admittance(k2[b : b + 1][None, None, :], kperp2[:, :, None], omega[b])
    )[:, :, 0]
    return float(np.sum(disc * eta * np.abs(fine) ** 2)) / pad**2


def test_finer_and_finer_references_converge_onto_the_exact_value(tiny_setup):
    # The nonlinear field of a real run on the test grid, through its 1 mm window,
    # which spans 3.9 bins in radius at 260 nm: the padded references approach the
    # exact value as the padding grows.
    setup = tiny_setup
    seen = {}
    with build_bridge(
        setup, np.array([5e-6]), 0.625e-6, backend=TEST_BACKEND, reduction="host"
    ) as b:
        tables = bridge_tables(b)
        visit_nonlinear(b, 3e-15, lambda _z, _f, n: seen.setdefault("n", n.copy()))
    nonlinear = seen["n"]
    omega = setup.tgrid.omega
    b = int(np.argmin(np.abs(omega - 2 * np.pi * c / 260e-9)))
    window = setup.windows[0]
    exact, _ = exact_window_spectra(
        nonlinear, setup.sgrid, omega, tables.k2, (window,), bins=np.array([b])
    )
    errors = [
        abs(_padded_energy(nonlinear, setup, tables.k2, window, b, pad)
            - exact[0, b]) / exact[0, b]
        for pad in (4, 8, 16)
    ]  # fmt: skip
    # The pixel-area rendering converges at about first order in the pixel size.
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-3
    assert wrap_share(nonlinear) < 1e-6


def test_concentric_windows_are_each_their_own_disc(grid):
    # Holes in one mask share a centre (and their phase factors); each window is still
    # its own disc, and a larger disc collects more of a positive integrand.
    omega = np.array([5e15])
    k2 = (N_GLASS * omega / c) ** 2 + 0j
    dk = float(grid.kx[1] - grid.kx[0])
    state, _ = _gaussian_state(grid, omega, (dk, -dk), 4 * dk)
    small = _window(omega[0], 3.1 * dk, (0.4 * dk, 0.0))
    large = replace(small, holediam=2 * small.holediam)
    together = exact_window_spectra(state, grid, omega, k2, (small, large))
    # Equal to the rounding of the matrix product, which sums in a different order for
    # one row than for two.
    for iw, window in enumerate((small, large)):
        alone = exact_window_spectra(state, grid, omega, k2, (window,))
        assert_allclose(together[0][iw], alone[0][0], rtol=1e-14)
        assert_allclose(together[1][iw], alone[1][0], rtol=1e-14)
    assert together[0][1, 0] > together[0][0, 0] > 0.0


def test_a_bin_off_the_band_collects_nothing(grid):
    # Off the band the material wavenumber is zero: no component propagates, the
    # admittance is zero everywhere, and the flux-weighted integrals vanish.
    omega = np.array([5e15])
    dk = float(grid.kx[1] - grid.kx[0])
    state, _ = _gaussian_state(grid, omega, (0.0, 0.0), 4 * dk)
    window = _window(omega[0], 4 * dk, (0.0, 0.0))
    energy, axis = exact_window_spectra(
        state, grid, omega, np.zeros(1, dtype=complex), (window,), bins=np.array([0])
    )
    assert energy[0, 0] == 0.0 and axis[0, 0] == 0.0


def test_a_disc_reaching_the_nyquist_limit_is_named(grid):
    limit = np.pi / grid.delta_x
    omega = np.array([4e15, 6e15])
    # Centred at 0.6 pi/dx with radius 0.3 pi/dx at the first frequency, the disc
    # stays inside the grid there and reaches 1.35 pi/dx at the second.
    window = _window(omega[0], 0.3 * limit, (0.0, 0.6 * limit))
    assert nyquist_reach(grid, omega[:1], (window,)) is None
    reason = nyquist_reach(grid, omega, (window, window)) or ""
    assert reason.startswith("window 1's exact disc reaches")
    assert f"{2 * np.pi * c / omega[1] * 1e9:.1f} nm down" in reason
    # Frozen at the first frequency, the achromatic window never grows.
    frozen = replace(window, achromatic_wavelength=2 * np.pi * c / omega[0])
    assert nyquist_reach(grid, omega, (frozen,)) is None


def test_an_exact_window_over_an_input_hole_warns():
    # The TG arm through the hole at (+d, +d) reaches a window at zmask = 2 f_foc at
    # (2d, 2d), a disc of twice the hole's diameter: a window there overlaps it.
    over_arm = WindowSpec(holex=2 * D_HOLE, holey=2 * D_HOLE, holediam=1e-3, zmask=0.2)
    clear = WindowSpec(holex=-2 * D_HOLE, holey=-2 * D_HOLE, holediam=1e-3, zmask=0.2)
    with pytest.warns(WindowOverlapWarning, match="window 2 overlaps an input hole"):
        build_setup(tiny_config(exact_windows=True, windows=(clear, over_arm)))
    # The signal corner clears every arm, and without exact windows the arm's light
    # is collected, so neither warns (warnings are errors in this suite).
    build_setup(tiny_config(exact_windows=True, windows=(clear,)))
    build_setup(tiny_config(windows=(clear, over_arm)))
