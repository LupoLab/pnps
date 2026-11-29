# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Planck-edged and achromatic windows, against the closed-form Planck taper."""

import math

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from pnps.beams import chromatic_mask
from pnps.bridge import bridge_tables, build_bridge
from pnps.extraction import WindowSpec, extract_observables
from pnps.kernels import APOD_PLANCK, profile_weight
from pnps.pulse import energy_prefactor
from pnps.reduce_numba import Reducer
from pnps.reference import operator_admittance
from pnps.setup import build_setup
from pnps.simulate import delayed_input
from pnps.statistics import statistics_refusal
from tests.helpers import D_HOLE, TEST_BACKEND, tiny_config

F_FOC = 0.1
PAD = 1.25


def _closed_form_taper(xc, x1, x2, x3, x4):
    """The Planck taper in closed form, written out independently of the package.

    Zero below ``x1``, rising to one at ``x2`` as ``1 / (1 + exp(a / (x - x1) +
    a / (x - x2)))`` with ``a = x2 - x1``, flat to ``x3`` and falling to zero at
    ``x4`` by the mirror image (McKechan, Robinson and Sathyaprakash, Class. Quantum
    Grav. 27, 084020 (2010)).
    """
    if xc < x1:
        return 0.0
    if x1 < xc < x2:
        return 1 / (1 + math.exp((x2 - x1) / (xc - x1) + (x2 - x1) / (xc - x2)))
    if x2 <= xc <= x3:
        return 1.0
    if x3 < xc < x4:
        return 1 / (1 + math.exp((x3 - x4) / (xc - x3) + (x3 - x4) / (xc - x4)))
    return 0.0


def _closed_form_planck(x, left0, left1, right1, right0):
    """The taper zero at ``left0`` and ``right0``, flat from ``left1`` to ``right1``."""
    x0 = (right0 + left0) / 2
    width = right0 - left0
    eps_left = abs(left1 - left0) / width
    eps_right = abs(right0 - right1) / width
    return _closed_form_taper(
        x - x0,
        -width / 2,
        -width / 2 * (1 - 2 * eps_left),
        width / 2 * (1 - 2 * eps_right),
        width / 2,
    )


@pytest.fixture(scope="module")
def grid():
    """A momentum axis and band covering the signal corner of the tiny setup."""
    setup = build_setup(tiny_config())
    band = setup.tgrid.sidx
    return setup.sgrid.kx, setup.tgrid.omega[band][::8]


def test_planck_kernel_is_the_masks_profile():
    radius = np.linspace(0.0, 2e-3, 401)
    kernel = [profile_weight(r, 2e-3, APOD_PLANCK, 0.5e-3) for r in radius]
    omega = np.array([2 * np.pi * c / 260e-9])
    k = radius * omega[0] / (c * F_FOC)
    mask = chromatic_mask(np.zeros(1), k, omega, 0, 0, 2e-3, F_FOC, "planck", 0.5e-3)
    assert_allclose(kernel, mask[0, :, 0], rtol=0, atol=4e-15)
    # Flat inside the hole, zero one width outside, half-way at the middle.
    assert mask[0, 180, 0] == 1.0 and mask[0, 320, 0] == 0.0
    assert mask[0, 250, 0] == pytest.approx(0.5, abs=1e-14)


def test_planck_edge_is_the_closed_form_chromatic_disc(grid):
    # At each frequency the window is flat to k_hole = (omega/c)(holediam/2)/f_foc
    # about k_c = (omega/c)(xc, yc)/f_foc and zero by pad k_hole -- a mask hole of
    # radius holediam/2 with a Planck edge of width (pad - 1) holediam/2 outside it.
    kx, omega = grid
    holediam = 1e-3
    ours = chromatic_mask(
        kx, kx, omega, -D_HOLE, -D_HOLE, holediam, F_FOC, "planck",
        (PAD - 1) * holediam / 2,
    )  # fmt: skip
    theirs = np.zeros_like(ours)
    for iw, w in enumerate(omega):
        kc = w / c * -D_HOLE / F_FOC
        khole = w / c * (holediam / 2) / F_FOC
        for iy, ky in enumerate(kx):
            for ix, kxv in enumerate(kx):
                kappa = math.hypot(ky - kc, kxv - kc)
                theirs[iy, ix, iw] = _closed_form_planck(
                    kappa, -khole, -khole, khole, PAD * khole
                )
    assert np.max(theirs) == 1.0 and np.count_nonzero(theirs) > 0
    # One formula on mask-plane and on momentum radii: rounding of the mapping.
    assert_allclose(ours, theirs, rtol=0, atol=1e-12)


def test_achromatic_planck_is_the_closed_form_fixed_disc(grid):
    # The same momentum-space disc for every frequency. Frozen
    # at a reference wavelength, a hole at mask-plane centre x and radius R is the
    # k-space disc centred at (omega_r / c) x / f_foc of radius (omega_r / c) R / f_foc.
    kx, omega = grid
    lam_ref = 260e-9
    k_ref = 2 * np.pi / lam_ref
    kxc, kwidth = k_ref * -D_HOLE / F_FOC, 2.5 / 20e-6
    radius = kwidth * F_FOC / k_ref
    ours = WindowSpec(
        holex=-D_HOLE, holey=-D_HOLE, holediam=2 * radius, zmask=F_FOC,
        apod="planck", apod_param=(PAD - 1) * radius, achromatic_wavelength=lam_ref,
    )  # fmt: skip
    omega_map = np.where(omega > 0, 2 * np.pi * c / lam_ref, omega)
    mask = chromatic_mask(
        kx, kx, omega_map, ours.holex, ours.holey, ours.holediam, ours.zmask,
        "planck", float(ours.apod_param or 0.0),
    )  # fmt: skip
    kappa = np.hypot(kx[:, None] - kxc, kx[None, :] - kxc)
    theirs = np.vectorize(
        lambda k: _closed_form_planck(k, -kwidth, -kwidth, kwidth, PAD * kwidth)
    )(kappa)
    for iw in range(len(omega)):
        assert_allclose(mask[:, :, iw], theirs, rtol=0, atol=1e-12)


@pytest.mark.parametrize("achromatic", [None, 260e-9])
def test_reducer_matches_the_reference_for_planck_windows(achromatic, tiny_zsave):
    windows = tuple(
        WindowSpec(
            -D_HOLE,
            -D_HOLE,
            diam,
            F_FOC,
            "planck",
            0.3e-3,
            "amplitude",  # a Planck edge lies outside the hole: a filter, not a weight
            achromatic_wavelength=achromatic,
        )
        for diam in (1e-3, 2e-3)
    )
    setup = build_setup(tiny_config(windows=windows))
    with build_bridge(setup, tiny_zsave, 1.25e-6, backend=TEST_BACKEND) as bridge:
        assert bridge.reduction == "host"  # solprop refuses both options
        field = [f.copy() for _, f in bridge.march(delayed_input(setup, 0.0))][-1]
        tables = bridge_tables(bridge)
    reducer = Reducer(
        tables, setup.sgrid.kx, setup.windows,
        energy_prefactor(setup.tgrid, setup.sgrid), False, setup.signal_region,
    )  # fmt: skip
    obs = reducer.reduce(field)
    kx, omega = setup.sgrid.kx, setup.tgrid.omega
    i_win, i_re, _ = extract_observables(
        field, kx, kx, omega, setup.windows, admittance=operator_admittance(tables)
    )
    # A summation bound over the n^2 nt elements, as for the other profiles.
    bound = max(1e-12, 4 * field.size * np.finfo(float).eps)
    for got, want in ((obs.i_omega_win, i_win), (obs.i_omega_reimaged, i_re)):
        peak = np.max(want, axis=-1, keepdims=True)
        assert np.max(np.abs(got - want) / peak) <= bound
    assert np.max(i_win) > 0


def test_solprop_refuses_planck_and_achromatic_windows():
    planck = (WindowSpec(-D_HOLE, -D_HOLE, 1e-3, F_FOC, "planck", 0.3e-3),)
    achromatic = (
        WindowSpec(-D_HOLE, -D_HOLE, 1e-3, F_FOC, "rcos", 0.2e-3, "quadrature", 260e-9),
    )
    assert "planck" in (statistics_refusal(planck) or "")
    assert "achromatic" in (statistics_refusal(achromatic) or "")
