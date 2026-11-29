# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The flux measure: the axial admittance, its air value and the flux-keeping launch."""

import numpy as np
from numpy.testing import assert_allclose
from scipy.constants import c

from pnps.flux import air_admittance, axial_admittance, launch_factor

EPS = np.finfo(float).eps


def test_the_admittance_is_n_cos_theta_in_a_lossless_medium():
    # c k_z / omega = n cos(theta) with sin(theta) = c k_perp / (n omega).
    n, omega = 1.46, 2 * np.pi * c / 260e-9
    theta = np.linspace(0.0, 1.2, 7)
    kperp2 = (n * omega / c * np.sin(theta)) ** 2
    got = axial_admittance(np.array((n * omega / c) ** 2 + 0j), kperp2, omega)
    assert_allclose(np.real(got), n * np.cos(theta), rtol=64 * EPS, atol=EPS)
    assert np.all(np.imag(got) == 0.0)
    assert_allclose(air_admittance(kperp2 / n**2, omega), np.cos(theta), rtol=64 * EPS)


def test_the_launch_conserves_each_components_flux():
    # eta g^2 = eta_air: the flux of every component is the same on both sides of
    # the face, in a lossy medium too (eta is the real part of the admittance).
    rng = np.random.default_rng(20261102)
    omega = rng.uniform(2e15, 1.2e16, 500)
    k2 = (1.5 * omega / c) ** 2 * (1 + 1e-3j)
    kperp2 = (omega / c) ** 2 * rng.uniform(0.0, 1.5, omega.size)
    g = launch_factor(k2, kperp2, omega)
    eta = np.real(axial_admittance(k2, kperp2, omega))
    air = air_admittance(kperp2, omega)
    assert_allclose(eta * g**2, air, rtol=16 * EPS, atol=0)
    # Components air cannot carry are not launched.
    assert np.all(g[kperp2 >= (omega / c) ** 2] == 0.0)
