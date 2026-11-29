# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The NumPy reference model: propagator, nonlinear term, Born signal, absorber."""

import dataclasses

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from pnps.absorber import band_edges, spectral_absorber
from pnps.bridge import bridge_tables, build_bridge
from pnps.reference import (
    admittance_weight,
    apply_linear,
    first_born_signal,
    linear_diagnostics,
    materials_tables,
    nonlinear_rhs,
    time_edge_fraction,
)
from pnps.simulate import delayed_input


@pytest.fixture(scope="module")
def tables(tiny_setup):
    return materials_tables(tiny_setup)


@pytest.fixture(scope="module")
def e0(tiny_setup):
    return delayed_input(tiny_setup, 1e-15)


def test_propagator_composes(tables, e0):
    # exp(L a) exp(L b) = exp(L (a + b)): the operator is diagonal, so only the
    # rounding of two exponentials against one separates them.
    twice = apply_linear(apply_linear(e0, tables, 1.5e-6), tables, 2.0e-6)
    once = apply_linear(e0, tables, 3.5e-6)
    assert np.max(np.abs(twice - once)) < 1e-13 * np.max(np.abs(once))


def test_propagator_is_lossy_or_conservative(tables, e0):
    # |exp(L z)| <= 1 everywhere: the absorber and evanescent decay only remove.
    later = apply_linear(e0, tables, 5e-6)
    assert np.sum(np.abs(later) ** 2) <= np.sum(np.abs(e0) ** 2)


def test_nonlinear_term_is_cubic_and_vanishes_without_chi3(tables, e0):
    base = nonlinear_rhs(e0, tables)
    assert_allclose(nonlinear_rhs(2 * e0, tables), 8 * base, rtol=1e-12, atol=0)
    silent = dataclasses.replace(tables, chi3=0.0)
    assert np.all(nonlinear_rhs(e0, silent) == 0.0)


def test_born_signal_scales_with_the_sixth_power_of_the_field(tables, e0):
    # The first-order signal field is cubic in the pump field, so its power goes
    # as the sixth power of the amplitude (the cube of the energy).
    weak = first_born_signal(e0, tables, 2e-6, n_nodes=8)
    strong = first_born_signal(2 * e0, tables, 2e-6, n_nodes=8)
    assert_allclose(strong, 64 * weak, rtol=1e-10, atol=1e-12 * strong.max())


def test_hard_band_limit_zeroes_the_inactive_bins(tables, e0, tiny_setup):
    limited = dataclasses.replace(tables, active=tiny_setup.tgrid.sidx)
    source = nonlinear_rhs(e0, limited)
    assert np.all(source[:, :, ~tiny_setup.tgrid.sidx] == 0.0)


def test_spectral_absorber_spares_the_band_and_refuses_no_budget(tiny_setup):
    tgrid, cfg = tiny_setup.tgrid, tiny_setup.cfg
    gamma, lap, gd_band = spectral_absorber(
        tgrid, cfg.thickness, 5e6, cfg.time_headroom
    )
    core = (tgrid.omega > tgrid.omega_min) & (tgrid.omega < tgrid.omega_max)
    # Zero on the physical band except where the lap budget bites, full strength
    # beyond the edge ramps.
    assert np.all(gamma[core & (gd_band == 0)] == 0.0)
    assert np.all(gamma[tgrid.omega > 1.1 * tgrid.omega_max] == 5e6)
    assert set(np.unique(gd_band)) <= {0.0, 1.0}
    # The whole is the band edges plus the lap budget's share, bit for bit, and the
    # share is the lap budget's alone: zero wherever it does not absorb.
    assert np.array_equal(gamma, band_edges(tgrid, 5e6) + lap)
    assert np.all(lap >= 0.0) and np.all(lap[gd_band == 0] == 0.0)
    assert np.any(lap[core] > 0.0)  # the tiny window is short for its band
    window = tgrid.nt * tgrid.delta_t
    with pytest.raises(ValueError, match="lap budget"):
        spectral_absorber(tgrid, cfg.thickness, 5e6, window / 2)


def test_diagnostics_are_consistent(tables, e0):
    diagnostics = linear_diagnostics(e0, tables)
    assert 0.0 <= diagnostics["gd_band_power"] <= 1.0
    assert diagnostics["absorb_omega"] >= 0.0
    assert diagnostics["absorb_k"] >= 0.0


def test_the_flux_weight_on_axis_is_the_index(tables):
    # At k_perp = 0 the admittance c k_z / omega is the refractive index on the band,
    # and zero off it (the tables' k^2 is zero there) and at omega <= 0.
    weight = admittance_weight(tables)[0, 0]
    omega = tables.omega
    band = (np.real(tables.k2) > 0) & (omega > 0)
    index = c * np.sqrt(np.real(tables.k2[band])) / omega[band]
    assert_allclose(weight[band], index, rtol=4 * np.finfo(float).eps)
    assert np.all(weight[~band] == 0.0)


def test_edge_fraction_detects_a_shift(tiny_setup, e0):
    tgrid = tiny_setup.tgrid
    shift = np.exp(1j * tgrid.omega * (tgrid.nt // 2 * tgrid.delta_t))
    assert time_edge_fraction(e0 * shift) > 1e3 * max(time_edge_fraction(e0), 1e-12)


def test_the_transverse_ramp_is_solprops(tiny_setup, tiny_zsave):
    # Re-derived here for the reference model, shape and designed strength; solprop's
    # safety ramp as the bridge's translated problem resolves it.
    with build_bridge(tiny_setup, tiny_zsave, 1.25e-6, backend="numpy_ref") as bridge:
        theirs = bridge_tables(bridge).gamma_k
    ours = materials_tables(tiny_setup).gamma_k
    assert ours is not None and theirs is not None
    # The strength carries optmat's index floor (about 1e-13) through the band's
    # smallest wavenumber; the two momentum axes agree to an ulp.
    assert_allclose(ours, theirs, rtol=1e-12, atol=0)
    # Zero inside 90 % of the band, the full rate at the corner.
    n = tiny_setup.sgrid.n
    assert ours[0, 0] == 0.0 and ours[n // 2, n // 2] == np.max(ours) > 0.0


def test_without_the_ramp_both_operators_carry_none(tiny_setup, tiny_zsave):
    # Switched off, the ramp is absent from both operators, not a zero-rate table.
    setup = dataclasses.replace(
        tiny_setup, cfg=dataclasses.replace(tiny_setup.cfg, transverse_absorber=False)
    )
    with build_bridge(setup, tiny_zsave, 1.25e-6, backend="numpy_ref") as bridge:
        assert bridge_tables(bridge).gamma_k is None
    assert materials_tables(setup).gamma_k is None


def test_the_evanescent_clamp_caps_the_decay(tables):
    # solprop caps the evanescent decay; with a cap the reference propagator decays
    # an evanescent element at the cap, not at |Im k_z|.
    capped = dataclasses.replace(tables, evanescent_clamp=200.0, gamma_k=None)
    e = np.ones((*capped.kperp2.shape, capped.omega.size), dtype=complex)
    dz = 1e-4
    out = apply_linear(e, capped, dz)
    # Off the band k^2 = 0, so every column but the axis is evanescent there.
    off = np.flatnonzero(np.real(capped.k2) == 0.0)[0]
    decay = 200.0 + capped.gamma_omega[off]
    assert_allclose(np.abs(out[0, 1, off]), np.exp(-decay * dz), rtol=1e-14)
