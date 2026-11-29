# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The fused host reduction against the NumPy reference reductions."""

import dataclasses

import numba
import numpy as np
import pytest

from pnps.bridge import bridge_tables, build_bridge
from pnps.extraction import extract_observables
from pnps.observables import inner_half_width
from pnps.pulse import energy_prefactor
from pnps.reduce_numba import Reducer
from pnps.reference import (
    admittance_weight,
    linear_diagnostics,
    operator_admittance,
    time_edge_fraction,
)
from pnps.simulate import delayed_input
from tests.helpers import TEST_BACKEND


def _alias(field, weight, kx):
    """The aliasing reading by NumPy: the energy outside the inner box, a share."""
    half = inner_half_width(kx)
    inside = (-half < kx) & (kx <= half)
    box = inside[:, None, None] & inside[None, :, None]
    power = weight * np.abs(field) ** 2
    return 1.0 - float(np.sum(np.where(box, power, 0.0))) / float(np.sum(power))


@pytest.fixture(scope="module")
def plane(tiny_setup):
    """A propagated plane (z = 5 um, tau = 3 fs) and the configured operator."""
    zsave = np.array([0.0, 5e-6])
    with build_bridge(tiny_setup, zsave, 1.25e-6, backend=TEST_BACKEND) as bridge:
        fields = [
            field.copy() for _, field in bridge.march(delayed_input(tiny_setup, 3e-15))
        ]
        tables = bridge_tables(bridge)
    return fields[-1], tables


def _reducer(setup, tables, edge=True):
    return Reducer(
        tables,
        setup.sgrid.kx,
        setup.windows,
        energy_prefactor(setup.tgrid, setup.sgrid),
        edge,
        setup.signal_region,
    )


def _peak_relative(got, want):
    """Worst deviation over each spectrum, relative to that spectrum's peak."""
    peak = np.max(np.abs(want), axis=-1, keepdims=True)
    return float(np.max(np.abs(got - want) / np.where(peak > 0, peak, np.inf)))


def test_reduction_matches_the_reference_reductions(tiny_setup, plane, record_property):
    field, tables = plane
    obs = _reducer(tiny_setup, tables).reduce(field)
    kx, omega = tiny_setup.sgrid.kx, tiny_setup.tgrid.omega
    i_win, i_re, i_full = extract_observables(
        field, kx, kx, omega, tiny_setup.windows,
        admittance=operator_admittance(tables),
    )  # fmt: skip
    diagnostics = linear_diagnostics(field, tables)
    weight = admittance_weight(tables)
    energy = energy_prefactor(tiny_setup.tgrid, tiny_setup.sgrid) * np.sum(
        weight * np.abs(field) ** 2
    )
    # The reductions run over n^2 nt elements in a different order from the
    # reference, so Higham's summation bound n_total eps (eq. 4.4), with a factor
    # 4 for the products feeding each term, is the budget; 1e-12 floors it for the
    # spectra whose sums are short.
    n_total = field.size
    bound = max(1e-12, 4 * n_total * np.finfo(float).eps)
    deviations = {
        "i_omega_win": _peak_relative(obs.i_omega_win, i_win),
        "i_omega_reimaged": _peak_relative(obs.i_omega_reimaged, i_re),
        "i_omega_full": _peak_relative(obs.i_omega_full, i_full),
        "energy": abs(obs.energy / energy - 1),
        "i_omega_beam": _peak_relative(
            obs.i_omega_beam, np.sum(weight * np.abs(field) ** 2, axis=(0, 1))
        ),
        "absorb_omega": abs(obs.absorb_omega / diagnostics["absorb_omega"] - 1),
        "absorb_lap": abs(obs.absorb_lap / diagnostics["absorb_lap"] - 1),
        "absorb_k": abs(obs.absorb_k / diagnostics["absorb_k"] - 1),
        "gd_band_power": abs(obs.gd_band_power / diagnostics["gd_band_power"] - 1),
        "alias_fraction": abs(obs.alias_fraction / _alias(field, weight, kx) - 1),
        "edge_fraction": abs(obs.edge_fraction / time_edge_fraction(field) - 1),
    }
    for name, deviation in deviations.items():
        record_property(
            "test_reduction_matches_the_reference_reductions",
            f"reduction vs reference {name}: {deviation:.2e} (bound {bound:.1e})",
        )
        assert deviation <= bound, (name, deviation, bound)
    # And it must actually be computing something: a reduction returning the
    # reference's zeros would pass every bound above.
    assert max(deviations.values()) > 0.0
    # The transverse ramp acts on this grid, because the tiny grid is smaller than
    # the sizing rule asks.
    assert obs.absorb_k > 0.0


def test_reduction_is_bitwise_repeatable_and_thread_count_invariant(tiny_setup, plane):
    # The two-stage reduction sums over transverse rows in index order precisely
    # so that the answer does not depend on how many threads were available.
    field, tables = plane
    reducer = _reducer(tiny_setup, tables)
    original = numba.get_num_threads()
    try:
        results = []
        for threads in (1, max(2, min(4, original))):
            numba.set_num_threads(threads)
            results.append(reducer.reduce(field))
            results.append(reducer.reduce(field))
    finally:
        numba.set_num_threads(original)
    for other in results[1:]:
        for name in results[0]._fields:
            a, b = getattr(results[0], name), getattr(other, name)
            if name == "edge_fraction":
                # The blocked scipy transform's own threads may split a row
                # differently; the ratio stays within rounding.
                assert abs(a / b - 1) < 1e-13
            else:
                assert np.array_equal(a, b), name


def test_edge_diagnostic_off_reports_nan(tiny_setup, plane):
    field, tables = plane
    obs = _reducer(tiny_setup, tables, edge=False).reduce(field)
    assert np.isnan(obs.edge_fraction)


def test_edge_diagnostic_detects_light_at_the_window_edges(tiny_setup, plane):
    field, tables = plane
    reducer = _reducer(tiny_setup, tables)
    centred = reducer.reduce(field).edge_fraction
    # Shift the whole field by half the window: the pulse lands on the edges.
    tgrid = tiny_setup.tgrid
    shift = np.exp(1j * tgrid.omega * (tgrid.nt // 2 * tgrid.delta_t))
    shifted = reducer.reduce(np.ascontiguousarray(field * shift)).edge_fraction
    assert shifted > 1e3 * max(centred, 1e-12)


def test_reducer_refuses_a_misshapen_field_and_mixed_windows(tiny_setup, plane):
    field, tables = plane
    with pytest.raises(ValueError, match="shape"):
        _reducer(tiny_setup, tables).reduce(field[:, :, :8])
    moved = dataclasses.replace(tiny_setup.windows[1], zmask=0.2)
    with pytest.raises(ValueError, match="differ only in diameter"):
        Reducer(
            tables,
            tiny_setup.sgrid.kx,
            (tiny_setup.windows[0], moved),
            1.0,
            False,
            tiny_setup.signal_region,
        )


def test_quadrature_reduction_matches_the_reference(tiny_setup, plane):
    # The quadrature weighting takes its own branch through the kernel.
    field, tables = plane
    windows = tuple(
        dataclasses.replace(w, apod="rcos", apod_param=0.2e-3, weighting="quadrature")
        for w in tiny_setup.windows
    )
    reducer = Reducer(
        tables,
        tiny_setup.sgrid.kx,
        windows,
        energy_prefactor(tiny_setup.tgrid, tiny_setup.sgrid),
        False,
        tiny_setup.signal_region,
    )
    obs = reducer.reduce(field)
    kx, omega = tiny_setup.sgrid.kx, tiny_setup.tgrid.omega
    i_win, i_re, _ = extract_observables(
        field, kx, kx, omega, windows, admittance=operator_admittance(tables)
    )
    # As in the amplitude case: a summation bound over the n^2 nt elements.
    bound = max(1e-12, 4 * field.size * np.finfo(float).eps)
    assert _peak_relative(obs.i_omega_win, i_win) <= bound
    assert _peak_relative(obs.i_omega_reimaged, i_re) <= bound
    assert np.max(obs.i_omega_win) > 0.0
