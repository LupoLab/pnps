# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The bridge to solprop: grids, operator pinning, schedule, provenance, reuse."""

import dataclasses
import inspect
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c, epsilon_0
from solprop import __version__
from solprop.exceptions import BackendError, BoundaryWarning
from solprop.grid import EnvelopeGrid, FreeGrid

from pnps import bridge as bridge_module
from pnps.bridge import (
    BOUNDARY_CHECK,
    bridge_tables,
    build_bridge,
    check_grid_rule,
    peak_kerr_rate,
)
from pnps.exceptions import ConfigError, EngineError, GridRuleError
from pnps.io_h5 import ENGINE_KEYS
from pnps.materials import silica_index
from pnps.reference import materials_tables
from pnps.setup import Config, build_setup
from pnps.simulate import delayed_input, run_delay_point
from tests.helpers import TEST_BACKEND, sd_config, tiny_config

H = 0.625e-6  # a step the bridge tests can afford; accuracy is not tested here


@pytest.fixture(scope="module")
def bridge(tiny_setup, tiny_zsave):
    with build_bridge(tiny_setup, tiny_zsave, H, backend=TEST_BACKEND) as built:
        yield built


def test_grids_reproduce_this_packages_sampling(bridge, tiny_setup):
    # Rebuilding the check on the bridge's own grids must pass, and the band mask
    # must be the very same bins as sidx.
    check_grid_rule(tiny_setup, bridge.grid, bridge.space)
    assert np.array_equal(np.asarray(bridge.grid.active_mask), tiny_setup.tgrid.sidx)
    assert np.all(np.asarray(bridge.space.window) == 1.0)  # no transverse collar


def test_grid_rule_names_the_divergence(bridge, tiny_setup):
    cfg = tiny_setup.cfg
    longer = EnvelopeGrid.from_limits(
        cfg.thickness, cfg.lam0, cfg.lam_lims, 2 * cfg.trange, thg=False
    )
    with pytest.raises(GridRuleError, match="n_t"):
        check_grid_rule(tiny_setup, longer, bridge.space)
    wider = FreeGrid(2 * cfg.r_max, cfg.n_transverse, 2 * cfg.r_max, cfg.n_transverse)
    with pytest.raises(GridRuleError, match="k_x"):
        check_grid_rule(tiny_setup, bridge.grid, wider)


MODELS = {"default": {}, "absorbing": {"absorption": True}}


@pytest.mark.parametrize("model", sorted(MODELS))
def test_configured_operator_is_this_packages_operator(model, tiny_zsave):
    # Phase-0 identities, re-checked on every build of the configured tables.
    setup = build_setup(tiny_config(**MODELS[model]))
    with build_bridge(setup, tiny_zsave, H, backend=TEST_BACKEND) as bridge:
        ours, theirs = materials_tables(setup), bridge_tables(bridge)
    band = setup.tgrid.sidx
    # The index through two implementations, on frequency axes one ulp apart:
    # optmat's fit carries its rounding floor (about 1e-13 in n, so 2e-13 in k^2;
    # measured 1.8e-13).
    rtol = 4e-13
    assert_allclose(np.real(theirs.k2[band]), np.real(ours.k2[band]), rtol=rtol)
    if model == "absorbing":
        # The absorption is carried too (Im k^2 > 0 is loss at the blue edge).
        assert_allclose(np.imag(theirs.k2[band]), np.imag(ours.k2[band]), rtol=rtol)
        assert np.max(np.imag(ours.k2[band])) > 0.0
    else:
        # A lossless slab, in both implementations.
        assert np.all(np.imag(theirs.k2) == 0.0)
        assert np.all(np.imag(ours.k2) == 0.0)
    assert np.all(theirs.k2[~band] == 0.0)
    # The pinned frame: beta0 + beta1 (omega - omega0) against beta1 omega +
    # beta0_ref, one rounding of a sum of two 1e7-sized terms.
    assert_allclose(theirs.frame, ours.frame, rtol=4e-15)
    # chi3 is handed to solprop unchanged.
    assert theirs.chi3 == ours.chi3
    assert_allclose(theirs.gamma_omega, ours.gamma_omega, rtol=0, atol=0)
    assert theirs.evanescent_clamp == 200.0


def test_input_is_handed_over_verbatim(bridge, tiny_setup):
    # Same raw-DFT convention and column order: the z = 0 plane solprop hands
    # back is the formed input, bit for bit.
    e0 = delayed_input(tiny_setup, 2e-15)
    z, field = bridge.march(e0)[0]
    assert z == 0.0
    assert np.array_equal(field, e0)


@pytest.mark.parametrize("tau", [None, 0.0])
def test_the_formed_input_is_freed_before_the_march(
    bridge, tiny_setup, monkeypatch, tau
):
    # solprop copies the input into its state; from then on neither the bridge nor
    # the runner may keep it alive, or it would sit beside every plane the host
    # reduces. The caller passes it without keeping it, as run_delay_point does;
    # both ways of naming it (a digest, or the delay) let it go.
    assert bridge.reduction == "host"
    formed: list[weakref.ref] = []

    def form() -> np.ndarray:
        e0 = delayed_input(tiny_setup, 0.0)
        formed.append(weakref.ref(e0))
        return e0

    freed: list[bool] = []
    reduce = bridge.reducer.reduce

    def watched(field):
        freed.append(formed[0]() is None)
        return reduce(field)

    monkeypatch.setattr(bridge.reducer, "reduce", watched)
    # Past the test session's type hook, whose checking wrapper holds a call's
    # arguments for as long as the call runs, as a user's process has no such hook.
    inspect.unwrap(type(bridge).observations)(bridge, form(), tau=tau)
    assert len(freed) == len(bridge.zsave)
    assert all(freed)


def test_one_bridge_serves_many_delay_points_bitwise(bridge, tiny_setup, tiny_zsave):
    # A replayed schedule is bit-reproducible, and set_initial replaces the state
    # completely: a delay point run after another equals the same point run first
    # on a fresh bridge.
    first = run_delay_point(bridge, -2e-15)
    run_delay_point(bridge, 3e-15)
    again = run_delay_point(bridge, -2e-15)
    with build_bridge(tiny_setup, tiny_zsave, H, backend=TEST_BACKEND) as fresh:
        alone = run_delay_point(fresh, -2e-15)
    for key, value in first.items():
        assert np.array_equal(value, again[key], equal_nan=True), key
        assert np.array_equal(value, alone[key], equal_nan=True), key


def test_every_save_plane_is_a_schedule_edge(bridge, tiny_zsave):
    edges = bridge.schedule.edges
    for z in tiny_zsave[tiny_zsave > 0]:
        assert np.min(np.abs(edges - z)) <= 4 * np.finfo(float).eps * z
    assert bridge.schedule.max_step <= H * (1 + 1e-12)


def test_metadata_records_the_engine(bridge):
    meta = bridge.metadata
    assert tuple(meta) == ENGINE_KEYS
    assert meta["backend"] == f"solprop:{bridge.backend.name}@{__version__}"
    assert meta["stepper"] == "solprop-rk4ip-lowstorage"  # the default stepper
    assert meta["pnps_engine"] == "solprop"
    assert meta["solprop_tableau"] == "RK4IP"  # the default stepper's
    assert meta["frame_pinned"] == 1
    assert meta["gamma_k_applied"] == 1  # the transverse ramp, on by default
    assert meta["evanescent_clamp"] == 200.0
    assert meta["reduction"] == "host"
    assert meta["index_model"] == "optmat"


def test_bridge_refuses_invalid_save_positions_and_steps(tiny_setup):
    with pytest.raises(ValueError, match="increasing"):
        build_bridge(tiny_setup, np.array([0.0, 2e-6, 1e-6]), H)
    with pytest.raises(ValueError, match="at or after z = 0"):
        build_bridge(tiny_setup, np.array([-1e-6, 1e-6]), H)
    with pytest.raises(ValueError, match="after z = 0"):
        build_bridge(tiny_setup, np.array([0.0]), H)
    with pytest.raises(ValueError, match="h_target"):
        build_bridge(tiny_setup, np.array([0.0, 1e-6]), 0.0)


def test_march_refuses_a_misshapen_input(bridge):
    with pytest.raises(ValueError, match="field0"):
        bridge.march(np.zeros((4, 4, 4), dtype=complex))


def test_unknown_backend_is_solprops_error(tiny_setup):
    with pytest.raises(BackendError, match="is not a backend"):
        build_bridge(tiny_setup, np.array([0.0, 1e-6]), H, backend="banana")


def test_metadata_records_the_dopri5_tableau(tiny_zsave):
    # Regression: the tableau was recorded as DOPRI5 whichever stepper ran.
    setup = build_setup(tiny_config(stepper="dopri5"))
    with build_bridge(setup, tiny_zsave, H, backend=TEST_BACKEND) as built:
        assert built.metadata["stepper"] == "solprop-erk-dopri5-fixed"
        assert built.metadata["solprop_tableau"] == "DOPRI5"


def test_grid_rule_names_a_moved_band_and_frequency_axis(bridge, tiny_setup):
    grid = bridge.grid

    class MovedBand(type(grid)):
        @property
        def active_mask(self):
            return ~np.asarray(super().active_mask)

    fields = {f.name: getattr(grid, f.name) for f in dataclasses.fields(grid) if f.init}
    with pytest.raises(GridRuleError, match="active band"):
        check_grid_rule(tiny_setup, MovedBand(**fields), bridge.space)
    shifted = dataclasses.replace(grid, omega=np.asarray(grid.omega) * (1 + 1e-9))
    with pytest.raises(GridRuleError, match="frequency axis"):
        check_grid_rule(tiny_setup, shifted, bridge.space)


def test_grid_rule_names_a_transverse_sample_count(bridge, tiny_setup):
    cfg = tiny_setup.cfg
    finer = FreeGrid(
        2 * cfg.r_max, 2 * cfg.n_transverse, 2 * cfg.r_max, cfg.n_transverse
    )
    with pytest.raises(GridRuleError, match="samples"):
        check_grid_rule(tiny_setup, bridge.grid, finer)


@pytest.mark.parametrize(
    "zsave",
    [
        np.zeros((2, 2)),
        np.array([0.0, 2e-6, 1e-6]),
        np.array([-1e-6, 1e-6]),
        np.zeros(1),
    ],
)
def test_build_bridge_refuses_bad_save_positions(tiny_setup, zsave):
    with pytest.raises(ConfigError, match="zsave"):
        build_bridge(tiny_setup, zsave, H, backend=TEST_BACKEND)


def test_a_solprop_reduction_without_its_spec_is_an_engine_error(bridge, tiny_setup):
    broken = dataclasses.replace(bridge, reduction="solprop", stats_spec=None)
    with pytest.raises(EngineError, match="without its spec"):
        broken.observations(delayed_input(tiny_setup, 0.0))


def test_the_transverse_edge_is_watched(tiny_zsave):
    # On by default: the tiny grid, a quarter of the sizing rule's, launches 7.8e-4
    # of its energy into the outer 5 % of the grid, which solprop's monitor reports.
    # Steps shorter than L/16, the monitor's read spacing, so that it reads every one.
    setup = build_setup(tiny_config(transverse_monitor=True))
    step = setup.cfg.thickness / 20
    with build_bridge(setup, tiny_zsave, step, backend=TEST_BACKEND) as bridge:
        assert bridge.settings.boundary_check is BOUNDARY_CHECK
        with pytest.warns(BoundaryWarning, match="outer 5%"):
            run_delay_point(bridge, 0.0)
    assert Config.transverse_monitor  # the default
    # The time window is left to the lap budget: no guard occupancy can warn.
    assert BOUNDARY_CHECK.budget * BOUNDARY_CHECK.stop_factor >= 1.0


def test_a_plane_without_its_field_is_an_engine_error():
    # A host reduction needs the field; a plane saved without it is refused by name.
    # Past the test session's type hook, which would refuse the stand-in plane.
    plane = SimpleNamespace(z=2.5e-6, field=None)
    with pytest.raises(EngineError, match="without its field"):
        inspect.unwrap(bridge_module._field_of)(plane)


def test_the_host_reduction_asks_solprop_for_no_statistics(bridge, tiny_setup):
    # Without a spec solprop would form its route's default statistics at every
    # plane, which the host reduction never reads.
    assert bridge.reduction == "host"
    stats: list[list[str]] = []
    bridge._run(
        [delayed_input(tiny_setup, 0.0)],
        lambda _, plane: stats.append(sorted(plane.stats)),
        tau=0.0,
    )
    assert stats == [[] for _ in bridge.zsave]


# --- the photon-number guard -----------------------------------------------------


def _measured_kerr_rate(setup, field):
    """``k0 n2 I`` at the peak of a state's field, by transforming it to (y, x, t)."""
    peak = float(np.max(np.abs(np.fft.ifftn(field)) ** 2))
    omega0 = 2 * np.pi * c / setup.cfg.lam0
    n0 = float(np.real(silica_index(np.array([omega0]))[0]))
    return omega0 / c * setup.n2 * n0 * epsilon_0 * c / 2 * peak


@pytest.mark.parametrize("make", [tiny_config, sd_config])
def test_peak_kerr_rate_is_the_formed_inputs_peak(make):
    # The arms' on-axis amplitudes summed coherently: a transform-limited input at
    # zero delay attains it, up to reading the admittance n cos(theta) as n, theta^2/2
    # at the holes' outer edge (13 mrad in the slab): 9e-5 (measured 5e-5 and 2e-5).
    setup = build_setup(make())
    measured = _measured_kerr_rate(setup, delayed_input(setup, 0.0))
    assert_allclose(peak_kerr_rate(setup), measured, rtol=9e-5)
    # A delayed test arm no longer overlaps the gates at the peak: still bounded.
    assert _measured_kerr_rate(setup, delayed_input(setup, 3e-15)) < peak_kerr_rate(
        setup
    )


def test_peak_kerr_rate_is_linear_in_the_energy():
    rates = [peak_kerr_rate(build_setup(tiny_config(energy=e))) for e in (1e-8, 1e-7)]
    assert_allclose(rates[1], 10 * rates[0], rtol=1e-12)  # intensity is energy-linear


def test_the_march_allowance_is_quadratic_in_the_kerr_rate(bridge, tiny_setup):
    # Two planes 2.5 um apart, four steps of H between them: the allowance is the
    # march coefficient times (kerr_rate H)^2 per step, plus rounding far below it.
    assert bridge.kerr_rate == peak_kerr_rate(tiny_setup)
    march = bridge_module._MARCH_PHOTON_COEFFICIENT * 4 * (bridge.kerr_rate * H) ** 2
    allowance = bridge.photon_allowance(0.0, 2.5e-6)
    assert march < allowance < march + 1e-11
    assert bridge.photon_allowance(0.0, 5e-6) > allowance  # twice the steps


def test_a_linear_bridge_is_allowed_only_rounding(tiny_setup, tiny_zsave):
    with build_bridge(
        tiny_setup, tiny_zsave, H, backend=TEST_BACKEND, nonlinear=False
    ) as linear:
        assert linear.kerr_rate == 0.0
        # Fifteen transforms per step of 4e5 points and two sums of them, in eps.
        assert 0.0 < linear.photon_allowance(0.0, 5e-6) < 1e-11
