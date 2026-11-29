# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The beam layouts: the self-diffraction holes, signal region and signal.

The end-to-end rungs mirror the TG ladder's (``tests/test_ladder.py``) on the
self-diffraction layout: the emergent field, isolated at field level, against the
first-Born quadrature projected onto the self-diffraction region, and the signal's
position against ``2 k_E - k_G``.
"""

from functools import cache

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c

from pnps.beams import beamlets_from_fields, build_beamlet_fields
from pnps.bridge import build_bridge
from pnps.exceptions import ConfigError, InstrumentError
from pnps.extraction import WindowSpec, extract_observables
from pnps.form_input import beamlet_diagnostics, form_arm, form_input
from pnps.geometry import (
    check_geometry,
    input_layout,
    region_mask,
    signal_centre,
    signal_region,
)
from pnps.grids import optimal_spatial_grid
from pnps.io_h5 import scan_grid_metadata
from pnps.memory import memory_budget
from pnps.pulse import energy_prefactor
from pnps.reduce_numba import Reducer
from pnps.reference import (
    apply_linear,
    first_born_signal,
    materials_tables,
    operator_admittance,
)
from pnps.setup import build_setup
from pnps.simulate import delayed_input, run_delay_point
from tests.helpers import SD_SIGNAL, TEST_BACKEND, medium, sd_config, tiny_config

#: The tiny configuration's centre-to-centre hole spacing, m.
SPACING = 2e-3

#: The step of the field-level rungs, the TG ladder's certified one.
H_FINE = 0.3125e-6
EPS = float(np.finfo(float).eps)


@pytest.fixture(scope="module")
def sd_setup():
    """Return the tiny self-diffraction setup."""
    return build_setup(sd_config())


# --- The layout --------------------------------------------------------------


def test_the_self_diffraction_holes_straddle_the_axis():
    holes, weights = input_layout("sd", 1e-3, 1e-3)
    assert holes[0].tolist() == [-SPACING / 2, 0.0]  # the probe
    assert holes[2].tolist() == [SPACING / 2, 0.0]  # the gate, which is delayed
    assert weights.tolist() == [1.0, 0.0, 1.0]
    # The signal 2 k_E - k_G, one slot beyond the probe.
    assert signal_centre("sd", 1e-3, 1e-3) == (2 * holes[0, 0] - holes[2, 0], 0.0)


def test_the_boxcar_signal_closes_the_three_holes():
    (g1, g2, test), weights = input_layout("tg", 1e-3, 1e-3)
    assert weights.tolist() == [1.0, 1.0, 1.0]
    assert np.array_equal(test - g1 + g2, signal_centre("tg", 1e-3, 1e-3))


def test_the_boxcar_region_is_the_stored_negative_quadrant(tiny_setup):
    kx = tiny_setup.sgrid.kx
    inside = region_mask(tiny_setup.signal_region, kx, kx)
    n = len(kx)
    want = np.zeros_like(inside)
    want[n // 2 :, n // 2 :, :] = True
    assert np.array_equal(inside, want)


def test_the_self_diffraction_region_ends_at_the_bisector():
    omega = np.array([-1.0, 0.0, 5e15, 7e15])
    region = signal_region("sd", omega, 0.1, 1e-3, 1e-3)
    # Mask-plane x = -s, midway between the signal and the probe, at each frequency.
    assert_allclose(region.kx_max[2:], -SPACING * omega[2:] / (c * 0.1), rtol=1e-15)
    assert np.all(region.kx_max[:2] == -np.inf)
    assert np.all(region.ky_max == np.inf)
    # Inside air's light cone, which solprop's half-plane aperture also keeps to.
    assert_allclose(region.kperp2_max[2:], (omega[2:] / c) ** 2, rtol=1e-15)


def test_an_unknown_geometry_is_refused_everywhere():
    with pytest.raises(ConfigError, match="geometry"):
        check_geometry("boxcar")
    # Set behind the dataclass's back: the annotation already refuses it under test.
    cfg = tiny_config()
    object.__setattr__(cfg, "geometry", "boxcar")
    with pytest.raises(ConfigError, match="geometry"):
        build_setup(cfg)
    with pytest.raises(ConfigError, match="geometry"):
        optimal_spatial_grid(0.1, 1e-3, 1e-3, 143e-9, 600e-9, geometry="boxcar")


def test_the_grid_sizing_follows_the_layout():
    args = (0.1, 1e-3, 1e-3, 143e-9, 600e-9)
    r_tg, n_tg = optimal_spatial_grid(*args)
    r_sd, n_sd = optimal_spatial_grid(*args, geometry="sd")
    # Real-space containment is the same; the momentum bound is 3.5 mm (the signal's
    # outer edge) against TG's 3 x 1.5 mm, so SD needs no more samples.
    assert r_sd == r_tg
    assert n_sd <= n_tg
    assert n_sd > 0


# --- The input ---------------------------------------------------------------


@pytest.mark.parametrize("tau", [0.0, 3e-15])
def test_the_former_forms_the_two_beam_input(sd_setup, tau):
    cfg = sd_setup.cfg
    e_probe, e_none, e_gate = build_beamlet_fields(
        sd_setup.tgrid, sd_setup.sgrid, cfg.beam, sd_setup.e_omega_input,
        cfg.energy, cfg.mask_diam, cfg.mask_spacing, cfg.apod, cfg.apod_param,
        geometry="sd", **medium(sd_setup),
    )  # fmt: skip
    assert not np.any(e_none)
    want = e_probe + e_gate * np.exp(1j * sd_setup.tgrid.omega * tau)
    got = form_input(sd_setup.former, tau)
    # As for TG (tests/test_form_input.py): a few ulps of the peak.
    assert np.max(np.abs(got - want)) <= 8 * np.finfo(float).eps * np.max(np.abs(want))
    diagnostics = beamlet_diagnostics(sd_setup.former, sd_setup.tgrid, sd_setup.sgrid)
    reference = beamlets_from_fields(
        e_probe, e_none, e_gate, sd_setup.tgrid, sd_setup.sgrid, **medium(sd_setup)
    )
    assert_allclose(
        diagnostics.delivered_energy, reference.delivered_energy, rtol=1e-13
    )
    assert_allclose(diagnostics.i_omega_beamlet, reference.i_omega_beamlet, rtol=1e-12)


def test_the_two_beams_are_mirror_images(sd_setup):
    # The symmetric layout cuts both beams from the same part of the illumination,
    # so they carry the same energy: SD's signal E^2 G* would not cancel an imbalance.
    probe = form_arm(sd_setup.former, "gate1")
    gate = form_arm(sd_setup.former, "test")
    assert_allclose(np.sum(np.abs(probe) ** 2), np.sum(np.abs(gate) ** 2), rtol=1e-12)


def test_self_diffraction_has_no_second_gate(sd_setup):
    with pytest.raises(InstrumentError, match="no 'gate2'"):
        form_arm(sd_setup.former, "gate2")


# --- The reduction -----------------------------------------------------------


def _sd_device_setup(**overrides):
    """The SD configuration with windows solprop accepts as apertures."""
    windows = tuple(
        WindowSpec(*SD_SIGNAL, diam, 0.1, "rcos", 0.2e-3, "quadrature")
        for diam in (1e-3, 2e-3)
    )
    return build_setup(sd_config(windows=windows, **overrides))


def test_self_diffraction_is_reduced_on_the_device():
    # The signal region is a half-plane of the mask, a solprop aperture row, so
    # "auto" takes solprop's statistics and no plane is copied out.
    setup = _sd_device_setup()
    zsave = np.array([5e-6])
    with build_bridge(setup, zsave, 1.25e-6, backend=TEST_BACKEND) as bridge:
        assert bridge.reduction == "solprop"
    budget = memory_budget(setup, zsave, 1.25e-6, backend=TEST_BACKEND)
    assert budget.plane_copy == 0


def test_solprop_and_the_host_agree_on_the_self_diffraction_signal():
    setup = _sd_device_setup(energy=1e-6)
    zsave, h, tau = np.array([0.0, 2.5e-6, 5e-6]), 0.625e-6, 2e-15
    results = {}
    for reduction in ("host", "solprop"):
        with build_bridge(
            setup, zsave, h, backend=TEST_BACKEND, reduction=reduction
        ) as bridge:
            results[reduction] = run_delay_point(bridge, tau)
    host, ours = results["host"], results["solprop"]
    # The same summation budget as the TG agreement (tests/test_statistics.py).
    n_total = setup.sgrid.n**2 * setup.tgrid.nt
    relative = (2 * n_total + 64) * np.finfo(float).eps
    for key in ("i_omega_full", "i_omega_beam", "energy"):
        assert_allclose(ours[key], host[key], rtol=relative, atol=0)
    # The signal emerges in the region: the comparison is not of zeros.
    assert np.all(host["i_omega_full"][0] == 0.0)
    assert host["i_omega_full"][-1].max() > 0.0


def test_the_host_keeps_to_the_light_cone_as_the_reference_does(sd_setup):
    # On these grids no column lies beyond air's light cone, so draw a cone inside
    # the grid: the reducer and the NumPy reference must cut it identically.
    rng = np.random.default_rng(3)
    n, nt = sd_setup.sgrid.n, sd_setup.tgrid.nt
    field = rng.normal(size=(n, n, nt)) + 1j * rng.normal(size=(n, n, nt))
    kx = sd_setup.sgrid.kx
    region = sd_setup.signal_region._replace(
        kperp2_max=np.full(nt, (0.5 * np.max(np.abs(kx))) ** 2)
    )
    tables = materials_tables(sd_setup)
    reducer = Reducer(
        tables, kx, sd_setup.windows,
        energy_prefactor(sd_setup.tgrid, sd_setup.sgrid), False, region,
    )  # fmt: skip
    _, _, want = extract_observables(
        field, kx, kx, sd_setup.tgrid.omega, sd_setup.windows, region,
        admittance=operator_admittance(tables),
    )  # fmt: skip
    got = reducer.reduce(field).i_omega_full
    assert np.max(want) > 0.0
    assert np.max(np.abs(got - want)) <= 4 * field.size * EPS * np.max(want)
    # And the cone removes something the half-plane alone would keep.
    unbounded = sd_setup.signal_region
    _, _, wider = extract_observables(
        field, kx, kx, sd_setup.tgrid.omega, sd_setup.windows, unbounded,
        admittance=operator_admittance(tables),
    )  # fmt: skip
    assert np.sum(wider) > 1.01 * np.sum(want)


@cache
def _sd_plane(energy: float) -> tuple[np.ndarray, np.ndarray]:
    """The tiny SD field at 5 um, at zero delay, and its input."""
    setup = build_setup(sd_config(energy=energy))
    e0 = delayed_input(setup, 0.0)
    with build_bridge(setup, np.array([5e-6]), H_FINE, backend=TEST_BACKEND) as b:
        ((_, field),) = [(z, f.copy()) for z, f in b.march(e0)]
    return field, e0


@pytest.mark.medium
def test_the_host_reduction_sums_the_self_diffraction_region(sd_setup):
    field, _ = _sd_plane(sd_setup.cfg.energy)
    tables = materials_tables(sd_setup)
    reducer = Reducer(
        tables,
        sd_setup.sgrid.kx,
        sd_setup.windows,
        energy_prefactor(sd_setup.tgrid, sd_setup.sgrid),
        False,
        sd_setup.signal_region,
    )
    obs = reducer.reduce(field)
    kx, omega = sd_setup.sgrid.kx, sd_setup.tgrid.omega
    i_win, _, i_full = extract_observables(
        field, kx, kx, omega, sd_setup.windows, sd_setup.signal_region,
        admittance=operator_admittance(tables),
    )  # fmt: skip
    # The same budget as the TG comparison (tests/test_reduce_numba.py).
    bound = 4 * field.size * np.finfo(float).eps
    assert np.max(np.abs(obs.i_omega_full - i_full)) <= bound * np.max(i_full)
    assert np.max(np.abs(obs.i_omega_win - i_win)) <= bound * np.max(i_win)


@pytest.mark.medium
def test_the_self_diffraction_signal_agrees_with_first_born(sd_setup, record_property):
    setup = build_setup(sd_config(energy=1e-9))
    field, e0 = _sd_plane(1e-9)
    tables = materials_tables(setup)
    kx = setup.sgrid.kx
    inside = region_mask(setup.signal_region, kx, kx)
    signal = np.where(inside, field - apply_linear(e0, tables, 5e-6), 0.0)
    marched = np.sum(np.abs(signal) ** 2, axis=(0, 1))
    born = first_born_signal(e0, tables, 5e-6, 48, region=inside)
    mask = born > 1e-4 * born.max()
    residual = float(np.max(np.abs(born - marched)[mask]) / born.max())
    record_property(
        "test_the_self_diffraction_signal_agrees_with_first_born",
        f"SD Born residual at 1e-9 J: {residual:.2e}",
    )
    # Measured 6.7e-5, against TG's 1.7e-4 at the same energy; the TG rung's 5e-3
    # still catches an order-one error in the layout, the region or the coupling.
    assert residual < 5e-3

    # Where it lands: the power-weighted mask-plane centre of the emergent field in
    # the region is the signal's, -3s/2 on the x axis (measured -2.90 mm against
    # -3.00 mm; the region's edge at -s pulls it inwards a little).
    omega = setup.tgrid.omega
    to_mask = c * setup.cfg.beam.f_foc / np.where(omega > 0, omega, np.inf)
    weight = np.abs(signal) ** 2
    x_centre = np.sum(weight * kx[None, :, None] * to_mask) / weight.sum()
    y_centre = np.sum(weight * kx[:, None, None] * to_mask) / weight.sum()
    assert abs(x_centre / SD_SIGNAL[0] - 1) < 0.05
    assert abs(y_centre) < 1e-6 * SPACING


@pytest.mark.medium
def test_the_signal_slot_is_dark_at_the_entrance_then_lit():
    # As in the TG ladder's rung (vi): behind compact windows the signal slot sees
    # nothing of the two beams at z = 0, exactly, and the signal then emerges into every
    # window.
    windows = tuple(
        WindowSpec(*SD_SIGNAL, diam, 0.1, apod="rcos", weighting="quadrature")
        for diam in (1e-3, 2e-3)
    )
    setup = build_setup(sd_config(windows=windows, energy=1e-6))
    zsave = np.array([0.0, 2.5e-6])
    with build_bridge(setup, zsave, 0.625e-6, backend=TEST_BACKEND) as bridge:
        result = run_delay_point(bridge, 0.0)
    assert np.all(result["i_omega_win"][0] == 0.0)
    assert np.all(result["i_omega_win"][1].sum(axis=-1) > 0.0)


def test_a_self_diffraction_file_records_its_layout(sd_setup):
    zsave = np.array([0.0, 5e-6])
    meta = scan_grid_metadata(sd_setup, zsave, 1.25e-6, {})
    assert (meta["geometry"], meta["signal_x"], meta["signal_y"]) == ("sd", *SD_SIGNAL)
