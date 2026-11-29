# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scans through the exact hard-disc windows (``Config.exact_windows``)."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.bridge import bridge_tables, build_bridge
from pnps.exact_windows import ExactWindows
from pnps.exceptions import ConfigError
from pnps.memory import memory_budget
from pnps.setup import build_setup
from pnps.simulate import run_delay_point, visit_nonlinear
from tests.helpers import TEST_BACKEND, sd_config, tiny_config

ZSAVE = np.array([0.0, 2.5e-6, 5e-6])
H = 1.25e-6
TAU = 2e-15

#: How closely solprop's exact discs reproduce the host's, over each spectrum's peak.
#: The weights agree to rounding (1.5e-15), so the bound is set by forming N: the two
#: linear operators agree to about 1e-12 of the input (the ladder's rung (i)), and the
#: exact masks' tails reach the arms, whose amplitude here is about 5e3 times the
#: signal's (the 1 mm window collects 3.8e-8 of the beam). The energy, quadratic in N,
#: then moves by at most 2 * 1e-12 * 5e3 = 1e-8 of its peak. Measured: 2.1e-11 (SD,
#: energy) and below that elsewhere, on native and numpy_ref.
AGREEMENT = 1e-8


@pytest.fixture(scope="module")
def exact_setup():
    return build_setup(replace(tiny_config(), exact_windows=True))


def test_a_scan_collects_through_the_exact_discs(exact_setup, tiny_setup):
    with build_bridge(
        exact_setup, ZSAVE, H, backend=TEST_BACKEND, reduction="host"
    ) as bridge:
        assert bridge.exact is not None
        got = run_delay_point(bridge, TAU)
    # The same plane's nonlinear part through the masks, built apart.
    want: dict[str, list[np.ndarray]] = {"win": [], "axis": []}
    with build_bridge(
        tiny_setup, ZSAVE, H, backend=TEST_BACKEND, reduction="host"
    ) as bridge:
        tables = bridge_tables(bridge)
        exact = ExactWindows(
            tiny_setup.sgrid, tiny_setup.tgrid.omega, tables.k2, tiny_setup.windows
        )

        def visit(_z, _field, nonlinear):
            win, axis = exact.reduce(nonlinear)
            want["win"].append(win)
            want["axis"].append(axis)

        visit_nonlinear(bridge, TAU, visit)
        rendered = run_delay_point(bridge, TAU)
    # The windowed spectra are the exact discs' on the band (zero off it, where
    # nothing propagates), and everything else is the rendered run's.
    bins = exact.bins
    assert_allclose(got["i_omega_win"][:, :, bins], np.array(want["win"])[:, :, bins])
    assert_allclose(
        got["i_omega_reimaged"][:, :, bins], np.array(want["axis"])[:, :, bins]
    )
    for key in ("i_omega_full", "i_omega_beam", "energy", "alias_fraction"):
        assert_allclose(got[key], rendered[key], rtol=1e-12, err_msg=key)
    # At the entrance nothing has been generated, so the exact windows are dark.
    assert np.all(got["i_omega_win"][0] == 0.0)
    assert np.all(got["i_omega_reimaged"][0] == 0.0)
    # The exact discs differ from the rendered ones by the rendering error.
    assert not np.allclose(got["i_omega_win"][-1], rendered["i_omega_win"][-1])


@pytest.mark.parametrize(
    "config",
    # The SD windows sit at three times the boxcar's offset: on 96 samples their discs
    # reach the grid's Nyquist limit at the band's blue end (refused below), on 128 not.
    [tiny_config(exact_windows=True), sd_config(exact_windows=True, n_transverse=128)],
    ids=["tg", "sd"],
)
def test_solprop_collects_the_exact_discs_as_the_host_does(config):
    setup = build_setup(config)
    with build_bridge(setup, ZSAVE, H, backend=TEST_BACKEND) as bridge:
        assert bridge.reduction == "solprop"  # "auto" takes solprop's exact discs
        assert bridge.exact is None and bridge.tables is None
        got = run_delay_point(bridge, TAU)
    with build_bridge(
        setup, ZSAVE, H, backend=TEST_BACKEND, reduction="host"
    ) as bridge:
        want = run_delay_point(bridge, TAU)
    for key in ("i_omega_win", "i_omega_reimaged", "i_omega_full"):
        error = np.abs(got[key] - want[key]).max() / np.abs(want[key]).max()
        assert error <= AGREEMENT, key
    # At the entrance nothing has been generated, and solprop's N is exactly zero.
    assert np.all(got["i_omega_win"][0] == 0.0)
    assert np.all(got["i_omega_reimaged"][0] == 0.0)


@pytest.mark.parametrize("reduction", ["host", "solprop"])
def test_a_disc_beyond_the_nyquist_limit_is_refused(reduction):
    setup = build_setup(sd_config(exact_windows=True))  # 96 samples
    with pytest.raises(ConfigError, match="window 1's exact disc reaches"):
        build_bridge(setup, ZSAVE, H, backend=TEST_BACKEND, reduction=reduction)


def test_the_memory_budget_counts_the_exact_windows(exact_setup, tiny_setup):
    budget = memory_budget(exact_setup, ZSAVE, H, backend="numpy_ref", reduction="host")
    plain = memory_budget(tiny_setup, ZSAVE, H, backend="numpy_ref", reduction="host")
    n, volume = exact_setup.sgrid.n, budget.field_volume
    with build_bridge(
        exact_setup, ZSAVE, H, backend="numpy_ref", reduction="host"
    ) as bridge:
        assert bridge.exact is not None
        assert budget.exact_masks == bridge.exact.masks.nbytes
        assert bridge.exact.masks.shape[1:] == (len(exact_setup.windows), n, n)
    assert budget.exact_input == volume and budget.exact_plane == 2 * volume
    assert budget.peak == plain.peak + budget.exact_masks + 3 * volume
    assert "exact window masks" in budget.report()
    assert plain.exact_masks == 0 and "exact" not in plain.report()


def test_solprops_exact_discs_are_in_its_own_ledger(exact_setup):
    budget = memory_budget(exact_setup, ZSAVE, H, backend=TEST_BACKEND)
    assert budget.exact_masks == budget.exact_input == budget.exact_plane == 0
    assert "far_field_exact_weights" in budget.engine
