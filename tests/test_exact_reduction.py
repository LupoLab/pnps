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
from tests.helpers import TEST_BACKEND, tiny_config

ZSAVE = np.array([0.0, 2.5e-6, 5e-6])
H = 1.25e-6
TAU = 2e-15


@pytest.fixture(scope="module")
def exact_setup():
    return build_setup(replace(tiny_config(), exact_windows=True))


def test_a_scan_collects_through_the_exact_discs(exact_setup, tiny_setup):
    with build_bridge(exact_setup, ZSAVE, H, backend=TEST_BACKEND) as bridge:
        assert bridge.reduction == "host"  # "auto" resolves to the host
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


def test_the_exact_discs_refuse_solprops_statistics(exact_setup):
    with pytest.raises(ConfigError, match="exact_windows needs reduction='host'"):
        build_bridge(exact_setup, ZSAVE, H, backend=TEST_BACKEND, reduction="solprop")
    # Asking for the host outright is the same as leaving it to "auto".
    with build_bridge(
        exact_setup, ZSAVE, H, backend=TEST_BACKEND, reduction="host"
    ) as bridge:
        assert bridge.reduction == "host" and bridge.exact is not None


def test_the_memory_budget_counts_the_exact_windows(exact_setup, tiny_setup):
    budget = memory_budget(exact_setup, ZSAVE, H, backend="numpy_ref")
    plain = memory_budget(tiny_setup, ZSAVE, H, backend="numpy_ref", reduction="host")
    n, volume = exact_setup.sgrid.n, budget.field_volume
    with build_bridge(exact_setup, ZSAVE, H, backend="numpy_ref") as bridge:
        assert bridge.exact is not None
        assert budget.exact_masks == bridge.exact.masks.nbytes
        assert bridge.exact.masks.shape[1:] == (len(exact_setup.windows), n, n)
    assert budget.exact_input == volume and budget.exact_plane == 2 * volume
    assert budget.peak == plain.peak + budget.exact_masks + 3 * volume
    assert "exact window masks" in budget.report()
    assert plain.exact_masks == 0 and "exact" not in plain.report()
