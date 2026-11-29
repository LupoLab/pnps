# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The memory budget against what a built bridge actually holds."""

import numpy as np
import pytest

from pnps.bridge import build_bridge
from pnps.extraction import WindowSpec
from pnps.memory import memory_budget
from pnps.setup import build_setup
from tests.helpers import D_HOLE, TEST_BACKEND, tiny_config

ZSAVE = np.array([0.0, 2.5e-6, 5e-6])
H = 1.25e-6


def _ledger(setup, backend: str) -> dict[str, int]:
    with build_bridge(setup, ZSAVE, H, backend=backend) as bridge:
        return dict(bridge.backend.memory_ledger())


@pytest.mark.parametrize("backend", sorted({"numpy_ref", TEST_BACKEND}))
def test_memory_budget_is_the_backends_ledger(tiny_setup, backend):
    # The budget builds the backend and reads its ledger: every buffer to the byte.
    # native also lists the heap its FFT planner grew by, a measurement that is
    # smaller once the planner has cached a plan, so the budget's first build bounds
    # a later one's.
    budget = memory_budget(tiny_setup, ZSAVE, H, backend=backend)
    ledger = _ledger(tiny_setup, backend)
    assert budget.backend == backend
    assert set(budget.engine) == set(ledger)
    growth = {name for name in ledger if name.endswith("heap_growth")}
    for name in set(ledger) - growth:
        assert budget.engine[name] == ledger[name], name
    for name in growth:
        assert 0 <= ledger[name] <= budget.engine[name], name


def test_memory_budget_parts_and_peak(tiny_setup):
    budget = memory_budget(tiny_setup, ZSAVE, H, backend="numpy_ref", reduction="host")
    n, nt = tiny_setup.sgrid.n, tiny_setup.tgrid.nt
    assert budget.field_volume == 16 * n * n * nt
    # The problem holds its broadcast placeholder as one row; the formed input and a
    # plane's host copy are one volume each and never alive together.
    assert budget.problem_input == 16 * nt
    assert budget.formed_input == budget.plane_copy == budget.field_volume
    assert budget.peak == budget.persistent + budget.field_volume
    assert budget.volumes == pytest.approx(budget.peak / budget.field_volume)
    assert "peak" in budget.report()


def test_memory_budget_counts_no_plane_copy_with_solprop_statistics():
    # Raised-cosine edges narrow enough for solprop's apertures (w <= D/4).
    windows = tuple(
        WindowSpec(-D_HOLE, -D_HOLE, diam, 0.1, "rcos", 0.2e-3, "quadrature")
        for diam in (1e-3, 2e-3)
    )
    setup = build_setup(tiny_config(windows=windows))
    budget = memory_budget(setup, ZSAVE, H, backend="numpy_ref", reduction="solprop")
    assert budget.plane_copy == 0
    assert budget.peak == budget.persistent + budget.formed_input
