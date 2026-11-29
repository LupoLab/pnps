# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The Richardson table: per plane, window and observable, and its worst entry."""

import numpy as np
import pytest

from pnps.calibrate import richardson_metric, richardson_table
from pnps.setup import build_setup
from pnps.simulate import OBSERVABLES
from tests.helpers import TEST_BACKEND, tiny_config


@pytest.fixture(scope="module")
def table(tiny_setup, tiny_zsave):
    return richardson_table(tiny_setup, 0.0, tiny_zsave, 1.25e-6, backend=TEST_BACKEND)


def test_the_table_has_one_entry_per_plane_and_window(table, tiny_setup, tiny_zsave):
    n_z, n_win = len(tiny_zsave), len(tiny_setup.windows)
    assert table.h_target == 1.25e-6
    assert set(table.difference) == set(table.peak) == set(OBSERVABLES)
    for key in ("i_omega_win", "i_omega_reimaged"):
        assert table.difference[key].shape == (n_z, n_win)
    assert table.difference["i_omega_full"].shape == (n_z,)
    assert table.alias_fraction.shape == (n_z,)
    assert np.all((table.alias_fraction >= 0) & (table.alias_fraction <= 1))


def test_a_dark_entrance_contributes_nothing(table):
    # Behind compact windows the signal corner is exactly dark at z = 0 in both runs:
    # a zero peak and a zero difference, which the normalisation must not turn into NaN.
    assert np.all(table.peak["i_omega_win"][0] == 0.0)
    assert np.all(table.relative("i_omega_win")[0] == 0.0)
    assert np.all(table.relative("i_omega_win")[1:] > 0.0)


def test_the_metric_is_the_tables_worst_entry(table, tiny_setup, tiny_zsave):
    metric = richardson_metric(
        tiny_setup, 0.0, tiny_zsave, 1.25e-6, backend=TEST_BACKEND
    )
    # The same two runs, deterministic on one backend: the same number exactly.
    assert metric == table.worst
    assert table.worst == max(float(np.max(table.relative(key))) for key in OBSERVABLES)


def test_a_smaller_step_shrinks_every_entry(tiny_zsave):
    setup = build_setup(tiny_config(energy=1e-7))
    coarse = richardson_table(setup, 0.0, tiny_zsave, 1.25e-6, backend=TEST_BACKEND)
    fine = richardson_table(setup, 0.0, tiny_zsave, 0.625e-6, backend=TEST_BACKEND)
    # A fourth-order march: halving h divides the difference by about 16, so a
    # factor 4 leaves room for the pre-asymptotic first pair on this grid.
    lit = coarse.difference["i_omega_win"][1:] > 0
    ratio = (
        coarse.difference["i_omega_win"][1:][lit]
        / fine.difference["i_omega_win"][1:][lit]
    )
    assert np.all(ratio > 4.0)
