# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Reading a scan file back: the trace, its planes and the recorded truths."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.exceptions import ScanError
from pnps.io_h5 import load_simulated_scan
from pnps.scan import run_scan
from tests.helpers import TEST_BACKEND, tiny_config

TAUS = np.array([-2e-15, 0.0, 2e-15])
ZSAVE = np.array([0.0, 2.5e-6, 5e-6])
H = 1.25e-6


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    """A tiny three-delay scan, written once."""
    out = tmp_path_factory.mktemp("reference")
    return run_scan(
        tiny_config(), TAUS, "tiny", ZSAVE, H, out_dir=out, backend=TEST_BACKEND
    )


def test_load_simulated_scan_reads_the_trace_in_frequency_order(reference):
    scan = load_simulated_scan(reference)
    assert np.all(np.diff(scan.omega) > 0)
    assert scan.trace.shape == (len(TAUS), len(scan.omega))
    assert scan.z_index == len(ZSAVE) - 1
    assert_allclose(scan.tau, TAUS)
    assert_allclose(scan.zsave, ZSAVE)
    with h5py.File(reference, "r") as f:
        raw = np.asarray(f["Iω_win"])
        order = np.argsort(np.asarray(f["grid/ω"]))
    assert np.array_equal(scan.trace, raw[:, -1, order])
    assert scan.metadata["index_model"] == "optmat"
    assert scan.i_omega_beamlet.shape == scan.omega.shape
    assert scan.to.shape == scan.i_to.shape == scan.i_to_beamlet.shape


def test_load_simulated_scan_selects_planes(reference):
    every = load_simulated_scan(reference, "Iω_full", z_index="all")
    assert every.z_index is None
    assert every.trace.shape[:2] == (len(TAUS), len(ZSAVE))
    nearest = load_simulated_scan(reference, "Iω_full", z_thickness=2.4e-6)
    assert nearest.z_index == 1
    assert np.array_equal(nearest.trace, every.trace[:, 1, :])


def test_load_simulated_scan_refuses_what_it_cannot_read(reference, tmp_path):
    with pytest.raises(ScanError, match="no trace"):
        load_simulated_scan(reference, "Iω_nothing")
    with pytest.raises(ScanError, match="out of range"):
        load_simulated_scan(reference, z_index=len(ZSAVE))
    empty = tmp_path / "empty.h5"
    with h5py.File(empty, "w") as f:
        f["x"] = 1.0
    with pytest.raises(ScanError, match="not a scan file"):
        load_simulated_scan(empty)
