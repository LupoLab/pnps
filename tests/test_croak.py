# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Croak, the retrieval package, reads this package's scan files unchanged.

Croak is not a dependency (it brings JAX and its own solvers), so this module skips
unless it is installed; CI installs it for this test alone.
"""

import numpy as np
import pytest

from pnps.extraction import WindowSpec
from pnps.io_h5 import load_simulated_scan
from pnps.scan import run_scan
from tests.helpers import D_HOLE, TEST_BACKEND, tiny_config

croak_io = pytest.importorskip("croak.io")
croak_params = pytest.importorskip("croak.session.params")
croak_pipeline = pytest.importorskip("croak.session.pipeline")


@pytest.fixture(scope="module")
def scan_file(tmp_path_factory):
    windows = tuple(
        WindowSpec(-D_HOLE, -D_HOLE, diam, 0.1, "rcos", 0.2e-3, "quadrature")
        for diam in (0.5e-3, 1e-3, 2e-3)
    )
    return run_scan(
        tiny_config(windows=windows),
        np.array([-2e-15, 0.0, 2e-15]),
        "croak",
        np.array([0.0, 2.5e-6, 5e-6]),
        1.25e-6,
        out_dir=tmp_path_factory.mktemp("croak"),
        backend=TEST_BACKEND,
    )


def test_croak_reads_every_trace_and_window(scan_file):
    path = str(scan_file)
    keys = croak_io.read_simulated_window_keys(path)
    assert set(keys) >= {"Iω_win", "Iω_win_reimaged", "Iω_full", "Iω_win_3"}
    # Croak lists every Iω dataset; the lap loss is a per-point record, not a trace.
    for key in (k for k in keys if k != "Iω_lap_lost"):
        theirs = croak_io.read_simulated_scan(path, window_key=key)
        ours = load_simulated_scan(path, key)
        # Croak holds (n_omega, n_delays) in ascending frequency: the same numbers.
        assert np.array_equal(np.asarray(theirs.trace), ours.trace.T)
        # The signal region's and the whole beam's spectra pass through no window.
        if key not in {"Iω_full", "Iω_beam"}:
            window = croak_io.read_simulated_mask_window(path, key)
            assert window.weighting == "quadrature"
            assert window.apod == "rcos"


def test_croak_reads_the_truths_and_thicknesses(scan_file):
    path = str(scan_file)
    assert set(croak_io.read_simulated_truth_keys(path)) == {
        "beamlet",
        "beamlet_reimaged",
        "source",
    }
    assert np.array_equal(
        croak_io.read_simulated_z_positions(path), [0.0, 2.5e-6, 5e-6]
    )
    for truth in ("beamlet", "beamlet_reimaged", "source"):
        scan = croak_io.read_simulated_scan(
            path, truth_source=truth, z_thickness=2.5e-6
        )
        assert scan.z_index == 1


def test_croaks_retrieval_pipeline_loads_the_file(scan_file):
    params = croak_params.SimulatedLoadParams(frog_path=str(scan_file))
    data = croak_pipeline.assemble_simulated_load_data(params)
    assert np.all(np.isfinite(data["trace"]))
    assert np.max(data["trace"]) > 0
