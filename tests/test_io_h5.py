# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Scan file layout, resume marker, shard merging, and the scan driver."""

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.beams import beamlets_from_fields, build_beamlet_fields
from pnps.exceptions import ScanError
from pnps.input_pulse import centre_pulse, load_input_pulse, normalise_peak
from pnps.io_h5 import (
    ENGINE_KEYS,
    create_scan_file,
    delivered_energy,
    engine_metadata,
    load_simulated_scan,
    merge_shards,
    point_done,
    scan_grid_metadata,
    trace_names,
    write_point,
)
from pnps.scan import run_scan
from pnps.setup import build_setup
from tests.helpers import TEST_BACKEND, analytic_source, medium, tiny_config


def test_trace_names_suffix_convention():
    assert trace_names(3) == [
        "Iω_win",
        "Iω_win_reimaged",
        "Iω_win_2",
        "Iω_win_2_reimaged",
        "Iω_win_3",
        "Iω_win_3_reimaged",
    ]


def _fake_result(nz: int, nw: int, nt: int, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "i_omega_win": rng.random((nz, nw, nt)) + 0.1,
        "i_omega_reimaged": rng.random((nz, nw, nt)),
        "i_omega_full": rng.random((nz, nt)),
        "i_omega_beam": rng.random((nz, nt)),
        "lap_lost": rng.random(nt),
    }


def test_create_write_resume_roundtrip(tmp_path):
    path = tmp_path / "scan_collected.h5"
    taus = np.linspace(-1e-15, 1e-15, 4)
    create_scan_file(path, taus, n_z=3, n_omega=8, n_windows=2, grid_meta={"ω0": 1.0})
    assert not point_done(path, 1)
    result = _fake_result(3, 2, 8, seed=0)
    write_point(path, 1, result)
    assert point_done(path, 1)
    with h5py.File(path, "r") as f:
        assert f["Iω_win"].shape == (4, 3, 8)  # type: ignore[union-attr]
        assert_allclose(f["Iω_win_2"][1], result["i_omega_win"][:, 1, :])  # type: ignore[index]
        assert_allclose(f["Iω_full"][1], result["i_omega_full"])  # type: ignore[index]
        assert_allclose(f["Iω_beam"][1], result["i_omega_beam"])  # type: ignore[index]
        assert_allclose(f["Iω_lap_lost"][1], result["lap_lost"])  # type: ignore[index]
        assert f["grid/ω0"][()] == 1.0  # type: ignore[index]
    # create_scan_file is idempotent: re-creating must not clobber data.
    create_scan_file(path, taus, n_z=3, n_omega=8, n_windows=2, grid_meta={"ω0": 1.0})
    assert point_done(path, 1)


def test_the_per_point_lap_loss_is_not_read_as_a_trace(tmp_path):
    # Iω_lap_lost has no plane axis: it is read as SimulatedScan.lap_lost.
    path = tmp_path / "scan_collected.h5"
    create_scan_file(path, np.zeros(2), n_z=3, n_omega=8, n_windows=1, grid_meta={})
    with pytest.raises(ScanError, match="lap_lost"):
        load_simulated_scan(path, "Iω_lap_lost")


def test_merge_shards(tmp_path):
    taus = np.zeros(4)
    target = tmp_path / "t_collected.h5"
    create_scan_file(target, taus, 2, 8, 1, {})
    shards = []
    results = {}
    for i in range(2):
        shard = tmp_path / f"t_collected.shard{i}.h5"
        create_scan_file(shard, taus, 2, 8, 1, {})
        for idx in range(i, 4, 2):
            results[idx] = _fake_result(2, 1, 8, seed=idx)
            write_point(shard, idx, results[idx])
        shards.append(shard)
    assert merge_shards(target, shards) == 4
    with h5py.File(target, "r") as f:
        for idx in range(4):
            assert_allclose(f["Iω_win"][idx], results[idx]["i_omega_win"][:, 0, :])  # type: ignore[index]


def test_run_scan_end_to_end_and_resume(tmp_path):
    cfg = tiny_config()
    taus = np.array([-2e-15, 0.0, 2e-15])
    zsave = np.array([0.0, 2.5e-6, 5e-6])
    path = run_scan(
        cfg, taus, "tiny", zsave, h_target=1e-6, out_dir=tmp_path, backend=TEST_BACKEND
    )
    with h5py.File(path, "r") as f:
        data = np.asarray(f["Iω_win"])
        omega = np.asarray(f["grid/ω"])
        assert f["grid/delay_convention"][()].decode() == "gate"  # type: ignore[union-attr]
        # The engine is recorded: which solprop backend, stepper and pinning.
        grid = f["grid"]
        assert isinstance(grid, h5py.Group)
        assert np.asarray(grid["pnps_engine"]).item().decode() == "solprop"
        assert (
            np.asarray(grid["backend"])
            .item()
            .decode()
            .startswith(f"solprop:{TEST_BACKEND}@")
        )
        assert np.asarray(grid["stepper"]).item().decode() == "solprop-rk4ip-lowstorage"
        assert int(np.asarray(grid["gamma_k_applied"])) == 1
        assert float(np.asarray(grid["evanescent_clamp"])) == 200.0
    # The engine keys read back as written, for building a merge target.
    engine = engine_metadata(path)
    assert set(engine) == set(ENGINE_KEYS)
    assert engine["pnps_engine"] == "solprop" and engine["frame_pinned"] == 1
    assert data.shape == (3, 3, len(omega))
    assert np.all(np.any(data, axis=(1, 2)))  # every point computed
    # Resume: a second run finds nothing to do and changes nothing.
    before = data.copy()
    run_scan(
        cfg, taus, "tiny", zsave, h_target=1e-6, out_dir=tmp_path, backend=TEST_BACKEND
    )
    with h5py.File(path, "r") as f:
        assert_allclose(np.asarray(f["Iω_win"]), before)


def test_run_scan_shard_validation(tmp_path):
    with pytest.raises(ValueError, match="shard"):
        run_scan(
            tiny_config(),
            np.zeros(2),
            "bad",
            np.array([0.0, 5e-6]),
            h_target=1e-6,
            out_dir=tmp_path,
            shard=(3, 2),
        )


def test_delivered_energy_is_the_post_hole_three_arm_energy():
    """Below the pre-mask energy, and the sum of what the two arms carry."""
    setup = build_setup(tiny_config(energy=1e-8))
    cfg = setup.cfg
    arms = build_beamlet_fields(
        setup.tgrid, setup.sgrid, cfg.beam, setup.e_omega_input, cfg.energy,
        cfg.mask_diam, cfg.mask_spacing, cfg.apod, cfg.apod_param, **medium(setup),
    )  # fmt: skip
    reference = beamlets_from_fields(*arms, setup.tgrid, setup.sgrid, **medium(setup))
    assert_allclose(delivered_energy(setup), reference.delivered_energy, rtol=1e-12)
    assert 0.0 < delivered_energy(setup) < 1e-8


def test_grid_metadata_flags_a_synthetic_input():
    setup = build_setup(tiny_config())
    meta = scan_grid_metadata(setup, np.array([0.0, 1e-6]), 0.5e-6, {"backend": "x"})
    assert meta["backend"] == "x"  # the engine's provenance is merged in
    assert meta["input_pulse"] == 0
    assert not any(key.startswith("input_source") for key in meta)
    assert meta["delivered_energy"] > 0.0


def test_grid_metadata_records_the_windows_as_configured_without_exact_windows():
    setup = build_setup(tiny_config())
    meta = scan_grid_metadata(setup, np.array([0.0, 1e-6]), 0.5e-6, {})
    assert meta["exact_windows"] == 0
    assert meta["window_field"] == "total"
    for suffix in ("", "_2"):
        for key in ("apod", "apod_param", "weighting"):
            collected = meta[f"window_def{suffix}_{key}"]
            assert collected == meta[f"window_def{suffix}_configured_{key}"]
    assert meta["window_def_apod"] == "rcos"


def test_grid_metadata_records_exact_windows_as_hard_discs_on_the_nonlinear_field():
    # croak rebuilds the collection aperture from window_def*: with exact windows
    # that is the hard disc, whatever rendering the WindowSpec names.
    setup = build_setup(tiny_config(exact_windows=True))
    meta = scan_grid_metadata(setup, np.array([0.0, 1e-6]), 0.5e-6, {})
    assert meta["exact_windows"] == 1
    assert meta["window_field"] == "nonlinear"
    for suffix, window in zip(("", "_2"), setup.windows, strict=True):
        assert meta[f"window_def{suffix}_apod"] == "hard"
        assert meta[f"window_def{suffix}_apod_param"] == 0.0
        assert meta[f"window_def{suffix}_weighting"] == "quadrature"
        assert meta[f"window_def{suffix}_configured_apod"] == window.apod
        assert meta[f"window_def{suffix}_configured_apod_param"] == window.apod_param
        assert meta[f"window_def{suffix}_configured_weighting"] == window.weighting


def test_grid_metadata_records_injected_pulse_provenance(tmp_path):
    """The file must say which field it measured and how it reached the grid."""
    source = analytic_source(tau_fwhm=2e-15, t_offset=13e-15)
    path = tmp_path / "rdw.h5"
    with h5py.File(path, "w") as f:
        f["ω"] = source.omega
        f["Eω"] = source.e_omega
    pulse, shift = centre_pulse(load_input_pulse(path))
    pulse = normalise_peak(pulse)
    setup = build_setup(tiny_config(input_pulse=pulse, tau_fwhm=2e-15))
    meta = scan_grid_metadata(setup, np.array([0.0, 1e-6]), 0.5e-6, {})

    assert meta["input_pulse"] == 1
    assert meta["input_source"] == "rdw.h5"
    assert len(meta["input_source_md5"]) == 32
    assert meta["input_resampling"] == "exact-dft"
    assert_allclose(meta["input_tshift"], shift, rtol=1e-12)
    assert_allclose(meta["input_norm"], pulse.norm, rtol=1e-12)
    assert "centre" in meta["input_history"] and "normalise" in meta["input_history"]
    assert_allclose(meta["input_band"], source.support, rtol=1e-12)
    low, high = meta["input_band_nm"]
    assert 0.0 < low < high
    # Nothing but the finite window and the input band-limit is lost.
    assert 0.9 < meta["input_energy_fraction"] <= 1.0 + 1e-9

    # The provenance survives the round trip through the file.
    out = tmp_path / "scan_collected.h5"
    create_scan_file(out, np.zeros(1), 2, setup.tgrid.nt, len(setup.windows), meta)
    with h5py.File(out, "r") as f:
        grid = f["grid"]
        assert isinstance(grid, h5py.Group)
        stored = np.asarray(grid["input_source"])
        assert stored.item().decode() == "rdw.h5"
        assert_allclose(grid["input_tshift"][()], shift, rtol=1e-12)  # type: ignore[index]


def test_run_scan_computes_only_the_requested_indices(tmp_path, tiny_zsave):
    # A validation subset must be a partial scan on the production
    # sampling, not a different scan: the delay axis is written in full so
    # the result can be compared against a reference cell for cell.
    taus = np.linspace(-4e-15, 4e-15, 7)
    path = run_scan(
        tiny_config(), taus, "subset", tiny_zsave, 2.5e-6,
        out_dir=tmp_path, indices=[5, 1], backend=TEST_BACKEND,
    )  # fmt: skip
    with h5py.File(path) as f:
        scanvars = f["scanvariables"]
        assert isinstance(scanvars, h5py.Group)
        assert_allclose(np.asarray(scanvars["τ"]), taus)
        # One dataset per window, each (n_delays, n_z, nt).
        computed = np.flatnonzero(np.any(np.asarray(f["Iω_win"]) != 0, axis=(1, 2)))
        assert sorted(computed) == [1, 5]


def test_run_scan_rejects_impossible_index_requests(tmp_path, tiny_zsave):
    taus = np.linspace(-4e-15, 4e-15, 7)
    common = {"zsave": tiny_zsave, "h_target": 2.5e-6, "out_dir": tmp_path}
    with pytest.raises(ValueError, match="not both"):
        run_scan(tiny_config(), taus, "x", shard=(0, 2), indices=[1], **common)
    with pytest.raises(ValueError, match="empty"):
        run_scan(tiny_config(), taus, "x", indices=[], **common)
    with pytest.raises(ValueError, match="out of range"):
        run_scan(tiny_config(), taus, "x", indices=[0, 9], **common)


def test_run_scan_shards_merge_to_the_unsharded_scan(tmp_path):
    cfg = tiny_config()
    taus = np.array([-2e-15, 0.0, 2e-15])
    zsave = np.array([0.0, 5e-6])
    common = {"h_target": 2.5e-6, "backend": TEST_BACKEND}
    whole = run_scan(cfg, taus, "whole", zsave, out_dir=tmp_path, **common)
    shards = [
        run_scan(cfg, taus, "split", zsave, out_dir=tmp_path, shard=(i, 2), **common)
        for i in range(2)
    ]
    assert [path.name for path in shards] == [
        "split_collected.shard0.h5",
        "split_collected.shard1.h5",
    ]
    target = tmp_path / "split_collected.h5"
    create_scan_file(target, taus, len(zsave), cfg_nt(whole), len(cfg.windows), {})
    assert merge_shards(target, shards) == len(taus)
    with h5py.File(whole, "r") as a, h5py.File(target, "r") as b:
        # One delay point is the same computation in either file: equal to rounding.
        assert_allclose(np.asarray(b["Iω_win"]), np.asarray(a["Iω_win"]), rtol=1e-12)


def cfg_nt(path):
    with h5py.File(path, "r") as f:
        return int(np.asarray(f["Iω_win"]).shape[-1])
