# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run files: TOML round trips, recipes and refusals, and the ``pnps`` command."""

import dataclasses
import importlib
import runpy
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.beams import GaussianBeam, UniformBeam
from pnps.cli import main
from pnps.exceptions import ConfigError
from pnps.extraction import WindowSpec
from pnps.runfile import PulseRecipe, RunFile, ScanSpec, _toml_value, dump_run, load_run
from tests.helpers import D_HOLE, TEST_BACKEND, analytic_source, tiny_config

SCAN = ScanSpec(
    name="tiny",
    taus=np.array([-2e-15, 0.0, 2e-15]),
    zsave=np.array([0.0, 2.5e-6, 5e-6]),
    h_target=1.25e-6,
    out_dir="out",
    backend=TEST_BACKEND,
)


def _assert_same(a: RunFile, b: RunFile) -> None:
    assert a.config == b.config
    for name in ("name", "h_target", "out_dir", "backend"):
        assert getattr(a.scan, name) == getattr(b.scan, name)
    assert np.array_equal(a.scan.taus, b.scan.taus)
    assert np.array_equal(a.scan.zsave, b.scan.zsave)


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {
            "beam": GaussianBeam(w0=3e-6, f_foc=0.1),
            "raman": True,
            "absorption": True,
            "geometry": "sd",
        },
        {
            "beam": UniformBeam(f_foc=0.1),
            "windows": (
                WindowSpec(
                    -D_HOLE,
                    -D_HOLE,
                    1e-3,
                    0.1,
                    "planck",
                    0.3e-3,
                    achromatic_wavelength=260e-9,
                ),
            ),
            "gamma_max": float("inf"),
        },
    ],
)
def test_a_run_file_reads_back_exactly(overrides, tmp_path):
    run = RunFile(config=tiny_config(**overrides), scan=SCAN, base=tmp_path)
    path = tmp_path / "run.toml"
    dump_run(run, path)
    _assert_same(load_run(path), run)


def test_axes_may_be_evenly_spaced_tables(tmp_path):
    path = tmp_path / "run.toml"
    dump_run(RunFile(config=tiny_config(), scan=SCAN), path)
    text = path.read_text(encoding="utf-8").replace(
        "taus = [-2e-15, 0.0, 2e-15]", "taus = {start = -2e-15, stop = 2e-15, num = 3}"
    )
    path.write_text(text, encoding="utf-8")
    assert_allclose(load_run(path).scan.taus, SCAN.taus, rtol=0, atol=1e-30)


def test_an_input_pulse_is_built_from_its_recipe(tmp_path):
    source = analytic_source()
    with h5py.File(tmp_path / "pulse.h5", "w") as f:
        f["ω"] = source.omega
        f["Eω"] = source.e_omega
    recipe = PulseRecipe(file="pulse.h5", window=(150e-9, 550e-9))
    run = RunFile(
        config=tiny_config(input_pulse=recipe.build(tmp_path)),
        scan=SCAN,
        input_pulse=recipe,
        base=tmp_path,
    )
    path = tmp_path / "run.toml"
    dump_run(run, path)
    back = load_run(path)
    assert back.input_pulse == recipe
    assert back.config.input_pulse is not None
    assert_allclose(back.config.input_pulse.e_omega, run.config.input_pulse.e_omega)  # type: ignore[union-attr]
    # Without its recipe, a configuration's pulse has no place in a run file.
    with pytest.raises(ConfigError, match="no recipe"):
        dump_run(dataclasses.replace(run, input_pulse=None), tmp_path / "bad.toml")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda t: t.replace("[scan]", "[elsewhere]"), r"no \[scan\]"),
        (lambda t: t.replace("lam0 =", "lambda0 ="), "unknown keys"),
        (lambda t: t.replace("energy = ", "# energy = "), "missing"),
        (lambda t: t.replace('type = "HE11Beam"', 'type = "Bessel"'), "type must be"),
        (lambda t: t.replace("taus = [", "taus = 3 # ["), "taus must be"),
    ],
)
def test_a_bad_run_file_is_refused_by_name(edit, message, tmp_path):
    path = tmp_path / "run.toml"
    dump_run(RunFile(config=tiny_config(), scan=SCAN), path)
    path.write_text(edit(path.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_run(path)


def test_a_run_file_without_a_beam_is_refused(tmp_path):
    path = tmp_path / "run.toml"
    dump_run(RunFile(config=tiny_config(), scan=SCAN), path)
    text = path.read_text(encoding="utf-8")
    start = text.index("[config.beam]")
    path.write_text(text[:start] + text[text.index("[[config.windows]]") :])
    with pytest.raises(ConfigError, match="beam"):
        load_run(path)


def test_toml_values_are_written_exactly():
    assert _toml_value(float("nan")) == "nan"
    assert _toml_value(float("-inf")) == "-inf"
    assert _toml_value('a "quoted" \\ path') == '"a \\"quoted\\" \\\\ path"'
    assert _toml_value(np.int64(3)) == "3"
    assert _toml_value(True) == "true"
    with pytest.raises(ConfigError, match="cannot be written"):
        _toml_value({"a": 1})


@pytest.fixture
def run_path(tmp_path) -> Path:
    path = tmp_path / "run.toml"
    dump_run(RunFile(config=tiny_config(), scan=SCAN), path)
    return path


def test_the_command_runs_a_scan(run_path, capsys):
    assert main(["scan", str(run_path)]) == 0
    written = Path(capsys.readouterr().out.strip())
    assert written == run_path.parent / "out" / "tiny_collected.h5"
    with h5py.File(written, "r") as f:
        assert np.all(np.any(np.asarray(f["Iω_win"]) != 0, axis=(1, 2)))


def test_the_command_shards_and_merges(run_path, capsys):
    for i in range(2):
        assert main(["scan", str(run_path), "--shard", f"{i}/2"]) == 0
    assert main(["merge", str(run_path), "--shards", "2"]) == 0
    assert "3 delay points" in capsys.readouterr().out
    merged = run_path.parent / "out" / "tiny_collected.h5"
    with h5py.File(merged, "r") as f:
        sharded = np.asarray(f["Iω_win"])
    assert main(["scan", str(run_path), "--recompute"]) == 0
    with h5py.File(merged, "r") as f:
        # One delay point is the same computation in either file.
        assert_allclose(sharded, np.asarray(f["Iω_win"]), rtol=1e-12)


def test_the_command_prints_the_budget(run_path, capsys):
    assert main(["budget", str(run_path), "--backend", "numpy_ref"]) == 0
    assert "peak" in capsys.readouterr().out


def test_the_command_reports_a_package_error(run_path, capsys):
    assert main(["merge", str(run_path), "--shards", "2"]) == 1
    assert "missing shard files" in capsys.readouterr().err


def test_the_command_refuses_a_malformed_shard(run_path):
    with pytest.raises(SystemExit):
        main(["scan", str(run_path), "--shard", "half"])


def test_a_scan_without_its_axes_is_refused(tmp_path):
    path = tmp_path / "run.toml"
    dump_run(RunFile(config=tiny_config(), scan=SCAN), path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("zsave = [", "# zsave = ["), encoding="utf-8")
    with pytest.raises(ConfigError, match="missing"):
        load_run(path)


def test_a_bare_recipe_loads_the_pulse_as_stored(tmp_path):
    source = analytic_source(t_offset=5e-15)
    with h5py.File(tmp_path / "pulse.h5", "w") as f:
        f["ω"] = source.omega
        f["Eω"] = source.e_omega
    pulse = PulseRecipe(file="pulse.h5", centre=False, normalise=False).build(tmp_path)
    assert np.array_equal(pulse.e_omega, source.e_omega)


def test_merging_again_refreshes_the_collected_file(run_path, capsys):
    for i in range(2):
        assert main(["scan", str(run_path), "--shard", f"{i}/2"]) == 0
    assert main(["merge", str(run_path), "--shards", "2"]) == 0
    assert main(["merge", str(run_path), "--shards", "2"]) == 0
    assert capsys.readouterr().out.count("3 delay points") == 2


def test_python_dash_m_runs_the_command(run_path, monkeypatch, capsys):
    monkeypatch.setattr(
        sys, "argv", ["pnps", "budget", str(run_path), "--backend", "numpy_ref"]
    )
    # runpy warns when the entry module is already imported, as the test below
    # does when it runs first in the same process.
    monkeypatch.delitem(sys.modules, "pnps.__main__", raising=False)
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("pnps", run_name="__main__")
    assert exit_info.value.code == 0
    assert "peak" in capsys.readouterr().out


def test_importing_the_entry_module_runs_nothing(capsys):
    importlib.import_module("pnps.__main__")
    assert capsys.readouterr().out == ""
