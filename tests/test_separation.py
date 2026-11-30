# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The transient-grating separation over the input arms (:mod:`pnps.separation`)."""

from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.bridge import build_bridge
from pnps.cli import main
from pnps.exceptions import ConfigError, EngineError, ScanError
from pnps.form_input import form_input
from pnps.io_h5 import load_simulated_scan, trace_names
from pnps.pulse import energy_prefactor
from pnps.reference import apply_linear
from pnps.runfile import RunFile, ScanSpec, dump_run
from pnps.scan import run_scan, run_separation_scan
from pnps.separation import (
    FIELD_PART,
    GATE_SUBSETS,
    PARTS,
    SUBSETS,
    TEST_SUBSETS,
    Separation,
    part_trace_names,
)
from pnps.setup import build_setup
from pnps.simulate import run_delay_point
from tests.helpers import TEST_BACKEND, sd_config, tiny_config

ZSAVE = np.array([2.5e-6, 5e-6])
H = 1.25e-6
TAU = 2e-15

#: How closely two routes to the same separated spectra agree, over each spectrum's
#: peak. Both sum the same propagated fields; they differ in the order of the sums and
#: in where the linear part is subtracted, and the arms the sums cancel are about 5e3
#: times the signal's amplitude in the windows (a 1 mm window collects 3.8e-8 of the
#: beam), so rounding of 1e-16 of the arms reaches 1e-12 of the signal's energy at
#: most. Measured: 4e-15, on native.
ROUNDING = 1e-12


def _exact_config(**overrides):
    return replace(tiny_config(), exact_windows=True, **overrides)


@pytest.fixture(scope="module")
def exact_setup():
    return build_setup(_exact_config())


@pytest.fixture(scope="module")
def bridge(exact_setup):
    with build_bridge(
        exact_setup, ZSAVE, H, backend=TEST_BACKEND, reduction="host"
    ) as built:
        yield built


@pytest.fixture(scope="module")
def separation(bridge):
    return Separation(bridge)


@pytest.fixture(scope="module")
def separated(separation):
    return separation.point(TAU)


def test_the_subsets_are_inclusion_and_exclusion_over_the_arms():
    # Each arm enters N_TG with weights summing to zero, so N_TG vanishes when any
    # arm is absent; the remainder is everything else of N(123).
    for arm in ("gate1", "gate2", "test"):
        assert sum(sign for arms, sign in SUBSETS if arm in arms) == 0
    assert sorted((a, -s) for a, s in SUBSETS[1:]) == sorted(
        (*GATE_SUBSETS, *TEST_SUBSETS)
    )


def test_the_separation_is_the_combination_of_each_subsets_nonlinear_part(
    bridge, exact_setup, separated
):
    # The independent route: every subset propagated alone, its own nonlinear part
    # formed by subtracting its linearly propagated input, then combined.
    assert bridge.exact is not None and bridge.tables is not None
    shape = exact_setup.former.shape
    tg = [np.zeros(shape, dtype=complex) for _ in ZSAVE]
    whole = [np.zeros(shape, dtype=complex) for _ in ZSAVE]
    for arms, sign in SUBSETS:
        e0 = form_input(exact_setup.former, TAU, arms=arms)
        for iz, (z, field) in enumerate(bridge.march(e0.copy())):
            nonlinear = field - apply_linear(e0, bridge.tables, z)
            tg[iz] += sign * nonlinear
            if len(arms) == 3:
                whole[iz] += nonlinear
    for iz in range(len(ZSAVE)):
        for key, field in (
            ("", tg[iz]),
            ("_nonlinear", whole[iz]),
            ("_remainder", whole[iz] - tg[iz]),
        ):
            win, axis = bridge.exact.reduce(field)
            got_win = separated[f"i_omega_win{key}"][iz]
            got_axis = separated[f"i_omega_reimaged{key}"][iz]
            assert_allclose(got_win, win, rtol=0, atol=ROUNDING * np.abs(win).max())
            assert_allclose(got_axis, axis, rtol=0, atol=ROUNDING * np.abs(axis).max())


def test_the_whole_nonlinear_part_is_what_a_scan_records(bridge, separated):
    scan = run_delay_point(bridge, TAU)
    for key in ("i_omega_win", "i_omega_reimaged"):
        want = scan[key]
        bound = ROUNDING * np.abs(want).max()
        assert_allclose(separated[f"{key}_nonlinear"], want, rtol=0, atol=bound)


def test_the_window_energies_are_the_traces_summed(exact_setup, separated):
    prefactor = energy_prefactor(exact_setup.tgrid, exact_setup.sgrid)
    for key in ("", *(f"_{part}" for part in PARTS)):
        energy = separated[f"energy_win{key}"]
        assert energy.shape == (len(ZSAVE), len(exact_setup.windows))
        assert_allclose(energy, prefactor * separated[f"i_omega_win{key}"].sum(-1))
    assert np.all(np.isfinite(separated["lap_lost"]))
    assert np.all(separated["i_omega_beam"] >= 0.0)


def test_the_transient_grating_needs_the_pulses_to_overlap(separation, separated):
    # At 10 fs the 1 fs pulses (about 2 fs after the slab's dispersion) no longer meet:
    # the three-arm signal goes, while each arm's own Kerr light and the gates' mixing
    # stay. Measured on the last plane: the transient grating falls to 8e-6 and 2e-5
    # of its value at zero delay in the two windows, the remainder to 0.4 and 0.2.
    apart = separation.point(10e-15)
    together = separation.point(0.0)
    tg = apart["energy_win"][-1] / together["energy_win"][-1]
    remainder = apart["energy_win_remainder"][-1] / together["energy_win_remainder"][-1]
    assert np.all(tg < 1e-4)
    assert np.all(remainder > 0.1)
    # And at overlap the signal window's light is the transient grating's.
    signal, rest = together["energy_win"][-1], together["energy_win_remainder"][-1]
    assert np.all(signal > 10 * rest)
    assert separated["energy_win"][-1, 0] > 0.0


def test_the_gate_part_is_propagated_once(separation):
    assert separation.gate_terms() is separation.gate_terms()


def test_the_separation_refuses_what_it_cannot_separate(exact_setup):
    with (
        build_bridge(
            exact_setup, ZSAVE, H, backend=TEST_BACKEND, reduction="solprop"
        ) as bridge,
        pytest.raises(EngineError, match="host"),
    ):
        Separation(bridge)
    with (
        build_bridge(
            build_setup(tiny_config()), ZSAVE, H, backend=TEST_BACKEND, reduction="host"
        ) as bridge,
        pytest.raises(ConfigError, match="exact_windows"),
    ):
        Separation(bridge)
    # The layout is refused before the windows are looked at.
    sd = build_setup(sd_config())
    with (
        build_bridge(sd, ZSAVE, H, backend=TEST_BACKEND, reduction="host") as bridge,
        pytest.raises(ConfigError, match="'sd'"),
    ):
        Separation(bridge)


def test_the_part_traces_are_named_after_the_window():
    assert part_trace_names(1, "nonlinear") == [
        "Iω_win_nonlinear",
        "Iω_win_nonlinear_reimaged",
    ]
    with pytest.raises(ConfigError, match="part"):
        part_trace_names(1, "linear")


TAUS = np.array([0.0, TAU])


def test_a_separation_scan_writes_the_transient_grating_traces(
    tmp_path, exact_setup, separated
):
    path = run_separation_scan(
        _exact_config(), TAUS, "tg", ZSAVE, H, out_dir=tmp_path, backend=TEST_BACKEND
    )
    scan = load_simulated_scan(path, "Iω_win_2", z_index="all")
    assert scan.metadata["field_part"] == FIELD_PART
    assert scan.metadata["window_field"] == "nonlinear"
    order = np.argsort(exact_setup.tgrid.omega)
    with h5py.File(path, "r") as f:
        prefactor = float(np.asarray(f["grid/energy_prefactor"]))
        names = [str(name) for name in f]
        for part in PARTS:
            assert set(part_trace_names(2, part)) <= set(names)
        remainder = np.asarray(f["Iω_win_remainder"])
    assert set(trace_names(2)) <= set(names)
    # The second delay is the point separated above, written cell for cell.
    want = separated["i_omega_win"][:, 1]
    assert_allclose(scan.trace[1], want[:, order], rtol=1e-12)
    assert_allclose(
        prefactor * remainder[1].sum(-1), separated["energy_win_remainder"][:, 0]
    )
    # Resuming finds every point written.
    assert (
        run_separation_scan(
            _exact_config(),
            TAUS,
            "tg",
            ZSAVE,
            H,
            out_dir=tmp_path,
            backend=TEST_BACKEND,
        )
        == path
    )


def test_a_separation_and_a_scan_never_share_a_file(tmp_path):
    args = (_exact_config(), TAUS[:1])
    where = {"out_dir": tmp_path, "backend": TEST_BACKEND}
    scan = run_scan(*args, "s", ZSAVE, H, **where)
    with pytest.raises(ScanError, match="not a transient-grating separation"):
        run_separation_scan(*args, "s", ZSAVE, H, **where)
    separated = run_separation_scan(*args, "t", ZSAVE, H, **where)
    with pytest.raises(ScanError, match="separated field part"):
        run_scan(*args, "t", ZSAVE, H, **where)
    assert scan != separated


@pytest.mark.parametrize(
    "config", [tiny_config(), sd_config(exact_windows=True)], ids=["rendered", "sd"]
)
def test_a_separation_scan_refuses_a_configuration_it_cannot_separate(tmp_path, config):
    with pytest.raises(ConfigError, match="exact_windows"):
        run_separation_scan(config, TAUS, "x", ZSAVE, H, out_dir=tmp_path)


def test_the_command_separates_shards_and_merges(tmp_path, capsys):
    run_path = tmp_path / "run.toml"
    spec = ScanSpec(
        name="tiny_tg", taus=TAUS, zsave=ZSAVE, h_target=H, out_dir="out",
        backend=TEST_BACKEND,
    )  # fmt: skip
    dump_run(RunFile(config=_exact_config(), scan=spec), run_path)
    for i in range(2):
        assert main(["separate", str(run_path), "--shard", f"{i}/2"]) == 0
    assert main(["merge", str(run_path), "--shards", "2"]) == 0
    assert "2 delay points" in capsys.readouterr().out
    merged = Path(tmp_path / "out" / "tiny_tg_collected.h5")
    with h5py.File(merged, "r") as f:
        assert np.asarray(f["grid/field_part"]).item().decode() == FIELD_PART
        for name in ("Iω_win", "Iω_win_2_remainder", "Iω_win_nonlinear_reimaged"):
            assert np.all(np.any(np.asarray(f[name]) != 0, axis=(1, 2))), name
