# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""What the lap budget removes: its share of the absorber, its loss and its warning."""

import logging

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.absorber import (
    lap_free_band,
    lap_loss_share,
    required_trange,
)
from pnps.bridge import build_bridge
from pnps.pulse import energy_prefactor
from pnps.setup import build_setup
from pnps.simulate import run_delay_point, simulate_delay_point
from tests.helpers import TEST_BACKEND, tiny_config

H = 0.25e-6


def _band(tgrid):
    return (tgrid.omega >= tgrid.omega_min) & (tgrid.omega <= tgrid.omega_max)


def test_a_linear_bin_loses_what_the_lap_budget_removes():
    # With no source and no transverse ramp a bin only decays, so the energy balance
    # is exact: what the lap budget removed is its share of what the bin lost.
    setup = build_setup(tiny_config(transverse_absorber=False))
    zsave = np.linspace(0.0, setup.cfg.thickness, 4)
    with build_bridge(setup, zsave, H, backend=TEST_BACKEND, nonlinear=False) as bridge:
        res = run_delay_point(bridge, 0.0)
    beam = res["i_omega_beam"]
    share = np.divide(
        setup.gamma_lap,
        setup.gamma_omega,
        out=np.zeros_like(setup.gamma_lap),
        where=setup.gamma_omega > 0.0,
    )
    assert_allclose(
        res["lap_lost"],
        share * (beam[0] - beam[-1]),
        rtol=1e-9,
        atol=1e-12 * float(np.max(beam[0])),
    )
    assert np.sum(res["lap_lost"]) > 0.0  # the tiny window is short for its band


def test_the_lap_loss_does_not_depend_on_the_planes(tiny_setup):
    # Each interval is solved exactly for a steady source, so the planes only
    # sample how the source varies: six and eleven planes agree to 1e-3 (measured
    # 3.4e-4; a trapezoid of the loss rate is off by a factor 1.5 to 2 here).
    lost = []
    for n_z in (6, 11):
        zsave = np.linspace(0.0, tiny_setup.cfg.thickness, n_z)
        res = simulate_delay_point(
            tiny_setup, 0.0, zsave, h_target=H, backend=TEST_BACKEND
        )
        lost.append(np.sum(res["lap_lost"]))
    assert lost[0] > 0.0
    assert abs(lost[0] / lost[1] - 1) < 1e-3


@pytest.mark.medium
def test_the_lap_loss_is_what_a_longer_window_keeps():
    # A window four times as long holds the whole band's walk-off, and its bins
    # interleave with the short window's, so over the same frequency cells the
    # short run's kept and lost energy should be the long run's kept energy, up to
    # how differently the two grids sample the input there (their entrance
    # energies differ by 7 % on this coarse band; the totals agree to that ratio
    # within 1e-3, measured 3e-4).
    short = build_setup(tiny_config())
    window = short.tgrid.nt * short.tgrid.delta_t
    long = build_setup(tiny_config(trange=4 * window * (1 - 1e-9)))
    assert long.tgrid.nt == 4 * short.tgrid.nt
    assert not np.any(long.gamma_lap[_band(long.tgrid)] > 0.0)
    zsave = np.linspace(0.0, short.cfg.thickness, 6)
    runs = {
        name: simulate_delay_point(setup, 0.0, zsave, h_target=H, backend=TEST_BACKEND)
        for name, setup in (("short", short), ("long", long))
    }
    omega = short.tgrid.omega
    d_omega = omega[1] - omega[0]
    absorbed = _band(short.tgrid) & (short.gamma_lap > 0.0)
    lo, hi = omega[absorbed].min() - d_omega / 2, omega[absorbed].max() + d_omega / 2
    cells = (long.tgrid.omega >= lo) & (long.tgrid.omega < hi)
    pre_s = energy_prefactor(short.tgrid, short.sgrid)
    pre_l = energy_prefactor(long.tgrid, long.sgrid)
    beam_s, beam_l = runs["short"]["i_omega_beam"], runs["long"]["i_omega_beam"]
    entrance = pre_s * beam_s[0, absorbed].sum() / (pre_l * beam_l[0, cells].sum())
    kept = pre_s * beam_s[-1, absorbed].sum()
    lost = pre_s * runs["short"]["lap_lost"][absorbed].sum()
    assert lost > 0.1 * kept  # the lap budget takes a good part of this band
    held = pre_l * beam_l[-1, cells].sum()
    assert abs((kept + lost) / held / entrance - 1) < 1e-3


def test_the_required_window_absorbs_nothing_in_band(caplog):
    tiny = build_setup(tiny_config())
    cfg = tiny.cfg
    needed = required_trange(tiny.tgrid, cfg.thickness, cfg.time_headroom)
    caplog.clear()  # the tiny window's own warning
    with caplog.at_level(logging.WARNING, logger="pnps.setup"):
        setup = build_setup(tiny_config(trange=needed))
    assert not caplog.records
    band = _band(setup.tgrid)
    assert not np.any(setup.gamma_lap[band] > 0.0)
    lam = 2 * np.pi * 299792458.0 / setup.tgrid.omega[band]
    assert lap_free_band(setup.tgrid, setup.gamma_lap) == (lam.min(), lam.max())


def test_a_short_window_is_named_with_the_window_that_keeps_the_band(caplog):
    with caplog.at_level(logging.WARNING, logger="pnps.setup"):
        setup = build_setup(tiny_config())
    (record,) = caplog.records
    lam_short, lam_long = lap_free_band(setup.tgrid, setup.gamma_lap)
    cfg = setup.cfg
    assert min(cfg.lam_lims) < lam_short < lam_long <= max(cfg.lam_lims) + 1e-12
    needed = required_trange(setup.tgrid, cfg.thickness, cfg.time_headroom)
    assert f"{needed * 1e15:.4g} fs" in record.getMessage()


def test_a_band_without_energy_has_no_share():
    omega = np.array([1e16, 2e16])
    assert np.isnan(lap_loss_share(np.zeros(2), np.zeros(2), omega, (1e-9, 1e-6)))
