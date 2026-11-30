# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The delay check: what light that wraps the time window can do at a delay point."""

import numpy as np
import pytest

from pnps.absorber import (
    WRAP_COUPLING_LIMIT,
    group_walkoff,
    wrap_attenuation,
    wrap_coupling,
)
from pnps.exceptions import ConfigError
from pnps.scan import run_scan, run_separation_scan
from pnps.setup import Setup, build_setup
from pnps.simulate import (
    _check_delay,  # pyright: ignore[reportPrivateUsage] - the guard under test
)
from tests.helpers import tiny_config

#: The production time grid (250 fs requested, 600 points) and slab, on the tiny
#: transverse grid: the check reads only the time grid, the slab and the input.
PRODUCTION = {"thickness": 40e-6, "trange": 250e-15, "time_headroom": 55e-15}

FS = 1e-15


def _admitted(setup: Setup, tau: float) -> bool:
    try:
        _check_delay(setup, tau)
    except ConfigError:
        return False
    return True


def _coupling(setup: Setup, tau: float) -> float:
    return wrap_coupling(
        setup.tgrid, setup.cfg.thickness, setup.gamma_omega, setup.e_omega_input, tau
    )


def _window(setup: Setup) -> float:
    return setup.tgrid.nt * setup.tgrid.delta_t


@pytest.fixture(scope="module")
def production() -> Setup:
    return build_setup(tiny_config(**PRODUCTION))


def test_the_production_grid_is_the_one_the_campaign_runs(production):
    # 250 fs requested is 600 points of 260.18 fs; its lap budget starts at 150.2 fs.
    assert production.tgrid.nt == 600
    assert _window(production) == pytest.approx(260.18e-15, abs=0.01e-15)


@pytest.mark.parametrize(
    ("chirp", "lowest", "highest"),
    [
        ({}, -40.0, 80.0),  # the 1 fs pulse
        ({"gdd": 2e-30}, -60.0, 80.0),
        ({"gdd": -2e-30}, -60.0, 80.0),
        ({"tod": 2e-45, "time_headroom": 65e-15}, -60.0, 80.0),
    ],
)
def test_the_long_delay_ranges_are_admitted_on_the_production_grid(
    chirp, lowest, highest
):
    # The coupling grows with |tau| (test below), so a range is admitted when its
    # ends are; the third-order chirp needs a longer headroom for +80 fs.
    setup = build_setup(tiny_config(**(PRODUCTION | chirp)))
    assert highest * FS > 0.75 * setup.cfg.time_headroom  # beyond the old rule
    for tau in (lowest * FS, highest * FS):
        assert _admitted(setup, tau)


def test_a_delay_whose_wrap_lands_before_the_ramp_is_refused(production):
    # At 110 fs light reaches the other pulse after T - 110 fs - (support) of
    # walk-off, under the lap budget's start at T - 2 H: bins walk that far
    # unabsorbed, so nothing stops it.
    budget = _window(production) - 2 * production.cfg.time_headroom
    walk = _window(production) - 110 * FS - 6 * FS  # the 1 fs pulse's support
    assert walk < budget
    assert wrap_attenuation(
        production.tgrid,
        production.cfg.thickness,
        production.gamma_omega,
        np.array([walk]),
    )[0] == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ConfigError, match="time_headroom"):
        _check_delay(production, 110 * FS)


def test_the_third_order_chirp_reaches_the_other_pulse_at_80_fs():
    # Its late wing walks late and wraps before the lap budget acts: the coupling
    # is about 1e-3 on the production headroom.
    setup = build_setup(tiny_config(**PRODUCTION, tod=2e-45))
    assert _coupling(setup, 80 * FS) > 100 * WRAP_COUPLING_LIMIT
    assert not _admitted(setup, 80 * FS)


@pytest.mark.parametrize("config", [{}, PRODUCTION])
def test_every_delay_the_headroom_rule_admitted_is_still_admitted(config):
    setup = build_setup(tiny_config(**config))
    limit = 0.75 * setup.cfg.time_headroom
    for tau in np.linspace(-limit, limit, 31):
        assert _admitted(setup, float(tau))


def test_the_headroom_rule_admits_what_the_coupling_alone_would_not(tiny_setup):
    # On the tiny 5 um grid the slab is too thin for the lap budget to reach the
    # limit at the edge of the old rule; the rule keeps those delays admitted.
    edge = 0.75 * tiny_setup.cfg.time_headroom
    assert _coupling(tiny_setup, edge) > WRAP_COUPLING_LIMIT
    assert _admitted(tiny_setup, edge)
    assert not _admitted(tiny_setup, edge + 0.5 * FS)


def test_the_coupling_grows_with_the_delay(production):
    couplings = [_coupling(production, tau * FS) for tau in range(0, 121, 5)]
    assert np.all(np.diff(couplings) >= 0.0)
    assert _coupling(production, -60 * FS) == _coupling(production, 60 * FS)


def test_the_attenuation_is_the_least_over_the_bins_that_walk_so_far(tiny_setup):
    tgrid, thickness = tiny_setup.tgrid, tiny_setup.cfg.thickness
    gamma = tiny_setup.gamma_omega
    walkoff = group_walkoff(tgrid, thickness)
    walks = np.linspace(-5 * FS, 1.2 * float(np.max(walkoff)), 97)
    got = wrap_attenuation(tgrid, thickness, gamma, walks)
    for walk, value in zip(walks, got, strict=True):
        reaching = (walkoff >= walk) & (walkoff > 0.0)
        if walk <= 0.0:
            expected = 0.0
        elif not reaching.any():
            expected = np.inf
        else:
            expected = float(
                np.min(gamma[reaching] * walk * thickness / walkoff[reaching])
            )
        # The same products in a different order: rounding.
        assert value == pytest.approx(expected, rel=1e-12)
    assert np.all(got[1:] >= got[:-1])


def test_the_coupling_is_its_definition_over_every_pair_of_times(tiny_setup):
    tgrid = tiny_setup.tgrid
    nt, dt = tgrid.nt, tgrid.delta_t
    power = np.abs(np.fft.ifft(tiny_setup.e_omega_input)) ** 2
    power /= np.max(power)
    t = (np.arange(nt) - nt // 2) * dt
    for tau in (0.0, 8 * FS, 13 * FS):
        walk = nt * dt - tau - np.abs(t[:, None] - t[None, :])
        attenuation = wrap_attenuation(
            tgrid, tiny_setup.cfg.thickness, tiny_setup.gamma_omega, walk
        )
        direct = np.max(np.sqrt(power)[:, None] * power[None, :] * np.exp(-attenuation))
        # The same products, maximised in a different order.
        assert _coupling(tiny_setup, tau) == pytest.approx(float(direct), rel=1e-12)


def test_pulses_that_meet_through_the_wrap_couple_fully(tiny_setup):
    # A delay of one window puts the pulses on each other with no walk at all.
    assert _coupling(tiny_setup, _window(tiny_setup)) == pytest.approx(1.0)
    assert not _admitted(tiny_setup, _window(tiny_setup))


def test_a_scan_is_refused_before_its_first_point(tmp_path):
    with pytest.raises(ConfigError, match="time_headroom"):
        run_scan(
            tiny_config(),
            np.array([0.0, 20 * FS]),
            "refused",
            np.array([0.0]),
            1e-6,
            tmp_path,
        )
    assert not any(tmp_path.iterdir())


def test_a_separation_scan_is_refused_before_its_first_point(tmp_path):
    with pytest.raises(ConfigError, match="time_headroom"):
        run_separation_scan(
            tiny_config(exact_windows=True),
            np.array([0.0, 20 * FS]),
            "refused",
            np.array([0.0]),
            1e-6,
            tmp_path,
        )
    assert not any(tmp_path.iterdir())
