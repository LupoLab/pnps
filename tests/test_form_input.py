# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The on-the-fly input former against the materialised reference rendering."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.beams import beamlets_from_fields, build_beamlet_fields, tanh_apod_default
from pnps.exceptions import InstrumentError
from pnps.form_input import ARMS, beamlet_diagnostics, form_arm, form_input
from pnps.setup import build_setup
from tests.helpers import medium, sd_config, tiny_config


def _reference_input(setup, tau):
    """The delayed input from three materialised arms (the NumPy rendering)."""
    cfg = setup.cfg
    e_g1, e_g2, e_test = build_beamlet_fields(
        setup.tgrid, setup.sgrid, cfg.beam, setup.e_omega_input, cfg.energy,
        cfg.mask_diam, cfg.mask_spacing, cfg.apod, cfg.apod_param, **medium(setup),
    )  # fmt: skip
    phase = np.exp(1j * setup.tgrid.omega * tau)
    return (e_g1 + e_g2) + e_test * phase, (e_g1, e_g2, e_test)


@pytest.mark.parametrize("apod", ["supergauss", "tanh", "area"])
@pytest.mark.parametrize("tau", [0.0, 3e-15])
def test_former_matches_the_materialised_arms(apod, tau):
    probe = build_setup(tiny_config())
    param = {
        "supergauss": 16.0,
        "tanh": tanh_apod_default(probe.tgrid, probe.sgrid, 0.1),
        "area": 4.0,
    }[apod]
    setup = build_setup(tiny_config(apod=apod, apod_param=param))
    want, _ = _reference_input(setup, tau)
    got = form_input(setup.former, tau)
    # The same products in the same order, but the normalisation comes from the
    # factors rather than the assembled array (an ulp apart, see
    # pnps.beams.illumination_scale) and the transcendentals of the profiles and the
    # launch weight from numba rather than NumPy: a few ulps of the peak.
    peak = np.max(np.abs(want))
    assert np.max(np.abs(got - want)) <= 8 * np.finfo(float).eps * peak
    assert got.flags.c_contiguous and got.dtype == np.complex128


def test_beamlet_diagnostics_match_the_materialised_arms():
    setup = build_setup(tiny_config())
    _, arms = _reference_input(setup, 0.0)
    want = beamlets_from_fields(*arms, setup.tgrid, setup.sgrid, **medium(setup))
    got = beamlet_diagnostics(setup.former, setup.tgrid, setup.sgrid)
    # Sums over n^2 = 4096 terms in a different order: n^2 eps relative bounds the
    # summation alone (Higham, eq. 4.4); the on-axis sum cancels, so it is held
    # to the same bound on the spectrum's peak rather than per bin.
    bound = setup.sgrid.n**2 * np.finfo(float).eps
    assert_allclose(got.i_omega_beamlet, want.i_omega_beamlet, rtol=bound)
    assert_allclose(
        got.i_omega_beamlet_reimaged,
        want.i_omega_beamlet_reimaged,
        rtol=bound,
        atol=bound * want.i_omega_beamlet_reimaged.max(),
    )
    assert_allclose(got.delivered_energy, want.delivered_energy, rtol=bound)


def test_former_writes_into_a_given_array_and_checks_it(tiny_setup):
    out = np.empty(tiny_setup.former.shape, dtype=np.complex128)
    result = form_input(tiny_setup.former, 1e-15, out)
    assert result is out
    assert np.array_equal(out, form_input(tiny_setup.former, 1e-15))
    with pytest.raises(ValueError, match="C-contiguous complex128"):
        form_input(tiny_setup.former, 0.0, np.empty((2, 2, 2), dtype=complex))
    with pytest.raises(ValueError, match="C-contiguous complex128"):
        form_input(tiny_setup.former, 0.0, out.astype(np.complex64))


def test_former_input_is_dark_off_the_positive_band(tiny_setup):
    # Non-positive frequencies carry no physical field (the chromatic mapping
    # diverges there), and the band-limited spectrum vanishes outside the active
    # band, so solprop's hard band limit never touches the input.
    e = form_input(tiny_setup.former, 0.0)
    off_band = ~tiny_setup.tgrid.sidx
    assert np.all(e[:, :, off_band] == 0.0)
    assert np.all(e[:, :, tiny_setup.tgrid.omega <= 0] == 0.0)


def test_former_forms_any_subset_of_the_arms(tiny_setup):
    former, tau = tiny_setup.former, 2e-15
    whole = form_input(former, tau)
    assert np.array_equal(form_input(former, tau, arms=ARMS), whole)
    # The former is linear in the arms: the single arms sum to the whole input to
    # rounding of its largest element.
    singles = sum(form_input(former, tau, arms=(arm,)) for arm in ARMS)
    assert_allclose(singles, whole, rtol=0, atol=1e-14 * np.abs(whole).max())
    # The gates carry no delay; the test arm alone is its zero-delay self, delayed.
    gates = form_input(former, tau, arms=("gate1", "gate2"))
    assert np.array_equal(gates, form_input(former, 0.0, arms=("gate2", "gate1")))
    phase = np.exp(1j * former.omega * tau)
    assert_allclose(
        form_input(former, tau, arms=("test",)),
        form_arm(former, "test") * phase,
        rtol=0,
        atol=1e-14 * np.abs(whole).max(),
    )


@pytest.mark.parametrize(
    ("arms", "match"),
    [((), "empty"), (("gate3",), "among"), (("gate1", "probe"), "among")],
)
def test_former_refuses_an_unknown_subset(tiny_setup, arms, match):
    with pytest.raises(InstrumentError, match=match):
        form_input(tiny_setup.former, 0.0, arms=arms)


def test_former_refuses_an_arm_the_layout_lacks():
    former = build_setup(sd_config()).former
    with pytest.raises(InstrumentError, match="'gate2'"):
        form_input(former, 0.0, arms=("gate1", "gate2"))
    with pytest.raises(InstrumentError, match="'gate2'"):
        form_arm(former, "gate2")
