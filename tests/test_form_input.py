# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The on-the-fly input former against the materialised reference rendering."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.beams import beamlets_from_fields, build_beamlet_fields, tanh_apod_default
from pnps.form_input import beamlet_diagnostics, form_input
from pnps.setup import build_setup
from tests.helpers import medium, tiny_config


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
