# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Material data: the fused-silica index, the Kerr index and the Raman fraction."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c, epsilon_0
from solprop.physdata.glasses import SellmeierGlass

from pnps import materials
from pnps.exceptions import MaterialError
from pnps.materials import (
    beta0_ref,
    beta1_ref,
    chi3_sio2,
    silica_index,
    silica_n2,
    silica_raman_fraction,
)

OMEGA_260 = 2 * np.pi * c / 260e-9


def test_silica_index_at_the_helium_d_line():
    # Fused silica's index at 587.6 nm is 1.4585 (Malitson 1965 measured 1.45846);
    # grades and fits differ by a few 1e-4, so the check is to 1e-3.
    n = silica_index(2 * np.pi * c / 587.6e-9)
    assert_allclose(np.real(n), 1.4585, atol=1e-3)


def test_silica_index_shows_normal_dispersion():
    omega = 2 * np.pi * c / np.array([260e-9, 400e-9, 1030e-9])
    n = np.real(silica_index(omega))
    assert n.shape == (3,)
    assert np.all(np.diff(n) < 0)  # n falls with wavelength


def test_optmat_index_absorbs_in_the_deep_ultraviolet_only_when_asked():
    # optmat's fit carries silica's absorption edge: kappa rises by orders of
    # magnitude between 260 nm and 143 nm.
    omega = 2 * np.pi * c / np.array([143e-9, 260e-9])
    absorbing = silica_index(omega, absorption=True)
    assert np.imag(absorbing)[0] > 1e-3
    assert 0.0 <= np.imag(absorbing)[1] < 1e-9
    # By default the loss is dropped and the real index is the same model's.
    lossless = silica_index(omega)
    assert np.all(np.imag(lossless) == 0.0)
    assert np.array_equal(np.real(lossless), np.real(absorbing))


def test_silica_n2_reports_the_extrapolation_below_350_nm():
    n2, extrapolated = silica_n2(260e-9)
    assert extrapolated
    # The fit rises towards the ultraviolet, above its near-infrared value and
    # within the range measured deep-UV values span.
    assert 2.7e-20 < n2 < 5e-20
    n2_ir, extrapolated_ir = silica_n2(1030e-9)
    assert not extrapolated_ir
    assert n2_ir < n2


def test_raman_fraction_is_the_paired_bundle_value():
    # Hollenbeck and Cantrell's shape paired with the Kerr fit: f_R = 0.2188.
    assert_allclose(silica_raman_fraction(), 0.2188, atol=5e-5)


def test_chi3_follows_from_n2():
    n0 = np.real(silica_index(OMEGA_260))
    n2 = silica_n2(260e-9)[0]
    assert_allclose(chi3_sio2(260e-9), 4 / 3 * n2 * epsilon_0 * c * n0**2, rtol=1e-10)


def test_group_index_at_carrier():
    # Group index of fused silica at 260 nm is ~1.6 (steep UV dispersion).
    ng = beta1_ref(260e-9) * c
    assert 1.55 < ng < 1.70
    # And beta0 is simply Re n * omega / c.
    n = np.real(silica_index(OMEGA_260))
    assert_allclose(beta0_ref(260e-9), n * OMEGA_260 / c)


def test_a_lossless_index_needs_an_optmat_glass(monkeypatch):
    # The lossless index is optmat's model taken as real, which only an optmat
    # glass can give; any other default silica is refused by name.
    sellmeier = SellmeierGlass(
        name="one_pole",
        source="a test glass",
        wavelength_range=(0.2e-6, 3e-6),
        citation="none",
        poles=((1.1, 0.1),),
    )
    monkeypatch.setattr(materials, "fused_silica", lambda: sellmeier)
    materials._optmat_silica.cache_clear()
    try:
        with pytest.raises(MaterialError, match="not an optmat glass"):
            materials._optmat_silica(False)
    finally:
        materials._optmat_silica.cache_clear()
