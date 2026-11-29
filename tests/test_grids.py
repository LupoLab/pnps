# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Grid construction: anchors derived from the production configuration."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pnps.grids import fft_size, optimal_spatial_grid, space_grid, time_grid


def test_fft_size_pow2_rounds_up():
    assert fft_size(100, "pow2") == 128
    assert fft_size(256, "pow2") == 256


def test_fft_size_smooth_is_even_235_smooth():
    assert fft_size(101, "smooth") == 108  # 2^2 * 27
    assert fft_size(37, "smooth") == 40
    assert fft_size(256, "smooth") == 256


def test_fft_size_rejects_unknown_mode():
    with pytest.raises(ValueError, match="mode"):
        fft_size(10, "nope")


def test_time_grid_production_anchor():
    # The production window: delta_t is fixed by the blue edge with 10%
    # headroom; 110 fs at pow2 rounding gives exactly 256 samples.
    tg = time_grid(260e-9, (143e-9, 600e-9), 110e-15, "pow2")
    assert tg.nt == 256
    assert_allclose(tg.delta_t, 0.4336333e-15, rtol=1e-5)
    # omega is absolute, FFT-ordered: element 0 is the carrier.
    assert_allclose(tg.omega[0], tg.omega0, rtol=1e-14)
    assert tg.sidx.sum() > 0


def test_time_grid_rejects_carrier_outside_limits():
    with pytest.raises(ValueError, match="lam_lims"):
        time_grid(700e-9, (143e-9, 600e-9), 110e-15)


def test_space_grid_layout():
    sg = space_grid(366e-6, 768)
    # Half-width carries the inherited 10% margin.
    assert_allclose(sg.delta_x, 2 * 366e-6 * 1.1 / 768, rtol=1e-14)
    assert sg.kx[0] == 0.0
    assert_allclose(sg.x[768 // 2], 0.0, atol=1e-20)
    assert_allclose(sg.k_nyquist, np.pi / sg.delta_x, rtol=1e-14)


def test_space_grid_rejects_odd_n():
    with pytest.raises(ValueError, match="even"):
        space_grid(1e-4, 63)


def test_optimal_spatial_grid_reproduces_production_choice():
    r_max, n = optimal_spatial_grid(0.1, 1e-3, 1e-3, 143e-9, 600e-9)
    assert_allclose(r_max, 366e-6, rtol=2e-3)
    assert n == 768
