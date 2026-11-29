# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Beamlets: HE11 far field, chromatic masks, k-space geometry anchors."""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.constants import c
from scipy.special import j1

from pnps.beams import (
    U11,
    GaussianBeam,
    UniformBeam,
    beamlets_from_fields,
    build_beamlet_fields,
    chromatic_mask,
    he11_far_field,
    quadrature_holediam,
    transverse_factor,
)
from pnps.exceptions import InstrumentError
from pnps.flux import launch_factor
from pnps.materials import silica_k2
from pnps.setup import build_setup
from pnps.simulate import simulate_delay_point
from tests.helpers import (
    D_HOLE,
    TEST_BACKEND,
    measured_energy,
    setup_admittance,
    tiny_config,
)


def _arms(setup, **overrides):
    """The three materialised arms of a setup's instrument (the reference rendering)."""
    cfg = setup.cfg
    args = {
        "beam": cfg.beam,
        "energy": cfg.energy,
        "mask_diam": cfg.mask_diam,
        "mask_spacing": cfg.mask_spacing,
        "apod": cfg.apod,
        "apod_param": cfg.apod_param,
        "k2": silica_k2(setup.tgrid, absorption=cfg.absorption),
        **overrides,
    }
    return build_beamlet_fields(
        setup.tgrid, setup.sgrid, e_omega=setup.e_omega_input, **args
    )


def test_he11_far_field_dc_and_singularity():
    a = 2.5e-6
    # k = 0: A = a^2 J1(u11) / u11.
    assert_allclose(
        float(np.asarray(he11_far_field(np.array(0.0), a))),
        a**2 * j1(U11) / U11,
        rtol=1e-12,
    )
    # The a*k = u11 ring is a removable singularity with a finite limit.
    on_ring = float(np.asarray(he11_far_field(np.array(U11 / a), a)))
    assert_allclose(on_ring, a**2 * j1(U11) ** 2 / 2, rtol=1e-12)
    near_ring = float(np.asarray(he11_far_field(np.array(U11 / a * (1 + 1e-7)), a)))
    assert_allclose(on_ring, near_ring, rtol=1e-5)


@pytest.mark.parametrize("apod", ["hard", "supergauss", "tanh"])
def test_chromatic_mask_hole_centre_and_far_field(apod):
    zmask = 0.1
    omega0 = 2 * np.pi * c / 260e-9
    omega = np.array([omega0])
    # The hole centre at (hx, hy) maps to k = h * omega / (c * zmask).
    k_centre = D_HOLE * omega0 / (c * zmask)
    k_axis = np.array([0.0, k_centre, 10 * k_centre])
    mask = chromatic_mask(
        k_axis,
        k_axis,
        omega,
        D_HOLE,
        D_HOLE,
        1e-3,
        zmask,
        apod,
        16.0 if apod != "tanh" else 1e-5,
    )
    assert mask.shape == (3, 3, 1)
    assert_allclose(float(mask[1, 1, 0]), 1.0, atol=1e-6)  # at the centre
    assert float(mask[2, 2, 0]) < 1e-6  # far outside the hole
    assert float(mask[0, 0, 0]) < 1e-6  # origin is a hole-diameter away


def test_chromatic_mask_nonpositive_frequency_is_dark():
    mask = chromatic_mask(
        np.array([0.0]),
        np.array([0.0]),
        np.array([0.0, -1e15]),
        0.0,
        0.0,
        1e-3,
        0.1,
        "hard",
        0.0,
    )
    assert float(np.sum(mask)) == 0.0


def test_beamlets_energy_and_k_position(tiny_setup):
    s = tiny_setup
    e_g1, e_g2, e_test = _arms(s)
    e_g12 = e_g1 + e_g2
    # Pre-mask normalisation: the masked beamlets carry less than the
    # requested energy, but a sizeable fraction of it.
    total = measured_energy(e_g12, s) + measured_energy(e_test, s)
    assert 0.001 * s.cfg.energy < total < s.cfg.energy
    # The setup's one-pass diagnostic is the same number.
    assert_allclose(s.beamlets.delivered_energy, total, rtol=1e-12)
    # The gate pair peaks at kx = +d omega0 / (c zmask) (both gates share
    # +kx), and the test beamlet at kx = -that.
    k_centre = D_HOLE * s.tgrid.omega0 / (c * s.cfg.beam.f_foc)
    profile = np.sum(np.abs(e_g12) ** 2, axis=(0, 2))
    k_peak = s.sgrid.kx[int(np.argmax(profile))]
    assert_allclose(k_peak, k_centre, atol=2 * (s.sgrid.kx[1] - s.sgrid.kx[0]))
    profile_t = np.sum(np.abs(e_test) ** 2, axis=(0, 2))
    k_peak_t = s.sgrid.kx[int(np.argmax(profile_t))]
    assert_allclose(k_peak_t, -k_centre, atol=2 * (s.sgrid.kx[1] - s.sgrid.kx[0]))


def test_beamlet_centred_in_real_space(tiny_setup):
    s = tiny_setup
    # The phase ramps put the focal spot at the centre of the spatial grid.
    et = np.fft.ifft2(_arms(s)[2], axes=(0, 1))
    profile = np.asarray(np.sum(np.abs(et) ** 2, axis=2))
    iy, ix = np.unravel_index(np.argmax(profile), profile.shape)
    n = s.sgrid.n
    assert abs(iy - n // 2) <= 1 and abs(ix - n // 2) <= 1


def test_uniform_beam_is_tophat(tiny_setup):
    # The ideal-instrument control: with flat illumination and a hard hole,
    # each arm's k-content at a given frequency is exactly the top-hat disc.
    s = tiny_setup
    _, _, e_test = _arms(
        s, beam=UniformBeam(f_foc=0.1), energy=1e-9, apod="hard", apod_param=0.0
    )
    # The flux launch weights each element by its obliquity (a 1e-5 tilt across the
    # disc); divided out, the illumination itself is flat.
    kx = s.sgrid.kx
    kperp2 = kx[:, None] ** 2 + kx[None, :] ** 2
    k2 = silica_k2(s.tgrid)
    launch = launch_factor(k2[:1], kperp2[:, :, None], s.tgrid.omega[:1])[:, :, 0]
    inside = np.abs(e_test[:, :, 0]) > 0  # omega0 bin
    vals = np.where(inside, np.abs(e_test[:, :, 0]) / np.where(inside, launch, 1.0), 0)
    inside = vals > 0
    assert inside.sum() > 0
    # flat inside the disc...
    assert_allclose(vals[inside], vals[inside].max(), rtol=1e-12)
    # ...with the expected disc area pi k_R^2 (within grid quantisation)
    k_r = s.tgrid.omega0 * 0.5e-3 / (c * 0.1)
    dk = s.sgrid.kx[1] - s.sgrid.kx[0]
    expected = np.pi * k_r**2 / dk**2
    assert 0.8 < inside.sum() / expected < 1.2


def test_rcos_mask_is_compact_and_antisymmetric():
    # The raised-cosine edge is exactly 1 inside D/2 - w, exactly 0 beyond
    # D/2 + w, and its transition satisfies phi(t) + phi(-t) = 1 — the
    # property that makes it an unbiased aperture weight.
    zmask, diam, width = 0.1, 1e-3, 3e-5
    omega0 = 2 * np.pi * c / 260e-9
    factor = zmask * c / omega0  # k -> mask-plane position
    offsets = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0]) * width
    k_axis = np.asarray((diam / 2 + offsets) / factor)
    zero = np.zeros(1)
    mask = np.asarray(
        chromatic_mask(
            zero, k_axis, np.array([omega0]), 0.0, 0.0, diam, zmask, "rcos", width
        )
    )[0, :, 0]
    assert mask[0] == 1.0 and mask[1] == 1.0  # saturated inside D/2 - w
    assert mask[-1] == 0.0 and mask[-2] == 0.0  # compact support, exactly zero
    assert_allclose(mask[3], 0.5, atol=1e-12)  # half transmission at the edge
    # antisymmetric about the edge: phi(+t) + phi(-t) = 1
    assert_allclose(mask[2] + mask[4], 1.0, atol=1e-12)


def test_area_mask_is_pixel_coverage():
    # The pixel-area mask is the exact hard hole averaged over each pixel:
    # bounded by [0, 1], saturated well inside and outside, and its total
    # is the disc area more accurately than point sampling manages.
    n, diam, zmask = 64, 1e-3, 0.1
    kx = np.asarray(2 * np.pi * np.fft.fftfreq(n, 4e-6))
    omega = np.array([2 * np.pi * c / 260e-9])
    kwargs = (kx, kx, omega, 0.0, 0.0, diam, zmask)
    area = np.asarray(chromatic_mask(*kwargs, "area", 8.0))[:, :, 0]
    hard = np.asarray(chromatic_mask(*kwargs, "hard", 0.0))[:, :, 0]
    assert area.min() == 0.0 and area.max() == 1.0
    assert np.all((area >= 0.0) & (area <= 1.0))
    # Saturated wherever the hard mask is not within a pixel of the edge.
    delta_k = float(kx[1] - kx[0])
    factor = zmask * c / float(omega[0])
    r = np.hypot(*np.meshgrid(np.asarray(kx), np.asarray(kx), indexing="ij")) * factor
    interior = r < diam / 2 - 2 * delta_k * factor
    exterior = r > diam / 2 + 2 * delta_k * factor
    assert np.all(area[interior] == 1.0) and np.all(area[exterior] == 0.0)
    # Unbiased: the pixel count matches the disc area better than point
    # sampling, which is off by the Gauss-circle fluctuation.
    exact = np.pi * (diam / 2 / factor) ** 2 / delta_k**2
    assert abs(area.sum() / exact - 1) < abs(hard.sum() / exact - 1)
    assert abs(area.sum() / exact - 1) < 2e-3


def test_area_mask_rejects_non_integer_supersampling():
    kx = np.asarray(2 * np.pi * np.fft.fftfreq(8, 4e-6))
    omega = np.array([2 * np.pi * c / 260e-9])
    with pytest.raises(ValueError, match="positive integer"):
        chromatic_mask(kx, kx, omega, 0.0, 0.0, 1e-3, 0.1, "area", 2.5)


@pytest.mark.parametrize(("apod", "pixels"), [("rcos", 2.0), ("tanh", 1.5)])
def test_quadrature_holediam_encloses_the_nominal_area(apod, pixels):
    # A smooth antisymmetric edge over-encloses the aperture by its second
    # moment, because the ring just outside the nominal radius is longer
    # than the ring just inside. The corrected diameter removes that term.
    n, diam, zmask = 192, 1e-3, 0.1
    kx = np.asarray(2 * np.pi * np.fft.fftfreq(n, 4e-6))
    omega = np.array([2 * np.pi * c / 260e-9])
    delta_k = float(kx[1] - kx[0])
    factor = zmask * c / float(omega[0])  # k -> mask-plane position
    param = pixels * delta_k * factor  # edge width, in mask-plane m
    exact = np.pi * (diam / 2 / factor) ** 2 / delta_k**2

    def enclosed(d):
        m = chromatic_mask(kx, kx, omega, 0.0, 0.0, d, zmask, apod, param)
        return float(np.sum(m)) / exact

    corrected = quadrature_holediam(diam, apod, param)
    assert corrected < diam  # the correction always shrinks the edge
    assert abs(enclosed(corrected) - 1) < 2e-3
    assert abs(enclosed(corrected) - 1) < abs(enclosed(diam) - 1) / 4


def test_quadrature_holediam_rejects_unusable_profiles():
    with pytest.raises(ValueError, match="antisymmetric"):
        quadrature_holediam(1e-3, "supergauss", 16.0)
    with pytest.raises(ValueError, match="too wide"):
        quadrature_holediam(1e-5, "rcos", 1e-3)


def test_beamlet_reimaged_truth_matches_the_gate_pair(tiny_setup):
    # The recorded on-axis truth is for ONE gate arm. The two gates are
    # mirror images in ky and the illumination is symmetric, so their focal
    # amplitudes coincide and the summed pair is exactly twice one arm.
    s = tiny_setup
    n = s.sgrid.n
    e_g1, e_g2, _ = _arms(s)
    pair = e_g1 + e_g2
    sign = (-1.0) ** (np.arange(n)[:, None] + np.arange(n)[None, :])
    centre_pair = np.sum(sign[:, :, None] * pair, axis=(0, 1)) / n**2
    closure = np.conj(setup_admittance(s)) * pair
    closure_pair = np.sum(sign[:, :, None] * closure, axis=(0, 1)) / n**2
    assert_allclose(
        np.real(centre_pair * np.conj(closure_pair)),
        4 * s.beamlets.i_omega_beamlet_reimaged,
        rtol=1e-10,
    )


def test_beamlet_reimaged_and_kintegrated_truths_are_not_proportional():
    # For flat illumination through a hard hole both truths are exact
    # counts: on axis the transmitted pixels add coherently (N^2), while the
    # k-integral adds their powers (N). Their ratio is therefore N/n^2 with
    # N the number of pixels the hole passes — which grows as omega^2,
    # because the hole subtends a fixed angle. The two truths differ by
    # nearly an order of magnitude across the band, which is why both are
    # recorded and why a re-imaged trace must not be compared to the
    # k-integrated truth.
    s = build_setup(tiny_config())
    bl = beamlets_from_fields(
        *_arms(
            s, beam=UniformBeam(f_foc=0.1), energy=1e-9, apod="hard", apod_param=0.0
        ),
        s.tgrid,
        s.sgrid,
        k2=silica_k2(s.tgrid),
    )
    omega = s.tgrid.omega
    band = (omega > 2 * np.pi * c / 400e-9) & (omega < 2 * np.pi * c / 200e-9)
    n = s.sgrid.n
    mask = chromatic_mask(
        np.asarray(s.sgrid.kx),
        np.asarray(s.sgrid.kx),
        np.asarray(omega),
        D_HOLE,
        D_HOLE,
        1e-3,
        0.1,
        "hard",
        0.0,
    )
    passed = np.asarray(np.sum(mask, axis=(0, 1)))  # pixels the hole passes
    ratio = bl.i_omega_beamlet_reimaged[band] / bl.i_omega_beamlet[band]
    # The counts are exact for equal pixels; the flux measure weights each pixel by
    # its obliquity, which departs from the axis's by at most theta^2 over the hole
    # (theta the largest angle to the axis inside it, in the slab).
    kx = np.asarray(s.sgrid.kx)
    k_perp = np.hypot(kx[:, None], kx[None, :])[:, :, None]
    k_slab = np.real(np.sqrt(silica_k2(s.tgrid)))[None, None, :]
    theta = np.where(mask > 0, k_perp / np.where(k_slab > 0, k_slab, 1.0), 0.0)
    obliquity = float(np.max(theta[:, :, band]) ** 2)
    assert_allclose(ratio, passed[band] / n**2, rtol=obliquity)
    assert ratio.max() / ratio.min() > 2.0  # far from proportional


def test_chromatic_mask_refuses_an_unknown_edge_profile():
    k = np.array([0.0, 4e5])
    omega = np.array([2 * np.pi * c / 260e-9])
    with pytest.raises(InstrumentError, match="apod must be one of"):
        chromatic_mask(k, k, omega, 0.0, 0.0, 1e-3, 0.1, "gaussian", 1e-5)


def test_gaussian_beam_far_field_is_the_focal_spots_spectrum(tiny_setup):
    # A focal field exp(-r^2 / w0^2) has the transverse spectrum
    # exp(-k^2 w0^2 / 4); the factor is that times unit-modulus centring ramps.
    sgrid = tiny_setup.sgrid
    w0 = 20e-6
    factor = transverse_factor(sgrid, GaussianBeam(w0=w0, f_foc=0.1))
    k_perp = np.hypot(sgrid.kx[:, None], sgrid.kx[None, :])
    assert_allclose(np.abs(factor), np.exp(-((k_perp * w0 / 2) ** 2)), rtol=1e-14)


def test_gaussian_beam_runs_end_to_end(tiny_zsave):
    # A focal spot the size of the HE11 one (a_scaled = 2.5 um), so the far field
    # (1/e^2 at k = 2 / w0, 6.7e5 rad/m) fills the input holes at k0 d / f = 2.4e5.
    setup = build_setup(tiny_config(beam=GaussianBeam(w0=3e-6, f_foc=0.1)))
    assert setup.beamlets.delivered_energy > 0.0
    result = simulate_delay_point(
        setup, 0.0, tiny_zsave, h_target=2.5e-6, backend=TEST_BACKEND
    )
    assert np.all(np.diff(result["energy"]) <= 0)
    assert np.max(result["i_omega_full"][-1]) > 0.0
