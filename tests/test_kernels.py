# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The shared scalar bodies against the NumPy expressions they transcribe.

The input former and the save-pass reduction evaluate the chromatic hole model one
element at a time with these bodies. They are only useful if they compute what the
array reference computes, so each is compared here element by element over a range
that includes the guarded branches: evanescent elements, non-positive frequencies,
and the propagating interior.
"""

import os
import sys
import types

import numba
import numpy as np
import pytest
from numba.core.config import NUMBA_NUM_THREADS  # pyright: ignore[reportAttributeAccessIssue]
from numpy.testing import assert_allclose
from scipy.constants import c

from pnps.beams import chromatic_mask
from pnps.exceptions import ThreadBindingWarning
from pnps.flux import axial_admittance, launch_factor
from pnps.kernels import (
    APOD_CODES,
    admittance,
    apod_code,
    area_weight,
    hole_weight,
    launch_weight,
    mask_plane_radius,
    profile_weight,
    release_main_thread,
    size_thread_pool,
)

EPS = np.finfo(float).eps


@pytest.fixture(scope="module")
def sample():
    """A spread of (k2, kperp2, omega) covering every branch."""
    rng = np.random.default_rng(20260903)
    n = 4000
    omega = np.concatenate(
        [np.zeros(20), -rng.uniform(0, 1e16, 20), rng.uniform(1e14, 1.5e16, n - 40)]
    )
    k2 = (1.5 * omega / 299792458.0) ** 2
    # Half the samples evanescent (kperp2 > k2), half propagating.
    kperp2 = k2 * rng.uniform(0.0, 2.0, omega.size)
    return omega, k2, kperp2


def _absorbing(k2):
    """The sample's squares with a small loss on every other element."""
    loss = np.where(np.arange(k2.size) % 2 == 0, 1e-4 * k2, 0.0)
    return k2 + 1j * loss


def test_admittance_matches_the_array_expression(sample):
    omega, k2, kperp2 = sample
    k2 = _absorbing(k2)
    got = np.array(
        [admittance(a, b, w) for a, b, w in zip(k2, kperp2, omega, strict=True)]
    )
    want = axial_admittance(k2, kperp2, omega)
    # One complex root and one division either way.
    assert_allclose(got, want, rtol=4 * EPS, atol=0)
    # Zero exactly where the column does not propagate or omega is not positive.
    dark = (k2.real - kperp2 <= 0.0) | (omega <= 0.0)
    assert np.all(got[dark] == 0.0)
    assert np.all(np.real(got[~dark]) > 0.0)


def test_launch_weight_matches_the_array_expression(sample):
    omega, k2, kperp2 = sample
    # Air carries less than the slab: transverse wavevectors up to the slab's k.
    k2 = _absorbing(k2)
    got = np.array(
        [launch_weight(a, b, w) for a, b, w in zip(k2, kperp2, omega, strict=True)]
    )
    want = launch_factor(k2, kperp2, omega)
    assert_allclose(got, want, rtol=8 * EPS, atol=0)
    # A component air cannot carry is not launched.
    air_dark = (kperp2 >= (omega / c) ** 2) | (omega <= 0.0)
    assert np.all(got[air_dark] == 0.0)
    # Normal incidence on a lossless index n: sqrt(1 / n).
    assert launch_weight(1.5**2 + 0j, 0.0, c) == pytest.approx(np.sqrt(1 / 1.5))


def test_apod_code_names_every_profile_and_refuses_others():
    assert {apod_code(name) for name in APOD_CODES} == set(APOD_CODES.values())
    with pytest.raises(ValueError, match="unknown apod"):
        apod_code("gaussian")


def _mask_grid(n=24, nt=12, seed=7):
    """A momentum/frequency grid on which a 1 mm hole spans a few pixels."""
    rng = np.random.default_rng(seed)
    kx = np.asarray(2 * np.pi * np.fft.fftfreq(n, 4e-6))
    omega = np.concatenate(
        [np.zeros(2), 2 * np.pi * 299792458.0 / rng.uniform(150e-9, 600e-9, nt - 2)]
    )
    return kx, omega


@pytest.mark.parametrize(
    ("apod", "param"),
    [("hard", 0.0), ("supergauss", 16.0), ("tanh", 3.9e-4), ("rcos", 6.5e-5)],
)
def test_profile_weight_matches_chromatic_mask(apod, param):
    kx, omega = _mask_grid()
    holex = holey = -1e-3
    holediam, zmask = 1e-3, 0.1
    want = chromatic_mask(kx, kx, omega, holex, holey, holediam, zmask, apod, param)
    code = APOD_CODES[apod]
    got = np.zeros_like(want)
    for k, w in enumerate(omega):
        if w <= 0:
            continue  # the mapping diverges; chromatic_mask reports zero
        factor = zmask * c / w
        for iy in range(kx.size):
            for ix in range(kx.size):
                radius = mask_plane_radius(kx[ix], kx[iy], factor, holex, holey)
                got[iy, ix, k] = profile_weight(radius, holediam, code, param)
    # Same terms in the same order, but the transcendentals may come from
    # different implementations (numba's against NumPy's vectorised pow, tanh
    # and sin), so a handful of elements can land a few ulps apart. The raised
    # cosine additionally uses its compact support to skip the sine outside the
    # transition band, where the answer is exactly 1 or 0 either way.
    assert_allclose(got, want, rtol=16 * EPS, atol=16 * EPS)


@pytest.mark.parametrize("sub", [1, 2, 4])
def test_area_weight_matches_chromatic_mask_including_the_early_out(sub):
    kx, omega = _mask_grid()
    holex = holey = -1e-3
    holediam, zmask = 1e-3, 0.1
    delta_kx = float(kx[1] - kx[0])
    want = chromatic_mask(
        kx, kx, omega, holex, holey, holediam, zmask, "area", float(sub)
    )
    got = np.zeros_like(want)
    for k, w in enumerate(omega):
        if w <= 0:
            continue
        factor = zmask * c / w
        for iy in range(kx.size):
            for ix in range(kx.size):
                got[iy, ix, k] = area_weight(
                    kx[ix], kx[iy], factor, delta_kx, delta_kx,
                    holex, holey, holediam, sub,
                )  # fmt: skip
    # The covered fraction is a count of subsamples over sub^2, so the
    # early-out must reproduce it exactly: any pixel whose coverage could
    # round either way falls through to the full supersampling.
    assert np.array_equal(got, want)
    # And the early-out has to be doing something: on this grid most pixels
    # are wholly inside or wholly outside the hole.
    interior_or_exterior = np.mean((want == 0.0) | (want == 1.0))
    assert interior_or_exterior > 0.5


@pytest.mark.parametrize("apod", ["supergauss", "rcos", "area"])
def test_hole_weight_dispatches_to_the_rendering(apod):
    kx, omega = _mask_grid()
    holex = holey = -1e-3
    param = {"supergauss": 16.0, "rcos": 6.5e-5, "area": 4.0}[apod]
    want = chromatic_mask(kx, kx, omega, holex, holey, 1e-3, 0.1, apod, param)
    delta_k = float(kx[1] - kx[0])
    got = np.zeros_like(want)
    for k, w in enumerate(omega):
        if w <= 0:
            continue
        for iy in range(kx.size):
            for ix in range(kx.size):
                got[iy, ix, k] = hole_weight(
                    kx[ix], kx[iy], 0.1 * c / w, delta_k, delta_k, holex, holey,
                    1e-3, apod_code(apod), param, round(param),
                )  # fmt: skip
    assert_allclose(got, want, rtol=16 * EPS, atol=16 * EPS)


def test_the_thread_pool_is_held_within_solprops_budget(monkeypatch):
    # SOLPROP_THREADS bounds the budget; the pool follows it, never above numba's own
    # ceiling.
    original = numba.get_num_threads()
    monkeypatch.setenv("SOLPROP_THREADS", "1")
    try:
        assert size_thread_pool() == 1 == numba.get_num_threads()
    finally:
        numba.set_num_threads(original)
    monkeypatch.delenv("SOLPROP_THREADS")
    try:
        assert 1 <= size_thread_pool() <= NUMBA_NUM_THREADS
    finally:
        numba.set_num_threads(original)


@pytest.mark.skipif(
    not hasattr(os, "sched_setaffinity") or len(os.sched_getaffinity(0)) < 2,
    reason="needs CPU affinity and at least two CPUs",
)
def test_a_main_thread_bound_to_one_cpu_is_given_its_cpus_back(monkeypatch):
    # What OMP_PROC_BIND does when solprop's native backend starts: the process had
    # these CPUs at import (PROCESS_CPUS), and the main thread is left with one.
    cpus = os.sched_getaffinity(0)
    monkeypatch.setitem(
        sys.modules, "solprop_native", types.SimpleNamespace(PROCESS_CPUS=tuple(cpus))
    )
    os.sched_setaffinity(0, {min(cpus)})
    try:
        with pytest.warns(ThreadBindingWarning, match="OMP_PROC_BIND"):
            assert release_main_thread()
        assert os.sched_getaffinity(0) == cpus
        assert not release_main_thread()  # nothing left to undo
    finally:
        os.sched_setaffinity(0, cpus)


def test_nothing_is_released_without_the_native_backend_or_cpu_affinity(monkeypatch):
    monkeypatch.delitem(sys.modules, "solprop_native", raising=False)
    assert not release_main_thread()
    monkeypatch.setitem(
        sys.modules, "solprop_native", types.SimpleNamespace(PROCESS_CPUS=(0, 1))
    )
    monkeypatch.delattr(os, "sched_setaffinity", raising=False)
    assert not release_main_thread()
