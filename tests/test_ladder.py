# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The validation ladder: solprop integrating this package's model.

Each rung tests that propagation against something it shares no integrator with, on the
tiny configuration (``tests/conftest.py``):

- (i) **exact linear parity** -- without the Kerr response the interaction-picture
  march must reproduce the exact propagator ``exp(L z)`` of the independent NumPy
  reference, and a co-moving frame (a per-frequency phase) must not move an
  observable;
- (ii) **first Born** -- the emergent four-wave-mixing field, isolated at field level,
  against the Gauss-Legendre quadrature of the linearly propagated source;
- (iii) **observed order** -- Richardson differences of the observables fall at the
  march's order: four for RK4IP, five for DOPRI5;
- (iv) **invariants** -- energy never grows, the signal corner is exactly dark at
  z = 0 behind compact windows, and the isolated signal power is cubic in the
  energy. (The host reduction against its NumPy reference is in
  ``tests/test_reduce_numba.py``.)

Run with ``pytest -s`` to see the measured numbers each rung prints.
"""

from dataclasses import replace
from functools import cache

import numpy as np
import pytest

from pnps.beams import tanh_apod_default
from pnps.bridge import build_bridge
from pnps.calibrate import convergence_order
from pnps.extraction import WindowSpec
from pnps.reference import apply_linear, first_born_signal, materials_tables
from pnps.setup import build_setup
from pnps.simulate import OBSERVABLES, delayed_input, run_delay_point
from tests.helpers import D_HOLE, TEST_BACKEND, tiny_config

EPS = np.finfo(float).eps

#: The step the field-level rungs run at; certified on this grid by rung (iii)
#: (D = 1.3e-8 at E = 1e-8 J).
H_FINE = 0.3125e-6


def _peak_relative(got: np.ndarray, want: np.ndarray) -> np.ndarray:
    """Worst deviation over omega, relative to the reference spectrum's peak."""
    peak = np.max(np.abs(want), axis=-1)
    worst = np.max(np.abs(got - want), axis=-1)
    return np.where(peak > 0, worst / np.where(peak > 0, peak, 1.0), worst)


@cache
def _marched_field(
    energy: float, tau: float, z_end: float = 5e-6, *, raman: bool = False
) -> np.ndarray:
    """solprop's field at ``z_end`` for the tiny configuration at ``energy``."""
    setup = build_setup(tiny_config(energy=energy, raman=raman))
    with build_bridge(setup, np.array([z_end]), H_FINE, backend=TEST_BACKEND) as bridge:
        ((_, field),) = [
            (z, f.copy()) for z, f in bridge.march(delayed_input(setup, tau))
        ]
    return field


def _isolated_signal(
    energy: float, tau: float, *, raman: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """The marched four-wave-mixing field in the signal quadrant, and the input.

    The linear part is removed at field level with the independent reference
    propagator, so what remains is the emergent signal, uncontaminated by the
    linear beamlet content that also occupies the quadrant.
    """
    setup = build_setup(tiny_config(energy=energy, raman=raman))
    n = setup.sgrid.n
    e0 = delayed_input(setup, tau)
    linear = apply_linear(e0, materials_tables(setup), setup.cfg.thickness)
    field = _marched_field(energy, tau, raman=raman)
    signal = (field - linear)[n // 2 :, n // 2 :, :]
    return signal, e0


# --- (i) exact linear parity ------------------------------------------------


#: optmat's fused-silica index carries a rounding floor of about 1e-13 relative (its
#: sum of many dispersion terms; measured at most 9.3e-14 between frequencies one ulp
#: apart), where a few-term Sellmeier fit has one ulp. This package and solprop
#: evaluate it on frequency axes that agree to an ulp, so their k differ by up to this
#: much.
OPTMAT_INDEX_FLOOR = 1e-13


def _tanh_setup(**overrides):
    """Tiny configuration whose input populates every momentum pixel.

    The default supergaussian input leaves the signal quadrant exactly dark, so in a
    linear run ``i_omega_full`` is rounding noise with no peak to normalise by; the
    tanh edge (conventional width, three mask-plane pixels) has tails everywhere.
    """
    probe = build_setup(tiny_config(**overrides))
    width = tanh_apod_default(probe.tgrid, probe.sgrid, probe.cfg.beam.f_foc)
    return build_setup(tiny_config(apod="tanh", apod_param=width, **overrides))


@pytest.fixture(scope="module")
def tanh_setup():
    """Return the tanh-edged tiny configuration on the default silica model."""
    return _tanh_setup()


MODELS = {"default": {}, "absorbing": {"absorption": True}}


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("tau", [0.0, 3e-15])
def test_i_linear_march_is_the_exact_propagator(
    tiny_zsave, tau, model, record_property
):
    # With absorption the exact propagator carries optmat's material loss, so this
    # also checks that solprop applies it as the reference does.
    setup = _tanh_setup(**MODELS[model])
    tables = materials_tables(setup)
    e0 = delayed_input(setup, tau)
    with build_bridge(
        setup, tiny_zsave, 0.625e-6, backend=TEST_BACKEND, nonlinear=False
    ) as bridge:
        planes = [(z, field.copy()) for z, field in bridge.march(e0)]
    for z, field in planes:
        exact = apply_linear(e0, tables, z)
        deviation = np.max(np.abs(field - exact)) / np.max(np.abs(exact))
        record_property(
            "test_i_linear_march_is_the_exact_propagator",
            f"(i) tau={tau:.0e} z={z:.2e}: |march - exp(Lz)| / peak = {deviation:.2e}",
        )
        # Two implementations of one operator. The rounding of the propagator
        # applications and transform round trips the march makes is about 1.5e-13
        # at 5 um, and 1e-12 leaves a factor 6; on top, k differs by up to optmat's
        # index floor, a phase of k_max z OPTMAT_INDEX_FLOOR (3.9e-11 rad at 5 um;
        # measured 7.7e-12 in all).
        k_max = float(np.sqrt(np.max(np.abs(tables.k2))))
        bound = 1e-12 + k_max * z * OPTMAT_INDEX_FLOOR
        assert deviation <= bound


def test_i_observables_do_not_depend_on_the_frame(
    tanh_setup, tiny_zsave, record_property
):
    # A co-moving frame is a per-frequency phase rate; every observable is a
    # per-frequency sum of |.|^2 or of |sum|^2, so in a linear run it can move
    # only through rounding of the propagator's modulus: one exp and one sincos
    # per application, a few applications per step, a few eps each on |E|^2,
    # amplified by the cancellation of the signed on-axis sum. 64 eps per step
    # covers those factors (measured 0.6-2.0e-14 over 8 steps).
    h = 0.625e-6
    runs = {}
    for pinned in (True, False):
        with build_bridge(
            tanh_setup, tiny_zsave, h, backend=TEST_BACKEND, nonlinear=False,
            pin_frame=pinned,
        ) as bridge:  # fmt: skip
            assert bridge.metadata["frame_pinned"] == int(pinned)
            runs[pinned] = run_delay_point(bridge, 1e-15)
    bound = 64 * EPS * round(tiny_zsave[-1] / h)
    for key in OBSERVABLES:
        deviation = float(np.max(_peak_relative(runs[False][key], runs[True][key])))
        record_property(
            "test_i_observables_do_not_depend_on_the_frame",
            f"(i) pinned vs unpinned {key}: {deviation:.2e} (bound {bound:.1e})",
        )
        assert deviation <= bound


# --- (ii) first Born -------------------------------------------------------


def _born_residual(energy: float, tau: float, *, raman: bool = False) -> float:
    """Peak-relative disagreement between Born and the marched isolated signal."""
    setup = build_setup(tiny_config(energy=energy, raman=raman))
    signal, e0 = _isolated_signal(energy, tau, raman=raman)
    marched = np.sum(np.abs(signal) ** 2, axis=(0, 1))
    born = first_born_signal(e0, materials_tables(setup), setup.cfg.thickness, 48)
    mask = born > 1e-4 * born.max()
    return float(np.max(np.abs(born - marched)[mask] / born.max()))


@pytest.mark.parametrize("raman", [False, True])
@pytest.mark.parametrize("tau", [0.0, 3e-15])
def test_ii_signal_agrees_with_first_born_at_low_energy(tau, raman, record_property):
    # With Raman the reference evaluates the delayed polarisation itself (a causal
    # linear convolution of |A|^2 with optmat's sampled shape, written in the
    # GNLSE form), and solprop through its own kernel with the 3/2 envelope factor:
    # a wrong amplitude would move the signal by a fraction of f_R.
    residual = _born_residual(1e-9, tau, raman=raman)
    record_property(
        "test_ii_signal_agrees_with_first_born_at_low_energy",
        f"(ii) Born residual at 1e-9 J, tau = {tau:.0e} s, raman = {raman}: "
        f"{residual:.2e}",
    )
    # At 1e-9 J the next order of the perturbation series (one further power of
    # the energy) is what separates the two: measured 1.65e-4 at zero delay, so
    # 5e-3 has a wide margin while
    # still catching a wrong prefactor, phase matching or collection (each an
    # order-one error). A wrong Raman amplitude is not order one on a pulse this
    # short, whose delayed share is small: giving the kernel chi3 instead of
    # (3/2) chi3 moves the residual only to 1.55e-3 (measured 1.30e-4 when right),
    # so with Raman the gate is 5e-4.
    assert residual < (5e-4 if raman else 5e-3)


def test_ii_born_residual_falls_linearly_with_energy(record_property):
    hi, lo = _born_residual(4e-9, 0.0), _born_residual(1e-9, 0.0)
    record_property(
        "test_ii_born_residual_falls_linearly_with_energy",
        f"(ii) Born residual 4e-9 J: {hi:.2e}, 1e-9 J: {lo:.2e}, ratio {lo / hi:.3f}",
    )
    # The relative residual is the next-order term, linear in the energy, so a
    # factor 4 in energy is a factor 4 in residual (0.25); 0.5 allows for the
    # integrator's own share.
    assert lo < 0.5 * hi


# --- (iii) observed order ----------------------------------------------------


@pytest.mark.parametrize(
    ("stepper", "order", "h_coarse"),
    # RK4IP's asymptotic regime starts a halving later on this grid: its pair order
    # from 0.3125 um is 3.35, then 4.00.
    [("dopri5", 5.0, 0.3125e-6), ("rk4ip", 4.0, 0.15625e-6)],
)
def test_iii_richardson_differences_fall_at_the_stepper_order(
    stepper, order, h_coarse, tiny_zsave, record_property
):
    # At 7e-7 J the nonlinearity is strong enough that truncation error clears the
    # rounding floor at fine steps, and weak enough to stay asymptotic (at 1e-6 J the
    # first pair order is 5.53, just pre-asymptotic). The asymptotic regime on this grid
    # starts at h <= 0.3125 um: coarser, one or two steps per 2.5 um segment give
    # erratic pair orders (docs/dev/numerics.md). With Config.absorption the band's blue
    # edge absorbs at up to 5e6 /m and the march is pre-asymptotic there until h <<
    # 1/alpha = 0.2 um (measured pair orders 7.1 and 4.2 here): a property of the
    # absorbing problem, not of the integrator this rung certifies. The transverse ramp
    # is such a rate too (up to 5e6 /m on the outer momentum bins, which this
    # under-sized grid fills: a first pair order of 5.54), so it is off here; a grid
    # sized by the rule leaves those bins empty.
    # The rung certifies the march, so it reads the field through smooth tanh amplitude
    # windows. Through the default raised-cosine quadrature windows the peak-normalised
    # metric on this under-sized grid is pre-asymptotic over every step range tried
    # (DOPRI5 pair orders 4.35, 5.38, 5.99 from 0.3125 um; the same with smooth input
    # holes), while through tanh windows it is 5.11, 5.15 (DOPRI5) and 4.02, 4.13
    # (RK4IP). A production run certifies its own windows (pnps.calibrate).
    windows = tuple(
        replace(w, apod="tanh", weighting="amplitude") for w in tiny_config().windows
    )
    setup = build_setup(
        tiny_config(
            energy=7e-7, stepper=stepper, transverse_absorber=False, windows=windows
        )
    )
    steps = [h_coarse, h_coarse / 2, h_coarse / 4]
    metrics, orders = convergence_order(
        setup, 0.0, tiny_zsave, steps, backend=TEST_BACKEND
    )
    record_property(
        "test_iii_richardson_differences_fall_at_the_stepper_order",
        f"(iii) {stepper}: D(h) = {metrics} for h = {steps}; observed orders {orders}",
    )
    assert np.all(metrics > 0)
    # DOPRI5 is fifth order and the RK4IP march fourth; half an order either way is
    # the gate.
    assert np.all(np.abs(orders - order) < 0.5), orders


# --- (iv) invariants --------------------------------------------------------


def test_iv_energy_never_grows(tiny_setup, tiny_zsave):
    with build_bridge(tiny_setup, tiny_zsave, 0.625e-6, backend=TEST_BACKEND) as b:
        for tau in (0.0, 3e-15):
            energy = run_delay_point(b, tau)["energy"]
            assert np.all(np.diff(energy) <= 0)


def test_iv_signal_corner_is_dark_at_the_entrance_behind_compact_windows():
    # With raised-cosine windows (compact support) the signal corner sees
    # nothing of the input arms at z = 0 -- exactly 0.0, in every window -- and
    # the signal then emerges.
    windows = tuple(
        WindowSpec(-D_HOLE, -D_HOLE, diam, 0.1, apod="rcos", weighting="quadrature")
        for diam in (1e-3, 2e-3)
    )
    setup = build_setup(tiny_config(windows=windows, energy=1e-6))
    zsave = np.array([0.0, 2.5e-6])
    with build_bridge(setup, zsave, 0.625e-6, backend=TEST_BACKEND) as bridge:
        result = run_delay_point(bridge, 0.0)
    assert np.all(result["i_omega_win"][0] == 0.0)
    assert np.all(result["i_omega_reimaged"][0] == 0.0)
    assert np.all(result["i_omega_win"][1].sum(axis=-1) > 0.0)


def test_iv_isolated_signal_power_is_cubic_in_the_energy(record_property):
    def power(energy: float) -> float:
        signal, _ = _isolated_signal(energy, 0.0)
        return float(np.sum(np.abs(signal) ** 2))

    ratio = power(2e-9) / power(1e-9)
    record_property(
        "test_iv_isolated_signal_power_is_cubic_in_the_energy",
        f"(iv) signal power ratio for an energy doubling: {ratio:.4f}",
    )
    # Signal field ~ E^(3/2) in pulse energy, so power doubles three times; the
    # next order adds a term linear in the energy, about 1 % at these energies
    # (the Born residual above), so 2 % is the gate.
    assert abs(ratio / 8.0 - 1) < 0.02


def test_iv_tiny_config_defaults_are_the_package_defaults():
    # Guard: the validation runs on the configured model, not a variant.
    cfg = tiny_config()
    assert (cfg.raman, cfg.absorption, cfg.transverse_absorber) == (False, False, True)
    assert replace(cfg, edge_diagnostic=True).edge_diagnostic
