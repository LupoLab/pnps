# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The observables as solprop's far-field statistics, against the host reduction.

The agreement bound is derived before measuring (``docs/dev/numerics.md``, "The
reductions through solprop"): the two reductions sum the same non-negative (or, on axis,
the same signed) terms in different orders, with window weights that differ by rounding.
For a weight evaluated at a radius computed to a few ulps, the absolute weight error
is at most ``KAPPA eps`` with ``KAPPA = 8 (2 + D / (2 w))``: a few eps for the
profile's own arithmetic, plus the profile's steepest slope (``pi / 4w`` for the
raised cosine, ``1/2w`` for tanh) times the radius error, and the same again for the
quadrature diameter. Hence, per frequency bin, with ``P = sum_c |E|^2``,
``M = sum_c |E| / N`` and ``N`` columns,

- collected spectrum: ``|d| <= p KAPPA eps P + (2N + 64) eps I`` (``p = 2`` amplitude,
  1 quadrature);
- on-axis spectrum: ``|dA| <= (KAPPA + N + 64) eps M`` and
  ``|d|A|^2| <= 2 |A| |dA| + |dA|^2``;
- column sums with unit weight (the quadrant, the energy, the rates):
  ``(2 N n_t + 64) eps`` relative.

A hard-edged window is not compared: whether a column on the edge is in or out
depends on the last bit of its radius, which the two codes round differently.
"""

import inspect
import math
import weakref
from contextlib import nullcontext
from dataclasses import replace

import numpy as np
import pytest
from solprop.exceptions import ApertureEdgeWarning
from solprop.spatial import quadrature_half_width

from pnps import bridge as bridge_module
from pnps.beams import quadrature_holediam
from pnps.bridge import build_bridge
from pnps.extraction import WindowSpec
from pnps.pulse import energy_prefactor
from pnps.setup import build_setup
from pnps.simulate import DIAGNOSTICS, delayed_input, run_delay_point
from pnps.statistics import (
    StatisticsScale,
    aperture_set,
    signal_quadrant_region,
    statistics_refusal,
    statistics_unavailable,
)
from tests.helpers import D_HOLE, TEST_BACKEND, tiny_config

EPS = np.finfo(float).eps


#: An edge narrow enough for solprop's limits (w <= D/4) on every window below.
EDGE = 0.2e-3


def _windows(apod: str, weighting: str) -> tuple[WindowSpec, ...]:
    return tuple(
        WindowSpec(
            holex=-D_HOLE,
            holey=-D_HOLE,
            holediam=diam,
            zmask=0.1,
            apod=apod,
            apod_param=EDGE,
            weighting=weighting,  # type: ignore[arg-type]
        )
        for diam in (1e-3, 2e-3)
    )


# --- the mapping --------------------------------------------------------------


def test_aperture_centres_are_negated_into_physical_axes():
    windows = _windows("rcos", "quadrature")
    apertures = aperture_set(windows)
    np.testing.assert_array_equal(apertures.centres, [[D_HOLE, D_HOLE]] * 2)
    np.testing.assert_array_equal(apertures.diameters, [1e-3, 2e-3])
    np.testing.assert_array_equal(apertures.distances, [0.1, 0.1])
    np.testing.assert_array_equal(apertures.edges, [EDGE, EDGE])
    assert (apertures.profile, apertures.weighting) == ("rcos", "quadrature")


def test_hard_windows_carry_no_edges():
    windows = tuple(
        replace(w, apod="hard", apod_param=0.0) for w in _windows("hard", "amplitude")
    )
    assert aperture_set(windows).edges is None


def test_exact_windows_are_solprops_exact_discs_on_the_nonlinear_field():
    apertures = aperture_set(_windows("rcos", "quadrature"), exact=True)
    assert apertures.row_profiles == ("exact", "exact")
    assert (apertures.weighting, apertures.field) == ("amplitude", "nonlinear")
    assert apertures.edges is None
    # Any rendering becomes its hard disc, even one solprop cannot express.
    area = (WindowSpec(-1e-3, -1e-3, 1e-3, 0.1, "area", 4.0),)
    assert statistics_refusal(area, exact=True) is None
    assert aperture_set(area, exact=True).row_profiles == ("exact",)
    # The SD signal half-plane joins the set and reduces the same field.
    sd = aperture_set(_windows("rcos", "quadrature"), (2e-3, 0.1), exact=True)
    assert sd.row_profiles == ("exact", "exact", "hard")
    assert sd.field == "nonlinear" and sd.edges is None


def test_achromatic_windows_cannot_be_exact_discs():
    windows = (
        replace(_windows("rcos", "quadrature")[0], achromatic_wavelength=260e-9),
    )
    assert "achromatic" in (statistics_refusal(windows, exact=True) or "")
    with pytest.raises(ValueError, match="reduction = 'host'"):
        aperture_set(windows, exact=True)


@pytest.mark.parametrize(
    ("windows", "match"),
    [
        (
            (
                WindowSpec(-1e-3, -1e-3, 1e-3, 0.1, "rcos", EDGE, "quadrature"),
                WindowSpec(-1e-3, -1e-3, 2e-3, 0.1, "tanh", EDGE, "quadrature"),
            ),
            "share one profile",
        ),
        ((WindowSpec(-1e-3, -1e-3, 1e-3, 0.1, "area", 4.0),), "profiles"),
        ((WindowSpec(-1e-3, -1e-3, 1e-3, 0.1, "rcos", None),), "resolved"),
    ],
)
def test_windows_solprop_cannot_express_are_refused(windows, match):
    assert match in (statistics_refusal(windows) or "")
    with pytest.raises(ValueError, match="reduction = 'host'"):
        aperture_set(windows)


def test_an_edge_too_wide_for_solprop_is_refused_naming_the_host_path():
    windows = (WindowSpec(-1e-3, -1e-3, 1e-3, 0.1, "rcos", 0.3e-3, "quadrature"),)
    assert statistics_refusal(windows) is None
    with pytest.raises(ValueError, match=r"solprop refuses.*reduction = 'host'"):
        aperture_set(windows)


@pytest.mark.parametrize("n", [8, 64])
def test_signal_quadrant_region_selects_the_upper_half_of_each_stored_axis(n):
    kx = 2 * np.pi * np.fft.fftfreq(n, d=3e-6)
    lo, hi, _, _ = signal_quadrant_region(kx)[0]
    kappa = -kx  # SEP 23 equation (1)
    selected = np.flatnonzero((kappa >= lo) & (kappa < hi))
    np.testing.assert_array_equal(selected, np.arange(n // 2, n))


def test_the_power_unit_is_the_energy_prefactor(tiny_setup):
    with build_bridge(
        tiny_setup, np.array([2.5e-6]), 2.5e-6, backend="numpy_ref"
    ) as bridge:
        grid, space = bridge.grid, bridge.space
    scale = StatisticsScale.for_grids(
        float(grid.dt), int(grid.n_t), float(space.spectral_weights[0])
    )
    want = energy_prefactor(tiny_setup.tgrid, tiny_setup.sgrid)
    assert scale.power == pytest.approx(want, rel=8 * EPS)
    # The spectral and on-axis units differ by the column weight dx^2 / N alone.
    assert scale.spectrum / scale.on_axis == pytest.approx(
        float(space.spectral_weights[0]), rel=4 * EPS
    )


# --- the agreement ------------------------------------------------------------


def _host_planes(setup, zsave, h, tau):
    """Return the fields at every plane from a host-reduction bridge (a replay)."""
    with build_bridge(setup, zsave, h, backend=TEST_BACKEND, reduction="host") as b:
        return [field.copy() for _, field in b.march(delayed_input(setup, tau))]


def _kappa(window: WindowSpec) -> float:
    return 8 * (2 + window.holediam / (2 * float(window.apod_param or 0.0)))


@pytest.mark.parametrize(
    ("apod", "weighting"), [("rcos", "quadrature"), ("tanh", "amplitude")]
)
def test_solprop_statistics_agree_with_the_host_reduction(
    apod, weighting, record_property
):
    setup = build_setup(tiny_config(windows=_windows(apod, weighting), stepper="rk4ip"))
    zsave, h, tau = np.array([0.0, 2.5e-6, 5e-6]), 0.625e-6, 3e-15
    results = {}
    for reduction in ("host", "solprop"):
        # solprop warns that a tanh edge this wide slopes at the hole centre (a
        # lattice error near 1e-5, which the bounds below do not need).
        edge_warning = (
            pytest.warns(ApertureEdgeWarning)
            if reduction == "solprop" and apod == "tanh"
            else nullcontext()
        )
        with (
            edge_warning,
            build_bridge(
                setup, zsave, h, backend=TEST_BACKEND, reduction=reduction
            ) as bridge,
        ):
            assert bridge.metadata["reduction"] == reduction
            results[reduction] = run_delay_point(bridge, tau)
    host, ours = results["host"], results["solprop"]
    fields = _host_planes(setup, zsave, h, tau)
    n_columns = setup.sgrid.n**2
    n_total = n_columns * setup.tgrid.nt
    p = 2 if weighting == "amplitude" else 1
    worst: dict[str, float] = {}
    for iz, field in enumerate(fields):
        power = np.sum(np.abs(field) ** 2, axis=(0, 1))
        modulus = np.sum(np.abs(field), axis=(0, 1)) / n_columns
        for iw, window in enumerate(setup.windows):
            kappa = _kappa(window)
            got, want = ours["i_omega_win"][iz, iw], host["i_omega_win"][iz, iw]
            bound = p * kappa * EPS * power + (2 * n_columns + 64) * EPS * want
            assert np.all(np.abs(got - want) <= bound), ("win", iz, iw)
            worst["i_omega_win"] = max(
                worst.get("i_omega_win", 0.0),
                float(np.max(np.abs(got - want) / np.maximum(bound, 1e-300))),
            )
            got, want = (
                ours["i_omega_reimaged"][iz, iw],
                host["i_omega_reimaged"][iz, iw],
            )
            d_amp = (kappa + n_columns + 64) * EPS * modulus
            bound = 2 * np.sqrt(want) * d_amp + d_amp**2
            assert np.all(np.abs(got - want) <= bound), ("reimaged", iz, iw)
            worst["i_omega_reimaged"] = max(
                worst.get("i_omega_reimaged", 0.0),
                float(np.max(np.abs(got - want) / np.maximum(bound, 1e-300))),
            )
    relative = (2 * n_total + 64) * EPS
    for key in ("i_omega_full", "i_omega_beam", "lap_lost"):
        np.testing.assert_allclose(ours[key], host[key], rtol=relative, atol=0)
    # The lap budget acts on the tiny window, so its channel is not vacuous.
    assert np.all(host["absorb_lap"][1:] > 0.0) and np.any(host["lap_lost"] > 0.0)
    for key in DIAGNOSTICS:
        if key == "edge_fraction":
            assert np.all(np.isnan(ours[key])) and np.all(np.isnan(host[key]))
            continue
        np.testing.assert_allclose(ours[key], host[key], rtol=relative, atol=0)
    record_property(
        "test_solprop_statistics_agree_with_the_host_reduction",
        f"solprop vs host ({apod}, {weighting}): worst deviation / bound {worst}",
    )
    # The comparison must not be vacuous: the signal emerges in every window.
    assert np.all(host["i_omega_win"][-1].max(axis=-1) > 0)


def test_the_edge_diagnostic_stays_on_the_host_with_solprop_statistics():
    setup = build_setup(
        tiny_config(windows=_windows("rcos", "quadrature"), edge_diagnostic=True)
    )
    zsave = np.array([0.0, 2.5e-6])
    out = {}
    for reduction in ("host", "solprop"):
        with build_bridge(
            setup, zsave, 1.25e-6, backend=TEST_BACKEND, reduction=reduction
        ) as bridge:
            assert bridge.settings.fields == "all"
            out[reduction] = run_delay_point(bridge, 0.0)["edge_fraction"]
    np.testing.assert_array_equal(out["solprop"], out["host"])
    assert np.all(np.isfinite(out["host"]))


def test_solprop_reduction_keeps_no_field():
    setup = build_setup(tiny_config(windows=_windows("rcos", "quadrature")))
    with build_bridge(
        setup, np.array([2.5e-6]), 2.5e-6, backend=TEST_BACKEND, reduction="solprop"
    ) as bridge:
        assert bridge.settings.fields == "none"
        assert bridge.stats_spec is not None
        fields: list[bool] = []
        bridge._run(
            [delayed_input(setup, 0.0)],
            lambda _, plane: fields.append(plane.field is None),
            tau=0.0,
        )
        assert fields == [True]


def test_solprop_reduction_frees_the_formed_input_before_the_march(monkeypatch):
    setup = build_setup(tiny_config(windows=_windows("rcos", "quadrature")))
    formed: list[weakref.ref] = []

    def form() -> np.ndarray:
        e0 = delayed_input(setup, 0.0)
        formed.append(weakref.ref(e0))
        return e0

    freed: list[bool] = []
    assemble = bridge_module.observation_from_statistics

    def watched(*args, **kwargs):
        freed.append(formed[0]() is None)
        return assemble(*args, **kwargs)

    monkeypatch.setattr(bridge_module, "observation_from_statistics", watched)
    with build_bridge(
        setup, np.array([2.5e-6]), 2.5e-6, backend=TEST_BACKEND, reduction="solprop"
    ) as bridge:
        # Past the test session's type hook, whose checking wrapper holds a call's
        # arguments while it runs (tests/test_bridge.py).
        inspect.unwrap(type(bridge).observations)(bridge, form(), tau=0.0)
    assert freed == [True]


def test_an_unknown_reduction_is_refused(tiny_setup):
    # Past the test session's type hook, as a user's call reaches the check.
    with pytest.raises(ValueError, match="reduction must be"):
        inspect.unwrap(build_bridge)(
            tiny_setup, np.array([2.5e-6]), 2.5e-6, backend="numpy_ref",
            reduction="device",  # type: ignore[arg-type]
        )  # fmt: skip


def test_quadrature_diameter_matches_solprop_equation_six():
    # solprop applies SEP 23's equation (6) itself; this package's helper is the same
    # formula with the same second moments, to rounding.
    for apod in ("rcos", "tanh"):
        ours = quadrature_holediam(1e-3, apod, EDGE) / 2
        theirs = float(
            np.asarray(quadrature_half_width(0.5e-3, EDGE, apod)).reshape(())
        )
        assert math.isclose(ours, theirs, rel_tol=16 * EPS), apod


def test_auto_reduction_uses_solprop_for_windows_it_accepts_cleanly(tiny_zsave):
    setup = build_setup(tiny_config(windows=_windows("rcos", "quadrature")))
    assert statistics_unavailable(setup.windows, setup.sgrid.kx) is None
    with build_bridge(setup, tiny_zsave, 2.5e-6, backend=TEST_BACKEND) as bridge:
        assert setup.cfg.reduction == "auto"  # the default
        assert bridge.reduction == "solprop"
        assert bridge.metadata["reduction"] == "solprop"


@pytest.mark.parametrize(
    ("windows", "reason"),
    [
        # A pixel-area rendering (four sub-samples per pixel) has no aperture
        # equivalent in solprop; the host reduction renders it.
        (
            tuple(replace(w, apod_param=4.0) for w in _windows("area", "amplitude")),
            "'area'",
        ),
        # solprop warns that this tanh edge slopes at the hole centre: an accuracy
        # caveat the host reduction does not have.
        (_windows("tanh", "amplitude"), "tanh"),
    ],
)
def test_auto_reduction_stays_on_the_host_otherwise(windows, reason, tiny_zsave):
    setup = build_setup(tiny_config(windows=windows))
    assert reason in (statistics_unavailable(setup.windows, setup.sgrid.kx) or "")
    with build_bridge(setup, tiny_zsave, 2.5e-6, backend=TEST_BACKEND) as bridge:
        assert bridge.reduction == "host"
