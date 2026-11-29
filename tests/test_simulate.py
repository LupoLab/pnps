# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""End-to-end driver: output contract, guards, signal emergence, flux."""

import inspect
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from solprop.nonlinear.raman import RamanResponse, SampledShape
from solprop.nonlinear.responses import KerrResponse

from pnps.bridge import build_bridge
from pnps.exceptions import ConfigError, EngineError
from pnps.extraction import WindowSpec
from pnps.form_input import form_arm, form_input
from pnps.input_pulse import centre_pulse
from pnps.materials import silica_raman_fraction
from pnps.pulse import energy_spectral, gaussian_pulse_spectrum
from pnps.reduce_numba import Reducer
from pnps.setup import build_setup, rescale_delivered_energy
from pnps.simulate import (
    DIAGNOSTICS,
    delayed_input,
    run_delay_point,
    simulate_delay_point,
    visit_nonlinear,
)
from tests.helpers import (
    TEST_BACKEND,
    analytic_source,
    measured_energy,
    sd_config,
    tiny_config,
)


def test_output_keys_shapes_and_units(tiny_setup, tiny_zsave):
    res = simulate_delay_point(
        tiny_setup, 0.0, tiny_zsave, h_target=1.25e-6, backend=TEST_BACKEND
    )
    nt, nz, nw = tiny_setup.tgrid.nt, len(tiny_zsave), len(tiny_setup.windows)
    # Exactly the keys io_h5.write_point, scan.run_scan and Croak files rely on.
    assert set(res) == {
        "i_omega_win",
        "i_omega_reimaged",
        "i_omega_full",
        "i_omega_beam",
        "lap_lost",
        "z",
        *DIAGNOSTICS,
    }
    assert res["i_omega_win"].shape == (nz, nw, nt)
    assert res["i_omega_reimaged"].shape == (nz, nw, nt)
    assert res["i_omega_full"].shape == (nz, nt)
    assert res["i_omega_beam"].shape == (nz, nt)
    assert res["lap_lost"].shape == (nt,)
    # The whole beam holds the signal region, and the lap budget only removes.
    assert np.all(res["i_omega_beam"] >= res["i_omega_full"])
    assert np.all(res["lap_lost"] >= 0.0)
    for key in DIAGNOSTICS:
        assert res[key].shape == (nz,), key
    assert_array_equal(res["z"], tiny_zsave)
    # Energies in joules: the input carries the delivered (post-hole) energy.
    assert_allclose(res["energy"][0], tiny_setup.beamlets.delivered_energy, rtol=1e-12)
    # The transverse ramp acts on this under-sized grid, and only after the entrance;
    # the edge diagnostic is off by default.
    assert res["absorb_k"][0] >= 0.0 and np.all(res["absorb_k"][1:] > 0.0)
    assert np.all(np.isnan(res["edge_fraction"]))


def test_edge_diagnostic_is_computed_when_asked(tiny_zsave):
    setup = build_setup(tiny_config(edge_diagnostic=True))
    res = simulate_delay_point(
        setup, 0.0, tiny_zsave, h_target=2.5e-6, backend=TEST_BACKEND
    )
    assert np.all((res["edge_fraction"] >= 0.0) & (res["edge_fraction"] < 1e-3))


def test_a_batch_of_delays_is_refused(tiny_setup, tiny_zsave):
    # solprop refuses spatial lockstep batches, so one delay point at a time.
    # Past the test session's type hook, as a user's call reaches the check.
    with pytest.raises(TypeError, match="one delay"):
        inspect.unwrap(simulate_delay_point)(
            tiny_setup,
            np.array([0.0, 1e-15]),  # type: ignore[arg-type] - the refused call
            tiny_zsave,
            h_target=2.5e-6,
        )


def test_simulate_delay_point_is_run_delay_point_on_a_fresh_bridge(
    tiny_setup, tiny_zsave
):
    single = simulate_delay_point(
        tiny_setup, 1e-15, tiny_zsave, h_target=2.5e-6, backend=TEST_BACKEND
    )
    with build_bridge(tiny_setup, tiny_zsave, 2.5e-6, backend=TEST_BACKEND) as bridge:
        reused = run_delay_point(bridge, 1e-15)
    for key, value in single.items():
        assert_array_equal(value, reused[key])


def test_signal_emerges_and_grows(tiny_zsave):
    # At an energy where the FWM signal dominates the linear beamlet tails, the
    # collected spectrum is essentially dark at z = 0 and then grows.
    res = simulate_delay_point(
        build_setup(tiny_config(energy=1e-6)),
        0.0,
        tiny_zsave,
        h_target=0.625e-6,
        backend=TEST_BACKEND,
    )
    sig = res["i_omega_win"][:, 0, :].sum(axis=-1)
    # The z = 0 value is linear beamlet leakage through the tanh window's tails;
    # on this deliberately coarse test grid it is percent-level, far larger than
    # at production resolution.
    assert sig[0] < 0.02 * sig[-1]
    assert np.all(np.diff(sig) > 0)


def test_energy_is_conserved_without_the_absorber():
    # The energy is the axial flux, which lossless propagation conserves: with
    # gamma_max = 0 and no transverse ramp only the nonlinearity's reshuffling and
    # the integrator move it, and no active pair is evanescent on this grid.
    setup = build_setup(tiny_config(gamma_max=0.0, transverse_absorber=False))
    res = simulate_delay_point(
        setup, 0.0, np.array([0.0, 5e-6]), h_target=0.625e-6, backend=TEST_BACKEND
    )
    assert abs(res["energy"][-1] / res["energy"][0] - 1) < 1e-4


def test_delay_beyond_headroom_raises(tiny_setup, tiny_zsave):
    with pytest.raises(ValueError, match="time_headroom"):
        simulate_delay_point(tiny_setup, 12e-15, tiny_zsave, h_target=1e-6)


def test_zsave_validation(tiny_setup):
    with pytest.raises(ValueError, match="increasing"):
        simulate_delay_point(
            tiny_setup, 0.0, np.array([0.0, 2e-6, 1e-6]), h_target=1e-6
        )


def test_rescaled_setup_delivers_the_stated_energy(tiny_setup):
    target = 2.5e-10
    rescaled = rescale_delivered_energy(tiny_setup, target)
    e0 = delayed_input(rescaled, 0.0)
    delivered = measured_energy(e0, rescaled)
    assert_allclose(rescaled.beamlets.delivered_energy, target, rtol=1e-14)
    # The formed input at zero delay carries the gates and test coherently
    # superposed; their overlap is negligible, so its energy is the target.
    assert_allclose(delivered, target, rtol=1e-6)
    ratio = rescaled.beamlets.i_omega_beamlet / np.where(
        tiny_setup.beamlets.i_omega_beamlet > 0, tiny_setup.beamlets.i_omega_beamlet, 1
    )
    scale2 = target / tiny_setup.beamlets.delivered_energy
    assert_allclose(ratio[tiny_setup.beamlets.i_omega_beamlet > 0], scale2, rtol=1e-12)
    with pytest.raises(ValueError, match="positive"):
        rescale_delivered_energy(tiny_setup, 0.0)


def test_the_arms_sum_to_the_input(tiny_setup):
    arms = [form_arm(tiny_setup.former, arm) for arm in ("gate1", "gate2", "test")]
    assert np.array_equal(
        (arms[0] + arms[1]) + arms[2], form_input(tiny_setup.former, 0.0)
    )
    with pytest.raises(ValueError, match="arm"):
        inspect.unwrap(form_arm)(tiny_setup.former, "probe")


def test_raman_splits_chi3_between_the_kerr_and_raman_responses(tiny_zsave):
    setup = build_setup(tiny_config(raman=True))
    f_r = silica_raman_fraction()
    assert setup.raman_fraction == f_r
    with build_bridge(setup, tiny_zsave, 2.5e-6, backend=TEST_BACKEND) as bridge:
        kerr, raman = bridge.responses
        assert isinstance(kerr, KerrResponse)
        assert isinstance(raman, RamanResponse)
        assert isinstance(raman.models[0], SampledShape)
        # The instantaneous response keeps 1 - f_R of the total chi3; the delayed one
        # is the bundle shape with integral (3/2) chi3, carrying f_R: the envelope
        # Raman polarisation (1/2) X |A|^2 A against the Kerr (3/4) chi3 |A|^2 A
        # makes the two shares sum to the total chi3 on the fundamental.
        assert kerr.chi3 == pytest.approx((1 - f_r) * bridge.chi3, rel=1e-15)
        assert raman.scale == f_r
        assert raman.models[0].amplitude == 1.5 * bridge.chi3
        shares = (2 / 3) * raman.scale * raman.models[0].amplitude + kerr.chi3
        assert shares == pytest.approx(bridge.chi3, rel=4e-16)


@pytest.mark.parametrize("backend", sorted({TEST_BACKEND, "numpy_ref"}))
def test_raman_runs_on_the_low_storage_march(backend):
    zsave = np.array([0.0, 2.5e-6, 5e-6])
    common = {"h_target": 1.25e-6, "backend": backend}
    with_raman = simulate_delay_point(
        build_setup(tiny_config(raman=True, energy=1e-6)), 0.0, zsave, **common
    )
    without = simulate_delay_point(
        build_setup(tiny_config(energy=1e-6)), 0.0, zsave, **common
    )
    assert np.all(np.diff(with_raman["energy"]) <= 0)
    # The signal is cubic in the field either way; moving a fifth of the response
    # into a delayed part of ~100 fs changes it by far more than rounding, while a
    # few-femtosecond pulse keeps most of the instantaneous signal.
    signal = with_raman["i_omega_full"][-1]
    reference = without["i_omega_full"][-1]
    rel = np.max(np.abs(signal - reference)) / np.max(reference)
    assert 1e-6 < rel < 0.5


def test_build_setup_rejects_unknown_material():
    with pytest.raises(ValueError, match="SiO2"):
        build_setup(tiny_config(material="BK7"))


def test_injected_pulse_replaces_the_synthetic_input():
    """A Config carrying an input pulse propagates that field, not a Gaussian.

    The injected Gaussian is the same pulse the synthetic path would build,
    so the two setups must agree to the accuracy of the resampling — which
    is what makes the substitution auditable: nothing else in the setup
    changes.
    """
    pulse, _ = centre_pulse(analytic_source(tau_fwhm=2e-15, t_offset=9e-15))
    setup = build_setup(tiny_config(input_pulse=pulse, tau_fwhm=2e-15))
    synthetic = build_setup(tiny_config(tau_fwhm=2e-15)).e_omega_input
    scale = np.vdot(setup.e_omega_input, synthetic) / np.vdot(
        setup.e_omega_input, setup.e_omega_input
    )
    assert_allclose(
        setup.e_omega_input * scale, synthetic, atol=1e-6 * np.abs(synthetic).max()
    )
    # And it is *not* the array the synthetic path would have produced: the
    # injected pulse arrives on its own absolute scale.
    assert not np.allclose(setup.e_omega_input, synthetic)


def test_injected_pulse_refuses_a_configured_chirp():
    pulse, _ = centre_pulse(analytic_source())
    with pytest.raises(ValueError, match="carries its own spectral phase"):
        build_setup(tiny_config(input_pulse=pulse, gdd=1e-30))
    with pytest.raises(ValueError, match="carries its own spectral phase"):
        build_setup(tiny_config(input_pulse=pulse, tod=1e-45))


def test_injected_pulse_entirely_out_of_band_raises():
    """A field the simulation window cannot carry must fail, not propagate zeros."""
    source = analytic_source()
    far_infrared = replace(
        source, e_omega=np.where(source.omega < 1.5e15, 1.0 + 0j, 0.0)
    )
    far_infrared, _ = centre_pulse(far_infrared)
    with pytest.raises(ValueError, match="identically zero after the band-limit"):
        build_setup(tiny_config(input_pulse=far_infrared))


def test_config_with_an_injected_pulse_stays_hashable():
    """Config is frozen and hashed by value; an array field must not break that."""
    pulse, _ = centre_pulse(analytic_source())
    assert isinstance(hash(tiny_config(input_pulse=pulse)), int)


def test_injected_pulse_is_band_limited_like_the_synthetic_one():
    """The input band-limit applies to an injected field too.

    Without it the recorded truth would describe a pulse carrying content
    that the propagation absorbers remove within a micrometre of the
    entrance, so the file's z = 0 truth would not be the field that
    propagates.
    """
    pulse, _ = centre_pulse(analytic_source(tau_fwhm=2e-15))
    setup = build_setup(tiny_config(input_pulse=pulse))
    tg = setup.tgrid
    far_red = tg.omega < tg.omega_min / 2
    assert np.any(far_red)
    assert_allclose(setup.e_omega_input[far_red], 0.0, atol=0.0)


def test_gaussian_and_injected_setups_share_every_other_input():
    """Only the source spectrum differs: grids, windows and operators do not."""
    pulse, _ = centre_pulse(analytic_source())
    plain, injected = (
        build_setup(tiny_config()),
        build_setup(tiny_config(input_pulse=pulse)),
    )
    assert_array_equal(plain.tgrid.omega, injected.tgrid.omega)
    assert_array_equal(plain.sgrid.kx, injected.sgrid.kx)
    assert plain.windows == injected.windows
    assert_array_equal(plain.gamma_omega, injected.gamma_omega)
    assert plain.chi3 == injected.chi3


def test_unused_gaussian_helper_is_still_the_synthetic_path():
    """Guard the substitution: the synthetic path is the analytic spectrum."""
    setup = build_setup(tiny_config())
    analytic = gaussian_pulse_spectrum(setup.tgrid, setup.cfg.tau_fwhm)
    ratio = setup.e_omega_input / np.where(analytic == 0, 1.0, analytic)
    assert np.all(np.abs(ratio) <= 1.0 + 1e-12)  # only the band-limit differs


def test_a_profile_without_a_conventional_edge_must_be_given_one():
    # supergauss has no conventional order to fall back on.
    window = WindowSpec(-1e-3, -1e-3, 1e-3, 0.1, apod="supergauss")
    with pytest.raises(ConfigError, match="no conventional apod_param"):
        build_setup(tiny_config(windows=(window,)))


def _lossless(**overrides):
    """The tiny configuration with no absorber: nothing may remove photons."""
    return build_setup(
        tiny_config(gamma_max=0.0, transverse_absorber=False, **overrides)
    )


def _photon_number(res, setup):
    """Each plane's photon number ``sum eta |E|^2 / omega``, in spectrum units."""
    live = setup.tgrid.omega > 0  # an off-band bin sits at omega = 0, carrying nothing
    return np.sum(res["i_omega_beam"][:, live] / setup.tgrid.omega[live], axis=-1)


def test_lossless_kerr_conserves_the_photon_number_and_moves_the_energy():
    # The envelope Kerr response without third-harmonic generation conserves the
    # photon number, not the energy (docs/dev/numerics.md). At a converged step the
    # photon number holds to the march's residue (measured 1.1e-12 at this step,
    # falling as h^4.5), while the energy rises by the Kerr exchange, 8.4e-8 of the
    # nonlinear phase (B = 0.009 rad here: +7.6e-10, converged to 0.3 %).
    setup = _lossless()
    res = simulate_delay_point(
        setup, 0.0, np.array([0.0, 5e-6]), h_target=0.15625e-6, backend=TEST_BACKEND
    )
    photons = _photon_number(res, setup)
    energy_change = res["energy"][-1] / res["energy"][0] - 1
    assert abs(photons[-1] / photons[0] - 1) < 1e-11  # ten times the residue
    assert energy_change == pytest.approx(7.6e-10, rel=0.05)  # the step's 0.3 % in it


@pytest.mark.parametrize(
    ("layout", "energy", "stepper", "h"),
    [
        ("tg", 1e-8, "rk4ip", 0.625e-6),
        ("tg", 1e-6, "rk4ip", 2.5e-6),
        ("tg", 1e-6, "dopri5", 2.5e-6),
        ("sd", 1e-6, "rk4ip", 1.25e-6),
    ],
)
def test_a_lossless_run_stays_within_the_photon_allowance(layout, energy, stepper, h):
    # Every lossless run, at coarse steps and up to a nonlinear phase of 0.9 rad
    # (1e-6 J), keeps its photon number within the march's allowance at every plane:
    # the guard never stops a sound run. The SD layout has the largest measured march
    # coefficient (6.3e-4 for one 1.25 um step, of the 1e-2 allowed).
    make = sd_config if layout == "sd" else tiny_config
    setup = build_setup(
        make(gamma_max=0.0, transverse_absorber=False, energy=energy, stepper=stepper)
    )
    zsave = np.array([0.0, 1.25e-6, 2.5e-6, 5e-6])
    with build_bridge(setup, zsave, h, backend=TEST_BACKEND) as bridge:
        res = run_delay_point(bridge, 0.0)  # the guard runs at every plane
        allowance = [bridge.photon_allowance(0.0, z) for z in zsave[1:]]
    growth = _photon_number(res, setup)[1:] / _photon_number(res, setup)[0] - 1
    assert np.all(growth <= allowance)


def test_exponential_photon_growth_is_an_engine_error(monkeypatch):
    # An instability grows exponentially from rounding. Seeded at 1e-15 with an
    # e-folding length of 0.25 um it passes the allowance of an interval (2.6e-8:
    # two 0.625 um steps at this Kerr rate) at the last plane, 5 um, where it is
    # 4.9e-7; the old fixed bound on the energy, 1e-6, would not have seen it within
    # the slab.
    setup = _lossless()
    zsave = np.linspace(0.0, 5e-6, 5)
    reduce = Reducer.reduce
    planes = iter(range(len(zsave)))

    def growing(self, field):
        obs = reduce(self, field)
        z = zsave[next(planes)]
        return obs._replace(
            i_omega_beam=obs.i_omega_beam * (1 + 1e-15 * np.exp(z / 0.25e-6))
        )

    monkeypatch.setattr(Reducer, "reduce", growing)
    with build_bridge(
        setup, zsave, 0.625e-6, backend=TEST_BACKEND, reduction="host"
    ) as bridge:
        assert 2e-8 < bridge.photon_allowance(zsave[3], zsave[4]) < 4.9e-7
        with pytest.raises(
            EngineError,
            match=r"photon number grew between z = 3\.75e-06 m and 5e-06 m",
        ):
            run_delay_point(bridge, 0.0)


@pytest.mark.medium
def test_the_slab_receives_the_energy_delivered_in_air(tiny_zsave):
    # The flux launch: solprop's own energy statistic, the medium's axial flux,
    # reads the formed input as the post-mask energy in air (the arms barely
    # overlap), while the vacuum field norm of the same field under-counts it by
    # about the index.
    # A raised-cosine edge narrow enough for solprop's apertures.
    windows = (
        WindowSpec(-1e-3, -1e-3, 1e-3, 0.1, "rcos", 0.2e-3, weighting="quadrature"),
    )
    setup = build_setup(tiny_config(windows=windows))
    zsave = np.array([0.0, 2.5e-6])
    with build_bridge(
        setup, zsave, 1.25e-6, backend=TEST_BACKEND, reduction="solprop"
    ) as bridge:
        energy = run_delay_point(bridge, 0.0)["energy"][0]
    assert_allclose(energy, setup.beamlets.delivered_energy, rtol=1e-6)
    vacuum = float(energy_spectral(delayed_input(setup, 0.0), setup.tgrid, setup.sgrid))
    assert 1.4 < energy / vacuum < 1.6


@pytest.mark.medium
def test_the_aliasing_reading_falls_as_the_grid_is_refined():
    # The tiny grid is below the sizing rule: on 48 samples a seventh of the energy
    # lies where its cubic products fold back into band, on 64 (the tiny grid) a
    # thousandth, already at the entrance, and on 96 only the products' tails
    # (measured 0.135, 1.2e-3 and 8.1e-8 at 5 um).
    zsave = np.array([0.0, 2.5e-6, 5e-6])
    readings = []
    for n in (48, 64, 96):
        setup = build_setup(tiny_config(n_transverse=n))
        res = simulate_delay_point(
            setup, 0.0, zsave, h_target=1.25e-6, backend=TEST_BACKEND
        )
        readings.append(res["alias_fraction"][-1])
    assert readings[0] > readings[1] > readings[2]
    assert readings[0] > 0.1 and readings[1] > 1e-4 and readings[2] < 1e-6


def test_the_nonlinear_part_is_what_the_kerr_response_generated(tiny_setup, tiny_zsave):
    seen = []

    def keep(z, field, nonlinear):
        seen.append((z, field.copy(), nonlinear.copy()))

    with build_bridge(tiny_setup, tiny_zsave, 1.25e-6, backend=TEST_BACKEND) as b:
        visit_nonlinear(b, 0.0, keep)
    assert [z for z, _, _ in seen] == list(tiny_zsave)
    e0 = delayed_input(tiny_setup, 0.0)
    # At the entrance nothing has been generated: exactly zero.
    assert np.array_equal(seen[0][1], e0)
    assert np.all(seen[0][2] == 0.0)
    # Linear propagation keeps each transverse wavevector, so where the input is
    # exactly zero (the signal corner behind compact input holes) the nonlinear
    # part is the field itself, bit for bit.
    dark = e0 == 0.0
    _, field, nonlinear = seen[-1]
    assert np.array_equal(nonlinear[dark], field[dark])
    assert np.max(np.abs(nonlinear[dark])) > 0.0


def test_without_the_kerr_response_the_nonlinear_part_is_rounding(
    tiny_setup, tiny_zsave
):
    worst = []
    with build_bridge(
        tiny_setup, tiny_zsave, 1.25e-6, backend=TEST_BACKEND, nonlinear=False
    ) as b:
        visit_nonlinear(
            b,
            0.0,
            lambda _z, field, nonlinear: worst.append(
                np.max(np.abs(nonlinear)) / np.max(np.abs(field))
            ),
        )
    # The configured operator against solprop's march of it: rung (i) of the
    # validation ladder bounds the two at 1e-12 of the peak over 5 um.
    assert max(worst) < 1e-12


def test_visiting_needs_the_field_on_the_host(tiny_setup, tiny_zsave):
    with build_bridge(
        tiny_setup, tiny_zsave, 1.25e-6, backend="numpy_ref", reduction="host"
    ) as b:
        broken = replace(b, reduction="solprop")
        with pytest.raises(EngineError, match="reduction='host'"):
            visit_nonlinear(broken, 0.0, lambda *_: None)
