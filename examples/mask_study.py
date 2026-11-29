# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Evidence for the mask-edge choices: aperture, dark corner, spectral ripple.

Reproduces the numbers quoted in the *Mask discretisation and the collection
observables* section of ``docs/model.md``. Three questions are asked of each
candidate rendering of a collection window, on the production transverse
grid:

*aperture* — against a flat field the collected energy is just the enclosed
area, so its ratio to ``pi R^2`` is the effective aperture the observable
actually implements.

*dark corner* — how much of the z = 0 input (three arms, no signal generated
yet) the window collects. A physical hard hole collects exactly none: the
nearest arm edge lies 250 um outside even the largest window. Anything
collected is the rendering's own tails.

*ripple* — the collected value must be a smooth function of frequency, since
the chromatic mapping and the field both are. Any bin-scale structure is
quadrature error from a hole spanning few momentum bins. The probe is the
first-Born TG source ``e_g2 conj(e_g1) e_test``, so the momentum structure
in the signal corner is realistic rather than assumed.

Run (a few minutes on a laptop CPU):

    uv run python examples/mask_study.py
"""

import argparse

import numpy as np
from scipy.constants import c

from pnps.beams import chromatic_mask, quadrature_holediam
from pnps.extraction import WindowSpec
from pnps.grids import space_grid

# The production boxcar geometry: 1 mm holes on a 1 mm gap, 100 mm focusing.
F_FOC = 0.1
HOLE_DIAM = 1e-3
HOLE_OFFSET = 1e-3  # mask_spacing / 2 + mask_diam / 2
WINDOW_DIAMS = (0.5e-3, 1.0e-3, 2.5e-3)
GATE1 = (HOLE_OFFSET, HOLE_OFFSET)
GATE2 = (HOLE_OFFSET, -HOLE_OFFSET)
TEST = (-HOLE_OFFSET, HOLE_OFFSET)
SIGNAL_CORNER = (-HOLE_OFFSET, -HOLE_OFFSET)
# Supersampling for the pixel-area renderings; 6x6 is well converged.
AREA_SUBSAMPLES = 6.0


def corner_window(
    apod: str, apod_param: float, weighting: str = "amplitude"
) -> WindowSpec:
    """A signal-corner window with the given edge treatment.

    ``holediam`` is left at zero and filled in per window later; only the
    edge treatment varies between candidates.
    """
    return WindowSpec(
        holex=SIGNAL_CORNER[0],
        holey=SIGNAL_CORNER[1],
        holediam=0.0,
        zmask=F_FOC,
        apod=apod,
        apod_param=apod_param,
        weighting="quadrature" if weighting == "quadrature" else "amplitude",
    )


def candidates(pixel: float) -> list[WindowSpec]:
    """Window renderings to compare, with edge widths scaled to the pixel size."""
    return [
        corner_window("tanh", 3 * pixel),
        corner_window("tanh", 1 * pixel),
        *(
            corner_window("rcos", bins * pixel, "quadrature")
            for bins in (1.0, 2.0, 3.0)
        ),
        corner_window("area", AREA_SUBSAMPLES, "quadrature"),
        corner_window("hard", 0.0, "quadrature"),
    ]


def label(spec: WindowSpec, pixel: float) -> str:
    """Human-readable name: the weighting, the profile, and its width."""
    kind = "w" if spec.weighting == "quadrature" else "W^2"
    if spec.apod in ("hard", "area"):
        return f"{kind} = {spec.apod}"
    return f"{kind} = {spec.apod} {(spec.apod_param or 0.0) / pixel:.0f} bins"


def energy_weight(
    spec: WindowSpec, holediam: float, kx: np.ndarray, omega: np.ndarray
) -> np.ndarray:
    """The array multiplying ``|E|^2`` in the collected-energy observable.

    A quadrature weight enters once (and its edge radius carries the
    second-moment correction); an amplitude filter enters squared.
    """
    param = spec.apod_param or 0.0
    if spec.weighting == "quadrature":
        holediam = quadrature_holediam(holediam, spec.apod, param)
        power = 1
    else:
        power = 2
    mask = chromatic_mask(
        kx, kx, omega, spec.holex, spec.holey, holediam, spec.zmask, spec.apod, param
    )
    return np.asarray(mask**power)[:, :, 0]


def input_arms(kx: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """The three z = 0 input arms, rendered as the accurate input mask does."""
    arms = [
        chromatic_mask(kx, kx, omega, hx, hy, HOLE_DIAM, F_FOC, "area", AREA_SUBSAMPLES)
        for hx, hy in (GATE1, GATE2, TEST)
    ]
    return arms[0] + arms[1] + arms[2]


def born_signal(kx: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """First-Born TG source power in the signal corner.

    ``P(x) = e_g2(x) conj(e_g1(x)) e_test(x)``, transformed back to
    momentum. No centring ramps are applied: they would only translate the
    source, which the power spectrum does not see.
    """
    fields = [
        np.fft.ifft2(
            chromatic_mask(
                kx, kx, omega, hx, hy, HOLE_DIAM, F_FOC, "area", AREA_SUBSAMPLES
            ).astype(complex),
            axes=(0, 1),
        )
        for hx, hy in (GATE1, GATE2, TEST)
    ]
    source = fields[1] * np.conj(fields[0]) * fields[2]
    return np.asarray(np.abs(np.fft.fft2(source, axes=(0, 1))) ** 2)[:, :, 0]


def report_aperture_and_darkness(
    specs: list[WindowSpec], kx: np.ndarray, omega0: float, pixel: float, delta_k: float
) -> None:
    """Print the enclosed aperture and the z = 0 leakage of each rendering."""
    om = np.array([omega0])
    factor = F_FOC * c / omega0  # k -> mask-plane position
    power_in = np.asarray(input_arms(kx, om) ** 2)[:, :, 0]
    power_in = power_in / power_in.max()
    head = "".join(f"{d * 1e3:>12.2f} mm" for d in WINDOW_DIAMS)
    print(f"\n{'window rendering':22s}{head}  |{head}")
    print(f"{'':22s}{'--- aperture / nominal ---':^42s}  "
          f"|{'--- dark corner at z = 0 ---':^42s}")  # fmt: skip
    for spec in specs:
        aperture, leak = [], []
        for diam in WINDOW_DIAMS:
            w = energy_weight(spec, diam, kx, om)
            exact = np.pi * (diam / 2 / factor) ** 2 / delta_k**2
            aperture.append(w.sum() / exact)
            leak.append((w * power_in).sum())
        cells = "".join(f"{a:15.5f}" for a in aperture)
        print(f"{label(spec, pixel):22s}{cells}  |"
              + "".join(f"{v:15.3e}" for v in leak))  # fmt: skip


def report_ripple(
    specs: list[WindowSpec], kx: np.ndarray, lam0: float, pixel: float, points: int
) -> None:
    """Print the bin-scale ripple each rendering imposes on a smooth signal.

    Ratios are taken against the first candidate (a deliberately
    over-smoothed tanh, which has no ripple of its own) so the strong
    physical variation of the source across the band divides out; a
    low-order polynomial then removes what smooth trend remains.
    """
    lams = np.linspace(0.8 * lam0, 1.2 * lam0, points)
    collected: dict[tuple[int, float], list[float]] = {}
    for lam in lams:
        om = np.array([2 * np.pi * c / lam])
        probe = born_signal(kx, om)
        for j, spec in enumerate(specs):
            for diam in WINDOW_DIAMS:
                weight = energy_weight(spec, diam, kx, om)
                collected.setdefault((j, diam), []).append(
                    float((weight * probe).sum())
                )
    head = "".join(f"{d * 1e3:>13.2f} mm" for d in WINDOW_DIAMS)
    print(f"\n{'window rendering':22s}{head}")
    print(f"{'':22s}{'--- spectral ripple, peak-to-peak ---':^48s}")
    for j, spec in enumerate(specs):
        row = []
        for diam in WINDOW_DIAMS:
            values = np.array(collected[(j, diam)]) / np.array(collected[(0, diam)])
            trend = np.polyval(np.polyfit(lams, values, 5), lams)
            row.append(float(np.ptp(values - trend) / np.median(values)))
        print(f"{label(spec, pixel):22s}" + "".join(f"{v:16.2e}" for v in row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=768, help="transverse samples")
    parser.add_argument("--r-max", type=float, default=366e-6, help="containment, m")
    parser.add_argument("--lam0", type=float, default=260e-9, help="carrier, m")
    parser.add_argument("--scan", type=int, default=81, help="ripple scan points")
    args = parser.parse_args()

    sgrid = space_grid(args.r_max, args.n)
    kx = np.asarray(sgrid.kx)
    delta_k = float(sgrid.kx[1] - sgrid.kx[0])
    omega0 = 2 * np.pi * c / args.lam0
    pixel = delta_k * F_FOC * c / omega0  # one momentum bin, in mask-plane m
    print(
        f"n = {args.n}, r_max = {args.r_max:.4g} m: one momentum bin is "
        f"{pixel * 1e6:.1f} um in the mask plane at {args.lam0 * 1e9:.0f} nm"
    )

    specs = candidates(pixel)
    report_aperture_and_darkness(specs, kx, omega0, pixel, delta_k)
    report_ripple(specs, kx, args.lam0, pixel, args.scan)


if __name__ == "__main__":
    main()
