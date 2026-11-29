# How the model is put on solprop, and the measurements behind it

This page records the identities the bridge ({mod}`pnps.bridge`) relies on and the
measurements that justify them. The code cites its sections.

## Grids and the raw-DFT convention

solprop's `EnvelopeGrid.from_limits(thickness, lam0, lam_lims, trange, thg=False,
fft_size="smooth")` reproduces {func}`pnps.grids.time_grid` exactly. This was measured
on the production configuration, the tiny test configuration and a 192-point one. The
two grids share:

- the same `n_t` (600, 96 and 300) and `dt`;
- the carrier, to one ulp;
- the frequency axis, to 4e-14 relative;
- the band mask, bit for bit;
- the centred time axis, exactly.

`FreeGrid(1.1 r_max, n, 1.1 r_max, n)` (no `collar_fraction`) reproduces
{func}`pnps.grids.space_grid`: `k_x` to 2 ulp, with no room for a real-space collar in
the grid itself. solprop's on-axis reconstruction weight equals `(-1)**(ix+iy)/N` to 1e-18. The
bridge checks the grid identities on every build ({class}`pnps.exceptions.GridRuleError`).

Both codes store the state as the unnormalised DFT in the same sign convention. An input
is therefore handed over by a no-copy reshape to `(n_y n_x, 1, n_t)`, with no
conjugation. solprop's statistics are physical in this package's units up to the three
constants of {mod}`pnps.statistics`.

## The operator

- **Index.** solprop's default silica, optmat's fit, agrees with this package's index
  to about 1e-13, the fit's own evaluation floor (a frequency moved by one ulp changes
  $n$ by about 1.4e-13). Both are exactly zero outside the active band.
- **Frame.** `Frame(omega0, subtract_beta0=True, beta0=beta0_ref + beta1_ref*omega0,
  beta1=beta1_ref)` makes solprop's co-moving frame this package's
  $\beta_1\omega + \beta_0^\mathrm{ref}$, to 3e-16.
- **Prefactor.** solprop writes $-i\omega^2/(2\varepsilon_0 c^2\,\mathrm{Re}\,k_z)$
  where this package writes $-i\mu_0\omega^2/(2\,\mathrm{Re}\,k_z)$, with $\mu_0$
  taken as $1/(\varepsilon_0 c^2)$ ({data}`pnps.reference.MU`), so the two carry one
  constant and $\chi^{(3)}$ is handed to solprop unchanged. (SciPy's tabulated
  $\mu_0$ would not do: it and $\varepsilon_0$ are each rounded to their published
  digits, and $\mu_0\varepsilon_0 c^2 = 1 + 1.19\times10^{-12}$.) The prefactor of a
  non-propagating bin is $-i\omega/2$ in both.
- **Spectral absorber.** $\gamma_\omega$, an amplitude rate, becomes solprop's power
  rate $2\gamma_\omega$ in an `Absorber` with no temporal rates: the band edges as
  its collar, and the lap budget's share as a custom rate
  (`solprop.boundaries.custom_absorber`), so that solprop's `absorbed_power` reports
  the two apart. Its sum is this package's $\gamma_\omega$ bit for bit
  ({func}`pnps.absorber.band_edges`). This package has no temporal window: the lap
  budget lives in $\gamma_\omega$, and with no temporal rates solprop takes no
  temporal pass.

## The transverse-wavevector ramp

A ramp damping the outer momentum band with an amplitude rate of up to 5e6 /m does no
measurable work on a grid that the sizing rule keeps 1.5 times clear of the mixing
products: removing it moved every observable by at most 1.3e-14 of the peak at zero
delay (and 6.8e-16 at 3 fs), measured at the production pixel size, on 192 points, a
130 fs window, 0.1 µJ and 40 µm.

Since solprop 0.2 the bridge applies solprop's safety ramp (its design proposal SEP 40,
listed among {doc}`solprop's proposals <solprop:dev/seps/index>`),
`Config.transverse_absorber`: a raised cosine over the outer tenth of the momentum
grid, whose strength is solprop's design and not a setting. Content in the ramp's upper
half loses about 10.5 nepers over the grid's half-width, the distance in which light
walking sideways would cross the grid and come back. That is 9.9e3 /m on the production grid and 1.29e4 /m on the tiny one, against the
1e7 /m pnps set under solprop 0.1. Over a 40 µm slab the ramp removes at most 0.4 nepers
of power, so in this package it is close to inert. Nothing is lost by that: light in a
40 µm slab walks under 30 µm sideways, far short of the 403 µm half-width, and
the ramp cannot remove an alias that in-band content generates, which is the sizing
rule's job. The shape and the designed strength are re-derived in
{func}`pnps.absorber.transverse_rate` and {func}`pnps.absorber.transverse_strength` and
checked against solprop's to 1e-12. The observed-order rung of the ladder runs with it
off, because the tiny test grid, a quarter of the sizing rule's, fills the ramp's bins
and its rate would hold the march pre-asymptotic there.

## Evanescent census

On the production grid (768 points, 366 µm, 250 fs window) the largest transverse
wavenumber is 4.24e6 /m. That is 0.559 of the smallest active material wavenumber,
7.58e6 /m at 1200 nm, so no active $(\omega, k_\perp)$ pair is evanescent and solprop's
200 /m evanescent clamp cannot act.

On the 2x transverse refinement (1536 points) 1.3e-4 of the pairs are evanescent. All
are at 1083–1200 nm, far outside the 143–600 nm band and inside the lap-budget
absorber's full-strength region (200 nepers of amplitude over 40 µm). The clamp is inert
there too. The bridge leaves it at solprop's default and records
`evanescent_clamp = 200.0`.

## The reductions through solprop

`reduction="solprop"` reads the observables from solprop's far-field statistics
({mod}`pnps.statistics` gives the mapping and the constants). The agreement with the
host reduction is bounded before it is measured.

The two reductions sum the same terms in different orders, with window weights that
differ by rounding. With `KAPPA = 8 (2 + D/2w)` eps the absolute error of a weight, the
bounds per frequency bin are:

- collected spectra: $|\delta i_\mathrm{win}| \le p\,\mathrm{KAPPA}\,\varepsilon P +
  (2N + 64)\varepsilon\, i_\mathrm{win}$, with $P = \sum_c |E|^2$ and $p = 2$ for
  amplitude weighting, 1 for quadrature;
- on-axis spectra: $|\delta A| \le (\mathrm{KAPPA} + N + 64)\varepsilon \sum_c |E|/N$;
- unit-weight sums: $(2 N n_t + 64)\varepsilon$ relative.

Measured on the tiny configuration, relative to the peak:

| quantity | measured |
|---|---|
| `i_omega_win`, rcos quadrature windows | 1.1e-15 |
| `i_omega_reimaged`, rcos quadrature windows | 2.0e-15 |
| `i_omega_full` | 9.9e-16 |
| `energy` | 2.1e-16 |
| `flux` | 2.5e-15 |
| `gd_band_power` | 3.3e-15 |
| tanh amplitude windows | up to 1.2e-11 |

The tanh tail $1 - \tanh x$ is computed with an absolute error of an ulp, which the
bright beamlets behind the tail amplify. The worst measured deviation is 3e-4 to 6e-4 of
the bound. At the production shape on a GPU the two agree to 3e-15 of the peak
({doc}`../accuracy`).
