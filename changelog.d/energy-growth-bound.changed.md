The check that stops a run as numerically unstable now watches the photon number,
`sum eta |E|^2 / omega`, not the energy. The envelope Kerr and Raman responses conserve
the photon number while moving the energy in proportion to the nonlinear phase (a blue
shift of 8.4e-8 per radian for the 1 fs PNPS input), so no fixed energy bound was both
tight and safe: 1e-9 stopped sound runs and 1e-6 would stop one near 12 rad. Between two
save planes the photon number may now grow only by rounding plus `1e-2 (Gamma h)^2` per
step of length `h` (`Bridge.photon_allowance`), with `Gamma` the configuration's peak
nonlinear wavenumber, new as `pnps.bridge.peak_kerr_rate` and `Bridge.kerr_rate`. The
measurements are in `docs/dev/numerics.md`.
