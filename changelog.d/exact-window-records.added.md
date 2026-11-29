With `Config.exact_windows` the scan file records the collected windows: each
`window_def*_apod` is `"hard"` (`_apod_param` 0, `_weighting` `"quadrature"`), so a reader
that rebuilds the aperture from these records builds the disc. New `/grid` scalars
`exact_windows` (0 or 1) and `window_field` (`"nonlinear"` or `"total"`) say what the
windows hold, and the configured rendering is kept as `window_def*_configured_apod`,
`_configured_apod_param` and `_configured_weighting`. An exact window that overlaps the
far field of an input hole emits a `pnps.exceptions.WindowOverlapWarning`, since it
leaves out the transmitted input light a detector there would see.
