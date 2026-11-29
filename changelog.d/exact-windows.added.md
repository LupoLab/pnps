`pnps.exact_windows.exact_window_spectra` integrates the nonlinear part of a plane exactly
over each window's hard disc, on the run's own grid, with `wrap_share` to check the
compact support it relies on; `examples/window_accuracy.py` measures each window's
quadrature against it and against padded references, and
`examples/step_certification.py` separates the step's effect on the linear and the
nonlinear parts of the field.
