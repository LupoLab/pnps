# API reference

Every public name, generated from the docstrings. The table finds an interface by
task; the module pages below give every signature.

| To | Use |
|---|---|
| Describe an instrument and a run | {class}`pnps.setup.Config`, {class}`pnps.beams.HE11Beam`, {class}`pnps.beams.GaussianBeam`, {class}`pnps.beams.UniformBeam`, {class}`pnps.extraction.WindowSpec` |
| Choose the beam layout and place the windows | {mod}`pnps.geometry`, {func}`pnps.geometry.signal_centre` |
| Build the grids, masks and operator once | {func}`pnps.setup.build_setup` |
| Simulate one delay point | {func}`pnps.simulate.simulate_delay_point` |
| Scan the delays into a file, sharded and resumable | {func}`pnps.scan.run_scan`, {func}`pnps.io_h5.merge_shards` |
| Reuse one solprop engine across delays | {func}`pnps.bridge.build_bridge`, {func}`pnps.simulate.run_delay_point` |
| Certify the step size | {mod}`pnps.calibrate` |
| Bound the nonlinear phase of a configuration | {func}`pnps.bridge.peak_kerr_rate` |
| Measure energy by the axial flux | {mod}`pnps.flux` |
| Inject a measured or simulated pulse | {func}`pnps.input_pulse.load_input_pulse`, {func}`pnps.input_pulse.centre_pulse`, {func}`pnps.input_pulse.spectral_window` |
| Size the grids | {func}`pnps.grids.time_grid`, {func}`pnps.grids.space_grid`, {func}`pnps.grids.optimal_spatial_grid` |
| Catch this package's errors | {mod}`pnps.exceptions` |

```{eval-rst}
.. autosummary::
   :toctree: generated
   :recursive:

   pnps
```
