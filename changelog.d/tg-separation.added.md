`pnps separate RUN.toml` (`pnps.scan.run_separation_scan`, `pnps.separation`)
separates the transient-grating field from the arms' own Kerr light by inclusion and
exclusion over the input arms, combined on the nonlinear field at every plane before the
exact hard-disc windows. Its scan file holds the transient grating in the usual `Iω_*`
traces, with `/grid/field_part = "transient_grating"`, and records the whole nonlinear
field's and the remainder's window traces beside them. `form_input` forms any subset of
the arms (`arms=`).
