The delay check admits a delay beyond 75% of `time_headroom` when light that wraps the
periodic time window can drive at most 1e-5 of the input's peak nonlinear polarization at
the other pulse (`pnps.absorber.wrap_coupling`, `pnps.absorber.WRAP_COUPLING_LIMIT`;
"Which delays the window holds" in the model page). Every delay admitted before is still
admitted. The change is to the check alone: the absorber, the input and the propagation
are untouched, so a scan over delays the previous release admitted gives bit-identical
results. On the production window (`trange` 250 fs, `time_headroom` 55 fs, 40 µm) the
1 fs pulse is admitted to ±96 fs, and a pulse with ±2 fs² of group-delay dispersion to
±81.75 fs; a third-order dispersion of 2 fs³ needs a `time_headroom` of 65 fs for
±80 fs. A scan checks every delay before its first point.
