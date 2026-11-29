# PNPS methods and the roadmap

pnps is organised around the PNPS (parametrized nonlinear process spectrum) formalism
of Geib et al. (2019), a single description of the family of self-referenced
ultrashort-pulse measurements: FROG, d-scan, MIIPS, time-domain ptychography and their
process variants. A PNPS measurement records a trace

$$
T(\delta, \omega) = \left|\,\mathcal{F}\!\left[S_\delta[E](t)\right](\omega)\right|^2,
$$

where the signal operator $S_\delta$ combines a nonlinear process $N[E]$ with a
parametrization filter $\mathcal{H}_\delta(\omega)$, the scanned modification (a
delay, a glass insertion, a phase-pattern shift). A technique is a process and a
parametrization: TG-FROG is the transient-grating process scanned in delay.

The standard forward models assume the process happens in an ideal thin collinear
medium. pnps replaces that assumption with the experiment itself: the beam-crossing
geometry, dispersion and walk-off in the nonlinear medium, phase matching, and the
chromatic apertures that cut and collect the beams all emerge from a 3-D propagation.
The simulated trace is a ground truth for developing and testing retrieval
algorithms.

N. C. Geib, M. Zilk, T. Pertsch and F. Eilenberger, "Common pulse retrieval
algorithm: a fast and universal method to retrieve ultrashort pulses," Optica 6,
495–505 (2019).

## Status

| technique | process | parametrization | status |
|---|---|---|---|
| TG-FROG | transient grating (degenerate four-wave mixing) | delay | available |
| SD-FROG | self-diffraction | delay | available (`geometry="sd"`) |
| X-TG-FROG | transient grating with a reference | delay | planned |
| THG-FROG | third-harmonic generation | delay | needs the field-resolved mode |
| SHG-FROG, SHG-d-scan | second-harmonic generation | delay, glass insertion | needs second-order nonlinearity in solprop |
| SD-d-scan | self-diffraction | glass insertion | planned |
| time-domain ptychography | SHG, THG or SD | position | planned |

## Next

- **The field-resolved mode.** Propagating the real field instead of its envelope,
  which third-harmonic generation needs. solprop has real-field grids; what remains
  is checking them with its free-space route and the low-storage march, and the
  memory that costs at the production shape.
