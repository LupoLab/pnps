# Performance

A delay point costs one propagation through the slab (the march, plane to plane) and
one reduction per save plane. At the production shape, 768 × 768 × 600 with 16 save
planes over 40 µm at 0.5 µm steps, that is 80 steps and 16 reductions. Every figure
below names the hardware, the date and what was timed; none is a promise for other
hardware.

## Per delay point, production shape

| hardware | solprop | reduction | s per delay point | device memory |
|---|---|---|---|---|
| NVIDIA H200 (2026-11-07) | 0.2.0, runner | solprop's statistics, TG | 20.6 | 22.4 GiB |
| NVIDIA H200 (2026-11-07) | 0.2.0, runner | solprop's statistics, SD | 20.9 | 22.4 GiB |
| NVIDIA H200 (2026-11-07) | 0.2.0, runner | host, 24 vCPU | 29.5 | 22.3 GiB |
| NVIDIA H200 (2026-10-23) | 0.1.0, hand loop | solprop's statistics | 34 | 33.7 GB |
| NVIDIA H200 (2026-10-23) | 0.1.0, hand loop | host, 14 CPU cores | 195 | 28.7 GB |

All are `native` CUDA builds, medians after a warm-up point. Under solprop 0.1 the host
reduction was limited by copying each 5.3 GiB plane to the host, and the device sat at
about 6 % utilisation. solprop 0.2 copies a state through a ring of pinned chunks, so
the host reduction now costs 1.4 times the field-free route rather than 5.8 times.
`reduction="auto"` still takes the field-free route whenever solprop can express the
windows, and since solprop 0.2 that includes the self-diffraction layout.

## Per step

The march alone, ms per RK4IP step (`stepper="rk4ip"`), with statistics-only planes.
B is 384 × 384 × 600 and C the production 768 × 768 × 600.

| hardware | backend | B | C | measured |
|---|---|---|---|---|
| AMD EPYC Zen 5, 64 cores | `native`, OpenMP | 380 | 1640 | 2026-10 |
| NVIDIA H200 | `native`, CUDA | 51.6 | 227 | 2026-10 |
| Apple M5 Max, 18 threads | `native`, OpenMP | 1070 | — | 2026-10 |
| AMD EPYC 7513 (Zen 3), 16 cores of a node | `native`, OpenMP | — | 10 500 | 2026-11 |

The step grows faster than the transform count from B to C (about 4.3 times per
step for the transforms alone): the larger state no longer fits the caches, on the
CPU and on the device alike.

The EPYC 7513 row is the difference between two `pnps scan` runs of one delay to 2 µm,
of four and eight steps, with the same two save planes, so the planes cancel; OpenMP's
variables were left unset. Under `OMP_PROC_BIND=close OMP_PLACES=cores` the same run took
75.6 s per step against 14.7 s unbound on 16 cores of another EPYC node, as the run then
used about one core, until pnps began undoing that binding: leave it unset
({doc}`clusters`).

## The reduction

On a CPU the two reductions cost the same per plane: on the native backend, Apple M5
Max, 18 threads, 16 ms on the host against 12 ms in solprop at 192 × 192 × 300, and 106 ms
against 110 ms at 384 × 384 × 600, beside steps of 140 ms and 1.35 s. The difference
is memory: the host reduction needs a copy of the plane, one field volume.

## Memory

A field volume is `16 n_x n_y n_t` bytes, 5.27 GiB at the production shape. A run peaks
at about five of them with the default march: 27.0 GiB, of which solprop's engine is
4.10 volumes ({doc}`engine`). {func}`pnps.memory.memory_budget`, or `pnps budget
run.toml`, prints the budget of a configuration before it is launched, building the
backend to read its ledger. The `dopri5` march holds about fifteen volumes.

## Raman

`raman=True` costs about 40 % more per step (204 ms against 145 ms at
192 × 192 × 300 on the native CPU backend, Apple M5 Max): the delayed response
is a convolution in time at every evaluation.
