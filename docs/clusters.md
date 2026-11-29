# Run files, the command line and clusters

A scan can be described in a **run file** and run from the command line, which is how
it runs on a cluster: a TOML file with the configuration (`[config]`, the fields of
{class}`pnps.setup.Config`) and the scan (`[scan]`: the delays, the save positions, the
step, the name, the output directory and the backend). {mod}`pnps.runfile` describes the
format; `examples/runs/window_series.toml` is a complete one at the production pixel
size.

```toml
[config]
lam0 = 260e-9
tau_fwhm = 1e-15
energy = 1e-7
thickness = 40e-6
mask_diam = 1e-3
mask_spacing = 1e-3
lam_lims = [143e-9, 600e-9]
trange = 250e-15
r_max = 366e-6
n_transverse = 768

[config.beam]
type = "HE11Beam"          # or "GaussianBeam" (w0, f_foc), "UniformBeam" (f_foc)
a = 125e-6
f_coll = 5.0
f_foc = 0.1

[[config.windows]]         # one table per collection window
holex = -1e-3
holey = -1e-3
holediam = 1e-3
zmask = 0.1

[scan]
name = "window_series"
taus = {start = -40e-15, stop = 40e-15, num = 161}   # or a list
zsave = {start = 0.0, stop = 40e-6, num = 17}
h_target = 0.5e-6
out_dir = "scans"
```

An injected input pulse is a recipe, `[config.input_pulse]`: the source `file` (relative
to the run file), its `omega_key` and `e_omega_key`, an optional `window = [lam_min,
lam_max]` with its edge fractions, and whether to `centre` and `normalise` it, applied
in that order as {mod}`pnps.input_pulse` does. {func}`pnps.runfile.load_run` reads a
run file and {func}`pnps.runfile.dump_run` writes one back exactly.

## The `pnps` command

```bash
pnps budget run.toml                 # the memory a run will need, before launching it
pnps scan run.toml                   # the whole scan, resuming points already written
pnps scan run.toml --shard 2/8       # delay indices 2, 10, 18, ... into a shard file
pnps merge run.toml --shards 8       # the shard files folded into one collected file
```

`python -m pnps` is the same command. `--backend` overrides the run file's solprop
backend, `--indices` restricts a scan to some delays and `--recompute` rewrites points
already in the file.

## On a Slurm cluster

One shard per array task, then one merge (`examples/runs/scan.sbatch`):

```bash
sbatch --array=0-7 scan.sbatch run.toml 8
# once every task has finished:
pnps merge run.toml --shards 8
```

Ask for the memory `pnps budget` reports as the peak: 27 GiB for the production shape,
about five field volumes (see {doc}`engine`). `pnps budget` builds the backend to read
its ledger, so run it on a node of the kind the job will run on. Each delay point is independent, so the shards
need no communication and a failed task is rerun as it is: the file resumes.

On a CPU node of several NUMA domains (sockets, or chiplet groups), run one process per
domain, each bound to its domain's cores and memory, rather than one process per node:
the field volumes are tens of GiB, and a process whose threads span domains spends its
time on remote memory. Set the thread budget to the cores a task owns (`SOLPROP_THREADS`, which holds
solprop's pools and this package's numba pool within it) and let OpenMP wait passively
(`OMP_WAIT_POLICY=passive`), as the example script does. Calibrate the native backend
once per node type before the array job (`solprop calibrate`, run with the task's thread
budget), so that no task spends its first point measuring ({doc}`engine`).
