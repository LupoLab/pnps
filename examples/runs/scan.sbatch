#!/bin/bash
# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later
#
# One shard of a scan per array task; merge once every task has finished:
#
#     sbatch --array=0-7 scan.sbatch window_series.toml 8
#     pnps merge window_series.toml --shards 8
#
# Size the job first with `pnps budget window_series.toml`: the peak is the memory to
# ask for. On a CPU node of several NUMA domains, prefer one task per domain, each
# confined to its cores by Slurm, over one task per node.
#SBATCH --job-name=pnps
#SBATCH --cpus-per-task=32
#SBATCH --mem=40G
#SBATCH --time=24:00:00

set -euo pipefail
RUN=$1
SHARDS=$2
export SOLPROP_THREADS=${SLURM_CPUS_PER_TASK}
# Use the profile `solprop calibrate` kept for this node type (run it once, with the
# same thread budget, before submitting), rather than measuring in every task.
export SOLPROP_CALIBRATION=use
# Leave OpenMP's own variables (OMP_PROC_BIND, OMP_PLACES, OMP_WAIT_POLICY) unset:
# solprop chooses them. Binding the threads pins the main thread to one CPU, and the
# run then uses about one core of the task (see the manual's clusters page).
pnps scan "${RUN}" --shard "${SLURM_ARRAY_TASK_ID}/${SHARDS}"
