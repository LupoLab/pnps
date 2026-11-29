# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Delay-scan driver: a plain loop with per-point writes and resume.

The simplest thing that scales: one process scans (a shard of) the delay axis and writes
each point into its own HDF5 file immediately after computing it. Interrupted scans
resume by skipping already-written points. One bridge to solprop
(:func:`pnps.bridge.build_bridge`) is built per process and reused for every delay
point, so the problem is translated and the backend allocated once. For several nodes,
run one process per shard (``shard=(i, n)`` computes delay indices ``i::n``) and merge
with :func:`pnps.io_h5.merge_shards`.
"""

import logging
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from jaxtyping import Float

from pnps.bridge import build_bridge
from pnps.exceptions import ScanError
from pnps.io_h5 import create_scan_file, point_done, scan_grid_metadata, write_point
from pnps.setup import Config, build_setup
from pnps.simulate import run_delay_point

__all__ = ["run_scan"]

logger = logging.getLogger(__name__)


def run_scan(  # noqa: PLR0913, PLR0917 - the scan, its file and the engine overrides
    cfg: Config,
    taus: Float[np.ndarray, " n_delays"],
    scan_name: str,
    zsave: Float[np.ndarray, " n_z"],
    h_target: float,
    out_dir: str | Path = ".",
    shard: tuple[int, int] | None = None,
    indices: Sequence[int] | None = None,
    skip_existing: bool = True,
    backend: str = "auto",
) -> Path:
    """Run a delay scan and write ``<scan_name>_collected.h5``.

    Parameters
    ----------
    cfg : Config
        The simulation configuration.
    taus : numpy.ndarray
        The full delay axis in s (identical across shards).
    scan_name : str
        Base name of the output file.
    zsave : numpy.ndarray
        Save positions in m, see
        :func:`pnps.simulate.simulate_delay_point`.
    h_target : float
        Largest step of the replayed schedule in m — calibrate with
        :mod:`pnps.calibrate` before a production scan.
    out_dir : str or pathlib.Path
        Directory for the output file.
    shard : tuple of (int, int) or None
        ``(i, n)``: compute only delay indices ``i::n`` and write to
        ``<scan_name>_collected.shard<i>.h5``. None computes everything
        into the collected file directly.
    indices : sequence of int or None
        Compute only these delay indices, leaving the rest of the file
        zero. The delay axis is still written in full, so the result is a
        partial scan on the production sampling rather than a different
        scan — which is what a validation subset has to be if it is to be
        compared against a reference cell for cell. Cannot be combined
        with ``shard``.
    skip_existing : bool
        Skip delay points whose slice in the target file is already
        non-zero (resume after interruption).
    backend : str
        The solprop backend registry name (``"auto"``, which is
        ``"native"``; ``"native"``; ``"numpy_ref"``). The backends agree to a stated
        floating-point bound rather than bit-for-bit, so a scan should not mix
        them; the recorded metadata names the one used.

    Returns
    -------
    pathlib.Path
        The file written by this process.
    """
    taus = np.asarray(taus, dtype=float)
    zsave = np.asarray(zsave, dtype=float)
    out_dir = Path(out_dir)
    if shard is not None and indices is not None:
        raise ScanError(
            "give either shard or indices, not both: a shard is a stride "
            "through the whole axis and indices are a chosen subset of it"
        )
    if shard is None:
        path = out_dir / f"{scan_name}_collected.h5"
        if indices is None:
            chosen = np.arange(len(taus))
        else:
            chosen = np.asarray(indices, dtype=int)
            if chosen.size == 0:
                raise ScanError("indices is empty: nothing to compute")
            if np.any((chosen < 0) | (chosen >= len(taus))):
                raise ScanError(
                    f"indices out of range for a {len(taus)}-delay axis: "
                    f"{sorted(set(chosen[(chosen < 0) | (chosen >= len(taus))]))}"
                )
    else:
        i_shard, n_shard = shard
        if not 0 <= i_shard < n_shard:
            raise ScanError(f"shard index {i_shard} not in [0, {n_shard})")
        path = out_dir / f"{scan_name}_collected.shard{i_shard}.h5"
        chosen = np.arange(i_shard, len(taus), n_shard)

    setup = build_setup(cfg)
    with build_bridge(setup, zsave, h_target, backend=backend) as bridge:
        create_scan_file(
            path,
            taus,
            len(zsave),
            setup.tgrid.nt,
            len(setup.windows),
            scan_grid_metadata(setup, zsave, h_target, bridge.metadata),
        )
        todo = [i for i in chosen if not (skip_existing and point_done(path, int(i)))]
        logger.info(
            "scan %s on %s: %d/%d points to compute -> %s",
            scan_name,
            bridge.metadata["backend"],
            len(todo),
            len(taus),
            path,
        )
        for i in todo:
            t0 = time.monotonic()
            result = run_delay_point(bridge, float(taus[i]))
            write_point(path, int(i), result)
            logger.info(
                "point %d (τ = %.2f fs) done in %.1f s; gd-band power %.2e",
                int(i),
                taus[i] * 1e15,
                time.monotonic() - t0,
                float(result["gd_band_power"].max()),
            )
    return path
