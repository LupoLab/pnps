# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""TG-FROG collection-window series — CPU example.

A 1 fs transform-limited DUV pulse at 260 nm from a hollow capillary, split into
three boxcar beamlets and focused into up to 40 um of UV fused silica; the
transient-grating signal is collected through six aperture diameters at 16
substrate thicknesses, scanned over delay. One HDF5 scan file is written.

The masks are rendered as the manual recommends (docs/windows.md): the input holes
as exact hard apertures antialiased over each momentum pixel (``apod="area"``), and the
collection windows as raised-cosine quadrature weights two momentum bins wide, which
leave the signal corner exactly dark at the entrance.

By default this runs a reduced *smoke* configuration (coarse transverse
grid, few delays) that exercises every code path. Pass ``--full`` for the
production grid (768 x 768 x 600: about six field volumes, 32 GiB; print the budget
with ``pnps budget``). The step target below is a conservative choice; certify it for
production with ``examples/calibrate_production.py``. ``--backend`` picks the solprop
backend (``auto`` prefers ``native`` when installed).

Run with:

    uv run python examples/tgfrog_window_series.py [--full] [--backend B]
"""

import argparse
import logging

import numpy as np

from pnps import Config, HE11Beam, WindowSpec
from pnps.beams import rcos_edge_default
from pnps.grids import space_grid, time_grid
from pnps.scan import run_scan

HOLE_DIAMS = [0.5e-3, 0.75e-3, 1.0e-3, 1.5e-3, 2.0e-3, 2.5e-3]
MASK_DIAM = 1.0e-3
MASK_SPACING = 1.0e-3
D = MASK_SPACING / 2 + MASK_DIAM / 2  # boxcar hole-centre offset
F_FOC = 0.1
LAM0 = 260.0e-9
LAM_LIMS = (143.0e-9, 600.0e-9)
# 250 fs holds most of the walked-off DUV spectrum without lapping the periodic
# window: 143 nm light trails the pulse by about 216 fs over 40 um of silica, and the
# lap budget absorbs only what would wrap onto the pulse (143-160 nm at the ends of the
# delay scan; docs/model.md).
TRANGE = 250.0e-15
R_MAX = 366.0e-6

# Save planes, the slab thicknesses of the window series.
ZSAVE_UM = (0, 1, 2, 3, 4, 6, 8, 9.5, 12, 16, 20, 24, 28, 32, 36, 40)
ZSAVE = np.array(ZSAVE_UM, dtype=float) * 1e-6


def make_config(full: bool) -> Config:
    n = 768 if full else 192
    # Two momentum bins of the grid, which the radius and not the sample count sets.
    edge = rcos_edge_default(
        time_grid(LAM0, LAM_LIMS, TRANGE), space_grid(R_MAX, n), F_FOC
    )
    return Config(
        lam0=LAM0,
        tau_fwhm=1.0e-15,
        energy=0.1e-6,
        thickness=40.0e-6,
        mask_diam=MASK_DIAM,
        mask_spacing=MASK_SPACING,
        beam=HE11Beam(a=125.0e-6, f_coll=5.0, f_foc=F_FOC),
        windows=tuple(
            WindowSpec(
                holex=-D,
                holey=-D,
                holediam=hd,
                zmask=F_FOC,
                apod="rcos",
                apod_param=edge,
                weighting="quadrature",
            )
            for hd in HOLE_DIAMS
        ),
        lam_lims=LAM_LIMS,
        trange=TRANGE,
        r_max=R_MAX,
        n_transverse=n,
        apod="area",
        apod_param=4.0,
        # Delays up to 40 fs fit in 75 % of the protected half-width.
        time_headroom=55.0e-15,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="production grid size")
    parser.add_argument(
        "--backend", default="auto", help="solprop backend registry name"
    )
    args = parser.parse_args()

    taus = (
        np.linspace(-24.0e-15, 24.0e-15, 16)
        if args.full
        else np.linspace(-18.0e-15, 18.0e-15, 5)
    )
    zsave = ZSAVE if args.full else ZSAVE[[0, 4, 10, 15]]
    name = "tgfrog_winseries_1fs_40umUVFS" + ("" if args.full else "_smoke")
    path = run_scan(
        make_config(args.full),
        taus,
        scan_name=name,
        zsave=zsave,
        h_target=0.5e-6,
        backend=args.backend,
    )
    print(f"scan written to {path}")


if __name__ == "__main__":
    main()
