# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Forward model of PNPS (TG-FROG) trace simulation in bulk media, on solprop.

The propagation state is the complex analytic envelope in the mixed
frequency/transverse-momentum domain, ``E[ky, kx, omega]`` (omega last), in SI units
(V/m before the unnormalised FFTs). solprop integrates the propagation
(:mod:`pnps.bridge`); this package defines the instrument -- the grids, the
chromatic masks, the input pulse -- forms the input state and reduces every saved
plane to the measured spectra, and writes Croak-compatible scan files.

Every error is a :class:`pnps.exceptions.PnpsError`. The package installs a
:class:`logging.NullHandler`; configure logging in a script to see progress.
"""

import logging
from importlib.metadata import PackageNotFoundError, version

from pnps.beams import GaussianBeam, HE11Beam, UniformBeam
from pnps.bridge import Bridge, build_bridge
from pnps.exceptions import PnpsError
from pnps.extraction import WindowSpec, extract_observables
from pnps.geometry import signal_centre
from pnps.grids import SpaceGrid, TimeGrid, space_grid, time_grid
from pnps.input_pulse import InputPulse, centre_pulse, load_input_pulse, spectral_window
from pnps.io_h5 import SimulatedScan, load_simulated_scan
from pnps.memory import MemoryBudget, memory_budget
from pnps.setup import Config, Setup, build_setup
from pnps.simulate import run_delay_point, simulate_delay_point

__all__ = [
    "Bridge",
    "Config",
    "GaussianBeam",
    "HE11Beam",
    "InputPulse",
    "MemoryBudget",
    "PnpsError",
    "Setup",
    "SimulatedScan",
    "SpaceGrid",
    "TimeGrid",
    "UniformBeam",
    "WindowSpec",
    "build_bridge",
    "build_setup",
    "centre_pulse",
    "extract_observables",
    "load_input_pulse",
    "load_simulated_scan",
    "memory_budget",
    "run_delay_point",
    "signal_centre",
    "simulate_delay_point",
    "space_grid",
    "spectral_window",
    "time_grid",
]

try:
    __version__ = version("pnps")
except PackageNotFoundError:  # pragma: no cover - only when run from a source checkout
    __version__ = "0.0.0"

logging.getLogger(__name__).addHandler(logging.NullHandler())
