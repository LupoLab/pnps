# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Test session configuration and the shared session fixtures.

Run a different solprop backend in its own pytest process (``PNPS_TEST_BACKEND``).
The helpers the tests import are in :mod:`tests.helpers`.
"""

import os

import numpy as np
import pytest
from hypothesis import settings
from jaxtyping import install_import_hook

# The tests need no tuning of threads or transforms to the machine, and solprop's
# calibration, which a first native run on a machine, allocation and release would
# make (about 30 s), announces itself with a warning the suite treats as an error.
os.environ.setdefault("SOLPROP_CALIBRATION", "off")

# Shapes and dtypes of the array annotations are checked at runtime during the tests
# only. The hook is installed for the whole session, before any pnps module is
# imported, so every module is instrumented with beartype. The PEP 484 numeric tower
# accepts an int where a float is annotated, as static checkers assume.
JAXTYPING_HOOK = install_import_hook(
    "pnps",
    "beartype.beartype(conf=beartype.BeartypeConf(is_pep484_tower=True))",
)

# Hypothesis's per-example deadline is a wall-clock limit that a parallel lane on a
# shared machine exceeds without anything being wrong; examples are bounded by count.
settings.register_profile("pnps", deadline=None)
settings.load_profile("pnps")

from pnps.setup import Setup, build_setup  # noqa: E402 - after the import hook
from tests.helpers import tiny_config  # noqa: E402 - after the import hook


@pytest.fixture(scope="session")
def tiny_setup() -> Setup:
    return build_setup(tiny_config())


@pytest.fixture(scope="session")
def tiny_zsave() -> np.ndarray:
    return np.array([0.0, 2.5e-6, 5.0e-6])
