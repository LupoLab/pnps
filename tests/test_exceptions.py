# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The exception hierarchy: one family, each member also its built-in."""

import inspect

import numpy as np
import pytest

from pnps import exceptions
from pnps.exceptions import (
    ConfigError,
    DelayError,
    PnpsError,
    PnpsWarning,
)
from pnps.setup import build_setup
from pnps.simulate import simulate_delay_point
from tests.helpers import tiny_config

ERRORS = [
    cls
    for name in exceptions.__all__
    if inspect.isclass(cls := getattr(exceptions, name))
    and issubclass(cls, Exception)
    and not issubclass(cls, Warning)
]


def test_exceptions_every_error_is_a_pnps_error():
    assert ERRORS
    for cls in ERRORS:
        assert issubclass(cls, PnpsError), cls


def test_exceptions_every_error_but_the_base_refines_a_builtin():
    # Code written against the built-ins (ValueError, RuntimeError, ...) keeps
    # catching what it caught before the hierarchy existed.
    builtins = (ValueError, TypeError, RuntimeError, NotImplementedError)
    for cls in ERRORS:
        if cls is not PnpsError:
            assert issubclass(cls, builtins), cls


def test_exceptions_the_warning_base_is_a_user_warning():
    assert issubclass(PnpsWarning, UserWarning)


def test_exceptions_a_bad_configuration_raises_config_error():
    with pytest.raises(ConfigError, match="window"):
        build_setup(tiny_config(windows=()))


def test_exceptions_a_batch_of_delays_raises_delay_error(tiny_setup, tiny_zsave):
    # Past the test session's type hook, as a user's call reaches the check.
    with pytest.raises(DelayError, match="one delay"):
        inspect.unwrap(simulate_delay_point)(
            tiny_setup,
            np.array([0.0, 1e-15]),  # type: ignore[arg-type] - the refused call
            tiny_zsave,
            h_target=2.5e-6,
        )
