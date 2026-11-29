# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Run the ``pnps`` command: ``python -m pnps``."""

import sys

from pnps.cli import main

if __name__ == "__main__":
    sys.exit(main())
