# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""The version comes from release tags only."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_the_version_describes_only_release_tags() -> None:
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]
    command = tool["hatch"]["version"]["raw-options"]["scm"]["git"]["describe_command"]
    assert command[-2:] == ["--match", "v*"]
