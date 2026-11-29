# SPDX-FileCopyrightText: 2026 John C. Travers and contributors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""Sphinx configuration for the pnps manual.

Markdown throughout (myst-parser), NumPy-style docstrings rendered by numpydoc and a
recursive autosummary API reference, on solprop's documentation stack. Warnings are
errors and missing references are warnings (``-W -n``), so every page must build clean.
"""

from importlib.metadata import version as _version
from typing import Any

project = "pnps"
author = "John C. Travers and contributors"
copyright = "2026, John C. Travers and contributors"
release = _version("pnps")
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "numpydoc",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
]

templates_path = ["_templates"]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
exclude_patterns = ["_build", "_inventories", "Thumbs.db", ".DS_Store"]

# --- myst
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# --- API reference
autosummary_generate = True
autosummary_imported_members = False
viewcode_follow_imported_members = False
autodoc_typehints = "description"
# numpydoc renders the parameters itself; "documented" types only what the docstring
# already names, so autodoc adds no second set of :type: fields from the annotations
# (whose jaxtyping shapes Sphinx cannot resolve).
autodoc_typehints_description_target = "documented"
autodoc_member_order = "bysource"
autodoc_default_options = {
    "members": True,
    "undoc-members": False,
    "show-inheritance": True,
}
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
numpydoc_xref_param_type = False
# Annotations are deferred (Python 3.14), so autodoc sees them as written in the source:
# the short names a module imports. Each maps to the object's documented home.
autodoc_type_aliases = {
    "np.ndarray": "numpy.ndarray",
    "EnvelopeGrid": "solprop.grid.EnvelopeGrid",
    "FreeGrid": "solprop.grid.FreeGrid",
    "SpatialMedium": "solprop.spatial.SpatialMedium",
    "Frame": "solprop.linear.Frame",
    "Absorber": "solprop.boundaries.Absorber",
    "FixedSchedule": "solprop.stepper.schedule.FixedSchedule",
    "SimulationSettings": "solprop.driver.simulation.SimulationSettings",
    "Simulation": "solprop.driver.simulation.Simulation",
    "KernelProblem": "solprop.translate.problem.KernelProblem",
    "Backend": "solprop.backends.protocol.Backend",
    "StatsSpec": "solprop.stats.StatsSpec",
}

# --- cross-references
# Each inventory is fetched from the project's site first and, failing that, read from
# the vendored copy under docs/_inventories/, so the build works offline. Refresh the
# copies occasionally with `curl -o docs/_inventories/<name>.inv <url>objects.inv`.
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", (None, "_inventories/python.inv")),
    "numpy": ("https://numpy.org/doc/stable/", (None, "_inventories/numpy.inv")),
    "scipy": ("https://docs.scipy.org/doc/scipy/", (None, "_inventories/scipy.inv")),
    "h5py": ("https://docs.h5py.org/en/stable/", (None, "_inventories/h5py.inv")),
    "numba": (
        "https://numba.readthedocs.io/en/stable/",
        (None, "_inventories/numba.inv"),
    ),
    "solprop": (
        "https://solprop.readthedocs.io/en/stable/",
        (None, "_inventories/solprop.inv"),
    ),
}
intersphinx_timeout = 10
nitpicky = True
# Array annotations are written with jaxtyping on numpy arrays; neither publishes an
# inventory Sphinx can resolve for these names.
nitpick_ignore_regex = [
    ("py:class", r"^jaxtyping\..*"),
    ("py:class", r"^numpy\._typing\..*"),
    ("py:class", r"^ndarray$"),
    ("py:class", r"^'.*'$"),
]

_GENERATED_PAGES = ("api/generated/",)


def _no_edit_link_on_generated_pages(
    _app: Any, pagename: str, _template: str, context: dict[str, Any], _doctree: Any
) -> None:
    if pagename.startswith(_GENERATED_PAGES):
        context["theme_use_edit_page_button"] = False


def setup(app: Any) -> None:
    app.connect("html-page-context", _no_edit_link_on_generated_pages)


html_theme = "pydata_sphinx_theme"
html_title = "pnps"
html_theme_options = {
    "navigation_with_keys": False,
    "show_prev_next": True,
    "header_links_before_dropdown": 5,
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/LupoLab/pnps",
            "icon": "fa-brands fa-github",
        },
    ],
    "use_edit_page_button": True,
}
# The "Edit on GitHub" link of each page.
html_context = {
    "github_user": "LupoLab",
    "github_repo": "pnps",
    "github_version": "main",
    "doc_path": "docs",
}
