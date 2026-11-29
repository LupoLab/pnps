# AGENTS.md

Working instructions for coding agents (and people) in this repository.

**Read first:** the design lives under `docs/dev/`, starting at
[`docs/dev/index.md`](docs/dev/index.md). This file holds the rules, each with a pointer
to the page that explains it; those pages win on any detail.
[`CONTRIBUTING.md`](CONTRIBUTING.md) is the short guide for a first contribution, and
holds the standard for issues and pull requests. The repository follows the standards of
[solprop](https://github.com/LupoLab/solprop), its propagation engine: where this file
is silent, solprop's `AGENTS.md` is the model.

**Rules marked ⚙ are enforced automatically** by the ruff, basedpyright, numpydoc,
codespell, reuse and pytest configuration in `pyproject.toml`. The configuration is the
source of truth; if a ⚙ rule and the configuration disagree, the configuration wins and
this file is out of date — say so.

Everything else is a judgement call. When a judgement call concerns physics or numerics
rather than style, ask rather than guess.

---

## Project facts

| | |
|---|---|
| Package | `pnps` (`src/pnps/`) |
| Purpose | Forward model of PNPS (TG-FROG) trace simulation in bulk media: the instrument (beams, chromatic mask holes, beamlets, collection windows), the formed input, the reduction to measured spectra and the scan files. The propagation is solprop's |
| Python | 3.14 — equal to `requires-python` in `pyproject.toml` |
| Engine | [solprop](https://github.com/LupoLab/solprop): its Cartesian free-space envelope route, on its `native` backend (the default) or its `numpy_ref` reference |
| Materials | [optmat](https://github.com/LupoLab/optmat), through solprop |
| Type checker | `basedpyright`, pinned exactly in the dev group |
| Scan files | the HDF5 layout that [Croak](https://github.com/LupoLab/croak) reads (`pnps.io_h5`) |
| Planned work | [GitHub issues](https://github.com/LupoLab/pnps/issues); [`CONTRIBUTING.md`](CONTRIBUTING.md) says how to write and label one |

---

## Commands

| Task | Command |
|---|---|
| Sync environment | `uv sync` (solprop's compiled backend, solprop-native, comes with solprop) |
| Full gate (see below) | `uv run poe check` |
| Reference lane | `uv run poe test-reference` (the default lane on solprop's `numpy_ref`); `uv run poe check-all` runs the gate and then it |
| Lint with autofix | `uv run ruff check --fix .` |
| Format | `uv run ruff format .` |
| Type-check | `uv run basedpyright` |
| Docstring validation | `uv run poe docstrings` |
| Spelling | `uv run codespell` |
| Copyright and licence of every file | `uv run poe reuse` |
| Default tests (fast + medium) | `uv run poe test` (under xdist, one thread per worker); `uv run pytest` runs them serially |
| Medium tier | `uv run poe test-medium` |
| Slow lane | `uv run poe test-slow` |
| Coverage lane (100 % required) | `uv run poe cov` (numba kernels interpreted first, the rest compiled) |
| Build docs | `uv run poe docs` |

Do not narrow a plain `pytest` run with `-m`: it replaces the default marker expression
in `addopts` and selects the slow tier too. Select by path or `-k` instead.

Run each solprop backend in its own pytest process (`PNPS_TEST_BACKEND` selects it; the
default is `native`). Never set `NUMBA_NUM_THREADS=1` for the tests: this package's own
input former and host reducer are numba kernels. The test session turns solprop's
machine calibration off (`SOLPROP_CALIBRATION=off`, in `tests/conftest.py`).

## Definition of done

**Documentation-only changes** need `git diff --check`, codespell on the changed files
and, when Sphinx content or links change, `uv run poe docs`.

**Other changes.** Run the fast checks and the directly affected test modules during
development, and the full gate before a change is finished. The full gate,
`uv run poe check`, runs in this order:

1. `ruff check --fix .` — lint first: autofix rewrites code.
2. `ruff format .` — format second, so fixes are formatted.
3. `ruff check .` — no `--fix`; catches what autofix could not.
4. `basedpyright` — no new errors.
5. `numpydoc lint` — every public docstring validates.
6. `codespell` — no misspellings.
7. `reuse lint` — every file states its copyright and licence.
8. `poe changelog-check` — the release-note fragments and `CHANGELOG.md` parse.
9. `poe test` — fast and medium tiers, doctests included.
10. `sphinx-build -W -n --keep-going` — docs build clean.

A change to how the engine is driven (`pnps.bridge`, `pnps.simulate`, `pnps.statistics`)
also runs `uv run poe test-reference`. Report what passed, failed or remains deferred. The
coverage lane requires 100 % of statements and branches (`fail_under = 100`); it stays
outside `poe check` only because it takes longer. `# pragma: no cover` needs a reason
on the same line.

**No test, lane or timing runs a production-length propagation** (the 768² × 600 grid,
a full scan): qualify on the tiny test configuration, and time on about ten steps with
the host and its load stated.

Do not declare work finished while any required check fails. If a check genuinely cannot
pass, say so explicitly and explain why — never suppress a check to make the gate green.

New functionality is not done until it is **tested**, **documented in the manual** as
well as in docstrings, and given a release-note fragment under `changelog.d/`
([`changelog.d/README.md`](changelog.d/README.md)). Any physical constant,
coefficient, citation or validity range you transcribe is cited to its primary source;
say in your summary what you verified against that source and what you could not.

---

## Working agreement

- **Generic features go into solprop.** A propagation feature this package needs
  (a response, a grid, an absorber, a statistic) that is not specific to the PNPS
  instrument belongs in solprop, through its SEP process; this package never carries a
  private variant of the engine. A gap found here becomes a solprop issue.
- **Agree the plan for large changes.** A new model, a changed physics default, or a
  public interface redesign starts from an agreed plan, recorded in
  `docs/dev/decisions.md` once taken.
- **Ask before adding a dependency.** Standard library, then NumPy/SciPy, then what
  solprop already depends on, then ask. A floor is the oldest release that works.
- **Re-derive, do not transcribe.** When taking a model from another code or a paper,
  re-derive it, test it against an analytic or independent reference and document it.
- **Stay in scope.** No refactoring, renaming or reformatting unrelated to the task;
  unrelated cleanup goes in its own commit or pull request.
- **Open an issue for what you find and do not fix** — a bug, a wrong statement, a
  missing test, a slow path — straight away, searching first
  ([`CONTRIBUTING.md`](CONTRIBUTING.md)). A fix says `Closes #N` in a pull request
  based on `main`, or comments on the issue.
- **Never hand-edit generated files**: `uv.lock`, `docs/_build/`, `docs/api/generated/`.
- **No `utils` modules.** Organise by domain concept.
- **Report failure honestly.** A check that fails, a test you could not make pass, an
  assumption you had to invent: say it plainly.
- **The public tree stands alone.** No local paths, host names, private notes or links to
  them, and no development-register identifiers, in code, tests, docs or the changelog.
  The hardware a measurement ran on is part of its record.

## Physics decisions that are not style

- **The silica model.** optmat's fused-silica index and its silica nonlinear bundle
  (n2 at the carrier, f_R, h_R) are the one silica model; material loss and Raman are
  options on it (`absorption`, `raman`). Every file records the model
  (`index_model`, `kerr_model`, `n2`, `n2_extrapolated`).
- **Energy is the medium's axial flux** (solprop's measure), at the launch and in every
  observable.
- **Error control is fixed step, certified by Richardson extrapolation on the
  observables**, with all dissipation inside the exact linear operator. No adaptive
  whole-field norm and no in-loop windows.

## Environment and dependencies

- Python and dependencies are managed with **uv**. Prefix commands with `uv run`. Never
  `pip install` into the environment by hand and never edit `uv.lock`; add dependencies
  with `uv add` / `uv add --dev` (after asking). A change that alters resolution commits
  the updated lockfile.
- Dependencies come from PyPI, solprop included (`docs/dev/releasing.md`, "Depend on a
  released solprop"). To work against an unreleased solprop, install its checkout over
  the locked one and run with `--no-sync`; never commit a path source.
- The package version is derived from git tags. Do not set a version string, and do not
  tag.

## Code style

Formatting and linting belong to `ruff format` and `ruff check` ⚙. What is left to
judgement:

- Fix the cause rather than silencing the warning. A suppression is rule-specific and
  carries a reason: `# noqa: E501 - URL must stay on one line`.
- Names state what a thing is or does. Domain abbreviations (`fwhm`, `he11`, `rdw`,
  `fwm`) are fine; `tmp2` is not. Greek letters are spelled out (`omega`, `chi3`,
  `tau`); wavelengths are `wavelength` or `lam0`, never `lambda`.
- f-strings, `pathlib.Path`, and an explicit `encoding="utf-8"` on every text read and
  write.
- Every code file starts with the SPDX header that `uv run reuse annotate --copyright
  "John C. Travers and contributors" --year 2026 --license GPL-3.0-or-later <file>`
  writes ⚙. Documentation, figures and data are covered by `REUSE.toml`.
- Declare the public surface of every public module with `__all__`.

## Types and arrays

- Annotate every public signature and class attribute ⚙; not obvious locals.
- Prefer `Sequence`/`Mapping` for read-only parameters, `X | None`, built-in generics;
  avoid `Any`, and confine and comment it when unavoidable. Structured data is a frozen
  `@dataclass`.
- **Arrays are annotated with jaxtyping on `np.ndarray`**, with fixed axis names:
  `n_delays n_z n_windows n_y n_x n_omega n_t`. The propagated state is
  `E[n_y, n_x, n_omega]`, omega contiguous; a scan's spectra are
  `[n_z, n_windows, n_omega]`. No `numpy.typing.NDArray`.
- Shapes and dtypes are checked at runtime under beartype in the test session
  (`tests/conftest.py`).
- numba and h5py ship no stubs: use a narrowly scoped ignore with a comment.

## Kernels

- The numba kernels (`pnps.kernels`, `pnps.form_input`, `pnps.reduce_numba`) hold no
  physics knowledge beyond their per-element bodies, allocate nothing, log nothing and
  raise nothing.
- Every kernel is exercised in the coverage lane with `NUMBA_DISABLE_JIT=1`.
- Results agree across backends to their error bound, not bit for bit; tests compare
  by bounds derived from the operation counts.

## Errors, warnings and logging

- One exception hierarchy rooted at `PnpsError` (`src/pnps/exceptions.py`): raise a
  specific subclass, never bare `Exception`.
- Never let NaN or Inf propagate silently: validate at the boundary, assert finiteness
  in tests.
- Warnings are errors in the test suite ⚙; assert an expected one with `pytest.warns`.
- `logging.getLogger(__name__)` per module; the package installs a `NullHandler`.
  Nothing logs inside kernels.

## Docstrings and comments

- **Public API** — a dotted name with no single-underscore component — has a
  **NumPy-style** docstring validated by `numpydoc lint` ⚙: an imperative one-line summary, then `Parameters`, `Returns`,
  `Raises`, `Examples`, `References` as applicable. State **units, valid ranges and
  array shapes**. `Examples` run as doctests ⚙, so they are deterministic. A frozen
  dataclass documents its fields under `Attributes`.
- **Private code** — any name with a single-underscore component, which numpydoc skips
  ⚙ — needs one summary line, then only what the signature and annotations don't say: a
  unit, a valid range, a condition, a convention, or why it exists.
- Comments explain **why**: the physics and mathematics (or the `docs/` page with the
  derivation), the numerics, non-obvious sign, unit and normalisation choices, and
  references. Mark follow-ups `# TODO(context): ...`.

## Tests

- **pytest**, in `tests/`, mirroring the package; `test_<unit>_<behaviour>`. Every
  public function has normal, edge and error-path tests; every bug fix brings a
  regression test.
- Deterministic and isolated ⚙ (random order is enforced): fixtures, `parametrize`, no
  network, no writes outside `tmp_path`; randomness through
  `np.random.default_rng(seed)` ⚙.
- Numerical assertions use `assert_allclose` or `pytest.approx` with explicit
  tolerances, each with a comment saying what sets it.
- Test invariants and behaviour: energy, the dark corner, convergence orders, parity
  (backend against backend, solprop reduction against host), the first-Born oracle, and
  `hypothesis` where an invariant holds over a range.
- The validation ladder (`tests/test_ladder.py`) is the package's evidence; a change
  that moves one of its measured numbers says so in the commit message.
- Golden arrays use `pytest-regressions` (`num_regression`), never a pasted literal.
- Tiers: fast tests unmarked, short real runs `@pytest.mark.medium`, full-size
  validation `@pytest.mark.slow`, `@pytest.mark.gpu`, `@pytest.mark.benchmark` ⚙.

## Documentation

- Sphinx (myst-parser, numpydoc, autosummary), building clean with
  `-W -n --keep-going`; the API reference is generated from docstrings.
- **All functionality is described in the user manual under `docs/`** — background, how
  it works and an example — not only in docstrings. Design pages under `docs/dev/`
  describe the code as it is and change with it, in the same branch.
- The example scripts under `examples/` appear in the manual's examples page, which
  includes them without running them (each is a real run, too costly for a docs build);
  a new example gets a section there.
- Keep `README.md` current. Notable changes get a unique
  `changelog.d/<slug>.<category>.md` fragment; only the rolling release pull request
  edits `CHANGELOG.md` ([`docs/dev/releasing.md`](docs/dev/releasing.md)).

## Git

- **Develop in a git worktree on a topic branch, never in the main checkout.** Create
  both yourself, named for the topic (`fix/…`, `feature/…`, `docs/…`, `chore/…`), for
  example `git worktree add -b fix/window-edge ../pnps-window-edge main`, and `uv sync`
  there.
- Small, logical commits with brief, descriptive messages; stage with `git add <paths>`.
  Manage dependencies with `uv add` (after asking), never `pip install`, and commit the
  lockfile a change alters. The version comes from git tags: set no version string.
- Changes reach `main` as pull requests with green CI, through the merge queue
  ([`CONTRIBUTING.md`](CONTRIBUTING.md#merging)), or by a local merge the maintainers
  ask for. Don't update a branch from `main` only to rerun CI. **Few pull requests, few pushes:** CI runs its whole matrix on
  every push, so keep one piece of work in one pull request and push in batches. Before
  opening an issue or a pull request, follow [`CONTRIBUTING.md`](CONTRIBUTING.md).
- **Coding agents:** merge, push, tag or release only when asked; never run a
  destructive or history-rewriting command (`git reset --hard`, `git checkout .`,
  `git restore` over uncommitted changes, `git clean`, `git commit --amend`,
  `git rebase`, `git push --force`) — it can destroy work that is not yours.
