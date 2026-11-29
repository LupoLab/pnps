# Contributing to pnps

Thank you for your interest in pnps. Bug reports, questions about the physics or the
numerics, documentation fixes and new functionality are all welcome.

## Check what already exists

Before opening an issue or a pull request, and before starting work on either, look at
the [issues](https://github.com/LupoLab/pnps/issues) and
[pull requests](https://github.com/LupoLab/pnps/pulls), open and recently closed, for
what already covers it or touches it:

```sh
gh issue list --state all --search "window"
gh pr list --state all --search "window"
```

If one already covers your work, add to it rather than opening another. If one only
touches it, such as an open pull request that changes the same files, link it from what
you open, even if you need nothing from it: GitHub shows the reference on both sides, and
the next reader then knows the two are connected. For a bug report, a quick search of the
issues is enough.

A problem in the propagation itself (the equation, a response, a backend) belongs to
[solprop](https://github.com/LupoLab/solprop/issues); one in retrieving a pulse from a
trace, to [Croak](https://github.com/LupoLab/croak/issues).

## Reporting a problem

Use the [report form](https://github.com/LupoLab/pnps/issues/new?template=report_a_problem.yml),
which asks for the smallest script or run file that shows it, the instrument and the run,
what you expected, what you got, and the versions:

```sh
python -c "import pnps, solprop, sys; print(pnps.__version__, solprop.__version__, sys.platform)"
```

For a physics question — a coefficient, a default, a model's validity range — say what
you compared against (a measurement, a paper, an analytic limit) and at what parameters.

That is all a report needs. A maintainer fills in the rest.

Report a security problem privately instead, as [`SECURITY.md`](SECURITY.md) describes.

## Writing an issue

Planned work lives in [GitHub issues](https://github.com/LupoLab/pnps/issues). So an issue
for planned work, written by a person or an agent, has to let someone pick up the task
from its text alone.

[Check what already exists](#check-what-already-exists) first, and link what you find.
Write one issue per coherent piece of work, not one per finding or per file.

Use these sections, which the [planned work template](.github/ISSUE_TEMPLATE/planned_work.md)
lays out, leaving out any that do not apply:

- **What happens**, or what is missing, so that someone new to this code can follow it.
- **Why it matters:** what a user or a developer gets wrong or pays for today.
- **Reproduction.** For a bug, the smallest script that shows it, which you have run,
  with its output. For a performance issue, the numbers, the machine and the command.
- **Context:** links to what a reader needs, namely the code, the manual, pull requests
  and other issues. Link code as a permalink to a commit (press `y` on a file's page on
  GitHub), and say which commit you checked against.
- **To do:** checkboxes that are actions, not restated symptoms. Name what must not change
  or break. Check that a suggested fix would work before writing it down.
- **Done when:** what someone can check to know it is finished, with a tolerance and a
  machine for a measurement. A criterion should cover every box, and one that no pull
  request can show should say what stands in for it.

Be exact about what you know:

- Say what you ran and what you only read ("read, not run"), and label a suspicion as one.
- Give a measurement its machine, grid and date, and a count its scope.
- Mark a choice that is not the contributor's with **Needs a decision:**, saying who
  decides and what you recommend. A physics judgement, a changed default and a changed
  public signature are the maintainers' ([`AGENTS.md`](AGENTS.md)).
- Issues are public, so leave out local paths, private notes and nicknames for machines.
  Name hardware by its model.

### Labels

Issues are filtered by [label](https://github.com/LupoLab/pnps/labels), so an issue
carries:

- one **type**, or two if it really is both: `bug` (wrong behaviour or a wrong result),
  `performance` (slower or larger than it should be, with no wrong result), `enhancement`
  (a new feature or a request), `documentation`, `refactor` (no change in behaviour) or
  `testing` (tests and CI coverage);
- one **priority**: `priority: high` (wrong results, wrong public statements or a user's
  first contact), `priority: medium` (real work that should not wait long) or
  `priority: low` (worth doing, no hurry);
- an **area** where one fits: `area: instrument` (beams, masks, windows, geometry),
  `area: engine` (the bridge to solprop, the reduction), `area: scans` (scan files, run
  files, the `pnps` command, clusters) or `area: packaging`;
- `good first issue` if it needs no physics judgement.

If you cannot set labels, suggest them in the text and a maintainer will.

## Setting up

pnps uses [uv](https://docs.astral.sh/uv/) and Python 3.14:

```sh
git clone https://github.com/LupoLab/pnps.git
cd pnps
uv sync                 # the package, editable, with the development tools
uv run poe check        # the full gate: lint, format, types, docstrings, spelling, notes, tests, docs
```

The suite runs on solprop's compiled backend, `native`, which comes with solprop. To run
it on solprop's NumPy reference backend as well, `uv run poe test-reference` (or
`uv run poe check-all` for the gate and then that lane). The
[developer's guide](docs/dev/index.md) holds the design decisions, the numerics and the
release process.

## Making a change

1. [Check what already exists](#check-what-already-exists), so that you neither repeat
   nor collide with work in hand. Look especially for open pull requests that change the
   same files.
2. Work on a branch named for its topic: `fix/…`, `feature/…`, `docs/…` or `chore/…`.
   For anything larger than a focused fix — a new instrument part, a changed physics
   default, a changed public signature — open an issue first so the approach can be
   agreed; decisions are recorded in `docs/dev/decisions.md`. Physics or numerics that
   are not specific to this instrument belong in
   [solprop](https://github.com/LupoLab/solprop).
3. Read [`AGENTS.md`](AGENTS.md): it holds the standards (types, docstrings, tests,
   documentation, units and conventions) for people and coding agents alike.
4. Keep the diff to the task. Add tests with the code, document new functionality in the
   manual as well as in docstrings, and add a release-note fragment under `changelog.d/`
   for a notable change, following [the fragment format](changelog.d/README.md). Leave
   `CHANGELOG.md` to the rolling release pull request, which collects the fragments after
   merges.
5. Run `uv run poe check` before opening the pull request, and `uv run poe cov`, which
   requires 100 % coverage. CI takes far longer than the local gate, so it should not be
   the first to find a failure. A change to the documentation alone needs only
   `git diff --check`, codespell on the changed files and `uv run poe docs`.
6. Open a pull request describing what changed, why, and how it was verified. Say plainly
   what you assumed, skipped or could not make pass. Search again first, since work may
   have appeared while you were busy. Link the issue it closes (`Closes #N`) and any
   issue or pull request it overlaps with or depends on, and give it a label or two: its
   type and, where one fits, its area, as for an issue.

## Review checklist

A pull request is ready to merge when:

- It links the issues and pull requests it closes, overlaps with or depends on.
- The applicable checks pass: the documentation checks for a documentation-only change;
  otherwise the gate and CI, with coverage still at 100 %.
- The physics is checked against a primary source or an independent derivation, with its
  validity range, and the validation ladder ([accuracy](docs/accuracy.md)) still holds.
- Every numerical tolerance in a test is justified in a comment, and every new dependency
  has been agreed.
- The manual page, docstrings and release-note fragment are present.

## Merging

`main` takes pull requests through GitHub's merge queue. A pull request does not have to
be up to date with `main`: when it is ready, choose **Merge when ready** (or arm
auto-merge). The queue then tests it merged onto the current `main`, together with the
entries ahead of it, and merges it only if CI passes there, so `main` never gets an
untested combination. Don't update a branch from `main` just to rerun CI; update it only
to resolve a conflict.

## Licence

By contributing you agree that your contribution is licensed under the
GPL-3.0-or-later (code) and CC-BY-4.0 (documentation), as the rest of the project.
