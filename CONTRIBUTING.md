# Contributing

## Set up

You need git, Python 3.11 or newer, and [uv](https://docs.astral.sh/uv/).

```console
git clone https://github.com/hverma99/hybopt.git
cd hybopt
uv sync --extra gurobi  # .venv with hybopt (editable) and the test and docs tools, from uv.lock
uvx prek install        # run the lint hooks before every commit
```

Without uv: `pip install -e ".[gurobi]" --group dev` (pip 25.1 or newer for `--group`).

## Check a change

| Command | What it does |
|---|---|
| `uv run pytest -k <name>` | the tests matching a name, quickly, in `.venv` |
| `uv run pytest -m "not slow"` | every test except those that train networks, in under a minute |
| `uvx prek -a` | ruff lint and format, whitespace, YAML and TOML, spelling, pyproject and lock checks; fixes what it can |
| `uvx nox -s tests-3.14` | all tests with coverage. Fails if the total drops below `fail_under` in `pyproject.toml`, or if a line or branch you changed is not covered (diff-cover against `origin/main`) |
| `uvx nox -s docs -- serve` | builds the docs (warnings are errors) and serves them at http://localhost:8000 |
| `uvx nox` | lint, then the tests on every supported Python |

## Pull requests

1. Branch from `main` and open a pull request, also for small changes.
2. Cover every line and branch you change with tests: CI's diff-cover check asks for 100%. A
   `# pragma: no cover` needs a reason on the same line. Warnings fail the tests. Mark tests that
   train networks `@pytest.mark.slow`, and tests that need Gurobi `@pytest.mark.gurobi` (they are
   skipped without it).
3. Add changes that users will notice to the `Unreleased` section of `CHANGELOG.md`.
4. Write docstrings in the NumPy format: `Parameters`, `Returns` and `Attributes` sections with
   `name : type` and the description indented below. The API reference shows them in full, and
   `uvx nox -s docs` fails on a malformed one.
5. After changing dependencies in `pyproject.toml`, run `uv lock` and commit `uv.lock`. On a
   conflict in `uv.lock`, run `uv lock` again instead of merging it by hand.
6. CI must pass: "All checks passed" (lint, the tests on Ubuntu with Python 3.11 to 3.14 and on
   Windows, the build) and the docs. Another member approves the pull request before it is merged.

CI runs Gurobi with the size-limited license that comes with `gurobipy`, so keep test models within
it: 2000 variables and 2000 linear constraints, or 200 variables with quadratic terms.

## Releases

1. Move the `Unreleased` entries of `CHANGELOG.md` under the new version and date, in a pull request.
2. Optional dry run: push a tag `vX.Y.ZrcN` and run `gh workflow run release.yml --ref vX.Y.ZrcN`,
   which publishes to TestPyPI.
3. Publish a GitHub Release with the tag `vX.Y.Z` (semantic versioning). The release workflow builds
   the distributions, checks their version against the tag, uploads them to PyPI after a maintainer
   approves, and attaches them to the release.
