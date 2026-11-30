## Summary

<!-- What changes and why. Link the issue, e.g. "Part of #10". -->

## Checklist

- [ ] `uvx nox -s tests-3.14` passes, including diff-cover (every changed line is covered)
- [ ] `uvx nox -s docs` passes, if docstrings or `docs/` changed
- [ ] `CHANGELOG.md` has an entry under `Unreleased`, if users will notice the change
- [ ] `uv lock` was run and `uv.lock` committed, if dependencies changed
