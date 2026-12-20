---
name: release
description: Cut a kgmodule-utils release — verify every doc and version surface is in sync, promote the changelog, write release notes, tag, and push. Use when releasing kg_utils / kgmodule-utils, publishing to PyPI, or cutting a version.
---

# Release Workflow (kg_utils / kgmodule-utils)

Releases here are **tag-triggered**. Pushing a `v*` tag runs
`.github/workflows/release.yml`, which builds, creates the GitHub Release from
`release-notes.md`, and publishes to PyPI via OIDC trusted publishing. There
are no credentials to supply — **and no undo.** PyPI accepts a version number
once; a mistake can only be yanked, not replaced.

So the work is almost entirely *verification before the tag*. Do not treat any
step below as a formality.

---

## Step 0 — Preconditions

```bash
git checkout main && git pull origin main
git status --porcelain          # must be empty
```

Confirm `## [Unreleased]` in `CHANGELOG.md` has content. If it is empty there
is nothing to release — stop.

## Step 1 — Decide the version

Read `version` in `pyproject.toml`. If a bump already landed (a
`chore(release): X.Y.Z` commit), adopt it and skip Step 3. Otherwise ask the
user for patch / minor / major unless they said. The tag is `v<version>`.

## Step 2 — Promote the changelog

Replace `## [Unreleased]` with `## [<version>] - <YYYY-MM-DD>` and insert a
fresh empty `## [Unreleased]` above it.

**One ASCII hyphen** between version and date — `fleet_audit.py` parses this
heading strictly, and the strictness is the point. See `FLEET_STANDARDS.md`.

## Step 3 — Bump the version (skip if already done)

Both of:

- `pyproject.toml` → `version = "..."`
- `src/kg_utils/__init__.py` → `__version__ = "..."`

Then `poetry lock`.

## Step 4 — THE SYNC AUDIT (this is the step that catches things)

Every release so far has found at least one of these stale. Check all of them
explicitly; do not assume a previous release left them correct.

**Six version surfaces must agree — three of them live in README.md.**
`fleet_audit.py` cross-checks only pyproject / CITATION / the badge, so the
citation blocks can drift indefinitely without any tool complaining.

The single command that finds them all:

```bash
grep -n '^version' pyproject.toml
grep -n '__version__' src/kg_utils/__init__.py
grep -n '^version:\|^date-released:' CITATION.cff
grep -n '[0-9]\+\.[0-9]\+\.[0-9]\+' README.md        # read every hit
```

- [ ] `pyproject.toml`
- [ ] `src/kg_utils/__init__.py`
- [ ] `CITATION.cff` `version:` — **and `date-released:`**, a second stale field
      hiding behind the first
- [ ] `README.md` version badge
- [ ] `README.md` **APA citation** — `(Version X.Y.Z) [Software]`
- [ ] `README.md` **BibTeX** — `version   = {X.Y.Z},`
- [ ] `README.md` **Latest News** — needs a new entry for this release

The v0.12.1 release commit already recorded the APA and BibTeX pair as stale,
and they were stale again at 0.18.0. Assume they are wrong until you have read
them.

**Prose must describe what actually shipped.** A new public module is not
released until it is documented:

- [ ] `README.md` feature paragraph names any new module
- [ ] `docs/features.md` has a module bullet for it

Grep for the module name before believing it is documented — `grep -n temporal
README.md` returned two hits for the 0.18.0 release and **both were false
positives**, matching "temporal snapshots" and "temporal metric tracking" on the
unrelated `snapshots` module. Read every hit; do not count them.

## Step 5 — Write `release-notes.md`

**This file has been stale at three consecutive releases** — 0.12.1, 0.13.1 and
0.18.0 all had to fix it in the release commit. It is the single most reliable
failure in this repo's release process. Regenerate it, never edit it.

The workflow feeds this file to `gh release create --notes-file`. If it is
stale, the GitHub Release describes **the previous release** — which is what
would have happened for 0.18.0, publishing the temporal contract under 0.17.0's
ingestion notes.

Generate it from the changelog rather than by hand, so the two cannot drift:

```python
import pathlib, re
VERSION, DATE = "0.18.0", "2026-08-22"
cl = pathlib.Path("CHANGELOG.md").read_text()
body = re.search(rf"^## \[{re.escape(VERSION)}\] - {DATE}\n(.*?)(?=^## \[)",
                 cl, re.S | re.M).group(1).strip("\n")
pathlib.Path("release-notes.md").write_text(
    f"# Release Notes — v{VERSION}\n\n> Released: {DATE}\n\n{body}\n\n"
    "---\n\n_Full changelog: [CHANGELOG.md](CHANGELOG.md)_\n"
)
```

Then confirm the first line says the version you are releasing.

## Step 6 — Verify the build is green

```bash
env -u VIRTUAL_ENV -u POETRY_ACTIVE poetry run pytest -q
poetry run ruff format --check . && poetry run ruff check . && poetry run ty check src/
poetry check --lock
```

The `env -u` prefix is not optional: an inherited `VIRTUAL_ENV` silently
retargets `poetry run` at another repo's interpreter, and the tests then pass
against the wrong dependency set.

## Step 6b — Test the wheel against every consumer (REQUIRED before tagging)

Fleet repos floor this package with no upper bound, so the next fresh
install of any of them picks this release up. The only check that a 0.x minor
breaks nothing is running every consumer against it first. Rule of record:
`kgrag_priv/docs/FLEET_STANDARDS.md`, "SDK releases are tested against every
consumer before tagging".

1. `poetry build`; confirm the wheel's METADATA lists each new dependency
   under its intended extra only.
2. Consumers: `FLEET_REPOS` from `kgrag_priv/scripts/fleet_audit.py`,
   filtered to repos whose `poetry.lock` holds `kgmodule-utils`
   (`rg -c 'name = "kgmodule-utils"' poetry.lock`). Never glob `~/repos/*`,
   and do not match the name in `pyproject.toml`: `_waverider` only mentions
   it in a comment and was tested twice for nothing (0.38.0, 0.39.0).
   `personal_agent` is on the list but its suite is never run: it needs
   LM Studio and switches the live `~/.persagent` user. Say so in the report.
3. Delegate to at most two testers (Sonnet is fine), each running its half
   one repo at a time. Per repo, with `env -u VIRTUAL_ENV -u POETRY_ACTIVE`:
   `poetry install --with dev --all-extras --sync`; full suite with `-rs`
   (baseline); `poetry run pip install --force-reinstall --no-deps <wheel>`
   plus any new extra dependency the repo declares; full suite again;
   restore with the same sync. Re-download `en_core_web_sm` in `diary_kg`,
   `gutenberg_kg` and `corpus_pepys` after each sync. `corpus_pepys` is
   `package-mode = false`: its tests run from the checkout.
4. Require: zero regressions, no new skips, every venv restored, no tracked
   file changed. A regression blocks the tag.
5. Packaging gaps are invisible to suites. For each consumer extra that
   reaches a changed SDK extra, install it in a fresh venv with the wheel and
   exercise it once (0.27.0: `kg-rag[ingest]` named anydoc directly and lost
   PDF support while all 16 suites passed).

## Step 7 — Commit and tag

```bash
git add CHANGELOG.md release-notes.md README.md CITATION.cff docs/features.md \
        pyproject.toml poetry.lock src/kg_utils/__init__.py
git commit -m "chore(release): v<version> release notes"
git tag -a v<version> -m "v<version>"
```

## Step 8 — Push (ASK FIRST — always)

Never push autonomously. Show the tag and the sync-audit result, and get
explicit approval. The tag push is the irreversible step.

```bash
git push origin main
git push origin v<version>
```

Then watch the run: build → GitHub Release → PyPI publish.

---

## Downstream

A consumer raises its floor only when it starts using something this release
introduced; every other consumer just relocks onto it. After publishing, list
the consumers whose locks now trail (`kgrag_priv/scripts/versions_snapshot.py`)
and any that must raise a floor, and note that the PyPI index can lag the
upload by minutes (`--refresh`, or retry the lock).

## Known environment quirk

`git push --delete` of a remote branch fails in the Claude Code remote
container (`send-pack: unexpected disconnect`, then a misleading "Everything
up-to-date"), and the GitHub MCP server has no delete-branch tool. Branch
deletion is a manual step for the user.
