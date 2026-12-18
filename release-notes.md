# Release Notes -- v0.37.0

> Released: 2026-12-18

### Added

- **`kg_utils.mcp.plugin`** generates a module's Claude Code plugin from its
  live server, without opening the KG. `render_plugin()` returns and
  `write_plugin()` writes `.claude-plugin/plugin.json` (name and version from
  the server; description, author, links, license and keywords from the
  installed package's metadata), `.mcp.json`, the `bin/<server>-mcp`
  wrapper and `skills/<skill>/references/tools.md`. The wrapper runs the
  global tool (`~/.local/bin` first, then `PATH`), refuses a `.venv/bin`
  copy and prints the `uv tool install` line when the tool is missing.
  Hand-written skills are left alone, and regenerating gives identical bytes.
- **`<tool> mcp --write-plugin DIR`** on the standard command writes the
  plugin there and exits. The package is found from the module that
  registered the command; `add_mcp_command()` takes `package=` and `skill=`
  where that is not enough.
- **`kg_utils.temporal.check_period(start, end)`** rejects a query window
  that nothing could fall in: a bound that is not an ISO-8601 date, or a
  start after the end (the end widened to its precision, so `2026-10-31`
  to `2026-10` passes). It raises `ValueError`. diary_kg and kgrag each
  carried a copy; they can drop them at their next release.
- **`kg_utils.testing.HashEmbedder`**, a model-free embedder for KG test
  suites: each word is hashed into one of `dim` dimensions (default 384),
  so a test can build and query a real store without downloading a model.
  swift_kg, tscode_kg, genealogy_kg and vault_kg each carry a copy in
  their tests; they can drop it once they require this release.

### Fixed

- **`query` and `pack` give the same results on every run.**
  `GraphStore.expand` walked its seeds as a set, so a node next to two
  matches was credited (`via_seed`) to whichever one Python's string
  hashing put first, and ranked by that match. Results changed from one
  process to the next, and such a node could rank by the weaker match.
  `expand` now takes its seeds in order, best match first, and keeps that
  order at every hop; `query` and `pack` pass them in search order. A set
  is still accepted.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
