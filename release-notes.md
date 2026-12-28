# Release Notes -- v0.41.0

> Released: 2026-12-28

### Added

- **`graph_is_built()`, `GraphStore.is_built()` and `KGModule.is_built()`.**
  True only when the graph holds a node, and nothing is created by asking.
  `db_path.exists()` accepts an empty `graph.sqlite`, so a command that checks
  it goes on and fails later with a raw error. Modules should switch to this
  check.
- **`kg_utils.retrieval.diary_plan`**, the diary search planner that
  gutenberg_kg's and corpus_pepys's workers each carried a copy of. The caller
  passes its system prompts, the diaries a question names and, for several
  diaries, the author of each.

### Changed

- **An unchanged snapshot is not saved.** When the version, subject and
  metrics match the latest snapshot, `save_snapshot()` returns `None` and
  writes nothing. It used to write the new key and delete the previous
  snapshot's file. `force=True` still saves. A command that prints the
  returned path must handle `None`.
- **Reading a graph that does not exist raises `GraphStoreNotFoundError`**, a
  `FileNotFoundError` that names the path. It used to create the folder and an
  empty `graph.sqlite`, and answer from that. Writing still creates both.
- **An MCP server refuses an empty graph** as it does a missing one, and falls
  back to the default store when one is set.

### Fixed

- **`SnapshotManager` creates its folder on the first save**, not when it is
  opened to read.
- **A wiped vector store gives its space back.** `SqliteVecBackend.open(wipe=True)`
  dropped the tables but SQLite kept their pages, so a store rebuilt smaller
  stayed at its old size: 581 MB of 1.33 GB in one bundle. If another
  connection blocks the shrink, the wipe still succeeds and logs a warning.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
