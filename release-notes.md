# Release Notes -- v0.42.0

> Released: 2027-01-01

### Added

- **`kg_utils.retrieval.matches_first()`**, the sort key that lists direct
  matches before the neighbors graph expansion brings in. `KGModule`'s default
  order already worked this way and now uses it; its results are unchanged. It
  is shared so that modules with their own `query` can use the same order.

### Changed

- **`rerank_mode="hybrid"` lists every direct match before any neighbor.** A
  neighbor inherits its match's vector score, so it could come before the next
  match and push it out of the results. In test searches built from two code
  graphs, more right answers reach the top 10 (442 to 479 of 600 in Swift, 286
  to 290 of 324 in TypeScript) and slightly fewer come first (318 to 307, 273 to
  271). `relevance.score` is unchanged, so scores no longer fall steadily down
  the list. swift_kg's and tscode_kg's servers use this mode by default.

### Fixed

- **`KGModule.close()` closes the vector store too.** It closed only the graph
  database, so a program that opened many stores could run out of open files and
  stop with `unable to open database file`.
- **`GraphStore.edges_within()` is faster on a large graph.** SQLite read every
  edge to find the ones between a few nodes. It now starts from those nodes, and
  returns the edges sorted by source, relation and target.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
