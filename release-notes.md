# Release Notes — v0.34.0

> Released: 2026-12-09

### Added

- **`kg_utils.contract`: the contract kgrag's generic adapter relies on.**
  A KG's constructor takes its root first and positionally (under any name:
  DocKG calls it `corpus_root`), then `db_path` and `vectors_path` as named
  parameters with defaults. Each `query()` or `pack()` node carries
  `id`, `kind`, `name` and `relevance` with both `semantic` (the raw cosine)
  and `score` (normalized per query), and may carry `module_path`,
  `docstring`, `metadata` and a `snippet` (`path`, `text`, `start`, `end`).
  `ResultNode`, `Relevance` and `Snippet` write the shape down as
  `TypedDict`s; `check_node()` and `check_constructor()` list every
  departure, so a KG that is not a `KGModule` can test itself against it.
  `KGModule` conforms, and a test holds it to that.

### Changed

- **`sentence-transformers` is capped below 6 in `[semantic]`.** Every KG
  package inherits it from here, and none caps it, so a fresh install
  resolved 6.x, which the fleet has not adopted. The lock stays at 5.7.0.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
