# Release Notes -- v0.35.0

> Released: 2026-12-10

### Added

- **`kg_utils.contract`: the call shape, checked on a built KG.**
  `check_query(kg, q)` runs `query` and confirms every node conforms and
  that `min_score` drops the hits below it. `check_pack(kg, q)` runs `pack`
  and confirms some node carries a snippet and that a larger `context`
  widens a line span. `check_methods(cls)` reports a missing `query`,
  `pack` or `analyze`. The checks are behavioral because a `KGModule`
  subclass that forwards `**kwargs` honors both parameters, while one that
  swallows them does not, and a signature cannot tell the two apart.
- **`NodeList` in `kg_utils.contract`.** A list whose `.nodes` is itself,
  so a KG whose `query` or `pack` has returned a plain list meets the
  contract without breaking a caller.
- **`KGModule` takes `embedder=`.** A module given a
  `kg_utils.embedder.Embedder` embeds with it and loads no model of its
  own, so a caller serving many KGs holds one model. It was possible only
  by setting the private `_embedder` after construction. The contract now
  names the parameter, and `check_embedder(make_kg, embedder, q)` opens a
  built KG with a counting wrapper and reports a constructor that rejects
  the embedder or a query that does not use it.

### Changed

- **`snippet.start` and `snippet.end` may be None** for a text with no line
  span, such as a conversation turn held only in the store. kgrag already
  reads a missing line number this way.
- **`check_constructor` rejects a path as the first parameter.** A KG
  whose constructor starts with `db_path` passed before, though it has no
  root.
- **`relevance.score` is each KG's own ranking score.** The contract said
  it is normalized per query. `KGModule` does that; DocKG keeps `score`
  equal to `semantic`, as its callers read it. No check changes: both keys
  must be numbers, and consumers compare `semantic`.

---

_Full changelog: [CHANGELOG.md](CHANGELOG.md)_
