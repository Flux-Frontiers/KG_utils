<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Flux-Frontiers/KG_utils/main/assets/kgutils_banner.png">
    <img src="https://raw.githubusercontent.com/Flux-Frontiers/KG_utils/main/assets/kgutils_banner_paper.png" alt="kgmodule-utils" width="720"/>
  </picture>
</p>

[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)](https://www.python.org/)
[![License: Elastic-2.0](https://img.shields.io/badge/License-Elastic%202.0-blue.svg)](https://www.elastic.co/licensing/elastic-license)
[![Version](https://img.shields.io/badge/version-0.42.0-blue.svg)](https://github.com/Flux-Frontiers/KG_utils/releases)
[![CI](https://github.com/Flux-Frontiers/KG_utils/actions/workflows/ci.yml/badge.svg)](https://github.com/Flux-Frontiers/KG_utils/actions/workflows/ci.yml)
[![Poetry](https://img.shields.io/endpoint?url=https://python-poetry.org/badge/v0.json)](https://python-poetry.org/)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21284866-blue.svg)](https://doi.org/10.5281/zenodo.21284866)

# kgmodule-utils

**kgmodule-utils** — Shared graph store, semantic index, pipeline base, and snapshot infrastructure for the KGModule SDK.

*Author: Eric G. Suchanek, PhD*

*Flux-Frontiers, Liberty TWP, OH*

---

## Overview

kgmodule-utils is the **shared SDK layer** for the Flux-Frontiers knowledge-graph ecosystem. It provides everything a domain KG module needs — from type abstractions and SQLite graph storage through vector indexing on sqlite-vec and a full build/query/pack pipeline — so domain authors implement only what is specific to their source domain.

Fleet modules use it in two ways. [PyCodeKG](https://github.com/Flux-Frontiers/pycode_kg), [TypeScriptKG](https://github.com/Flux-Frontiers/tscode_kg), and [FTreeKG](https://github.com/Flux-Frontiers/ftree_kg) subclass `KGModule` from here and implement exactly three methods: `make_extractor()`, `kind()`, and `analyze()`. The rest — [DocKG](https://github.com/Flux-Frontiers/doc_kg), MemoryKG, MetaboKG, and others — keep their own pipelines and pull in the shared pieces they need: embedders, vector backends, snapshots, synthesis.

---

## Latest News

- **0.42.0 (2027-01-01)** -- Search lists every direct match before the neighbors it
  brings, now in the `hybrid` order too. The shared sort key is
  `kg_utils.retrieval.matches_first()`. `KGModule.close()` also closes the
  vector store, and `GraphStore.edges_within()` no longer reads every edge of a
  large graph.
- **0.41.0 (2026-12-28)** -- An unchanged snapshot is not saved: `save_snapshot()`
  returns `None` and the last snapshot stays, so a command that prints the
  returned path must handle `None`. `is_built()` tells an empty graph from a
  built one, and reading a missing graph raises an error instead of creating
  an empty store. New `kg_utils.retrieval.diary_plan`, the diary search
  planner. A wiped vector store gives its disk space back.
- **0.40.0 (2026-12-26)** -- `--write-plugin` generates both Claude Code and
  Codex configurations from one launcher template and package metadata.
  Codex forwards the default-store, embedding-device and model-cache
  variables, and declared domain variables.
- **0.39.1 (2026-12-22)** -- `synthesize_rag` tells the model each passage's
  date. A hit with a `timestamp`, such as a diary entry, has its date in the
  passage label, so answers about dated passages can give the right day.
- **0.39.0 (2026-12-20)** -- A default store for a KG that does not live in the
  project. With `$<SERVER>_REPO` set (`$VAULTKG_REPO` for `vaultkg`), a
  server whose project has nothing to serve answers from that root, so a
  vault or a dataset is reachable from every project. The project's own
  graph always wins.
- **0.38.0 (2026-12-20)** -- An MCP server starts in a project with no graph. The
  KG opens on the session's first tool call; until the graph is built each
  call returns a tool error naming the missing file, and the first call
  after the build answers with no restart. A Claude Code plugin's tools now
  appear in every project, built or not.
- **0.37.0 (2026-12-18)** -- `query` and `pack` give the same results on every run:
  a node next to two matches is now credited to the better one, not to
  whichever Python's hashing put first. `kg_utils.mcp.plugin` and
  `<tool> mcp --write-plugin DIR` generate a module's Claude Code plugin.
  `kg_utils.temporal.check_period()` rejects a bad query window, and
  `kg_utils.testing.HashEmbedder` is a model-free embedder for test suites.
- **0.36.0 (2026-12-12)** -- Five new species, sixteen in all, for the Knowledge
  Press web forest: `SPECIES["ginkgo"]`, `SPECIES["larch"]`, `SPECIES["fig"]`,
  `SPECIES["beech"]` and `SPECIES["copperbeech"]`. The London plane is 1%
  narrower. The fir, Douglas fir, stone pine and blackthorn stay.
- **0.35.0 (2026-12-10)** -- `KGModule` takes `embedder=`, so a caller that serves
  many KGs holds one model. `kg_utils.contract` now checks the call shape
  on a built KG: `check_query()`, `check_pack()`, `check_methods()` and
  `check_embedder()`. `NodeList` lets a KG that returns a plain list meet
  the contract. `snippet.start` and `snippet.end` may be None.
- **0.34.0 (2026-12-09)** -- `kg_utils.contract` writes down what kgrag's generic
  adapter relies on: the constructor (root first, then `db_path` and
  `vectors_path` by name) and the result-node shape (`id`, `kind`, `name`,
  `relevance.semantic` and `score`, optional `metadata` and `snippet`), with
  `check_node()` and `check_constructor()` to test a KG against it.
  `[semantic]` now caps `sentence-transformers` below 6.
- **0.33.0 (2026-11-30)** -- Two new species, eleven in all: `SPECIES["maple"]`, the
  sugar maple, and `SPECIES["douglas"]`, the Douglas fir, for the Knowledge
  Press web forest's American-literature and natural-history groves. The fir
  now matches the web forest (`clear_bole` 0.16, `lift` 0.2), so its lowest
  tier stays off the ground. `scripts/species_table.py` writes `SPECIES` as
  JSON for the web forest's parity test.
- **0.32.0 (2026-11-24)** -- `pack()` never cuts a snippet from a source file
  that changed since the build. The build records a hash per source file;
  `pack()` omits a changed file's snippets with a warning, and
  `KGModule.stale_sources()` lists changed and missing files. Breaking: the
  image half of `kg_utils.synthesis` and the `[synthesis-mflux]` extra are
  removed; image generation is in imagewright.
- **0.31.0 (2026-11-22)** -- A second image rewrite prompt, for non-prose
  text. `rewrite_for_image(system=IMAGE_REWRITE_TECHNICAL_SYSTEM)` turns source
  code, records, agent memory or graph data into a technical illustration
  prompt; the default is still the historical-prose prompt. The LAN worker's
  `rewrite` op carries the choice as an optional `system` field.
- **0.30.2 (2026-11-17)** -- A synthesis key now goes only to its own backend.
  The `omlx` backend no longer sends `OPENAI_API_KEY` to the local oMLX server
  when `VLLM_API_KEY` is unset, and cloud backends no longer get oMLX's key.
- **0.30.1 (2026-11-17)** -- The image rewrite prompt asks for an accurate
  scene: the end of the moment, a person turned into something shown only as
  what they became, the narrator in the scene, everyone clothed, and no
  lettering. A rewrite model of Qwen3.6-35B-A3B or Qwen3.8-27B follows the
  rules; a 4B model mostly ignores them.
- **0.30.0 (2026-11-05)** -- An Anthropic text backend: `SYNTH_BACKEND=anthropic`
  (or `backend="anthropic"`) answers through Claude via the `anthropic` SDK,
  now part of the `synthesis` extras. And OpenAI's gpt-5 and later answer
  again: the OpenAI backend sends `max_completion_tokens`, drops a
  temperature the model refuses, logs failures, and lists only chat models.
- **0.29.2 (2026-11-02)** -- A security release. The `synthesis` extras
  floor Pillow at 13.0.0 and `viz3d-qt` floors quiltwright at 0.17.0, so a
  fresh install can no longer resolve Pillow 12.3.0 and its 41 advisories.
  No code changed.
- **0.29.1 (2026-10-27)** -- `resolve_symbols()` no longer links a stub to
  every definition sharing its bare name: an ambiguous name stays
  unresolved, and stubs flagged `scope_local` (per-scope variable nodes) are
  skipped. On ansible this took `RESOLVES_TO` from 7.9M edges to 6,897 and a
  build that never finished to 198 s. Exact matching now also covers `lib/`
  layouts and package `__init__` modules.
- **0.29.0 (2026-10-25)** -- New `kg_utils.mcp`: one MCP server base for every
  KG module (`mcp` extra), with the fleet's canonical tools (`stats`, `query`,
  `pack`, `get_node`, `neighbors`) and the standard `<tool> mcp` command; new
  `kg_utils.stats`: one shape for a KG's statistics, which `KGModule.stats()`
  now returns; `KGModule.neighbors()`. **Breaking:** LanceDB support is gone
  (sqlite-vec is the only backend), and `KGModule.stats()` no longer returns
  the flat `total_nodes` / `node_counts` keys (`flat_stats()` gives them back).
- **0.28.0 (2026-10-23)** -- New `kg_utils.devicepack`: the on-device
  search-pack format the Knowledge Press apps read (passage pack, vector
  sidecar, manifest, golden rankings), lifted out of gutenberg_kg's
  `export-swift` so any KG can write it. genealogy_kg's `export-swift` is its
  first user. `SqliteVecBackend.iter_vectors()` reads a store's vectors back.
- **0.27.1 (2026-10-19)** -- `[pdf]` and `[ingest]` work again on a fresh
  install. pymupdf4llm 2.0 is an empty placeholder (its code now ships inside
  pymupdf 2.0), so 0.27.0's `pymupdf4llm>=1.28.2` resolved to no PDF support.
  Both extras now declare `pymupdf>=2.0`. No API change.
- **0.27.0 (2026-10-14)** -- One converter per format, and incremental
  vectors. `PdfConverter` is the fleet's single PDF converter (the same
  `pymupdf4llm` call `doc_kg` makes), `PandocConverter` reads `.tex` and
  `.html`, and `write_derived()` writes a converted document with provenance
  frontmatter. `KGModule.sync()` rewrites the graph but re-embeds only the
  nodes whose text changed. New `[pdf]` extra.
- **0.26.0 (2026-09-26)** -- Leaves hang as the Knowledge Press web forest hangs
  them. New `hang_leaves()` puts each leaf's stalk on its nearest twig, its
  blade out and lifted, its face to the sky, and returns the frame so any
  renderer can stamp a flat species leaf in it. `leaf_frames()` is
  unchanged.
- **0.25.1 (2026-09-26)** -- Two species presets fixed. The blackthorn's
  limbs coiled into helices and the fir grew a branch back down to its lowest
  whorl, both because too short an influence radius let growth random-walk.
  A new test bounds how far any species' limbs may wander, and checks the
  0.25.0 values fail it.
- **0.25.0 (2026-09-26)** -- Organic trees grow as species. New
  `kg_utils.viz3d.species`: a `Habit` sets the crown's envelope (dome, cone,
  umbrella, spindle, ...) and how the wood grows toward it -- tropism, reach,
  taper, a central leader, gravity droop -- and `SPECIES` holds eleven tuned
  presets, oak to Douglas fir; `grow_tree(..., habit=)` grows as one. The data
  still sets the height, the sections and one crown point per chunk.
  `bark_sweep()`/`bark_mesh()` sweep continuous bark with texture
  coordinates, so trees can carry bark images. `bounded_int()` and
  `require_query()` now reject loosely typed input (`"8"`, `True`, `3.7`, a
  non-string query) -- a behaviour change -- and `frame_tree(fov=...)` fits a
  rounded crown tightly. Run against all 15 consumers before tagging.
- **0.24.0 (2026-09-22)** -- Wiping the graph now drops the vector index
  it invalidates. `KGModule.build_graph(wipe=True)` used to leave the
  previous build's vectors in place, so a graph-only rebuild followed by
  `query()` could return notes the new graph no longer held; it now calls the
  new `KGModule.drop_index()`, and a query without an index says so. The 2-D
  renderer gains `build_graph_html(..., edge_labels=False)`, which keeps
  relations on hover instead of printing them across a dense graph, and
  `leaf_glyphs()` takes one size per leaf, so leaf size can carry data as
  `tint` carries colour. Both came out of building vault_kg.
- **0.23.0 (2026-09-20)** -- `KGModule.query()` and `pack()` now check their
  arguments before touching the index: an empty query, `k` outside 1-100,
  `hop` outside 0-5 or `max_nodes` outside 1-500 raises `ValueError` naming
  the parameter. The bounds are class attributes (`max_k`, `max_hop`,
  `max_max_nodes`, `max_query_len`), so a module that needs different ones
  sets those rather than overriding `query()`. They were lifted from
  `genealogy_kg`, where three repos had copied the same check by hand.
  `KGModule.__enter__` and `GraphStore.__enter__` also return `Self`, so
  `with MyKG(...) as kg:` narrows `kg` to `MyKG` under `ty`.
- **0.22.0 (2026-09-17)** -- `cast_scene_to_looking_glass()` caps the camera
  sweep at 35 degrees instead of sweeping the preset's full cone. It rendered
  with no `view_cone`, so a cast swept whatever the preset carries -- 50
  degrees for `16-landscape`, the cone the panel can display rather than the
  cone that reliably fuses -- while the same repo's CLI, rendering the same
  scene through quiltwright, swept 35. The difference was visible only on the
  glass. The cap is not redeclared here: the cast path calls quiltwright's
  `resolve_view_cone()`, which caps rather than overrides, so a spec already
  under 35 keeps its own cone. A new `view_cone` argument is honored as given,
  including past the cap, and a narrowed cone is named in the progress
  message. The `viz3d-qt` extra now needs `quiltwright>=0.14.1`.

- **0.21.0 (2026-09-10)** — Two fixes to state that reaches disk.
  `SnapshotManager.save_snapshot()`'s dedup branch refreshed only four fields
  of the manifest entry it reused, so re-saving a snapshot with a corrected
  `subject` — or any changed `metrics_ignore` key — updated the file and left
  the manifest carrying the old value, with a zero exit. `snapshot list` reads
  the manifest and `snapshot show` reads the file, so the two could disagree
  indefinitely. Both branches now build the entry from one place.
  `SqliteVecBackend` raises the new `VectorStoreNotFoundError` when a store is
  read before anything built it, instead of a bare
  `sqlite3.OperationalError("unable to open database file")` that named
  neither the file nor what creates it — and no longer leaves an empty
  database behind when the path was simply wrong.

- **0.20.0 (2026-09-08)** — Six extension points on `SnapshotManager`, each
  replacing an override that two or more KG modules were carrying:
  `package_name`, `dict_metric_deltas`, `metrics_ignore`, and
  `capture_aliases` as class attributes, a `_domain_metrics(stats)` capture
  hook, and `timestamp` plus `issues_delta` in the `diff_snapshots()` result.
  Every default reproduces 0.19.1 behaviour; nothing on disk changes.

- **0.19.1 (2026-09-06)** — `SnapshotManager.load_snapshot()` backfills a
  missing delta through `_compute_delta_from_metrics`, the extension point
  every KG module overrides, instead of building a two-key nodes/edges dict
  inline. A subclass's domain fields — `coverage_delta`,
  `kinetic_params_delta`, `files_delta` — were absent from a backfilled delta
  and present from `list_snapshots()` and `diff_snapshots()`, so the same
  snapshot reported different deltas depending on which method you asked.
  Nothing on disk changes and no migration is needed.

- **0.19.0 (2026-09-05)** — `Snapshot.key` is now a caller-supplied value
  instead of a git tree hash read before `git add` staged the snapshot,
  which resolved for only 63 of 605 fleet snapshot keys. `SnapshotManager.
  capture()` takes `key=`: pass a release tag for a repo snapshot, or omit
  it for a corpus (no tag) to get a UTC timestamp. `tree_hash` stays on the
  record as provenance. New `subject`, `tool`, and `tool_version` fields on
  `Snapshot` separate what was measured from the version of the measuring
  tool. The manifest loader accepts all three key shapes (`commit`,
  `tree_hash`, `key`), so existing snapshots stay addressable.
- **0.18.1 (2026-08-25)** — `resolve_symbols()` no longer guesses across
  classes when it doesn't have to. A dotted call stub's `RESOLVES_TO` edge
  used to match by trailing name alone, so any first-party definition sharing
  a method name could pick up a fabricated edge regardless of receiver. When
  a caller records a `receiver_class` in the stub's `metadata` (e.g. a
  visitor that traced a call's receiver back to a type annotation), matching
  now scopes to that class, and a typed stub with no match in it stays
  unresolved instead of falling back to the untyped guess.
- **0.18.0 (2026-08-22)** — New `kg_utils.temporal`: a shared temporal
  contract so time can become a federation axis instead of a per-module
  convention. Modules write the same `occurred_start` / `occurred_end` /
  `recorded_at` metadata keys, and a federated query can filter and order
  dated nodes across all of them. Precision is preserved — `"1876"` stays a
  year and overlaps any query touching 1876 — and *occurred* is kept distinct
  from *recorded*, so a diary entry written tonight about last Tuesday lands on
  Tuesday. Also fixes `NodeSpec.metadata`, which the store had always dropped
  on write; existing databases are migrated on open.
- **0.17.0 (2026-08-18)** — New `kg_utils.ingest` sub-package behind an
  `ingest` extra: `IngestPipeline` turns a folder of mixed-format documents
  (PDF, Word, PowerPoint, Excel, EPUB, and more) into a staged Markdown corpus
  any builder can consume. Conversion is anydoc; a 40-page text PDF converts in
  about 20 ms. Every file examined gets a manifest record — including the
  skips and failures — so a corpus explains its own gaps. The CLI surface is
  `kgrag ingest` in kg-rag; this package supplies the library. See
  [Document ingestion](#document-ingestion).
- **0.16.0 (2026-08-16)** — `cast_scene_to_looking_glass()` now returns a
  `CastResult` (`path`, `error`, `elapsed`, status-bar `message`) instead of a
  `(path, error)` tuple, and defaults its quilt spec sensibly. Breaking for
  callers of the tuple form.
- **0.15.0 (2026-08-16)** — New `viz3d-qt` extra: `PovRenderSession` and
  `PovRenderWorker` keep POV-Ray off the GUI thread and shut down safely on
  window close. Tag pushes now publish to PyPI through trusted publishing.

Older changes are in the [CHANGELOG](CHANGELOG.md).

---

## Features

The SDK covers the full life of a knowledge graph: core contracts and SQLite
storage (`specs`, `extractor`, `store`, `pipeline`), semantic indexing over
pluggable vector backends (`semantic`, `vector_backend`, `embed`, `embedder`),
document ingestion (`ingest`), a shared temporal contract for dated nodes
(`temporal`), on-device search packs for the Knowledge Press apps
(`devicepack`), one MCP server base for every module that also writes its
Claude Code and Codex plugin (`mcp`), one shape for a KG's statistics (`stats`),
temporal snapshots (`snapshots`), a planner for dated diary questions
(`retrieval.diary_plan`), a shared result order that lists matches before their
neighbors (`retrieval.matches_first`), a model-free embedder for test suites
(`testing`), text + image synthesis (`synthesis`), centrality analysis
(`analysis`), and a visualization stack that runs from interactive HTML
(`viz`) through 3-D layouts and organic trees grown as species (`viz3d`,
`viz3d.species`) to Looking Glass light-field casting (`viz3d.qt`).

The module-by-module feature list lives in [docs/features.md](docs/features.md).

---

## Installation

**Requirements:** Python ≥ 3.12, < 3.14

### Core only (stdlib, no optional deps)

```bash
pip install kgmodule-utils
```

### With semantic search (sqlite-vec + sentence-transformers)

```bash
pip install 'kgmodule-utils[semantic]'
```

### With document ingestion (PDF, Word, PowerPoint, Excel, EPUB, …)

Only needed for non-textual sources — `.md`, `.txt` and `.rst` ingest with no
extra dependency at all.

```bash
pip install 'kgmodule-utils[ingest]'
```

### With the MCP server base

Serves any `KGModule` to an AI agent over MCP, with the fleet's canonical tools
and the standard `<tool> mcp` command (`kg_utils.mcp`).

```bash
pip install 'kgmodule-utils[mcp]'
```

### With text synthesis (oMLX / Ollama / OpenAI / Anthropic)

```bash
pip install 'kgmodule-utils[synthesis]'
```

Image generation is in [imagewright](https://github.com/Flux-Frontiers/imagewright)
since 0.32.0. `TextSynthesizer.rewrite_for_image()` still turns a passage into
an image prompt.

### With interactive graph rendering (pyvis / vis-network)

```bash
pip install 'kgmodule-utils[viz]'
```

### With 3-D graph layout (numpy)

```bash
pip install 'kgmodule-utils[viz3d]'
```

### With 3-D rendering (numpy + pyvista)

The layouts above return coordinates and draw nothing. To build meshes from them
— `smooth_paths`, `tree_mesh`, `leaf_glyphs` — you need a renderer too:

```bash
pip install 'kgmodule-utils[viz3d-render]'
```

### With the Qt render lifecycle (PyQt5 + quiltwright)

To ray-trace and cast to a Looking Glass display from a Qt viewer — the
`kg_utils.viz3d.qt` worker thread, session lifecycle, and cast path:

```bash
pip install 'kgmodule-utils[viz3d-qt]'
```

### In a Poetry project

```toml
[tool.poetry.dependencies]
kgmodule-utils = { version = ">=0.27.0", extras = ["semantic", "synthesis"] }
```

---

## Quick Start

### Build a domain KG module

```python
from collections.abc import Iterator
from pathlib import Path

from kg_utils.extractor import KGExtractor
from kg_utils.pipeline import KGModule
from kg_utils.specs import EdgeSpec, NodeSpec


class MyExtractor(KGExtractor):
    def node_kinds(self) -> list[str]:
        return ["document", "section"]

    def edge_kinds(self) -> list[str]:
        return ["CONTAINS"]

    def meaningful_node_kinds(self) -> list[str]:
        return ["section"]

    def extract(self) -> Iterator[NodeSpec | EdgeSpec]:
        for doc in self.repo_path.glob("**/*.md"):
            doc_id = f"document:{doc}"
            yield NodeSpec(node_id=doc_id, kind="document",
                           name=doc.stem, qualname=doc.stem,
                           source_path=str(doc))
            # … yield sections and CONTAINS edges


class MyKG(KGModule):
    _default_dir = ".mykg"

    def make_extractor(self) -> KGExtractor:
        return MyExtractor(self.repo_root)

    def kind(self) -> str:
        return "my"

    def analyze(self) -> str:
        s = self.stats()
        return f"# MyKG\nnodes={s['total_nodes']}"


# Build and query
kg = MyKG("/path/to/repo")
kg.build(wipe=True)

result = kg.query("authentication flow", k=8, hop=1)
pack   = kg.pack("error handling", max_nodes=10)
print(pack.to_markdown())
```

### Track metrics over time

```python
from kg_utils.snapshots import SnapshotManager

mgr = SnapshotManager(".mykg/snapshots", package_name="my-kg")

snapshot = mgr.capture(
    version="1.0.0",
    branch="main",
    graph_stats_dict=kg.stats(),
)
mgr.save_snapshot(snapshot)

snaps = mgr.list_snapshots(limit=5)
delta = mgr.diff_snapshots(snaps[-1]["key"], snaps[0]["key"])
```

---

## API Reference

### `kg_utils.specs`

| Class | Description |
|---|---|
| `NodeSpec` | Graph node: `node_id`, `kind`, `name`, `qualname`, `source_path`, `lineno`, `end_lineno`, `docstring`, `metadata` |
| `EdgeSpec` | Graph edge: `source_id`, `target_id`, `relation`, `weight`, `metadata` |
| `BuildStats` | Build result: node/edge counts, indexed rows, embedding dim |
| `QueryResult` | Query result: nodes, edges, seeds, hop, relevance metadata |
| `SnippetPack` | Pack result: nodes with snippets, `to_markdown()`, `to_json()`, `save()` |

### `kg_utils.extractor`

| Class | Description |
|---|---|
| `KGExtractor` | ABC — implement `node_kinds()`, `edge_kinds()`, `extract()` |

### `kg_utils.store`

| Class | Description |
|---|---|
| `GraphStore` | SQLite persistence: `write()`, `expand()`, `query_nodes()`, `resolve_symbols()`, `callers_of()`, `stats()`. `record_sources()` stores a sha256 per source file and `source_hashes()` reads them back (`None` when none are recorded); every `write()` and `clear()` drops them. Only writing creates the file |
| `graph_is_built()` | Whether a `graph.sqlite` holds at least one node; also `GraphStore.is_built()` and `KGModule.is_built()`. Use it instead of `db_path.exists()`, which accepts an empty store. Creates nothing |
| `GraphStoreNotFoundError` | Raised by every read of a store that does not exist; a `FileNotFoundError` |

### `kg_utils.semantic`

| Class / function | Description |
|---|---|
| `SemanticIndex` | Vector index over sqlite-vec (`VectorBackend` is the seam, `SqliteVecBackend` its one implementation): `build()`, `search()`, `close()` |
| `SentenceTransformerEmbedder` | Local embedding via sentence-transformers |
| `resolve_model_path()` | Resolve model name / alias to local cache path |
| `suppress_ingestion_logging()` | Silence verbose HF / tqdm output during ingestion |

### `kg_utils.pipeline`

| Class | Description |
|---|---|
| `KGModule` | Concrete base — implement `make_extractor()`, `kind()`, `analyze()`; get `build()`, `query()`, `pack()`, `stats()`, `node()`, `neighbors()` for free. `build_graph(wipe=True)` drops the vector index it invalidates; `drop_index()` does so on demand. `sync()` rewrites the graph and re-embeds only the nodes whose index text changed. Both record each source file's hash; `pack()` then omits the snippets of a file that changed since, with a warning, and `stale_sources()` lists changed and missing files |

### `kg_utils.snapshots`

| Class | Description |
|---|---|
| `Snapshot` | Temporal snapshot keyed by a supplied release tag or timestamp, with metrics, deltas, and tree-hash provenance |
| `SnapshotManager` | Capture, persist, load, list, diff, and prune snapshots. `save_snapshot()` returns `None` and writes nothing when the version, subject and metrics match the latest snapshot; `force=True` saves anyway |
| `SnapshotManifest` | Fast-lookup index with format versioning |

### `kg_utils.synthesis`

> Full reference: [docs/synthesis.md](docs/synthesis.md)

| Class / function | Description |
|---|---|
| `TextBackend` | Enum: `omlx` \| `ollama` \| `openai` \| `anthropic` |
| `TextConfig` | Backend config dataclass with `resolved_endpoint()` / `resolved_model()` |
| `TextSynthesizer` | `list_models()`, `synthesize_rag()`, `rewrite_for_image()` |
| `text_config_from_env()` | Build `TextConfig` from `SYNTH_*` env vars |
| `text_synthesizer_from_env()` | Convenience: config + synthesizer in one call |

### `kg_utils.viz`

> Requires the `viz` extra.

| Class / function | Description |
|---|---|
| `build_graph_html()` | Render nodes + edges to a self-contained interactive HTML page (vis-network inlined); `edge_labels=False` keeps relations on hover only |
| `select_nodes()` | Cap a display graph while keeping it connected — seed on central nodes, expand to neighbours |
| `GraphTheme` | Names a domain's node kinds and edge relations (`KindStyle`, `with_alpha()`) |
| `TooltipSpec` | Names the node fields worth showing in a tooltip (`TooltipRow`) |

### `kg_utils.viz3d`

> Requires the `viz3d` extra for layouts, or `viz3d-render` to build meshes.

A layout maps nodes and edges onto `{node_id: [x, y, z]}` and draws nothing, so the
same layout feeds a PyVista desktop viewer, an off-screen light-field renderer, or a
plain scatter plot. Which kind is a root, which relation means containment, and which
kind sits on which Z level are all constructor arguments — one engine, every domain.

| Class / function | Description |
|---|---|
| `Layout3D` | ABC for layout strategies: `compute(nodes, edges) -> {id: [x, y, z]}` |
| `AlliumLayout` | Each root node becomes a Giant Allium — a stem with a Fibonacci-sphere head of its children (`root_kind`, `contains_rel`) |
| `FunnelLayout` | Node kind picks the Z layer, golden-angle disc spiral within each layer (`zlevels`, `level_sizes`, `default_level`) |
| `LayoutNode` / `LayoutEdge` | Domain-neutral node and edge DTOs (`from_dict()`) |
| `fibonacci_sphere()` / `fibonacci_annulus()` / `golden_spiral_2d()` | Even point distributions for building your own layout |

#### Organic trees — `kg_utils.viz3d.organic`

Lattice layouts place nodes; this half *grows* a skeleton toward them, so a
corpus reads as wood rather than as a scatter plot. Leaf-level positions become
attraction points and the branching comes from space colonization, so every limb
is a real structural path and the canopy's shape is the graph's shape.

The engine takes crown attractors and a root — **the hierarchy is yours to
choose**. A document corpus grows document → section → chunk; a diary grows
trunk → one limb per year → entry cluster → leaves. Because the pipe model sizes
a limb by what it carries, a prolific year grows visibly heavier wood.

| Function | Description |
|---|---|
| `grow_tree(attractors, root, key=..., habit=...)` | One-call entry point: `colonize` then `pipe_radii`, seeded reproducibly from `key`; with a `habit`, grows as that species and droops (`Skeleton.crown` is where the leaves hang) |
| `colonize()` | Space colonization (Runions, Lane & Prusinkiewicz 2007) → `Skeleton` |
| `pipe_radii()` | Per-node branch radius by da Vinci's rule (`PIPE_EXPONENT`) |
| `root_to_tip_paths()` / `smooth_paths()` | Skeleton paths, and their Catmull-Rom smoothing |
| `tree_mesh()` / `leaf_glyphs()` | Swept-tube wood and foliage as `PolyData`; leaf `size` may be one value or one per leaf |
| `bark_sweep()` / `bark_mesh()` | Continuous textured bark: one tube per chain with UVs that wrap in whole tiles and keep the image's aspect; `bark_mesh` is the `PolyData` for `add_mesh(..., texture=...)` |
| `hang_leaves()` | Leaves hung as the Knowledge Press web forest hangs them: stalk on the nearest twig within `LEAF_REACH`, blade out and lifted, face to the sky; returns `(bases, blades, faces)` for any renderer to stamp a flat leaf in |
| `droop_skeleton()` | Bend thin wood toward the ground, carrying the chunks with their twigs |
| `crown_spacing()` / `seed_from_key()` | Natural length scale of a cloud; stable seed from any string |

The geometry above is NumPy-only and needs just `viz3d`. The four that return
PyVista objects — `smooth_paths`, `tree_mesh`, `bark_mesh`, `leaf_glyphs` — import it lazily
and raise a `ModuleNotFoundError` naming the install if it is absent, so reach
for `viz3d-render` when you intend to build meshes.

```python
from kg_utils.viz3d import grow_tree, tree_mesh

skeleton = grow_tree(chunk_positions, root=[0, 0, 0], key="pepys")
wood = tree_mesh(skeleton)          # needs pyvista; see below
```

**Species.** `kg_utils.viz3d.species` makes those trees look like species. A
`Habit` sets where the crown sits — an envelope (`dome`, `cone`, `umbrella`,
`spindle`, ...), width, clear bole, whorls — and how the wood grows toward it:
tropism, reach, step, jitter, taper, a central leader, and gravity droop.
`SPECIES` holds sixteen tuned presets (oak, chestnut, fir, plane, blackthorn,
pine, birch, willow, poplar, maple, douglas, ginkgo, larch, fig, beech,
copperbeech). The data still sets the height, the sections and
one crown point per chunk; the habit only decides where they sit and how the
wood reaches them.

```python
from kg_utils.viz3d import SPECIES, bark_mesh, crown_sections, grow_tree, section_cluster, vary_habit

habit = vary_habit(SPECIES["willow"], key="pepys")  # vary once, use for both
tips = crown_sections(n_sections, trunk_height, branch_length, habit)
crown = np.vstack([section_cluster(n, tip, [0, 0, tip[2]], 1.5, habit) for n, tip in zip(chunks_per_section, tips)])
skeleton = grow_tree(crown, root=[0, 0, 0], key="pepys", habit=habit)
wood = bark_mesh(skeleton, aspect=2.0)  # texture coordinates for a 1:2 bark image
```

> **The `viz3d` extra installs NumPy only.** The geometry above is pure NumPy;
> only `smooth_paths`, `tree_mesh`, `bark_mesh` and `leaf_glyphs` need PyVista, which they
> import lazily. Install `pyvista` alongside if you want meshes — everything
> else works without it.

```python
from kg_utils.viz3d import FunnelLayout, LayoutEdge, LayoutNode

layout = FunnelLayout(
    layer_gap=12.0,
    zlevels={"document": 0, "section": 1, "chunk": 2},
    level_sizes={0: 1.8, 1: 0.9, 2: 0.28},
)
positions = layout.compute(nodes, edges)   # {node_id: np.array([x, y, z])}
```

#### Qt render lifecycle — `kg_utils.viz3d.qt`

> Requires the `viz3d-qt` extra. Not re-exported from `kg_utils.viz3d`:
> these classes subclass `QThread`/`QDialog`/`QObject`, so importing them
> requires PyQt5 at class-definition time, and importing a layout must not.

The machinery a Qt viewer needs to ray-trace a scene and cast it to a
Looking Glass display, factored out of `pycode_kg` and `gutenberg_kg`.
Which node becomes a trunk stays per-repo; the session takes its progress
bar and status callback as constructor arguments and makes no assumptions
about the host window.

| Class / function | Description |
|---|---|
| `PovRenderSession` | Owns the render lifecycle: temp views directory, file-count progress, cleanup, and a `shutdown()` that detaches from a live worker so closing the window mid-render cannot abort the process |
| `PovRenderWorker` | `QThread` that runs POV-Ray off the GUI thread |
| `ImagePopup` | Dialog that previews the rendered image |
| `cast_scene_to_looking_glass()` | Build the PyVista scene, render, write the quilt, and cast it to the display; sweeps the spec's cone capped at 35 degrees unless `view_cone` says otherwise, and returns a `CastResult` |
| `CastResult` | Outcome of one cast: `path`, `error`, `elapsed`, and the `message` a status bar shows |
| `DEFAULT_QUILT_PRESET` / `DEFAULT_CAST_SCALE` | The preset and scale a cast uses when no `spec` is given (`"16-landscape"` at half size) |

### `kg_utils.devicepack`

The on-device search-pack format: what the Knowledge Press apps open with no
server. Needs NumPy for vectors (`semantic` or `viz3d` extra).

| Class / function | Description |
|---|---|
| `Passage` | One searchable row: id, KG, kind, content, and the optional title, author, genre and location columns |
| `write_passage_pack()` | Write `<name>.pack` (passages + FTS5) and its `<name>.vectors` sidecar from a vector map; returns `PackStats` |
| `search_pack()` | The reference hybrid search: dense over the sidecar, BM25 over FTS5 (phrase, then any term), RRF-fused; filters on `genre` only |
| `build_manifest()` | `manifest.json`: pack version, the embedder, every pack with sizes and checksums |
| `build_golden()` | `golden.json`: each query's top-k as the packs answer it, the app's parity gate |
| `read_vector_sidecar()` | Memory-map a sidecar; rejects a truncated or foreign file |
| `encode_vector()`, `rrf_fuse()`, `fts_phrase_expression()` | The pieces the search is built from |

### `kg_utils.mcp`

One MCP server base for every KG module (`mcp` extra). A module passes a
factory that opens its KG and adds its own domain tools; everything else is
shared. Plan of record: `kgrag_priv/docs/MCP_CENTRALIZATION_PLAN.md`.

| Class / function | Description |
|---|---|
| `make_server()` | Build a server for one KG with the canonical tools: `stats`, `query`, `pack`, `get_node`, `neighbors`. The KG opens on a session's first tool call and closes with the session. The server starts with no graph: an unbuilt graph is each call's tool error, never served empty |
| `KGServer` | The `FastMCP` subclass it returns. Add domain tools with `@server.tool()`; replace a canonical tool with a richer version under the same name with `@server.canonical("query")`, refused at build time if it drops or retypes a canonical parameter; the instructions regenerate on every change |
| `kg_from()` | Inside a domain tool, the KG this session opened (declare `ctx: Context`) |
| `add_mcp_command()` | The standard `<tool> mcp [--repo] [--db] [--vectors] [--model] [--transport] [--host] [--port] [--manifest] [--write-plugin DIR]`; relative `--db`/`--vectors` are taken from `--repo`. Where the project under `--repo` has nothing to serve and `$<SERVER>_REPO` is set (`$VAULTKG_REPO` for `vaultkg`), the server answers from that root: a default store for a KG that does not live in the project. The project's own graph always wins; `--db` or `--vectors` turn the default off |
| `manifest()`, `describe_tools()` | The tool list as JSON and as text, without opening the KG |
| `render_plugin()`, `write_plugin()` | The module's Claude Code and Codex plugin files (`kg_utils.mcp.plugin`), without opening the KG: both host manifests, both MCP configurations, a shared global-tool wrapper template and `skills/<skill>/references/tools.md`. Codex forwards the default-store variable, `KG_EMBED_DEVICE`, `KGRAG_MODEL_DIR` and optional names supplied with `env_vars`. Hand-written skills are left alone. `<tool> mcp --write-plugin plugin/` calls it |
| `run()` | Serve over `stdio` (stdout reserved for the protocol, all other output sent to stderr) or `streamable-http`; `sse` is refused |

```python
from kg_utils.mcp import Context, add_mcp_command, kg_from, make_server

def build_server(repo, db, vectors, model):
    kwargs = {"model": model} if model else {}
    server = make_server(lambda: MyKG(repo, db, vectors, **kwargs), name="mykg", kind="my")

    @server.tool()
    def callers(node_id: str, ctx: Context) -> list[dict]:
        """Every node that calls this one."""
        return kg_from(ctx).callers(node_id)

    return server

add_mcp_command(cli, build_server)
```

### `kg_utils.stats`

The fleet's one shape for a KG's statistics. Every module's public `stats()`,
and so every server's canonical `stats` tool, returns `{"kind", "nodes":
{"total", "by_kind"}, "edges": {"total", "by_rel"}}` plus the module's own
measures as top-level extras. `KGModule.stats()` already does; a store's own
`stats()` keeps its flat `total_nodes` / `node_counts` keys, which snapshots
persist.

| Function | Description |
|---|---|
| `kg_stats()` | Build the shape from per-kind and per-relation counts; the totals are summed from them, so they cannot disagree |
| `stats_from_store()` | Reshape a store's flat `stats()`, keeping its other keys as extras |
| `flat_stats()` | The inverse: the flat keys, for a report or a snapshot |
| `stats_problems()` | Every way a dict departs from the shape; the `stats` tool reports them as a tool error |

### `kg_utils.contract`

What a KG keeps so kgrag can serve it through one generic adapter. The
constructor is `KG(root, db_path=None, vectors_path=None, embedder=None,
...)`: the root first and positional, under any name, and both paths named
parameters so a registry can relocate the store. A KG given an `embedder`
embeds with it and loads no model of its own. `query()` and `pack()` take
`k`, `min_score` and `context` by keyword and return an object whose
`nodes` is the list of result nodes. Each node carries `id`, `kind`, `name`
and `relevance` (`semantic`, the raw cosine, and `score`, the KG's own
ranking score within one result), and may carry `module_path`, `docstring`,
`metadata` and, from `pack()`, a `snippet` (`path`, `text`, `start`,
`end`). `start` and `end` are None for a text with no line span. `KGModule`
already conforms.

| Name | Description |
|---|---|
| `ResultNode`, `Relevance`, `Snippet` | The node shape, as `TypedDict`s |
| `CONSTRUCTOR_PARAMS` | `("repo_root", "db_path", "vectors_path")` |
| `check_node()` | Every way a result node departs from the shape; empty when it conforms |
| `check_constructor()` | Every way a KG class's constructor departs from the contract |
| `check_methods()` | A missing `query`, `pack` or `analyze` |
| `check_query()` | Runs `query` on a built KG: every node conforms, and `min_score` drops the hits below it |
| `check_pack()` | Runs `pack` on a built KG: some node carries a snippet, and a larger `context` widens a line span |
| `check_embedder()` | Opens a built KG with a counting embedder: reports a constructor that rejects it or a query that does not use it |
| `NodeList` | A list whose `.nodes` is itself, for a KG whose `query` or `pack` returns a plain list |

### `kg_utils.analysis`

| Class / function | Description |
|---|---|
| `load_scores()` | Read a centrality metric back out of SQLite into a `ScoreSet` |
| `available_metrics()` | List the centrality metrics persisted in a graph store (`MetricRef`) |
| `ScoreSet` | Per-node raw score, dense rank, percentile, and range scaling (`Scaler`) |

---

## Project Structure

```
KG_utils/
├── pyproject.toml
├── docs/
│   ├── features.md           # Module-by-module feature list
│   ├── synthesis.md          # Synthesis sub-package reference
│   ├── encode-batch-memory-postmortem.md
│   └── viz-bootstrap-selfcontainment.md
├── src/
│   └── kg_utils/
│       ├── __init__.py
│       ├── specs.py          # NodeSpec, EdgeSpec, BuildStats, QueryResult, SnippetPack
│       ├── extractor.py      # KGExtractor ABC
│       ├── store.py          # GraphStore (SQLite)
│       ├── semantic.py       # SemanticIndex, SentenceTransformerEmbedder, SeedHit
│       ├── vector_backend.py # VectorBackend protocol, SqliteVecBackend
│       ├── pipeline.py       # KGModule concrete base class
│       ├── contract.py       # The adapter contract: ResultNode, NodeList, check_node, check_query, check_pack
│       ├── module.py         # Re-export shim
│       ├── embed.py          # Embedder protocol, model registry
│       ├── embedder.py       # SentenceTransformerEmbedder factory functions
│       ├── corpus_embedder.py # CorpusEmbedder / EmbeddingCache: multi-worker corpus embedding
│       ├── ingest/          # Documents → staged Markdown corpus (ingest extra)
│       │   ├── __init__.py
│       │   ├── converters.py # Converter protocol, PassthroughConverter, AnydocConverter
│       │   ├── manifest.py   # IngestRecord, IngestManifest, IngestStats — per-file provenance
│       │   └── pipeline.py   # IngestPipeline: walk, convert, stage, dedup by content digest
│       ├── mcp/              # MCP server base for every KG module (mcp extra)
│       │   ├── __init__.py
│       │   ├── server.py     # make_server, KGServer, canonical tools, manifest, run
│       │   └── cli.py        # add_mcp_command: the standard `<tool> mcp`
│       ├── retrieval/        # Serialize + enrich KG hits (hit_to_dict, attach_content_by_sqlite)
│       │   ├── __init__.py
│       │   ├── hits.py
│       │   ├── order.py      # matches_first: direct matches before their neighbors
│       │   └── diary_plan.py # Question -> dated diary search: plan, weave, pick
│       ├── worker/           # RunPod /runsync client (WorkerClient, decode/handle helpers)
│       │   ├── __init__.py
│       │   ├── client.py
│       │   └── ops.py
│       ├── snapshots/
│       │   ├── __init__.py
│       │   ├── models.py     # Snapshot, SnapshotManifest, PruneResult
│       │   └── manager.py    # SnapshotManager
│       ├── synthesis/
│       │   ├── __init__.py   # Public API + factory functions
│       │   ├── _config.py    # TextBackend, TextConfig, text_config_from_env
│       │   ├── _text.py      # TextSynthesizer
│       │   └── factory.py    # Per-request backend override helpers
│       ├── viz/              # Shared graph rendering (viz extra)
│       │   ├── __init__.py   # build_graph_html, select_nodes, GraphTheme, TooltipSpec
│       │   ├── graph_html.py # Interactive HTML renderer (vis-network inlined)
│       │   ├── theme.py      # GraphTheme, KindStyle, with_alpha
│       │   └── tooltip.py    # TooltipSpec, TooltipRow
│       ├── viz3d/            # Shared 3-D graph layout (viz3d extra)
│       │   ├── __init__.py   # Layout3D, AlliumLayout, FunnelLayout, LayoutNode, LayoutEdge
│       │   ├── layout.py     # Layout engine + Fibonacci point distributions
│       │   ├── organic.py    # Space-colonization trees + POV-Ray export (viz3d-render extra for meshes)
│       │   └── qt.py         # Qt render lifecycle: worker thread, session, cast path (viz3d-qt extra)
│       └── analysis/
│           ├── __init__.py   # load_scores, available_metrics, ScoreSet
│           └── scores.py     # Read persisted centrality out of SQLite
└── tests/                    # One test module per source module; conftest.py
                              # forces Qt onto the offscreen platform
```

---

## Document ingestion

Turn a folder of mixed-format documents into a corpus any KGModule builder can
consume:

```python
from kg_utils.ingest import IngestPipeline

pipeline = IngestPipeline(staging_root="corpora/specs")
stats = pipeline.run(["~/Documents/specs", "handbook.docx"])

print(f"{stats.ingested} staged, {stats.skipped} skipped, {stats.failed} failed")
```

Then build over the staged corpus as usual — `dockg build --repo corpora/specs`.

This module is the library layer; the command-line surface lives one level up
in [kg-rag](https://github.com/Flux-Frontiers/KGRAG), whose `kgrag ingest`
stages a source tree, registers the corpus, and runs `dockg build` over it in
one step. kgmodule-utils itself ships no CLI.

A run rebuilds the staging corpus from nothing by default — the same contract
as `dockg build` and `pycodekg build`. The corpus therefore reflects exactly the
sources given: a document removed upstream does not linger as a phantom, and a
converter upgrade is picked up with no special flag.

Pass `update=True` for the incremental path (`dockg build --update`,
`pycodekg update`), which keeps what is already staged and converts only what is
new. The trade is that a source deleted upstream keeps its staged copy.

Either way, sources are deduplicated by the SHA-256 of their *bytes* rather than
their filename, so the same document arriving twice under different names is
ingested once.

Each format has one converter:

| Formats | Converter | Needs |
|---|---|---|
| `.md`, `.markdown`, `.txt`, `.rst` | `PassthroughConverter` (no transformation) | nothing |
| `.pdf` | `PdfConverter` (`pymupdf4llm`, the same call `doc_kg` makes) | `[ingest]` or `[pdf]` extra |
| Word, PowerPoint, Excel, OpenDocument, `.rtf`, `.epub`, `.csv` | `AnydocConverter` | `[ingest]` extra |
| `.tex`, `.latex`, `.html`, `.htm` | `PandocConverter` | the `pandoc` binary on `PATH` |

Every file examined is accounted for, including the ones that did not make it.
No converter performs OCR, so a scanned PDF is recorded as failed rather than
converted, and a missing `pandoc` is recorded the same way; a corpus should say
so rather than simply lack them:

```python
for record in pipeline.manifest().problems():
    print(f"{record.source_path}: {record.status} — {record.reason}")
```

The same records live in `<staging_root>/.ingest/manifest.json`, with the
converter and version that produced each staged file.

Staged files are bare Markdown; their provenance lives in the manifest. For a
curated import that keeps provenance in the file itself (the `vault_kg` and
LLM-wiki case), `write_derived` writes one converted document with YAML
frontmatter (`source_path` relative to an import root, `source_sha256`,
`source_format`, `converter`, `converter_version`, `ingested_at`, and the
document's own title, author, date and page count when it has them). It
refuses to overwrite, so `ingested_at` is written once:

```python
from pathlib import Path
from kg_utils.ingest import PdfConverter, write_derived

src = Path("~/papers/turtlend.pdf").expanduser()
write_derived(PdfConverter().convert(src), src, Path("RAW/articles/turtlend.md"),
              source_root=src.parent, extra={"kind": "articles"})
```

For the end-to-end pipeline — converters, staging layout, manifest schema,
re-run semantics, and the `kgrag ingest` command that drives build and
registration — see
[KGRAG's ingestion guide](https://github.com/Flux-Frontiers/KGRAG/blob/main/docs/INGESTION.md).

## Development

Requires Python 3.12 or 3.13 (`requires-python = ">=3.12,<3.14"`); CI builds on
3.12.

```bash
git clone https://github.com/Flux-Frontiers/KG_utils.git
cd KG_utils
poetry env use python3.12
poetry install --with dev --extras "semantic" --extras "synthesis" --extras "viz" \
  --extras "viz3d-render" --extras "viz3d-qt" --extras "mcp"
```

**The extras are not optional for testing.** The core install is deliberately
zero-dependency (`dependencies = []`), so `poetry install --with dev` on its own
installs no runtime packages at all — pytest then aborts during *collection* on
missing `numpy` and `httpx` and runs nothing. The six extras above are what CI
installs, in both the test and the type-check job, and pre-commit runs ty, so
install them locally.

The dev group installs `doc-kg` for the one test that imports it, so no test
is skipped. Run the fast test suite (no model downloads); it reports
**988 passed**:

```bash
poetry run pytest -m "not integration"
```

The Qt suite runs on the offscreen platform automatically (`tests/conftest.py`
sets `QT_QPA_PLATFORM=offscreen`), so no windows appear during a test run. To
see real widgets while debugging one, override it:
`QT_QPA_PLATFORM=cocoa poetry run pytest tests/test_viz3d_qt.py`.

Run everything, including the `integration` marker — these download embedding
models on first use and are excluded from CI:

```bash
poetry run pytest
```

`TEIEmbedder`'s live tests are skipped unless a Text Embeddings Inference
server is reachable; point them at one to include them:

```bash
KG_EMBED_ENDPOINT=http://localhost:8080 poetry run pytest -m integration
```

---

## Citation

If you use kgmodule-utils in research or a project, please cite it:

[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.21284866-blue.svg)](https://doi.org/10.5281/zenodo.21284866)

**APA**

> Suchanek, E. G. (2026). *kgmodule-utils: Shared SDK for the KGModule Knowledge-Graph Ecosystem* (Version 0.42.0) [Software]. Flux-Frontiers. https://doi.org/10.5281/zenodo.21284866

**BibTeX**

```bibtex
@software{suchanek_kgmodule_utils,
  author    = {Suchanek, Eric G.},
  title     = {{kgmodule-utils}: Shared SDK for the KGModule Knowledge-Graph Ecosystem},
  version   = {0.42.0},
  year      = {2026},
  publisher = {Flux-Frontiers},
  url       = {https://github.com/Flux-Frontiers/KG_utils},
  doi       = {10.5281/zenodo.21284866},
}
```

Citation metadata is also available in [CITATION.cff](CITATION.cff).

---

## License

[Elastic License 2.0](https://www.elastic.co/licensing/elastic-license) — see [LICENSE](LICENSE).

Free to use, modify, and distribute. You may not offer the software as a hosted or managed service to third parties. Commercial use internally is permitted.
