"""kg_utils — Shared types, store, semantic index, and pipeline base for the KGModule SDK.

Sub-packages / modules:
    kg_utils.specs      — NodeSpec, EdgeSpec, BuildStats, QueryResult, SnippetPack.
    kg_utils.extractor  — KGExtractor abstract base class.
    kg_utils.store      — GraphStore: SQLite-backed authoritative node/edge store.
    kg_utils.semantic   — Embedder, SentenceTransformerEmbedder, SemanticIndex, SeedHit.
    kg_utils.pipeline   — KGModule: concrete base class with full build/query/pack pipeline.
    kg_utils.ingest     — IngestPipeline, IngestManifest, AnydocConverter: convert
                          PDF/Word/PowerPoint/Excel/OpenDocument/RTF/EPUB/CSV
                          sources into a staged Markdown corpus any builder can
                          consume, with per-file provenance (needs the 'ingest'
                          extra; .md/.txt/.rst need nothing).
    kg_utils.temporal   — Shared temporal contract: OCCURRED_START/OCCURRED_END/
                          RECORDED_AT metadata keys, TemporalSpan, temporal_metadata(),
                          read_span(), check_period(), spine_id(), spine_chain().
                          Lets a federated query filter and order dated nodes
                          across every module without knowing which one produced
                          them.
    kg_utils.snapshots  — Snapshot, SnapshotManager, SnapshotManifest, etc.
    kg_utils.embed      — Embedder protocol, DEFAULT_MODEL, KNOWN_MODELS,
                          kg_model_cache_dir(), resolve_model_path().
    kg_utils.embedder   — Concrete SentenceTransformerEmbedder, get_embedder(),
                          wrap_embedder(), load_sentence_transformer(), resolve_device().
    kg_utils.corpus_embedder — CorpusEmbedder, EmbeddingCache: multi-process,
                          device-safe corpus embedding engine.
    kg_utils.synthesis  — Unified text synthesis: TextSynthesizer.
                          Backends: omlx | ollama | openai | anthropic. Image
                          generation is in the imagewright package.
    kg_utils.worker     — RunPod worker protocol helpers and WorkerClient for /runsync calls.
    kg_utils.retrieval  — Shared retrieval helpers: hit_to_dict, attach_content_by_sqlite.
    kg_utils.retrieval.diary_plan — plan_diary_query, weave, pick_diary_entries,
                          lead_with: how a worker turns a question into a dated
                          search over diaries. Prompts are the caller's.
    kg_utils.analysis   — ScoreSet, load_scores, available_metrics: persisted
                          centrality read back for ranking and visual encoding.
    kg_utils.testing    — HashEmbedder: a model-free embedder for KG test suites.
    kg_utils.mcp        — make_server, KGServer, add_mcp_command, kg_from, manifest:
                          one MCP server base for every KG module, with the
                          fleet's canonical tools (stats, query, pack, get_node,
                          neighbors) and the standard `<tool> mcp` command
                          (needs the 'mcp' extra).
    kg_utils.viz        — GraphTheme, TooltipSpec, build_graph_html, select_nodes:
                          shared interactive graph rendering (needs the 'viz' extra).
    kg_utils.viz3d      — Layout3D, LayoutNode, LayoutEdge, AlliumLayout, FunnelLayout:
                          shared 3-D graph layout (needs the 'viz3d' extra).
    kg_utils.viz3d.organic — colonize, pipe_radii, grow_tree, Skeleton: organic tree
                          skeletons from crown attractors. Layout maths needs only
                          'viz3d'; smooth_paths, tree_mesh and leaf_glyphs build
                          PyVista meshes and need 'viz3d-render'.
    kg_utils.viz3d.species — Habit, SPECIES, crown_sections, vary_habit: growth
                          habits that make organic trees look like species (crown
                          envelope, leader, tropism, droop), sixteen tuned presets.
    kg_utils.viz3d.qt   — PovRenderSession, PovRenderWorker, ImagePopup,
                          cast_scene_to_looking_glass, CastResult: the Qt machinery a
                          viewer needs to ray-trace and cast without freezing (needs
                          'viz3d-qt').
                          Deliberately not re-exported from kg_utils.viz3d — importing
                          a layout must not require PyQt.

Optional extras
---------------
The core install is stdlib-only; everything heavier is opt-in.

    pip install 'kgmodule-utils[ingest]'           # anydoc — document → Markdown
    pip install 'kgmodule-utils[mcp]'              # mcp + click — serve a KG over MCP
    pip install 'kgmodule-utils[semantic]'         # sentence-transformers + torch
                                                   #   + sqlite-vec (the default backend)
    pip install 'kgmodule-utils[sqlite-vec]'       # sqlite-vec alone
    pip install 'kgmodule-utils[viz]'              # pyvis — interactive graph HTML
    pip install 'kgmodule-utils[viz3d]'            # numpy — 3-D graph layout
    pip install 'kgmodule-utils[viz3d-render]'     # + pyvista — build the meshes,
                                                   #   not just the coordinates
    pip install 'kgmodule-utils[viz3d-qt]'         # + PyQt5 + quiltwright — ray-trace
                                                   #   and cast from a live viewer
    pip install 'kgmodule-utils[synthesis]'        # httpx + openai + pillow
"""

__version__ = "0.42.0"
