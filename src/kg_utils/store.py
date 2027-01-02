"""kg_utils/store.py — SQLite persistence layer for knowledge graph modules.

GraphStore is the authoritative, canonical node/edge store.
No embeddings, no vector store, no domain-specific parsing.

Schema
------
nodes (id, kind, name, qualname, module_path, lineno, end_lineno, docstring, metadata)
edges (src, rel, dst, evidence)

``metadata`` holds a node's domain extension data as JSON — including the
:mod:`kg_utils.temporal` contract keys, which is what lets a federated query
scope by time. It was added after the other columns, so :func:`_migrate`
brings existing databases forward; see the note there.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Self

from kg_utils.specs import EdgeSpec, NodeSpec

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS nodes (
  id           TEXT PRIMARY KEY,
  kind         TEXT NOT NULL,
  name         TEXT NOT NULL,
  qualname     TEXT,
  module_path  TEXT,
  lineno       INTEGER,
  end_lineno   INTEGER,
  docstring    TEXT,
  metadata     TEXT
);

CREATE TABLE IF NOT EXISTS edges (
  src      TEXT NOT NULL,
  rel      TEXT NOT NULL,
  dst      TEXT NOT NULL,
  evidence TEXT,
  PRIMARY KEY (src, rel, dst)
);

CREATE INDEX IF NOT EXISTS idx_nodes_kind   ON nodes(kind);
CREATE INDEX IF NOT EXISTS idx_nodes_name   ON nodes(name);
CREATE INDEX IF NOT EXISTS idx_nodes_module ON nodes(module_path);

CREATE INDEX IF NOT EXISTS idx_edges_src ON edges(src);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);
CREATE INDEX IF NOT EXISTS idx_edges_rel ON edges(rel);
"""

DEFAULT_RELS: tuple[str, ...] = ("CONTAINS", "CALLS", "IMPORTS", "INHERITS")


def _module_to_dotted_variants(module_path: str | None) -> tuple[str, ...]:
    """Convert a module path to dotted notation, including common layout aliases.

    A ``src/`` or ``lib/`` root is also dropped, and a package's
    ``__init__`` module is also named by its package.

    :param module_path: Path like ``src/pkg/mod.py``.
    :return: Tuple of dotted variants, e.g. ``("src.pkg.mod", "pkg.mod")``.
    """
    if not module_path:
        return ()
    if module_path.endswith(".py"):
        module_path = module_path[:-3]
    dotted = module_path.replace("/", ".")
    variants = [dotted]
    if dotted.startswith(("src.", "lib.")):
        variants.append(dotted[4:])
    variants += [v.removesuffix(".__init__") for v in variants if v.endswith(".__init__")]
    return tuple(dict.fromkeys(v for v in variants if v))


# ---------------------------------------------------------------------------
# Provenance metadata
# ---------------------------------------------------------------------------


class ProvMeta:
    """Provenance metadata for a node returned by :meth:`GraphStore.expand`.

    :param best_hop: Minimum hop distance from any seed node.
    :param via_seed: ID of the seed node that yielded the shortest path.
    """

    __slots__ = ("best_hop", "via_seed")

    def __init__(self, best_hop: int, via_seed: str) -> None:
        self.best_hop = best_hop
        self.via_seed = via_seed

    def __repr__(self) -> str:
        return f"ProvMeta(best_hop={self.best_hop}, via_seed={self.via_seed!r})"


# ---------------------------------------------------------------------------
# GraphStore
# ---------------------------------------------------------------------------


class GraphStoreNotFoundError(FileNotFoundError):
    """Raised when a graph store is read before anything has built it.

    The graph's counterpart of
    :class:`~kg_utils.vector_backend.VectorStoreNotFoundError`, and a
    :class:`FileNotFoundError` for the same reason: a caller already catching
    :class:`OSError` is unaffected.
    """


def graph_is_built(db_path: str | Path) -> bool:
    """Whether *db_path* is a graph store that holds at least one node.

    A file that exists is not proof of a build: opening a store used to create
    an empty one, and an interrupted build leaves one behind. Never creates
    the file, and never raises for one that is missing or is not a graph.

    :param db_path: Path to a ``graph.sqlite`` with the standard ``nodes`` table.
    :return: ``True`` when the store has a node to serve.
    """
    path = Path(db_path)
    if not path.is_file():
        return False
    # A WAL store in a read-only directory cannot open normally; immutable
    # reads it without the sidecar files SQLite would have to create.
    for mode in ("mode=rw", "immutable=1"):
        try:
            con = sqlite3.connect(f"{path.resolve().as_uri()}?{mode}", uri=True)
        except sqlite3.Error:
            continue
        try:
            return con.execute("SELECT 1 FROM nodes LIMIT 1").fetchone() is not None
        except sqlite3.Error:
            continue
        finally:
            con.close()
    return False


class GraphStore:
    """SQLite-backed authoritative store for a knowledge graph.

    Manages the ``nodes`` and ``edges`` tables and provides graph traversal
    primitives consumed by the query layer.

    Writing creates the database file. Reading does not: every read method
    raises :class:`GraphStoreNotFoundError` while the file does not exist.

    :param db_path: Path to the SQLite database file.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._con: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    @property
    def con(self) -> sqlite3.Connection:
        """Lazy SQLite connection, creating the database file if it is absent.

        This is the write path. The read methods go through :attr:`_reader`.
        """
        if self._con is None:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._con = sqlite3.connect(
                str(self.db_path),
                check_same_thread=False,
            )
            self._con.executescript(_SCHEMA_SQL)
            _migrate(self._con)
        return self._con

    @property
    def _reader(self) -> sqlite3.Connection:
        """The connection for a read, refusing to invent a missing store.

        :raises GraphStoreNotFoundError: If the database file does not exist.
        """
        if self._con is None and str(self.db_path) != ":memory:" and not self.db_path.exists():
            raise GraphStoreNotFoundError(
                f"Graph store not found: {self.db_path}. Nothing has written it -- "
                "build the knowledge graph first."
            )
        return self.con

    def is_built(self) -> bool:
        """Whether the store holds at least one node; never creates the file.

        :return: ``False`` for a missing store and for an empty one.
        """
        if self._con is not None:
            return self._con.execute("SELECT 1 FROM nodes LIMIT 1").fetchone() is not None
        return graph_is_built(self.db_path)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        if self._con is not None:
            self._con.close()
            self._con = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Delete all nodes and edges, and forget the recorded source hashes."""
        self.con.execute("DELETE FROM edges;")
        self.con.execute("DELETE FROM nodes;")
        self.con.execute("DROP TABLE IF EXISTS sources;")
        self.con.commit()

    def write(
        self,
        nodes: Sequence[NodeSpec],
        edges: Sequence[EdgeSpec],
        *,
        wipe: bool = False,
    ) -> None:
        """Persist a complete graph to SQLite.

        :param nodes: NodeSpec list from a :class:`~kg_utils.types.KGExtractor`.
        :param edges: EdgeSpec list from a :class:`~kg_utils.types.KGExtractor`.
        :param wipe: If ``True``, clear existing data before writing.
        """
        if wipe:
            self.clear()
        # Recorded hashes describe the nodes as they were; any write may change
        # those, so the writer records them again (record_sources) afterwards.
        self.con.execute("DROP TABLE IF EXISTS sources;")
        self._upsert_nodes(nodes)
        self._upsert_edges(edges)

    def record_sources(self, repo_root: Path) -> int:
        """Record the sha256 of every source file the nodes point at.

        :meth:`write` and :meth:`clear` drop these, so call this after the last
        write of a build. ``pack()`` then omits the snippets of any file whose
        bytes have changed since (sweep item 97).

        :param repo_root: The root that each node's ``module_path`` is relative to.
        :return: The number of files recorded.
        """
        paths = [
            row[0]
            for row in self.con.execute(
                "SELECT DISTINCT module_path FROM nodes WHERE module_path IS NOT NULL"
                " AND module_path != ''"
            )
        ]
        rows = []
        for rel in paths:
            f = Path(repo_root) / rel
            if f.is_file():
                rows.append((rel, hashlib.sha256(f.read_bytes()).hexdigest()))
        self.con.execute("DROP TABLE IF EXISTS sources;")
        self.con.execute("CREATE TABLE sources (path TEXT PRIMARY KEY, sha256 TEXT NOT NULL);")
        self.con.executemany("INSERT INTO sources (path, sha256) VALUES (?, ?)", rows)
        self.con.commit()
        return len(rows)

    def source_hashes(self) -> dict[str, str] | None:
        """The source hashes recorded at build, by path.

        :return: ``{path: sha256}``, or ``None`` when the store has none recorded
            (built before hashes existed, or by a writer that does not record).
        """
        exists = self._reader.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'sources'"
        ).fetchone()
        if not exists:
            return None
        return dict(self._reader.execute("SELECT path, sha256 FROM sources").fetchall())

    def _upsert_nodes(self, nodes: Iterable[NodeSpec]) -> None:
        rows = [
            (
                n.node_id,
                n.kind,
                n.name,
                n.qualname,
                n.source_path,
                n.lineno,
                n.end_lineno,
                n.docstring,
                (json.dumps(n.metadata, ensure_ascii=False) if n.metadata else None),
            )
            for n in nodes
        ]
        self.con.executemany(
            """
            INSERT INTO nodes
              (id, kind, name, qualname, module_path, lineno, end_lineno, docstring,
               metadata)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
              kind=excluded.kind,
              name=excluded.name,
              qualname=excluded.qualname,
              module_path=excluded.module_path,
              lineno=excluded.lineno,
              end_lineno=excluded.end_lineno,
              docstring=excluded.docstring,
              metadata=excluded.metadata
            """,
            rows,
        )
        self.con.commit()

    def _upsert_edges(self, edges: Iterable[EdgeSpec]) -> None:
        rows = [
            (
                e.source_id,
                e.relation,
                e.target_id,
                (json.dumps(e.metadata, ensure_ascii=False) if e.metadata else None),
            )
            for e in edges
        ]
        self.con.executemany(
            """
            INSERT INTO edges (src, rel, dst, evidence)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(src, rel, dst) DO UPDATE SET
              evidence=excluded.evidence
            """,
            rows,
        )
        self.con.commit()

    # ------------------------------------------------------------------
    # Read — single node
    # ------------------------------------------------------------------

    def node(self, node_id: str) -> dict[str, Any] | None:
        """Fetch a single node by id.

        :param node_id: Stable node identifier.
        :return: Node dict or ``None`` if not found.
        """
        row = self._reader.execute(
            """
            SELECT id, kind, name, qualname, module_path, lineno, end_lineno, docstring,
                   metadata
            FROM nodes WHERE id = ?
            """,
            (node_id,),
        ).fetchone()
        return _row_to_node(row) if row else None

    # ------------------------------------------------------------------
    # Read — filtered node lists
    # ------------------------------------------------------------------

    def query_nodes(
        self,
        *,
        kinds: Sequence[str] | None = None,
        module: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return nodes matching optional filters.

        :param kinds: Restrict to these node kinds.
        :param module: Restrict to nodes in this module path (exact match).
        :return: List of node dicts.
        """
        clauses: list[str] = []
        params: list[object] = []

        if kinds:
            placeholders = ",".join("?" for _ in kinds)
            clauses.append(f"kind IN ({placeholders})")
            params.extend(kinds)

        if module is not None:
            clauses.append("module_path = ?")
            params.append(module)

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._reader.execute(
            f"""
            SELECT id, kind, name, qualname, module_path, lineno, end_lineno, docstring,
                   metadata
            FROM nodes {where}
            ORDER BY module_path, lineno
            """,
            params,
        ).fetchall()
        return [_row_to_node(r) for r in rows]

    # ------------------------------------------------------------------
    # Read — edges
    # ------------------------------------------------------------------

    def edges_within(self, node_ids: set[str]) -> list[dict[str, Any]]:
        """Return all edges where both src and dst are in *node_ids*.

        :param node_ids: Set of node IDs to restrict to.
        :return: List of edge dicts.
        """
        if not node_ids:
            return []

        self._reader.execute("DROP TABLE IF EXISTS _tmp_ids;")
        self._reader.execute("CREATE TEMP TABLE _tmp_ids (id TEXT PRIMARY KEY);")
        self._reader.executemany("INSERT INTO _tmp_ids (id) VALUES (?)", [(i,) for i in node_ids])
        # CROSS JOIN makes SQLite start from the given nodes, not from every edge.
        rows = self._reader.execute(
            """
            SELECT e.src, e.rel, e.dst, e.evidence
            FROM _tmp_ids s
            CROSS JOIN edges e ON e.src = s.id
            CROSS JOIN _tmp_ids d ON d.id = e.dst
            ORDER BY e.src, e.rel, e.dst
            """
        ).fetchall()
        return [{"src": r[0], "rel": r[1], "dst": r[2], "evidence": r[3]} for r in rows]

    # ------------------------------------------------------------------
    # Graph traversal
    # ------------------------------------------------------------------

    def expand(
        self,
        seed_ids: Iterable[str],
        *,
        hop: int = 1,
        rels: tuple[str, ...] = DEFAULT_RELS,
    ) -> dict[str, ProvMeta]:
        """Expand the graph from *seed_ids* up to *hop* hops.

        A node reached from more than one seed at the same hop is credited
        (``via_seed``) to the seed that comes first in *seed_ids*, so pass the
        seeds best match first. A set gives no such order.

        :param seed_ids: Starting node IDs (hop 0), best match first.
        :param hop: Maximum number of hops to traverse.
        :param rels: Edge relation types to follow.
        :return: ``{node_id: ProvMeta}`` for all reachable nodes.
        """
        rels = tuple(rels)
        meta: dict[str, ProvMeta] = {}
        for sid in seed_ids:
            meta.setdefault(sid, ProvMeta(best_hop=0, via_seed=sid))
        frontier: list[str] = list(meta)

        for h in range(1, hop + 1):
            nxt: list[str] = []
            for nid in frontier:
                rows = self._reader.execute(
                    f"""
                    SELECT src, dst FROM edges
                    WHERE (src = ? OR dst = ?)
                      AND rel IN ({",".join("?" for _ in rels)})
                    """,
                    (nid, nid, *rels),
                ).fetchall()
                for src, dst in rows:
                    for cand in (src, dst):
                        if cand not in meta:
                            meta[cand] = ProvMeta(best_hop=h, via_seed=meta[nid].via_seed)
                            nxt.append(cand)
            frontier = nxt

        return meta

    # ------------------------------------------------------------------
    # Symbol resolution (relevant for code KGs with stub nodes)
    # ------------------------------------------------------------------

    def resolve_symbols(self) -> int:
        """Add RESOLVES_TO edges from ``sym:`` stub nodes to their definitions.

        Matches stubs to first-party definitions by name (and optionally by
        fully-qualified dotted name).  When a stub carries a ``receiver_class``
        key in its ``metadata`` — e.g. a call site ``plotter.render()`` where
        the visitor traced ``plotter``'s annotation back to a class — matching
        is scoped to definitions whose qualname is ``f"{receiver_class}.{name}"``
        instead of the bare trailing-name match against every definition in the
        graph. A typed stub that matches nothing does not fall back to the
        untyped guess; it simply stays unresolved.  The same holds for an
        untyped stub whose bare name matches more than one definition: it
        stays unresolved rather than linking to every candidate.  A stub whose
        ``metadata`` sets ``scope_local`` (a per-scope variable or attribute
        node, not a reference to a definition) is never resolved.
        Idempotent — duplicate edges are silently ignored.

        :return: Number of new RESOLVES_TO edges written.
        """
        sym_rows = self.con.execute(
            "SELECT id, name, qualname, metadata FROM nodes WHERE kind = 'symbol'"
        ).fetchall()

        def_rows = self.con.execute(
            """
            SELECT id, kind, name, qualname, module_path
            FROM nodes
            WHERE kind != 'symbol' AND name IS NOT NULL
            """
        ).fetchall()

        name_to_defs: dict[str, list[str]] = {}
        dotted_to_defs: dict[str, list[str]] = {}
        qualname_to_defs: dict[str, list[str]] = {}
        for def_id, def_kind, def_name, def_qualname, def_module_path in def_rows:
            name_to_defs.setdefault(def_name, []).append(def_id)
            if def_qualname:
                qualname_to_defs.setdefault(def_qualname, []).append(def_id)

            module_dotted_variants = _module_to_dotted_variants(def_module_path)
            if def_kind == "module":
                for module_dotted in module_dotted_variants:
                    dotted_to_defs.setdefault(module_dotted, []).append(def_id)
            elif module_dotted_variants and def_qualname:
                for module_dotted in module_dotted_variants:
                    dotted_key = f"{module_dotted}.{def_qualname}"
                    dotted_to_defs.setdefault(dotted_key, []).append(def_id)

        edges: list[tuple[str, str, str, str]] = []
        for sym_id, sym_name, sym_qualname, sym_metadata_raw in sym_rows:
            if not sym_name:
                continue
            sym_metadata = _load_metadata(sym_metadata_raw)
            if sym_metadata.get("scope_local"):
                continue

            candidates: list[str] = []
            mode = "name_fallback"
            confidence = "medium"

            if sym_qualname and "." in sym_qualname:
                exact = dotted_to_defs.get(sym_qualname, [])
                if exact:
                    candidates = exact
                    mode = "exact_qualname"
                    confidence = "high"

            receiver_class = None
            if not candidates:
                receiver_class = sym_metadata.get("receiver_class")
                if receiver_class:
                    typed = qualname_to_defs.get(f"{receiver_class}.{sym_name}", [])
                    if typed:
                        candidates = typed
                        mode = "receiver_typed"
                        confidence = "high"

            if not candidates and not receiver_class:
                named = name_to_defs.get(sym_name, [])
                if len(named) == 1:
                    candidates = named

            for def_id in candidates:
                evidence: dict[str, Any] = {
                    "resolution_mode": mode,
                    "confidence": confidence,
                    "symbol": sym_id,
                }
                edges.append(
                    (
                        sym_id,
                        "RESOLVES_TO",
                        def_id,
                        json.dumps(evidence, ensure_ascii=False),
                    )
                )

        if edges:
            self.con.executemany(
                """
                INSERT INTO edges (src, rel, dst, evidence)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(src, rel, dst) DO UPDATE SET
                  evidence=excluded.evidence
                """,
                edges,
            )
            self.con.commit()

        return len(edges)

    # ------------------------------------------------------------------
    # Caller lookup (fan-in)
    # ------------------------------------------------------------------

    def callers_of(self, node_id: str, *, rel: str = "CALLS") -> list[dict[str, Any]]:
        """Return all nodes that have a *rel* edge pointing at *node_id*.

        Two-phase lookup:
        1. Direct: ``edges WHERE dst = node_id AND rel = rel``
        2. Indirect: find ``sym:`` stubs with RESOLVES_TO edges to *node_id*
           and collect their incoming *rel* edges.

        :param node_id: Target node identifier.
        :param rel: Relation type to invert (default ``"CALLS"``).
        :return: List of caller node dicts, deduplicated.
        """
        direct = self._reader.execute(
            "SELECT src, evidence FROM edges WHERE dst = ? AND rel = ?",
            (node_id, rel),
        ).fetchall()

        stubs = self._reader.execute(
            "SELECT src FROM edges WHERE dst = ? AND rel = 'RESOLVES_TO'",
            (node_id,),
        ).fetchall()

        stub_callers: list[tuple[str, str | None, str]] = []
        for (stub_id,) in stubs:
            rows = self._reader.execute(
                "SELECT src, evidence FROM edges WHERE dst = ? AND rel = ?",
                (stub_id, rel),
            ).fetchall()
            for src_id, evidence in rows:
                stub_callers.append((src_id, evidence, stub_id))

        seen: set[str] = set()
        result: list[dict[str, Any]] = []
        for caller_id, evidence in direct:
            if caller_id in seen:
                continue
            seen.add(caller_id)
            n = self.node(caller_id)
            if n:
                lineno = _parse_call_site_lineno(evidence)
                if lineno is not None:
                    n = {**n, "call_site_lineno": lineno}
                result.append(n)

        for caller_id, evidence, _stub_id in stub_callers:
            if caller_id in seen:
                continue
            if not self._is_compatible_stub_caller(caller_id, evidence, node_id):
                continue
            seen.add(caller_id)
            n = self.node(caller_id)
            if n:
                lineno = _parse_call_site_lineno(evidence)
                if lineno is not None:
                    n = {**n, "call_site_lineno": lineno}
                result.append(n)

        return result

    def _is_compatible_stub_caller(
        self, caller_id: str, evidence: str | None, target_node_id: str
    ) -> bool:
        """Validate a stub-resolved caller against import hints from its module.

        :param caller_id: Caller node ID from an incoming CALLS edge.
        :param evidence: JSON-encoded edge evidence from the CALLS edge.
        :param target_node_id: Target node currently being reverse-resolved.
        :return: ``True`` if caller is compatible with target resolution.
        """
        if not evidence:
            return True
        try:
            ev = json.loads(evidence)
        except (TypeError, json.JSONDecodeError):
            return True

        expr = ev.get("expr")
        if not isinstance(expr, str) or not expr:
            return True

        short_name = expr.split(".")[-1]
        caller_node = self.node(caller_id)
        if not caller_node:
            return True

        module_path = caller_node.get("module_path")
        if not module_path:
            return True

        # Generic: find the module node by kind+module_path (no ID prefix assumptions)
        module_row = self._reader.execute(
            "SELECT id FROM nodes WHERE kind = 'module' AND module_path = ? LIMIT 1",
            (module_path,),
        ).fetchone()
        if not module_row:
            return True

        module_id = module_row[0]
        import_rows = self._reader.execute(
            "SELECT dst FROM edges WHERE src = ? AND rel = 'IMPORTS'",
            (module_id,),
        ).fetchall()

        matching_import_symbols = [
            sym_id
            for (sym_id,) in import_rows
            if sym_id.startswith("sym:") and sym_id.split(".")[-1] == short_name
        ]
        if not matching_import_symbols:
            return True

        for sym_id in matching_import_symbols:
            hit = self._reader.execute(
                "SELECT 1 FROM edges WHERE src = ? AND rel = 'RESOLVES_TO' AND dst = ? LIMIT 1",
                (sym_id, target_node_id),
            ).fetchone()
            if hit:
                return True
        return False

    def edges_from(
        self, node_id: str, *, rel: str = "CALLS", limit: int | None = None
    ) -> list[dict[str, Any]]:
        """Return all edges originating from *node_id* with the given relation type.

        :param node_id: Source node identifier.
        :param rel: Relation type to match (default ``"CALLS"``).
        :param limit: Maximum number of edges to return (``None`` for unlimited).
        :return: List of edge dicts with keys ``src``, ``rel``, ``dst``, ``evidence``.
        """
        query = "SELECT src, rel, dst, evidence FROM edges WHERE src = ? AND rel = ?"
        params: list[object] = [node_id, rel]
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        rows = self._reader.execute(query, params).fetchall()
        return [{"src": r[0], "rel": r[1], "dst": r[2], "evidence": r[3]} for r in rows]

    def edges_touching(
        self,
        node_id: str,
        *,
        direction: str = "both",
        rels: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the edges incident on *node_id*, in either or both directions.

        Unlike :meth:`edges_from`, which follows one relation outward, this is
        the one-hop neighbourhood: every relation unless *rels* narrows it.
        Rows come back ordered by ``(rel, src, dst)`` so a capped result is
        deterministic.

        :param node_id: The node whose edges to return.
        :param direction: ``"out"`` (``node_id`` is the source), ``"in"``
            (``node_id`` is the destination) or ``"both"``.
        :param rels: Relation types to keep, or ``None`` for all of them.
        :param limit: Maximum number of edges, or ``None`` for no cap.
        :return: Edge dicts with keys ``src``, ``rel``, ``dst``, ``evidence``.
        :raises ValueError: If *direction* is not one of the three values.
        """
        if direction == "out":
            where, params = "src = ?", [node_id]
        elif direction == "in":
            where, params = "dst = ?", [node_id]
        elif direction == "both":
            where, params = "(src = ? OR dst = ?)", [node_id, node_id]
        else:
            raise ValueError(f"direction must be 'out', 'in' or 'both', got {direction!r}")
        sql = f"SELECT src, rel, dst, evidence FROM edges WHERE {where}"
        args: list[object] = list(params)
        if rels:
            sql += f" AND rel IN ({','.join('?' for _ in rels)})"
            args.extend(rels)
        sql += " ORDER BY rel, src, dst"
        if limit is not None:
            sql += " LIMIT ?"
            args.append(limit)
        rows = self._reader.execute(sql, args).fetchall()
        return [{"src": r[0], "rel": r[1], "dst": r[2], "evidence": r[3]} for r in rows]

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return node and edge counts by kind/relation, plus domain-specific metrics.

        :return: dict with ``total_nodes``, ``meaningful_nodes``, ``total_edges``,
                 ``node_counts``, ``edge_counts``, ``docstring_coverage``,
                 ``snapshot_count``.
        """
        node_rows = self._reader.execute(
            "SELECT kind, COUNT(*) FROM nodes GROUP BY kind"
        ).fetchall()
        edge_rows = self._reader.execute("SELECT rel, COUNT(*) FROM edges GROUP BY rel").fetchall()
        total_nodes = self._reader.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
        total_edges = self._reader.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

        node_counts: dict[str, int] = {r[0]: r[1] for r in node_rows}
        symbol_count = node_counts.get("symbol", 0)

        fn_count = node_counts.get("function", 0)
        method_count = node_counts.get("method", 0)
        fn_method_total = fn_count + method_count
        with_doc = self._reader.execute(
            "SELECT COUNT(*) FROM nodes"
            " WHERE kind IN ('function','method')"
            " AND docstring IS NOT NULL AND docstring != ''"
        ).fetchone()[0]

        snapshot_count = 0
        manifest_path = self.db_path.parent / "snapshots" / "manifest.json"
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                snapshot_count = len(manifest.get("snapshots", []))
            except (OSError, ValueError, KeyError):
                pass

        return {
            "db_path": str(self.db_path),
            "total_nodes": total_nodes,
            "meaningful_nodes": total_nodes - symbol_count,
            "total_edges": total_edges,
            "node_counts": node_counts,
            "edge_counts": {r[0]: r[1] for r in edge_rows},
            "module_count": node_counts.get("module", 0),
            "class_count": node_counts.get("class", 0),
            "function_count": fn_count,
            "method_count": method_count,
            "docstring_coverage": round(with_doc / fn_method_total, 3) if fn_method_total else 0.0,
            "snapshot_count": snapshot_count,
        }

    def __repr__(self) -> str:
        return f"GraphStore(db_path={self.db_path!r})"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_call_site_lineno(evidence: str | None) -> int | None:
    if not evidence:
        return None
    try:
        ev = json.loads(evidence)
        lineno = ev.get("lineno")
        return int(lineno) if lineno is not None else None
    except (TypeError, ValueError, json.JSONDecodeError):
        return None


def _migrate(con: sqlite3.Connection) -> None:
    """Bring an existing database up to the current schema, additively.

    ``_SCHEMA_SQL`` uses ``CREATE TABLE IF NOT EXISTS``, which is a no-op
    against a database created by an earlier version — so a column added to
    that statement never reaches existing stores. Every KG in the fleet is an
    existing store, and they are rebuilt on their own schedules, so a column
    has to be added here as well to be readable before the next rebuild.

    Idempotent: each column is added only if absent.

    :param con: Open connection to migrate in place.
    """
    have = {row[1] for row in con.execute("PRAGMA table_info(nodes)")}
    if "metadata" not in have:
        con.execute("ALTER TABLE nodes ADD COLUMN metadata TEXT")
        con.commit()


def _row_to_node(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "id": row[0],
        "kind": row[1],
        "name": row[2],
        "qualname": row[3],
        "module_path": row[4],
        "lineno": row[5],
        "end_lineno": row[6],
        "docstring": row[7],
        "metadata": _load_metadata(row[8]) if len(row) > 8 else {},
    }


def _load_metadata(raw: str | None) -> dict[str, Any]:
    """Decode a stored metadata blob, tolerating anything unreadable.

    A corrupt or hand-edited blob yields an empty dict rather than raising:
    metadata is extension data, and losing it must not make the node itself
    unreadable.

    :param raw: The stored JSON text, or ``None``.
    :return: The decoded mapping, or ``{}``.
    """
    if not raw:
        return {}
    try:
        loaded = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return {}
    return loaded if isinstance(loaded, dict) else {}
