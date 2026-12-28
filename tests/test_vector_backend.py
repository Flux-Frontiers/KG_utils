"""Tests for kg_utils.vector_backend — SqliteVecBackend, the one backend.

Exercised through the VectorBackend protocol against real sqlite-vec (no
mocks): protocol conformance, an int8 round-trip (sqlite-vec gotcha: raw blobs
must be wrapped with vec_int8), and a SemanticIndex integration test with a
deterministic fake embedder (no model download).

The LanceDB ANN-gate tests that used to live here went with ``LanceDBBackend``
in 0.29.0.
"""

# pylint: disable=redefined-outer-name,missing-function-docstring

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from kg_utils.semantic import SeedHit, SemanticIndex
from kg_utils.vector_backend import (
    SqliteVecBackend,
    VectorBackend,
    VectorStoreNotFoundError,
)

sqlite_vec = pytest.importorskip("sqlite_vec")

DIM = 16
META = ("kind", "name", "qualname", "module_path")


def _corpus(n: int = 8) -> tuple[list[dict], np.ndarray]:
    rng = np.random.default_rng(42)
    v = rng.standard_normal((n, DIM)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    rows = [
        {
            "id": f"n{i}",
            "kind": "class" if i % 2 else "function",
            "name": f"name{i}",
            "qualname": f"q{i}",
            "module_path": f"m{i}.py",
            "text": f"text {i}",
            "vector": v[i].tolist(),
        }
        for i in range(n)
    ]
    return rows, v


def _make_sqlite(tmp_path, **kw) -> SqliteVecBackend:
    return SqliteVecBackend(tmp_path / "vectors.sqlite", dim=DIM, meta_columns=META, **kw)


@pytest.fixture
def backend(tmp_path) -> VectorBackend:
    b = _make_sqlite(tmp_path)
    b.open(wipe=True)
    return b


# ---------------------------------------------------------------------------
# Protocol conformance
# ---------------------------------------------------------------------------


def test_is_vector_backend(backend):
    assert isinstance(backend, VectorBackend)


def test_upsert_count_and_existing_ids(backend):
    rows, _ = _corpus()
    written = backend.upsert(rows, batch_size=3)
    assert written == 8
    assert backend.count() == 8
    assert backend.existing_ids() == {f"n{i}" for i in range(8)}


def test_iter_vectors_reads_back_what_was_stored(backend):
    rows, v = _corpus()
    backend.upsert(rows)
    got = dict(backend.iter_vectors())
    assert set(got) == {f"n{i}" for i in range(8)}
    np.testing.assert_allclose(got["n5"], v[5], rtol=1e-6)


def test_iter_vectors_dequantises_an_int8_store(tmp_path):
    rows, v = _corpus()
    be = _make_sqlite(tmp_path, dtype="int8")
    be.open(wipe=True)
    be.upsert(rows)
    got = dict(be.iter_vectors())
    np.testing.assert_allclose(got["n2"], v[2], atol=1 / 127)


def test_iter_vectors_of_a_missing_store_is_empty(tmp_path):
    assert list(_make_sqlite(tmp_path).iter_vectors()) == []


def test_search_returns_self_first(backend):
    rows, v = _corpus()
    backend.upsert(rows)
    hits = backend.search(v[3].tolist(), 4)
    assert hits[0]["id"] == "n3"
    assert hits[0]["_distance"] == pytest.approx(0.0, abs=1e-5)
    assert len(hits) == 4
    # returned rows carry the declared meta columns
    for col in META:
        assert col in hits[0]


def test_filtered_search_is_prefilter(backend):
    rows, v = _corpus()
    backend.upsert(rows)
    hits = backend.search(v[3].tolist(), 4, where="kind = 'class'")
    assert hits, "expected some class hits"
    assert all(h["kind"] == "class" for h in hits)
    assert all(h["id"] in {"n1", "n3", "n5", "n7"} for h in hits)


def test_delete_ids(backend):
    rows, _ = _corpus()
    backend.upsert(rows)
    removed = backend.delete_ids(["n0", "n1", "missing"])
    assert removed == 2
    assert backend.count() == 6
    assert "n0" not in backend.existing_ids()


def test_upsert_replaces_existing_id_incremental(backend):
    # Fresh build skips dedup for speed; replace semantics apply on a
    # subsequent non-fresh (incremental) open — the real re-embed path.
    rows, v = _corpus()
    backend.upsert(rows)
    backend.open(wipe=False)
    rows[2] = {**rows[2], "vector": v[5].tolist()}
    backend.upsert([rows[2]])
    assert backend.count() == 8
    ids = [h["id"] for h in backend.search(v[5].tolist(), 8)]
    assert ids.count("n2") == 1


# ---------------------------------------------------------------------------
# sqlite-vec specifics
# ---------------------------------------------------------------------------


def test_sqlite_int8_round_trip(tmp_path):
    """int8 blobs must be wrapped with vec_int8() on insert AND match."""
    rows, v = _corpus()
    sb = SqliteVecBackend(
        tmp_path / "vectors_int8.sqlite", dim=DIM, meta_columns=META, dtype="int8"
    )
    sb.open(wipe=True)
    sb.upsert(rows)
    assert sb.count() == 8
    hits = sb.search(v[4].tolist(), 3)
    # quantization preserves the self-hit at rank 0
    assert hits[0]["id"] == "n4"


def test_sqlite_rejects_bad_dtype(tmp_path):
    with pytest.raises(ValueError):
        SqliteVecBackend(tmp_path / "x.sqlite", dim=DIM, dtype="float16")


def test_sqlite_wipe_resets(tmp_path):
    rows, _ = _corpus()
    sb = _make_sqlite(tmp_path)
    sb.open(wipe=True)
    sb.upsert(rows)
    assert sb.count() == 8
    sb.open(wipe=True)
    assert sb.count() == 0


def _big_store(path, n=3000):
    rng = np.random.default_rng(0)
    sb = SqliteVecBackend(path, dim=DIM, meta_columns=META)
    sb.open(wipe=True)
    sb.upsert([{"id": f"n{i}", "vector": rng.normal(size=DIM).tolist()} for i in range(n)])
    return sb


def test_sqlite_wipe_gives_the_space_back(tmp_path):
    """Dropped tables leave free pages; a wiped store must not keep its old size."""
    path = tmp_path / "vectors.sqlite"
    sb = _big_store(path)
    sb.close()
    full = path.stat().st_size

    rows, v = _corpus()
    sb.open(wipe=True)
    sb.upsert(rows)
    assert [h["id"] for h in sb.search(v[4].tolist(), 1)] == ["n4"]
    assert sb._c().execute("PRAGMA freelist_count").fetchone()[0] == 0
    sb.close()
    assert path.stat().st_size < full / 2


def test_sqlite_wipe_survives_an_open_reader(tmp_path):
    """The shrink is best effort: a reader mid-query must not fail the build."""
    path = tmp_path / "vectors.sqlite"
    _big_store(path).close()
    reader = sqlite3.connect(path)
    cursor = reader.execute("SELECT id FROM vec_meta")
    cursor.fetchone()

    sb = SqliteVecBackend(path, dim=DIM, meta_columns=META)
    sb.open(wipe=True)
    rows, _ = _corpus()
    sb.upsert(rows)
    assert sb.count() == len(rows)
    assert len(cursor.fetchall()) == 2999  # its snapshot is intact
    reader.close()
    sb.close()


# ---------------------------------------------------------------------------
# SemanticIndex over the backend (deterministic fake embedder)
# ---------------------------------------------------------------------------

_KEYWORDS = ["alpha", "beta", "gamma", "delta"]


class _FakeEmbedder:
    """Maps any text to a basis vector chosen by the keyword it contains."""

    dim = len(_KEYWORDS)

    def embed_texts(self, texts, encode_batch_size: int = 128):
        out = []
        for t in texts:
            vec = [0.0] * self.dim
            low = t.lower()
            for i, kw in enumerate(_KEYWORDS):
                if kw in low:
                    vec[i] = 1.0
            if not any(vec):
                vec[0] = 1e-3
            out.append(vec)
        return out

    def embed_query(self, query: str):
        return self.embed_texts([query])[0]


class _FakeStore:
    def query_nodes(self, *, kinds=None, module=None):
        return [
            {
                "id": f"{kw}:1",
                "kind": "function",
                "name": kw,
                "qualname": f"{kw}_fn",
                "module_path": f"{kw}.py",
                "lineno": 1,
                "docstring": f"does {kw} things",
            }
            for kw in _KEYWORDS
        ]


def test_semantic_index_over_backend(tmp_path):
    be = SqliteVecBackend(tmp_path / "v.sqlite", dim=_FakeEmbedder.dim, meta_columns=META)

    # The path is inert here — an explicit backend is passed, so it is only
    # what the default backend *would* have used.
    idx = SemanticIndex(tmp_path / "v.sqlite", embedder=_FakeEmbedder(), backend=be)
    stats = idx.build(_FakeStore(), wipe=True, batch_size=2)
    assert stats["indexed_rows"] == 4
    assert stats["dim"] == 4

    hits = idx.search("tell me about gamma", k=2)
    assert isinstance(hits[0], SeedHit)
    assert hits[0].name == "gamma"
    assert hits[0].qualname == "gamma_fn"

    # filtered search reaches the backend's where path
    hits2 = idx.search("alpha", k=4, where="kind = 'function'")
    assert all(h.kind == "function" for h in hits2)


# -- missing store -----------------------------------------------------------


def test_searching_a_missing_store_names_the_path(tmp_path: Path) -> None:
    """A store nobody built must say so, not raise a driver error.

    Previously this surfaced as ``sqlite3.OperationalError("unable to open
    database file")`` when the parent directory was missing -- naming neither
    the file nor what creates it. ``count()`` and ``existing_ids()`` already
    degraded to 0 and the empty set; ``search()`` is the path that reaches
    the connection unguarded.
    """
    missing = tmp_path / "never-built" / "vectors.sqlite"
    backend = SqliteVecBackend(missing, dim=4)

    with pytest.raises(VectorStoreNotFoundError, match=str(missing)):
        backend.search([0.0, 0.0, 0.0, 1.0], 5)


def test_searching_a_missing_store_does_not_invent_one(tmp_path: Path) -> None:
    """With the parent present, sqlite would have created an empty database.

    That turned a mistyped path into ``no such table: vec_meta`` further down,
    and left a stray file behind.
    """
    missing = tmp_path / "vectors.sqlite"
    backend = SqliteVecBackend(missing, dim=4)

    with pytest.raises(VectorStoreNotFoundError):
        backend.search([0.0, 0.0, 0.0, 1.0], 5)
    assert not missing.exists()


def test_missing_store_error_is_catchable_as_oserror(tmp_path: Path) -> None:
    """Callers already catching OSError keep working; a degrading caller can be specific."""
    backend = SqliteVecBackend(tmp_path / "absent.sqlite", dim=4)

    with pytest.raises(OSError):
        backend.search([0.0, 0.0, 0.0, 1.0], 5)


def test_open_still_creates_a_store(tmp_path: Path) -> None:
    """The guard is on the lazy read path only -- open() is what builds."""
    path = tmp_path / "fresh" / "vectors.sqlite"
    backend = SqliteVecBackend(path, dim=4)
    backend.open()
    try:
        assert path.exists()
        assert backend.search([0.0, 0.0, 0.0, 1.0], 5) == []
    finally:
        backend.close()
