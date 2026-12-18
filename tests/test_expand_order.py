"""``expand`` credits a shared neighbor to the best match (sweep item 138).

``GraphStore.expand`` walked a set of seed IDs, so a node next to two
matches was credited (``via_seed``) to whichever one Python's string hashing
put first, and ``query`` and ``pack`` ranked it by that match. Results then
changed from run to run, and a neighbor could rank by the weaker match. Seeds
now go in best first and keep that order at every hop.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from kg_utils.specs import EdgeSpec, NodeSpec
from kg_utils.store import GraphStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _node(nid: str) -> NodeSpec:
    return NodeSpec(node_id=nid, kind="function", name=nid, qualname=nid, source_path="m.py")


def _edge(src: str, dst: str) -> EdgeSpec:
    return EdgeSpec(source_id=src, target_id=dst, relation="CALLS")


@pytest.fixture
def store(tmp_path: Path) -> Iterator[GraphStore]:
    s = GraphStore(tmp_path / "graph.sqlite")
    yield s
    s.close()


@pytest.mark.parametrize("order", [["s1", "s2", "s3"], ["s3", "s2", "s1"], ["s2", "s3", "s1"]])
def test_shared_neighbor_goes_to_the_first_seed(store: GraphStore, order: list[str]) -> None:
    store.write([_node(n) for n in ("s1", "s2", "s3", "x")], [_edge(s, "x") for s in order])
    meta = store.expand(order, hop=1)
    assert meta["x"].via_seed == order[0]


def test_seed_order_holds_at_the_second_hop(store: GraphStore) -> None:
    # s1 -> a -> x and s2 -> b -> x: x is two hops from both seeds.
    store.write(
        [_node(n) for n in ("s1", "s2", "a", "b", "x")],
        [_edge("s2", "b"), _edge("b", "x"), _edge("s1", "a"), _edge("a", "x")],
    )
    for order in (["s1", "s2"], ["s2", "s1"]):
        meta = store.expand(order, hop=2)
        assert meta["x"].best_hop == 2
        assert meta["x"].via_seed == order[0]


def test_a_set_of_seeds_is_still_accepted(store: GraphStore) -> None:
    store.write([_node("a"), _node("b")], [_edge("a", "b")])
    assert set(store.expand({"a"}, hop=1)) == {"a", "b"}


# ---------------------------------------------------------------------------
# End to end: query and pack under different hash seeds
# ---------------------------------------------------------------------------

from kg_utils.extractor import KGExtractor  # noqa: E402
from kg_utils.pipeline import KGModule  # noqa: E402

# Three matches of falling strength, all linked to one hub that matches nothing.
_DOCS = {"s1": "alpha beta gamma", "s2": "alpha beta", "s3": "alpha", "hub": "zzz"}
_QUERY = "alpha beta gamma"


class _Extractor(KGExtractor):
    def node_kinds(self) -> list[str]:
        return ["function"]

    def edge_kinds(self) -> list[str]:
        return ["CALLS"]

    def meaningful_node_kinds(self) -> list[str]:
        return ["function"]

    def extract(self) -> Iterator[NodeSpec | EdgeSpec]:
        for name, text in _DOCS.items():
            yield NodeSpec(
                node_id=f"function:{name}",
                kind="function",
                name=name,
                qualname=name,
                source_path=f"{name}.py",
                lineno=1,
                end_lineno=1,
                docstring=text,
            )
        for name in ("s1", "s2", "s3"):
            yield EdgeSpec(source_id=f"function:{name}", target_id="function:hub", relation="CALLS")


class _KG(KGModule):
    _default_dir = ".orderkg"

    def make_extractor(self) -> KGExtractor:
        return _Extractor(self.repo_root)

    def kind(self) -> str:
        return "order"

    def analyze(self) -> str:
        return "# order"


def _kg(repo: Path) -> _KG:
    from tests.test_drop_index import _HashEmbedder  # needs numpy and sqlite-vec

    kg = _KG(repo)
    kg._embedder = _HashEmbedder()
    return kg


def _probe(repo: str) -> None:
    """Print the hub's credited seed from ``query`` and ``pack`` (run in a subprocess)."""
    with _kg(Path(repo)) as kg:
        q = {n["id"]: n for n in kg.query(_QUERY, k=3, hop=1).nodes}
        p = {n["id"]: n for n in kg.pack(_QUERY, k=3, hop=1).nodes}
        print(
            q["function:hub"]["relevance"]["via_seed"], p["function:hub"]["relevance"]["via_seed"]
        )


def test_query_and_pack_credit_the_best_match_under_every_hash_seed(tmp_path: Path) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sqlite_vec")
    with _kg(tmp_path) as kg:
        kg.build(wipe=True)
        assert [n["id"] for n in kg.query(_QUERY, k=3, hop=0).nodes][0] == "function:s1"

    code = f"from tests.test_expand_order import _probe; _probe({str(tmp_path)!r})"
    seen = set()
    for seed in range(8):
        env = {**os.environ, "PYTHONHASHSEED": str(seed)}
        out = subprocess.run(
            [sys.executable, "-c", code],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.split()
        seen.add(tuple(out))
    assert seen == {("function:s1", "function:s1")}
