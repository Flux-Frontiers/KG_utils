"""The shared result order: direct matches ahead of the neighbours they bring."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kg_utils.embedder import Embedder
from kg_utils.extractor import KGExtractor
from kg_utils.pipeline import KGModule
from kg_utils.retrieval import matches_first
from kg_utils.specs import EdgeSpec, NodeSpec


def test_a_weak_match_ranks_ahead_of_a_strong_matchs_neighbor():
    found = {
        "neighbor of best": matches_first(1, 0.1, 0),
        "weak match": matches_first(0, 0.4, 0),
        "best match": matches_first(0, 0.1, 0),
        "neighbor of weak": matches_first(1, 0.4, 0),
    }
    assert sorted(found, key=lambda n: found[n]) == [
        "best match",
        "weak match",
        "neighbor of best",
        "neighbor of weak",
    ]


def test_ties_are_settled_in_the_order_given():
    assert matches_first(0, 0.2, 1, "a") < matches_first(0, 0.2, 2, "a")
    assert matches_first(0, 0.2, 1, "a") < matches_first(0, 0.2, 1, "b")


class _WhaleEmbedder(Embedder):
    """The more often a text says whale, the nearer it is to the question."""

    dim = 2

    def embed_texts(self, texts, encode_batch_size: int = 32):
        return [[t.lower().count("whale") + 0.01, 3.0] for t in texts]

    def embed_query(self, query: str):
        return [1.0, 0.0]


class _Extractor(KGExtractor):
    """Four functions about whales, each calling one about the ocean."""

    def node_kinds(self) -> list[str]:
        return ["function"]

    def edge_kinds(self) -> list[str]:
        return ["CALLS"]

    def meaningful_node_kinds(self) -> list[str]:
        return ["function"]

    def extract(self) -> Iterator[NodeSpec | EdgeSpec]:
        for n in range(1, 5):
            for name, doc in ((f"f{n}", "whale " * n), (f"g{n}", "ocean")):
                yield NodeSpec(
                    node_id=name,
                    kind="function",
                    name=name,
                    qualname=name,
                    source_path=f"{name}.txt",
                    lineno=1,
                    end_lineno=1,
                    docstring=doc,
                )
            yield EdgeSpec(source_id=f"f{n}", target_id=f"g{n}", relation="CALLS")


class _KG(KGModule):
    _default_dir = ".seakg"

    def make_extractor(self) -> KGExtractor:
        return _Extractor(self.repo_root)

    def kind(self) -> str:
        return "sea"

    def analyze(self) -> str:
        return "# sea"


@pytest.mark.parametrize("mode", ["legacy", "hybrid"])
@pytest.mark.parametrize("search", ["query", "pack"])
def test_every_match_comes_before_any_neighbor(tmp_path: Path, search: str, mode: str) -> None:
    pytest.importorskip("numpy")
    pytest.importorskip("sqlite_vec")
    for name in ("f1", "f2", "f3", "f4", "g1", "g2", "g3", "g4"):
        (tmp_path / f"{name}.txt").write_text(name)
    with _KG(tmp_path) as kg:
        kg._embedder = _WhaleEmbedder()
        kg.build(wipe=True)
        found = getattr(kg, search)("whale ocean", k=4, hop=1, rerank_mode=mode)
    ids = [n["id"] for n in found.nodes]
    assert ids[:4] == ["f4", "f3", "f2", "f1"]
    assert sorted(ids[4:]) == ["g1", "g2", "g3", "g4"]
