"""The adapter contract (kg_utils.contract) against KGModule's real output.

The integration class builds a real KGModule over a small text corpus and
checks every node its query() and pack() return. The unit classes feed the
checkers hand-built nodes and constructors that break one rule each.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kg_utils.contract import CONSTRUCTOR_PARAMS, check_constructor, check_node
from kg_utils.pipeline import KGModule
from tests.test_pipeline_module import _TextKG


def _node(**overrides):
    node = {
        "id": "fn:src/a.py:run",
        "kind": "function",
        "name": "run",
        "module_path": "src/a.py",
        "docstring": "Run it.",
        "metadata": None,
        "relevance": {"semantic": 0.62, "score": 1.0, "hop": 0},
    }
    node.update(overrides)
    return node


@pytest.fixture(scope="module")
def kg(tmp_path_factory: pytest.TempPathFactory) -> _TextKG:
    root = tmp_path_factory.mktemp("contract")
    (root / "src").mkdir()
    (root / "src" / "corpus.py").write_text("# placeholder\n", encoding="utf-8")
    (root / "store.txt").write_text(
        "The graph store persists nodes and edges in a SQLite database.", encoding="utf-8"
    )
    (root / "embedder.txt").write_text(
        "The embedder turns text into dense float32 vectors.", encoding="utf-8"
    )
    kg = _TextKG(root)
    kg.build(wipe=True)
    return kg


@pytest.mark.integration
class TestKGModuleKeepsTheContract:
    """KGModule is the reference implementation, so its output must conform."""

    def test_query_nodes_conform(self, kg: _TextKG) -> None:
        nodes = kg.query("where are nodes persisted", k=4).nodes
        assert nodes
        assert {n["id"]: check_node(n) for n in nodes} == {n["id"]: [] for n in nodes}

    def test_pack_nodes_conform(self, kg: _TextKG) -> None:
        nodes = kg.pack("where are nodes persisted", k=4).nodes
        assert any("snippet" in n for n in nodes)
        assert {n["id"]: check_node(n) for n in nodes} == {n["id"]: [] for n in nodes}

    def test_constructor_conforms(self) -> None:
        assert check_constructor(KGModule) == []
        assert check_constructor(_TextKG) == []

    def test_paths_passed_by_keyword_are_used(self, tmp_path: Path) -> None:
        kg = _TextKG(tmp_path, db_path=tmp_path / "g.sqlite", vectors_path=tmp_path / "v.sqlite")
        assert (kg.db_path, kg.vectors_path) == (tmp_path / "g.sqlite", tmp_path / "v.sqlite")


class TestCheckNode:
    def test_a_conforming_node_has_no_problems(self) -> None:
        assert check_node(_node()) == []

    def test_optional_keys_may_be_absent(self) -> None:
        node = _node()
        for key in ("module_path", "docstring", "metadata"):
            del node[key]
        assert check_node(node) == []

    @pytest.mark.parametrize("key", ["id", "kind", "name"])
    def test_identity_keys_are_required(self, key: str) -> None:
        node = _node()
        del node[key]
        assert check_node(node) == [f"{key!r} must be a str, got None"]

    def test_relevance_needs_a_raw_semantic_score(self) -> None:
        problems = check_node(_node(relevance={"score": 1.0}))
        assert problems == ["'relevance.semantic' must be a number, got None"]

    def test_relevance_scores_must_be_numbers(self) -> None:
        problems = check_node(_node(relevance={"semantic": "0.6", "score": True}))
        assert len(problems) == 2

    def test_metadata_must_be_a_dict(self) -> None:
        assert check_node(_node(metadata="1876")) == ["'metadata' must be a dict or None, got str"]

    def test_snippet_needs_path_text_and_int_lines(self) -> None:
        good = {"path": "src/a.py", "text": "x", "start": 1, "end": 2}
        assert check_node(_node(snippet=good)) == []
        bad = {"path": "src/a.py", "text": "x", "start": "1"}
        assert check_node(_node(snippet=bad)) == [
            "'snippet.start' must be an int, got '1'",
            "'snippet.end' must be an int, got None",
        ]

    def test_a_non_dict_is_reported(self) -> None:
        assert check_node(["id"]) == ["node is a list, not a dict"]


class TestCheckConstructor:
    def test_params_are_named_in_order(self) -> None:
        assert CONSTRUCTOR_PARAMS == ("repo_root", "db_path", "vectors_path")

    def test_the_root_may_have_any_name(self) -> None:
        class KG:
            def __init__(self, corpus_root, db_path=None, vectors_path=None) -> None: ...

        assert check_constructor(KG) == []

    def test_the_root_must_be_positional(self) -> None:
        class KG:
            def __init__(self, *, root, db_path=None, vectors_path=None) -> None: ...

        assert check_constructor(KG) == [
            "the first parameter must be the root, passed positionally"
        ]

    def test_paths_swallowed_by_kwargs_do_not_count(self) -> None:
        class KG:
            def __init__(self, repo_root, **kwargs) -> None: ...

        assert check_constructor(KG) == ["no 'db_path' parameter", "no 'vectors_path' parameter"]

    def test_paths_need_defaults(self) -> None:
        class KG:
            def __init__(self, repo_root, db_path, vectors_path=None) -> None: ...

        assert check_constructor(KG) == ["'db_path' must have a default"]
