"""The adapter contract (kg_utils.contract) against KGModule's real output.

The integration class builds a real KGModule over a small text corpus and
checks every node its query() and pack() return. The unit classes feed the
checkers hand-built nodes and constructors that break one rule each.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from kg_utils.contract import (
    CONSTRUCTOR_PARAMS,
    NodeList,
    check_constructor,
    check_embedder,
    check_methods,
    check_node,
    check_pack,
    check_query,
)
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
    # Twenty lines, so a larger pack context has lines to take in.
    (root / "src" / "corpus.py").write_text("# line\n" * 20, encoding="utf-8")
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

    def test_methods_conform(self) -> None:
        assert check_methods(KGModule) == []

    def test_query_and_pack_behave(self, kg: _TextKG) -> None:
        assert check_query(kg, "where are nodes persisted", k=4) == []
        assert check_pack(kg, "where are nodes persisted", k=4) == []

    def test_a_query_that_swallows_min_score_is_caught(self, kg: _TextKG) -> None:
        class SwallowingKG(_TextKG):
            # ftree_kg's shape before item 82 step 5: kwargs taken, min_score dropped.
            def query(self, q, k=8, **kwargs):
                return super().query(q, k=k)

        swallowing = SwallowingKG(kg.repo_root)
        problems = check_query(swallowing, "where are nodes persisted", k=4)
        assert len(problems) == 1
        assert problems[0].startswith("query: min_score=")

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
            "'snippet.start' must be an int or None, got '1'",
            "'snippet.end' is missing",
        ]

    def test_a_snippet_with_no_line_span_has_none_lines(self) -> None:
        turn = {"path": ".agentkg/graph.sqlite", "text": "x", "start": None, "end": None}
        assert check_node(_node(snippet=turn)) == []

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

    def test_the_root_is_not_a_path(self) -> None:
        class KG:
            def __init__(self, db_path=None, vectors_path=None) -> None: ...

        assert check_constructor(KG) == ["the first parameter must be the root, not 'db_path'"]

    def test_paths_need_defaults(self) -> None:
        class KG:
            def __init__(self, repo_root, db_path, vectors_path=None) -> None: ...

        assert check_constructor(KG) == ["'db_path' must have a default"]


class TestCheckMethods:
    def test_a_class_with_all_three_methods_conforms(self) -> None:
        class KG:
            def query(self, q, **kwargs): ...
            def pack(self, q, **kwargs): ...
            def analyze(self): ...

        assert check_methods(KG) == []

    def test_missing_methods_are_reported(self) -> None:
        class KG: ...

        assert check_methods(KG) == ["no query() method", "no pack() method", "no analyze() method"]


class _Result(list):
    @property
    def nodes(self):
        return list(self)


class _FakeKG:
    """A stand-in KG whose behavior each test sets; the contract checkers only call it."""

    def __init__(self, sems, honor_min_score=True, honor_context=True, lines=True) -> None:
        self.sems, self.honor_min_score, self.honor_context, self.lines = (
            sems,
            honor_min_score,
            honor_context,
            lines,
        )

    def _nodes(self, min_score=0.0, context=0):
        out = []
        for i, sem in enumerate(self.sems):
            if self.honor_min_score and sem < min_score:
                continue
            pad = context if self.honor_context else 0
            snippet = {"path": "a.txt", "text": "x", "start": None, "end": None}
            if self.lines:
                snippet.update(start=max(1, 10 - pad), end=12 + pad)
            out.append(
                _node(id=f"n{i}", relevance={"semantic": sem, "score": sem}, snippet=snippet)
            )
        return _Result(out)

    def query(self, q, k=8, min_score=0.0, **kwargs):
        return self._nodes(min_score=min_score)

    def pack(self, q, k=8, context=5, **kwargs):
        return self._nodes(context=context)


class TestCheckQueryAndPack:
    def test_a_conforming_kg_has_no_problems(self) -> None:
        kg = _FakeKG([0.9, 0.7, 0.5])
        assert check_query(kg, "q") == []
        assert check_pack(kg, "q") == []

    def test_an_ignored_min_score_is_caught(self) -> None:
        problems = check_query(_FakeKG([0.9, 0.7, 0.5], honor_min_score=False), "q")
        assert problems == ["query: min_score=0.7000 kept hits below it: ['n2']"]

    def test_min_score_with_tied_scores_still_finds_a_hit_below(self) -> None:
        problems = check_query(_FakeKG([0.8, 0.6, 0.6], honor_min_score=False), "q")
        assert problems == ["query: min_score=0.8000 kept hits below it: ['n1', 'n2']"]

    def test_an_ignored_context_is_caught(self) -> None:
        problems = check_pack(_FakeKG([0.9], honor_context=False), "q")
        assert problems == ["pack: context=5 widened no snippet span over context=0"]

    def test_context_is_not_required_without_line_spans(self) -> None:
        assert check_pack(_FakeKG([0.9], honor_context=False, lines=False), "q") == []

    def test_a_rejected_keyword_is_reported(self) -> None:
        class KG:
            def query(self, q, k=8):
                return _Result()

        assert check_query(KG(), "q")[0].startswith("query(k, min_score) raised TypeError")

    def test_a_bare_list_is_reported(self) -> None:
        class KG:
            def query(self, q, k=8, min_score=0.0):
                return []

        assert check_query(KG(), "q") == ["query() result has no .nodes list"]

    def test_an_empty_result_asks_for_a_better_query(self) -> None:
        assert check_query(_FakeKG([]), "q") == [
            "query('q') returned no nodes; pick a query with hits"
        ]

    def test_tied_scores_are_reported_as_untestable(self) -> None:
        problems = check_query(_FakeKG([0.6, 0.6]), "q")
        assert problems == [
            "query('q'): every hit scores 0.6, so min_score cannot be tested; pick another query"
        ]


class _Vectors:
    """An embedder for the fake KGs below: every text is the same vector."""

    dim = 2

    def embed_query(self, query):
        return [1.0, 0.0]


class TestCheckEmbedder:
    def test_a_kg_that_embeds_with_what_it_is_given_has_no_problems(self) -> None:
        class KG(_FakeKG):
            def __init__(self, embedder=None) -> None:
                super().__init__([0.9])
                self.embedder = embedder

            def query(self, q, k=8, min_score=0.0, **kwargs):
                self.embedder.embed_query(q)
                return super().query(q, k=k, min_score=min_score)

        assert check_embedder(lambda e: KG(embedder=e), _Vectors(), "q") == []

    def test_a_constructor_that_rejects_the_embedder_is_reported(self) -> None:
        class KG(_FakeKG):
            def __init__(self) -> None:
                super().__init__([0.9])

        problems = check_embedder(lambda e: KG(embedder=e), _Vectors(), "q")
        assert len(problems) == 1
        assert problems[0].startswith("the constructor does not take embedder")

    def test_a_kg_that_ignores_the_embedder_is_reported(self) -> None:
        class KG(_FakeKG):
            def __init__(self, embedder=None) -> None:
                super().__init__([0.9])

        assert check_embedder(lambda e: KG(embedder=e), _Vectors(), "q") == [
            "query() did not embed the query with the embedder it was given"
        ]

    def test_the_wrapper_passes_other_attributes_through(self) -> None:
        seen = []

        class KG(_FakeKG):
            def __init__(self, embedder=None) -> None:
                super().__init__([0.9])
                seen.append(embedder.dim)

        check_embedder(lambda e: KG(embedder=e), _Vectors(), "q")
        assert seen == [2]


@pytest.mark.integration
def test_a_kgmodule_embeds_with_the_embedder_it_is_given(kg: _TextKG) -> None:
    problems = check_embedder(
        lambda e: _TextKG(kg.repo_root, embedder=e), kg.embedder, "graph store"
    )
    assert problems == []


class TestNodeList:
    def test_it_is_a_list_and_its_own_nodes(self) -> None:
        result = NodeList([_node()])
        assert result == [_node()]
        assert result.nodes is result

    def test_a_kg_returning_one_meets_the_query_check(self) -> None:
        class KG:
            def query(self, q, k=8, min_score=0.0):
                hits = [
                    _node(id="a", relevance={"semantic": 0.9, "score": 1.0}),
                    _node(id="b", relevance={"semantic": 0.4, "score": 0.44}),
                ]
                return NodeList(h for h in hits if h["relevance"]["semantic"] >= min_score)

        assert check_query(KG(), "q") == []
