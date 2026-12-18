"""Tests for kg_utils.testing -- the model-free embedder KG test suites share."""

from __future__ import annotations

import math

from kg_utils.embedder import Embedder
from kg_utils.testing import HashEmbedder


def test_is_an_embedder_with_the_default_dimension() -> None:
    e = HashEmbedder()
    assert isinstance(e, Embedder)
    assert e.dim == 384
    assert len(e.embed_query("graph store")) == 384


def test_dimension_can_be_set() -> None:
    assert len(HashEmbedder(dim=32).embed_texts(["graph store"])[0]) == 32


def test_vectors_are_unit_length_and_repeatable() -> None:
    a, b = HashEmbedder().embed_texts(["Graph store persists nodes", "graph STORE persists nodes"])
    assert a == b
    assert math.isclose(math.sqrt(sum(x * x for x in a)), 1.0)


def test_empty_text_gives_a_zero_vector() -> None:
    assert HashEmbedder(dim=8).embed_query("") == [0.0] * 8


def test_shared_words_score_higher() -> None:
    e = HashEmbedder()
    q = e.embed_query("vector index")
    near, far = e.embed_texts(["vector index seeds queries", "graph store persists nodes"])
    dot = lambda u, v: sum(x * y for x, y in zip(u, v, strict=True))  # noqa: E731
    assert dot(q, near) > dot(q, far)
