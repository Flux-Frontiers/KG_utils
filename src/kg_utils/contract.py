"""
kg_utils/contract.py

The contract a knowledge graph keeps so that kgrag can serve it through one
generic adapter.

A KG that kgrag federates has to be constructed the same way and return
result nodes of the same shape. ``KGModule`` already does both; this module
writes the shape down, so a KG that is not a ``KGModule`` (diary, memory,
agent) can be checked against it, and so a change to ``KGModule``'s output is
a visible change to a contract rather than a silent one.

Constructor::

    KG(repo_root, db_path=None, vectors_path=None, ...)

The root comes first and is passed positionally, so its name is the KG's own
(``corpus_root`` in DocKG, ``root`` in DiaryKG). ``db_path`` and
``vectors_path`` are named parameters with defaults, resolving to the KG's
own layout under the root; they are how a registry points a KG at a store
kept anywhere else.

Result node (one entry of ``query(...).nodes`` or ``pack(...).nodes``)::

    {
        "id": "fn:src/a.py:run",          # stable node id
        "kind": "function",
        "name": "run",
        "module_path": "src/a.py",        # optional; source file or document
        "docstring": "...",               # optional; summary text
        "metadata": {...},                # optional; domain data, e.g. dates
        "relevance": {
            "semantic": 0.62,             # raw cosine similarity
            "score": 1.0,                 # ranking score, normalized per query
            ...                           # other keys are free
        },
        "snippet": {                      # pack() only, and optional there
            "path": "src/a.py", "text": "...", "start": 10, "end": 24,
        },
    }

``relevance.semantic`` is what a consumer compares across queries and across
KGs. ``relevance.score`` is normalized so the top hit of every query reads
1.0, so it ranks hits within one result and means nothing outside it.

Settled 2026-12-09, kgrag_priv FLEET_SWEEP_PLAN item 82.

Author: Eric G. Suchanek, PhD
License: Elastic 2.0
"""

from __future__ import annotations

import inspect
from typing import Any, NotRequired, Required, TypedDict

__all__ = [
    "CONSTRUCTOR_PARAMS",
    "Relevance",
    "ResultNode",
    "Snippet",
    "check_constructor",
    "check_node",
]

#: The constructor parameters every federated KG accepts, in this order. The
#: first is passed positionally, so a KG may name it as it likes.
CONSTRUCTOR_PARAMS: tuple[str, ...] = ("repo_root", "db_path", "vectors_path")


class Snippet(TypedDict):
    """Source text attached to a node by ``pack()``."""

    path: str
    text: str
    start: int
    end: int


class Relevance(TypedDict, total=False):
    """How a node matched the query. Keys beyond these two are free."""

    semantic: Required[float]
    score: Required[float]


class ResultNode(TypedDict, total=False):
    """One node of a ``query()`` or ``pack()`` result."""

    id: Required[str]
    kind: Required[str]
    name: Required[str]
    relevance: Required[Relevance]
    module_path: NotRequired[str | None]
    docstring: NotRequired[str | None]
    metadata: NotRequired[dict[str, Any] | None]
    snippet: NotRequired[Snippet]


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def check_node(node: Any) -> list[str]:
    """List the ways a result node breaks the contract.

    :param node: One entry of a ``query()`` or ``pack()`` result's ``nodes``.
    :return: One message per problem; empty when the node conforms.
    """
    if not isinstance(node, dict):
        return [f"node is a {type(node).__name__}, not a dict"]
    problems: list[str] = []
    for key in ("id", "kind", "name"):
        if not isinstance(node.get(key), str):
            problems.append(f"{key!r} must be a str, got {node.get(key)!r}")
    for key in ("module_path", "docstring"):
        if key in node and not isinstance(node[key], str | None):
            problems.append(f"{key!r} must be a str or None, got {type(node[key]).__name__}")
    if "metadata" in node and not isinstance(node["metadata"], dict | None):
        problems.append(f"'metadata' must be a dict or None, got {type(node['metadata']).__name__}")
    relevance = node.get("relevance")
    if not isinstance(relevance, dict):
        problems.append("'relevance' must be a dict")
    else:
        for key in ("semantic", "score"):
            if not _is_number(relevance.get(key)):
                problems.append(f"'relevance.{key}' must be a number, got {relevance.get(key)!r}")
    if "snippet" in node:
        snippet = node["snippet"]
        if not isinstance(snippet, dict):
            problems.append("'snippet' must be a dict")
        else:
            for key in ("path", "text"):
                if not isinstance(snippet.get(key), str):
                    problems.append(f"'snippet.{key}' must be a str, got {snippet.get(key)!r}")
            for key in ("start", "end"):
                value = snippet.get(key)
                if not isinstance(value, int) or isinstance(value, bool):
                    problems.append(f"'snippet.{key}' must be an int, got {value!r}")
    return problems


def check_constructor(cls: type) -> list[str]:
    """List the ways a KG class's constructor breaks the contract.

    :param cls: The KG class, for example a ``KGModule`` subclass.
    :return: One message per problem; empty when the constructor conforms.
    """
    params = list(inspect.signature(cls.__init__).parameters.values())[1:]
    problems: list[str] = []
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    if not params or params[0].kind not in positional:
        problems.append("the first parameter must be the root, passed positionally")
    by_name = {p.name: p for p in params}
    for name in CONSTRUCTOR_PARAMS[1:]:
        # Named, not swallowed by **kwargs: a KG that took its paths through
        # **kwargs and dropped them is how a registry's paths went ignored.
        param = by_name.get(name)
        if param is None:
            problems.append(f"no {name!r} parameter")
            continue
        if param.kind is inspect.Parameter.POSITIONAL_ONLY:
            problems.append(f"{name!r} must be accepted by keyword")
        if param.default is inspect.Parameter.empty:
            problems.append(f"{name!r} must have a default")
    return problems
