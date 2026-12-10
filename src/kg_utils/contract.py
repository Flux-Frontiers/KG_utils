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

    KG(repo_root, db_path=None, vectors_path=None, embedder=None, ...)

The root comes first and is passed positionally, so its name is the KG's own
(``corpus_root`` in DocKG, ``root`` in DiaryKG). ``db_path`` and
``vectors_path`` are named parameters with defaults, resolving to the KG's
own layout under the root; they are how a registry points a KG at a store
kept anywhere else. ``embedder`` is a ``kg_utils.embedder.Embedder`` the
caller already holds: a KG given one embeds with it and loads no model of
its own, which is how kgrag serves many KGs from one model. The caller
answers for it matching the model the store was built with.
:func:`check_embedder` tests it. PyCodeKG, SwiftKG, TypeScriptKG and
GenealogyKG, whose constructors predate the parameter, take it at their
next release; until then kgrag sets their ``_embedder`` after construction.

Methods::

    kg.query(q, k=8, min_score=0.0)   -> result with .nodes
    kg.pack(q, k=8, context=5)        -> result with .nodes
    kg.analyze()                      -> Markdown report

``k``, ``min_score`` and ``context`` are accepted by keyword and honored: a
method that takes them through ``**kwargs`` must pass them on, not drop them.
``min_score`` drops hits whose ``relevance.semantic`` is below it. ``context`` is the number of extra lines
around each snippet's span; it has no effect on a snippet with no line span.
The result may be any object, a list included, whose ``nodes`` attribute is
the list of result nodes.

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
            "score": 1.0,                 # ranking score within this result
            ...                           # other keys are free
        },
        "snippet": {                      # pack() only, and optional there
            "path": "src/a.py", "text": "...", "start": 10, "end": 24,
        },
    }

``snippet.start`` and ``snippet.end`` are 1-based line numbers in
``snippet.path``, inclusive. A text with no line span, such as a conversation
turn held only in the store, sets both to None.

``relevance.semantic`` is what a consumer compares across queries and across
KGs. A hit found by keyword alone has no cosine, so the KG gives it a
stand-in: DocKG a value just under its best vector hit, FileTreeKG 0.0.
``relevance.score`` ranks hits within one result and means nothing outside
it. ``KGModule`` normalizes it so the top hit of every query reads 1.0;
DocKG keeps it equal to ``semantic``, as its callers have always read it.

Settled 2026-12-09, kgrag_priv FLEET_SWEEP_PLAN item 82.

Author: Eric G. Suchanek, PhD
License: Elastic 2.0
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any, NotRequired, Required, TypedDict

__all__ = [
    "CONSTRUCTOR_PARAMS",
    "NodeList",
    "Relevance",
    "ResultNode",
    "Snippet",
    "check_constructor",
    "check_embedder",
    "check_methods",
    "check_node",
    "check_pack",
    "check_query",
]

#: The constructor parameters every federated KG accepts, in this order. The
#: first is passed positionally, so a KG may name it as it likes.
CONSTRUCTOR_PARAMS: tuple[str, ...] = ("repo_root", "db_path", "vectors_path")


class Snippet(TypedDict):
    """Source text attached to a node by ``pack()``."""

    path: str
    text: str
    start: int | None
    end: int | None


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


class NodeList(list):
    """A list of result nodes that is also a result: ``.nodes`` is the list itself.

    For a KG whose ``query`` or ``pack`` has always returned a plain list:
    returning a ``NodeList`` meets the contract without breaking a caller that
    iterates, indexes or measures the list.
    """

    @property
    def nodes(self) -> NodeList:
        """The nodes: this list."""
        return self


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
                if key not in snippet:
                    problems.append(f"'snippet.{key}' is missing")
                    continue
                value = snippet[key]
                if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
                    problems.append(f"'snippet.{key}' must be an int or None, got {value!r}")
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
    elif params[0].name in CONSTRUCTOR_PARAMS[1:]:
        problems.append(f"the first parameter must be the root, not {params[0].name!r}")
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


class _CountingEmbedder:
    """Passes every call to the embedder it wraps and counts the embedding calls."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls = 0

    def embed_query(self, query: str) -> list[float]:
        self.calls += 1
        return self._inner.embed_query(query)

    def embed_texts(self, texts: list[str], *args: Any, **kwargs: Any) -> list[list[float]]:
        self.calls += 1
        return self._inner.embed_texts(texts, *args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def check_embedder(make_kg: Callable[[Any], Any], embedder: Any, q: str) -> list[str]:
    """Open a built KG with an embedder and list the ways it fails to use it.

    The check is behavioral, like :func:`check_query`: results cannot show
    which embedder answered when both hold the same model, so the embedder
    is wrapped and its calls are counted. A count shows the embedder was
    used, not that the KG loaded no second model; a KG's own tests assert
    that against its own loader.

    :param make_kg: Opens the KG with the embedder it is passed, for example
        ``lambda e: MyKG(root, embedder=e)``.
    :param embedder: A ``kg_utils.embedder.Embedder`` for the store's model.
    :param q: A query to run.
    :return: One message per problem; empty when the KG uses the embedder.
    """
    counting = _CountingEmbedder(embedder)
    try:
        kg = make_kg(counting)
    except TypeError as exc:
        return [f"the constructor does not take embedder: {exc}"]
    kg.query(q, k=1)
    if not counting.calls:
        return ["query() did not embed the query with the embedder it was given"]
    return []


def check_methods(cls: type) -> list[str]:
    """List the query methods a KG class lacks.

    Whether ``min_score`` and ``context`` are honored is a matter of
    behavior, not signature (a ``KGModule`` subclass that forwards
    ``**kwargs`` to the base honors both); :func:`check_query` and
    :func:`check_pack` test that on a built KG.

    :param cls: The KG class.
    :return: One message per missing method; empty when all are present.
    """
    return [
        f"no {m}() method"
        for m in ("query", "pack", "analyze")
        if not callable(getattr(cls, m, None))
    ]


def _call(kg: Any, method: str, q: str, **kwargs: Any) -> tuple[list[Any] | None, list[str]]:
    try:
        result = getattr(kg, method)(q, **kwargs)
    except TypeError as exc:
        return None, [f"{method}({', '.join(kwargs)}) raised TypeError: {exc}"]
    nodes = getattr(result, "nodes", None)
    if not isinstance(nodes, list):
        return None, [f"{method}() result has no .nodes list"]
    problems = [
        f"{method} {n.get('id') if isinstance(n, dict) else n!r}: {p}"
        for n in nodes
        for p in check_node(n)
    ]
    return nodes, problems


def check_query(kg: Any, q: str, k: int = 5) -> list[str]:
    """Run ``query`` on a built KG and list the ways it breaks the contract.

    Checks every node, then that ``min_score`` drops the hits below it: the
    query is repeated with ``min_score`` set to the second-lowest distinct
    semantic score.

    :param kg: A built KG.
    :param q: A query that has hits in this KG.
    :param k: Seed hits.
    :return: One message per problem; empty when the query conforms.
    """
    nodes, problems = _call(kg, "query", q, k=k, min_score=0.0)
    if nodes is None or problems:
        return problems
    if not nodes:
        return [f"query({q!r}) returned no nodes; pick a query with hits"]
    scores = sorted({n["relevance"]["semantic"] for n in nodes})
    if len(scores) < 2:
        return [
            f"query({q!r}): every hit scores {scores[0]}, so min_score cannot be tested; pick another query"
        ]
    floor = scores[1]  # the lowest score falls below it
    kept, problems = _call(kg, "query", q, k=k, min_score=floor)
    if kept is None or problems:
        return problems
    below = [n["id"] for n in kept if n["relevance"]["semantic"] < floor]
    if below:
        problems.append(f"query: min_score={floor:.4f} kept hits below it: {below[:3]}")
    return problems


def check_pack(kg: Any, q: str, k: int = 5) -> list[str]:
    """Run ``pack`` on a built KG and list the ways it breaks the contract.

    Checks every node, that some node carries a snippet, and, when snippets
    have line spans, that a larger ``context`` widens at least one span.
    A snippet is optional per node, but kgrag's pack serves only nodes that
    carry one, so a KG with source text must give at least one. A KG with no
    source text (connectome) checks ``query`` alone.

    :param kg: A built KG.
    :param q: A query that has hits in this KG.
    :param k: Seed hits.
    :return: One message per problem; empty when the pack conforms.
    """
    narrow, problems = _call(kg, "pack", q, k=k, context=0)
    if narrow is None or problems:
        return problems
    snippets = {n["id"]: n["snippet"] for n in narrow if n.get("snippet")}
    if not snippets:
        return [f"pack({q!r}) returned no node with a snippet"]
    wide, problems = _call(kg, "pack", q, k=k, context=5)
    if wide is None or problems:
        return problems
    spans = {i: (s["start"], s["end"]) for i, s in snippets.items() if s["start"] is not None}
    if spans:
        widened = [
            n["id"]
            for n in wide
            if n["id"] in spans
            and n.get("snippet", {}).get("start") is not None
            and (n["snippet"]["end"] - n["snippet"]["start"])
            > (spans[n["id"]][1] - spans[n["id"]][0])
        ]
        if not widened:
            problems.append("pack: context=5 widened no snippet span over context=0")
    return problems
