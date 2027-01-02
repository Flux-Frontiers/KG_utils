"""The result order shared by the KG modules' ``query`` and ``pack``."""

from __future__ import annotations

from typing import Any


def matches_first(hop: int, dist: float, *ties: Any) -> tuple[Any, ...]:
    """Sort key that lists direct matches before the neighbours they bring.

    A neighbour reached by graph expansion inherits the distance of the match
    that reached it. Sorting on distance first therefore puts all of a strong
    match's neighbours ahead of the next match, and a result limit can then
    drop matches the search did find.

    :param hop: Hops from the nearest match; ``0`` for a match itself.
    :param dist: The match's distance to the query; smaller is nearer.
    :param ties: Values that settle equal hops and distances, in order.
    :return: The key; sort ascending.
    """
    return (hop, dist, *ties)
