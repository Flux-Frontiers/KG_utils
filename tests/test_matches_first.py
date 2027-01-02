"""The shared result order: direct matches ahead of the neighbours they bring."""

from kg_utils.retrieval import matches_first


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
