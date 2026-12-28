"""Tests for kg_utils.retrieval.diary_plan: the model's reply is never trusted."""

from __future__ import annotations

from datetime import date

from kg_utils.retrieval.diary_plan import (
    PICK_CANDIDATES,
    PICK_LEAD,
    DiaryPlan,
    lead_with,
    parse_pick,
    parse_plan,
    pick_diary_entries,
    plan_diary_query,
    weave,
)

FIRE = "what did Pepys see and do during the Great Fire of London?"
GOOD = (
    '{"queries": ["the burning of London", "the fire in the city"], '
    '"date_from": "1666-09-02", "date_to": "1666-09-06"}'
)
PEPYS = frozenset({"pepys-complete"})
SYSTEM = "You turn a question into searches."


class _Synth:
    def __init__(self, reply=None, exc=None):
        self.reply, self.exc, self.calls = reply, exc, []

    def complete(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if self.exc:
            raise self.exc
        return self.reply


def test_good_reply_gives_phrases_dates_and_diarist():
    plan = parse_plan(GOOD, PEPYS)
    assert plan.queries == ("the burning of London", "the fire in the city")
    assert (plan.date_from, plan.date_to) == (date(1666, 9, 2), date(1666, 9, 6))
    assert plan.slugs == PEPYS
    assert plan.filtered


def test_reply_wrapped_in_prose_and_think_tags_still_parses():
    plan = parse_plan(f"<think>hmm</think>Here you go:\n{GOOD}\nDone.")
    assert plan.date_from == date(1666, 9, 2)


def test_garbage_or_none_keeps_only_the_diarist():
    for reply in (None, "", "no json here", "{not json}", "[1, 2]"):
        assert parse_plan(reply, PEPYS) == DiaryPlan(slugs=PEPYS)


def test_bad_dates_are_dropped():
    plan = parse_plan('{"queries": [], "date_from": "September 1666", "date_to": null}')
    assert plan.date_from is None and plan.date_to is None


def test_backwards_range_is_dropped_whole():
    plan = parse_plan('{"date_from": "1667-01-01", "date_to": "1666-01-01"}')
    assert not plan.filtered


def test_queries_are_capped_and_cleaned():
    plan = parse_plan('{"queries": ["a", " ", 3, "b", "c", "d"]}')
    assert plan.queries == ("a", "b", "c")


def test_plan_uses_the_request_model_at_temperature_zero():
    synth = _Synth(GOOD)
    plan_diary_query(synth, FIRE, "Qwen3-8B-MLX-4bit", system=SYSTEM)
    messages, kwargs = synth.calls[0]
    assert messages == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": FIRE},
    ]
    assert kwargs["model"] == "Qwen3-8B-MLX-4bit"
    assert kwargs["temperature"] == 0.0


def test_a_failing_model_never_raises():
    plan = plan_diary_query(_Synth(exc=RuntimeError("down")), FIRE, system=SYSTEM, slugs=PEPYS)
    assert plan == DiaryPlan(slugs=PEPYS)


def test_weave_takes_two_plain_then_one_dated_without_repeats():
    assert weave(["a", "b", "c", "d"], ["x", "b", "y"], 6) == ["a", "b", "x", "c", "d", "y"]
    assert weave(["a", "b"], [], 5) == ["a", "b"]
    assert weave(["a", "b", "c"], ["x"], 2) == ["a", "b"]


def test_lead_with_caps_the_picked_and_keeps_the_rest_in_order():
    first = [f"p{i}" for i in range(PICK_LEAD + 3)]
    out = lead_with(first, ["w0", "p1", "w1"], PICK_LEAD + 2)
    assert out == [*first[:PICK_LEAD], "w0", "w1"]


def test_parse_pick_keeps_only_ids_that_were_shown():
    assert parse_pick('<think>x</think>{"ids": [2, 9, 2, "3", 0, true, 1]}', 3) == [1, 0]
    for reply in (None, "", "none of them", '{"ids": "2"}', "{bad"):
        assert parse_pick(reply, 3) == []


HITS = [
    {
        "kg_name": "pepys-complete",
        "timestamp": "1660-10-13T00:00:00",
        "content": "I went  out\nto Charing Cross",
    },
    {"kg_name": "evelyn-volume-1", "timestamp": None, "content": ""},
]


DIARISTS = {"pepys-complete": "Samuel Pepys", "evelyn-volume-1": "John Evelyn"}


def _shown(synth: _Synth) -> list[str]:
    """The entry lines of the one pick prompt that was sent."""
    return synth.calls[0][0][1]["content"].split("Entries:\n")[1].splitlines()


def test_pick_shows_each_entry_with_its_date_and_diarist():
    synth = _Synth('{"ids": [1]}')
    picked = pick_diary_entries(
        synth, "Harrison?", HITS, "Qwen3-8B-MLX-4bit", system=SYSTEM, diarists=DIARISTS
    )
    assert picked == [0]
    assert _shown(synth) == [
        '{"id": 1, "date": "1660-10-13", "diarist": "Samuel Pepys", '
        '"text": "I went out to Charing Cross"}',
        '{"id": 2, "date": "", "diarist": "John Evelyn", "text": ""}',
    ]
    messages, kwargs = synth.calls[0]
    assert messages[0]["content"] == SYSTEM
    assert kwargs["model"] == "Qwen3-8B-MLX-4bit"
    assert kwargs["temperature"] == 0.0


def test_a_single_diary_worker_shows_no_diarist():
    synth = _Synth('{"ids": []}')
    assert pick_diary_entries(synth, "Harrison?", HITS, system=SYSTEM) == []
    assert _shown(synth)[0] == (
        '{"id": 1, "date": "1660-10-13", "text": "I went out to Charing Cross"}'
    )


def test_a_failing_pick_never_raises():
    synth = _Synth(exc=RuntimeError("down"))
    assert pick_diary_entries(synth, "x", HITS, system=SYSTEM) == []


def test_the_picked_days_leave_room_for_the_woven_list():
    assert PICK_LEAD < PICK_CANDIDATES
