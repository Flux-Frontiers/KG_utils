# © 2026 Eric G. Suchanek, PhD — Flux-Frontiers · SPDX-License-Identifier: Elastic-2.0
"""Turn a reader's question into a search plan for one or more diaries.

Diarists write in their own period wording, never name themselves and never use
modern names for events, so "what did Pepys see during the Great Fire of
London?" sits far from Pepys's own entry for 2 September 1666 ("Jane called us
up ... a great fire") in embedding space. The answer model supplies:

* a **date range** for the event the question names;
* a few **phrases in period wording**, searched alongside the question.

The dates are a guess, made before the model has seen an entry, and a wrong
guess used as a filter hides the right day. On 44 questions with known dates
(2026-12-25) the guessed range missed the day 17 times with Qwen3 8B. So the search without dates and the
search inside the guessed dates are woven into one list (:func:`weave`), the
model is shown each entry with **the date it was written**, and it picks the
entries that answer (:func:`pick_diary_entries`). Those days lead the results
(:func:`lead_with`). The right day then reached the first 12 passages for 35 of
the 44 questions, from 24.

What belongs to one worker stays there: the prompts, which name its diarists,
and the diaries a question picks. Both workers run this module, gutenberg_kg
over several diaries and corpus_pepys over one.

Pure functions, standard library only.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

__all__ = [
    "PICK_CANDIDATES",
    "PICK_LEAD",
    "DiaryPlan",
    "lead_with",
    "parse_pick",
    "parse_plan",
    "pick_diary_entries",
    "plan_diary_query",
    "weave",
]

_MAX_QUERIES = 3
_MAX_QUERY_CHARS = 200

#: Entries shown to the model, and how much of each.  Forty entries of 300
#: characters are about 4,500 tokens, inside the smallest worker model's window.
PICK_CANDIDATES = 40
_PICK_CHARS = 300
_MAX_PICKS = 5
#: Places the picked days may take; the rest stay with the woven list, so a
#: wrong pick cannot empty the results.
PICK_LEAD = 8


@dataclass(frozen=True)
class DiaryPlan:
    """What to search the diaries for, and where.

    :param queries: Extra phrases to search alongside the question.
    :param date_from: First day of the range, inclusive, or ``None``.
    :param date_to: Last day of the range, inclusive, or ``None``.
    :param slugs: Diaries to search; empty means all of them.
    """

    queries: tuple[str, ...] = ()
    date_from: date | None = None
    date_to: date | None = None
    slugs: frozenset[str] = field(default_factory=frozenset)

    @property
    def filtered(self) -> bool:
        """Whether the plan narrows the search by date or diarist."""
        return bool(self.date_from or self.date_to or self.slugs)


def _parse_date(value: object) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value.strip()[:10])
    except ValueError:
        return None


def parse_plan(text: str | None, slugs: frozenset[str] = frozenset()) -> DiaryPlan:
    """Read the model's JSON reply into a plan, keeping only what validates.

    Anything malformed is dropped rather than trusted: no JSON gives a plan with
    *slugs* alone, a date that does not parse is ignored, and a range
    that runs backwards is dropped whole.

    :param text: The model's reply, or ``None`` when the call failed.
    :param slugs: The diaries the question names, carried into the plan.
    :returns: The plan.
    """
    data: object = None
    match = re.search(r"\{.*\}", text or "", re.S)
    if match:
        try:
            data = json.loads(match.group(0))
        except ValueError:
            data = None
    if not isinstance(data, dict):
        return DiaryPlan(slugs=slugs)

    raw = data.get("queries")
    queries = tuple(
        q.strip()[:_MAX_QUERY_CHARS]
        for q in (raw if isinstance(raw, list) else [])
        if isinstance(q, str) and q.strip()
    )[:_MAX_QUERIES]
    date_from, date_to = _parse_date(data.get("date_from")), _parse_date(data.get("date_to"))
    if date_from and date_to and date_from > date_to:
        date_from = date_to = None
    return DiaryPlan(queries=queries, date_from=date_from, date_to=date_to, slugs=slugs)


def plan_diary_query(
    synth: Any,
    question: str,
    model: str | None = None,
    *,
    system: str,
    slugs: frozenset[str] = frozenset(),
) -> DiaryPlan:
    """Ask the answer model for a plan; never raises.

    :param synth: A kg_utils text synthesizer with ``complete``.
    :param question: The reader's question.
    :param model: The request's model, so no second model loads.
    :param system: The system prompt. It names the diaries and asks for JSON
        with ``queries``, ``date_from`` and ``date_to``.
    :param slugs: The diaries the question names; empty means all of them.
    :returns: The plan; with *slugs* alone if the model fails.
    """
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    try:
        text = synth.complete(messages, model=model, max_tokens=300, temperature=0.0)
    except Exception as exc:  # noqa: BLE001 -- a plan is an aid, never a failure
        print(f"[query] diary plan failed, plain search: {type(exc).__name__}: {exc}")
        text = None
    return parse_plan(text, slugs)


def weave(plain: list, dated: list, n: int) -> list:
    """Two plain items, then one dated, without repeats.

    :param plain: Items found without a date filter, best first.
    :param dated: Items found inside the guessed dates, best first.
    :param n: Most items to return.
    :returns: The woven list; just ``plain`` when ``dated`` is empty.
    """
    out: list = []
    seen: set = set()
    sources = [iter(plain), iter(plain), iter(dated)]
    while len(out) < n:
        before = len(out)
        for source in sources:
            for item in source:
                if item not in seen:
                    seen.add(item)
                    out.append(item)
                    break
        if len(out) == before:
            break
    return out[:n]


def lead_with(first: list, rest: list, k: int) -> list:
    """Put up to ``PICK_LEAD`` of ``first`` ahead of ``rest``, without repeats.

    :param first: The picked items, best first.
    :param rest: The woven list they were picked from.
    :param k: Most items to return.
    :returns: The final order.
    """
    out: list = []
    for item in [*first[:PICK_LEAD], *rest]:
        if item not in out:
            out.append(item)
    return out[:k]


def parse_pick(text: str | None, count: int) -> list[int]:
    """Read the model's picked ids into positions in the list it was shown.

    :param text: The model's reply, or ``None`` when the call failed.
    :param count: How many entries the model was shown.
    :returns: Zero-based positions, best first, without repeats; empty when
        the reply has no usable ids.
    """
    match = re.search(r"\{.*\}", text or "", re.S)
    try:
        ids = json.loads(match.group(0)).get("ids") if match else None
    except (ValueError, AttributeError):
        ids = None
    out: list[int] = []
    for i in ids if isinstance(ids, list) else []:
        if isinstance(i, int) and not isinstance(i, bool) and 1 <= i <= count and i - 1 not in out:
            out.append(i - 1)
    return out[:_MAX_PICKS]


def pick_diary_entries(
    synth: Any,
    question: str,
    hits: list[dict],
    model: str | None = None,
    *,
    system: str,
    diarists: Mapping[str, str] | None = None,
) -> list[int]:
    """Ask the answer model which of the found entries answer; never raises.

    :param synth: A kg_utils text synthesizer with ``complete``.
    :param question: The reader's question.
    :param hits: Diary hits with ``timestamp`` and ``content``, and ``kg_name``
        when *diarists* is given.
    :param model: The request's model, so no second model loads.
    :param system: The system prompt. It describes the entries and asks for
        JSON with ``ids``.
    :param diarists: Author by ``kg_name``, shown with each entry. Leave it out
        when the worker serves one diary.
    :returns: Positions in ``hits`` of the picked entries, best first; empty
        if the model picks none or fails.
    """
    rows = []
    for i, hit in enumerate(hits, start=1):
        row = {"id": i, "date": str(hit.get("timestamp") or "")[:10]}
        if diarists is not None:
            row["diarist"] = diarists.get(hit.get("kg_name", ""), "")
        row["text"] = " ".join((hit.get("content") or "").split())[:_PICK_CHARS]
        rows.append(json.dumps(row))
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Question: {question}\nEntries:\n" + "\n".join(rows)},
    ]
    try:
        text = synth.complete(messages, model=model, max_tokens=200, temperature=0.0)
    except Exception as exc:  # noqa: BLE001 -- a pick is an aid, never a failure
        print(f"[query] diary pick failed, woven order: {type(exc).__name__}: {exc}")
        text = None
    return parse_pick(text, len(hits))
