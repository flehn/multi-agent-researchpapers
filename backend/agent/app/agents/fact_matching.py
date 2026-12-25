"""Find which facts and passages of other papers belong together with the facts of a new paper.

1. Search: for every new fact, similar facts and similar passages from other papers.
2. Score: the decision model says for each pair whether both address the same question.
3. Share: every new fact gets its best matches in turn, so none is crowded out by the others.

The same model also compares finished statements, so that a combined fact is one
comparison and does not repeat another.
If the decision model fails, the search ranking decides and nothing is treated as a repeat.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import Counter
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.agents.fact_intro_check import noul

if TYPE_CHECKING:
    from paper_core.feed import FactStore, PaperFact

    from app.agents.decisions import DecisionService
    from app.loop.working_memory import SharedWorkingMemory

logger = logging.getLogger("app.fact_matching")

FACT_HITS_PER_FACT = 15
PASSAGE_HITS_PER_FACT = 6
MAX_RELATED_FACTS = 12
MAX_RELATED_PASSAGES = 6
MAX_FACTS_PER_OTHER_PAPER = 3
PASSAGE_CHARS = 900
# Set on 45 fact pairs and 38 statement pairs from the live library that were read by hand.
SAME_QUESTION_ABOVE = 0.5
# Two combined facts about the same papers: showing the same thing twice is the main risk.
REPEATS_ABOVE = 0.14
# A fact from one paper is hidden behind a combined one only if that clearly includes it.
INCLUDED_ABOVE = 0.6
# The paper that was just added must not show its own fact next to a combined one that repeats it, even
# if a detail is missing there. Set on the 70 newest papers: the pairs above it state the same result.
REPEATS_OWN_ABOVE = 0.75
# Below this, a combined fact is a list of loosely related results. Set on 37 combined facts.
ONE_QUESTION_ABOVE = 0.22
# Asked per paper, set on 35 judged facts. Below the first, a paper only cites the result of others.
OWN_RESULT_ABOVE = 0.3
CONTRADICTS_ABOVE = 0.5
# A paper is unused if both questions about it score lower. Set on 220 listed papers of 88 facts and
# 88 papers on the same topic that were added on purpose: 2 listed (both unused) and 81 added are below.
USED_ABOVE = 0.3
# Up to three such steps, each tried twice, must fit the worker timeout next to the writing steps.
DECISION_TIMEOUT_SECONDS = 8.0
LOOKUP_CONCURRENCY = 8


def all_papers(fact: PaperFact) -> set[str]:
    """Every paper a fact rests on, including those that disagree."""
    return {fact.paper_id, *fact.supporting_paper_ids, *fact.contradicting_paper_ids}


def is_current(fact: PaperFact) -> bool:
    return fact.fact_status != "superseded" and fact.verification_status != "rejected"


@dataclass
class RelatedEvidence:
    """What the writer of combined facts gets to see, and which new facts each item belongs to."""

    facts: list[PaperFact] = field(default_factory=list)
    passages: list[dict[str, Any]] = field(default_factory=list)
    # Current combined facts that were found, chosen or not: a new one must not repeat them.
    combined_facts: list[PaperFact] = field(default_factory=list)
    # fact_id or passage number -> ids of the new facts that address the same question
    matches: dict[str | int, list[str]] = field(default_factory=dict)
    candidate_count: int = 0

    @property
    def paper_ids(self) -> set[str]:
        return {f.paper_id for f in self.facts} | {str(p["paper_id"]) for p in self.passages}


def share_fairly[K: Hashable](
    scores: Mapping[str, Mapping[K, float]],
    *,
    limit: int,
    above: float,
    paper_of: Mapping[K, str],
    per_paper: int,
) -> list[K]:
    """Let every new fact pick its best remaining candidate in turn until ``limit`` is reached."""
    queues = [
        [key for key, score in sorted(row.items(), key=lambda item: -item[1]) if score >= above]
        for row in scores.values()
    ]
    chosen: list[K] = []
    papers: Counter[str] = Counter()
    while len(chosen) < limit and any(queues):
        for queue in queues:
            while queue:
                key = queue.pop(0)
                if key in chosen or papers[paper_of[key]] >= per_paper:
                    continue
                chosen.append(key)
                papers[paper_of[key]] += 1
                break
            if len(chosen) == limit:
                break
    return chosen


def _same_question(kind: str, title: str, text: str) -> dict[str, Any]:
    return {
        "type": "noul",
        "instructions": f'{kind} from another paper, "{title}": "{text}"\n'
        "Do this and the NEW FACT address the same specific question, so that one short statement "
        "could compare or combine their results?",
        "criteria": {
            "true_description": "Both report on the same effect, relationship, method or quantity. "
            "Their results may agree, disagree or refine each other.",
            "false_description": "They only share a topic, a term or a field, or answer different "
            "questions about it.",
        },
    }


async def _score_pairs[K: Hashable](
    new_facts: Sequence[PaperFact],
    questions: Mapping[str, Mapping[K, dict[str, Any]]],
    decision_service: DecisionService | None,
) -> dict[str, dict[K, float]] | None:
    """One call per new fact. ``None`` means the decision model could not be used."""
    if decision_service is None:
        return None

    async def _score(fact: PaperFact) -> dict[K, float]:
        keys = list(questions[fact.fact_id])
        if not keys:
            return {}
        answers = await decision_service.answer_questions(
            state=[f'NEW FACT from "{fact.paper_title}": "{fact.claim_text}"'],
            questions={f"q{i}": questions[fact.fact_id][key] for i, key in enumerate(keys)},
            timeout_s=DECISION_TIMEOUT_SECONDS,
        )
        return {key: noul(answers[f"q{i}"]) for i, key in enumerate(keys)}

    try:
        rows = await asyncio.gather(*(_score(fact) for fact in new_facts))
    except Exception as exc:  # combining facts is a side effect: fall back to the search ranking
        logger.warning("Scoring related facts failed: %s: %s", type(exc).__name__, exc)
        return None
    return {fact.fact_id: row for fact, row in zip(new_facts, rows, strict=True)}


async def find_related_evidence(
    *,
    new_paper_id: str,
    new_facts: Sequence[PaperFact],
    paper_store: Any,
    fact_store: FactStore,
    decision_service: DecisionService | None,
    wm: SharedWorkingMemory | None = None,
) -> RelatedEvidence:
    """Search, score and fairly choose the facts and passages that may be combined."""
    search = getattr(paper_store, "asearch_memory", None)
    if not callable(search) or not new_facts:
        return RelatedEvidence()
    started = time.perf_counter()

    async def _hits(fact: PaperFact, chunk_type: str, count: int) -> list[Any]:
        try:
            return list(
                await search(
                    f"{fact.claim_text} {fact.plain_description}".strip(),
                    max_search_results=count,
                    mode="hybrid",
                    excluded_paper_ids=[new_paper_id],
                    chunk_types=[chunk_type],
                    trace_source="fact_synthesis",
                    record_trace=False,
                )
                or []
            )
        except Exception as exc:
            logger.warning("Search for related %s failed: %s", chunk_type, exc)
            return []

    fact_hits, passage_hits = await asyncio.gather(
        asyncio.gather(*(_hits(f, "verified_fact", FACT_HITS_PER_FACT) for f in new_facts)),
        asyncio.gather(*(_hits(f, "page", PASSAGE_HITS_PER_FACT) for f in new_facts)),
    )

    # The index can lag behind, so read the current facts: one direct lookup per paper found.
    def _meta(hit: Any) -> dict[str, Any]:
        return getattr(hit, "metadata", None) or {}

    paper_ids = {str(_meta(h).get("paper_id") or "") for hits in fact_hits for h in hits} - {""}
    gate = asyncio.Semaphore(LOOKUP_CONCURRENCY)

    async def _facts_of(paper_id: str) -> list[PaperFact]:
        async with gate:
            try:
                facts = await asyncio.to_thread(fact_store.list_facts_for_paper, paper_id)
            except Exception as exc:
                logger.warning("Could not read the facts of %s: %s", paper_id, exc)
                return []
        return [f for f in facts if is_current(f)]

    stored = await asyncio.gather(*(_facts_of(pid) for pid in sorted({*paper_ids, new_paper_id})))
    current = {f.fact_id: f for facts in stored for f in facts}
    # A paper that is processed again must not repeat its own earlier combined facts either.
    own_combined = [
        f for f in current.values() if f.paper_id == new_paper_id and len(all_papers(f)) > 1
    ]

    fact_ranks: dict[str, dict[str, float]] = {}
    passage_ranks: dict[str, dict[int, float]] = {}
    passages: list[dict[str, Any]] = []
    numbers: dict[tuple[str, int, str], int] = {}
    for new_fact, f_hits, p_hits in zip(new_facts, fact_hits, passage_hits, strict=True):
        # Without the decision model the rank in the search is the only order there is.
        found = [str(_meta(hit).get("fact_id") or "") for hit in f_hits]
        found += [f.fact_id for f in own_combined]
        fact_ranks[new_fact.fact_id] = {
            fid: 1.0 / rank for rank, fid in enumerate(dict.fromkeys(found), 1) if fid in current
        }
        row = passage_ranks.setdefault(new_fact.fact_id, {})
        for rank, hit in enumerate(p_hits, 1):
            meta = _meta(hit)
            pid = str(meta.get("paper_id") or "")
            text = str(getattr(hit, "content", None) or getattr(hit, "text", None) or "")
            text = " ".join(text.split())[:PASSAGE_CHARS]
            if not pid or not text:
                continue
            page = int(meta.get("page_number") or 1)
            number = numbers.setdefault((pid, page, text[:80]), len(passages))
            if number == len(passages):
                passages.append(
                    {
                        "paper_id": pid,
                        "title": str(meta.get("title") or pid),
                        "page_number": page,
                        "text": text,
                    }
                )
            row.setdefault(number, 1.0 / rank)

    questions: dict[str, dict[str | int, dict[str, Any]]] = {
        new_fact.fact_id: {
            **{
                fid: _same_question("Fact", current[fid].paper_title, current[fid].claim_text)
                for fid in fact_ranks[new_fact.fact_id]
            },
            **{
                n: _same_question("Passage", passages[n]["title"], passages[n]["text"])
                for n in passage_ranks[new_fact.fact_id]
            },
        }
        for new_fact in new_facts
    }
    scores = await _score_pairs(new_facts, questions, decision_service)
    above = SAME_QUESTION_ABOVE
    if scores is None:
        above = 0.0
        scores = {fid: {**fact_ranks[fid], **passage_ranks[fid]} for fid in fact_ranks}

    fact_scores = {
        fid: {k: s for k, s in row.items() if isinstance(k, str)} for fid, row in scores.items()
    }
    passage_scores = {
        fid: {k: s for k, s in row.items() if isinstance(k, int)} for fid, row in scores.items()
    }
    chosen_facts = share_fairly(
        fact_scores,
        limit=MAX_RELATED_FACTS,
        above=above,
        paper_of={fid: f.paper_id for fid, f in current.items()},
        per_paper=MAX_FACTS_PER_OTHER_PAPER,
    )
    chosen_passages = share_fairly(
        passage_scores,
        limit=MAX_RELATED_PASSAGES,
        above=above,
        paper_of={n: str(p["paper_id"]) for n, p in enumerate(passages)},
        per_paper=2,
    )
    matches: dict[str | int, list[str]] = {
        key: [fid for fid, row in scores.items() if row.get(key, -1.0) >= above]
        for key in chosen_facts
    }
    matches |= {
        index: [fid for fid, row in scores.items() if row.get(n, -1.0) >= above]
        for index, n in enumerate(chosen_passages)
    }
    found_ids = {fid for row in fact_ranks.values() for fid in row}
    result = RelatedEvidence(
        facts=[current[fid] for fid in chosen_facts],
        passages=[passages[n] for n in chosen_passages],
        combined_facts=[current[fid] for fid in found_ids if len(all_papers(current[fid])) > 1],
        matches=matches,
        candidate_count=len(found_ids) + len(passages),
    )
    if wm is not None:
        wm.record_trace(
            "fact_synthesizer",
            "tool",
            "RelatedFactScoring",
            paper_id=new_paper_id,
            candidates=result.candidate_count,
            chosen_facts=len(result.facts),
            chosen_passages=len(result.passages),
            matches_per_new_fact=[
                sum(score >= above for score in scores[f.fact_id].values()) for f in new_facts
            ],
            scored_by="decision_model" if above > 0 else "search_rank",
            latency_ms=round((time.perf_counter() - started) * 1000, 1),
        )
    return result


async def find_loose_lists(
    combined: Sequence[PaperFact], decision_service: DecisionService | None
) -> set[str]:
    """Ids of combined facts whose results do not belong to one common question."""
    if decision_service is None or not combined:
        return set()
    try:
        answers = await decision_service.answer_questions(
            state=["Judge statements that combine findings from several research papers."],
            questions={
                fact.fact_id: {
                    "type": "noul",
                    "instructions": f'STATEMENT: "{fact.claim_text}"\n'
                    "Do all results in the STATEMENT answer one and the same question?",
                    "criteria": {
                        "true_description": "Every result is part of one comparison or supports "
                        "one conclusion.",
                        "false_description": "It lists results that answer different questions, "
                        "use different measures or are only related by topic.",
                    },
                }
                for fact in combined
            },
            timeout_s=DECISION_TIMEOUT_SECONDS,
        )
        return {f.fact_id for f in combined if noul(answers[f.fact_id]) < ONE_QUESTION_ABOVE}
    except Exception as exc:
        logger.warning("Checking combined facts failed: %s: %s", type(exc).__name__, exc)
        return set()


async def check_sources(
    claim: str, evidence_docs: Sequence[Mapping[str, Any]], decision_service: DecisionService | None
) -> tuple[str, set[str]]:
    """Check a combined claim against one paper at a time.

    Returns "" or the reason to drop the claim, and the ids of papers it reports nothing from.
    Read together, papers hide three mistakes: a result credited to the wrong paper, a review that
    only cites the other paper but is counted as a second study, and a paper that is only listed.
    """
    docs = [doc for doc in evidence_docs if str(doc.get("text") or "").strip()]
    if decision_service is None or not docs:
        return "", set()

    async def _ask(doc: Mapping[str, Any]) -> tuple[float, float, float]:
        answers = await decision_service.answer_questions(
            state=[f'PAPER "{doc["title"]}":\n{doc["text"]}'],
            questions={
                "contradicts": {
                    "type": "noul",
                    "instructions": f'STATEMENT about several papers: "{claim}"\n'
                    "Look only at the parts of the STATEMENT that describe the study in this PAPER. "
                    "Does the PAPER contradict any of them?",
                    "criteria": {
                        "true_description": "A number, a direction, a condition, a method or a "
                        "setting in those parts differs from what the paper reports.",
                        "false_description": "Those parts match the paper. Parts about other papers "
                        "do not count.",
                    },
                },
                "own_result": {
                    "type": "noul",
                    "instructions": f'STATEMENT: "{claim}"\nDoes this PAPER report own data, an own '
                    "analysis or an own argument for its part of the STATEMENT?",
                    "criteria": {
                        "true_description": "The authors did the study, the analysis or the "
                        "reasoning themselves, or pooled several studies.",
                        "false_description": "The paper only cites a result of someone else for it.",
                    },
                },
                "reports": {
                    "type": "noul",
                    "instructions": f'STATEMENT: "{claim}"\nDoes any part of the STATEMENT report a '
                    "result, method or argument of the study in this PAPER?",
                    "criteria": {
                        "true_description": "At least one part of the statement describes what this "
                        "paper found, did or argues.",
                        "false_description": "Every part of the statement describes other studies, "
                        "even if this paper is about the same topic.",
                    },
                },
                "needed": {
                    "type": "noul",
                    "instructions": f'STATEMENT: "{claim}"\nThe STATEMENT combines several papers. '
                    "Would it lose a result if this PAPER were taken off the list of sources?",
                    "criteria": {
                        "true_description": "A result, number or argument in the statement comes "
                        "from this paper.",
                        "false_description": "Everything in the statement comes from other papers; "
                        "this one only covers the same topic.",
                    },
                },
            },
            timeout_s=DECISION_TIMEOUT_SECONDS,
        )
        used = max(noul(answers["reports"]), noul(answers["needed"]))
        return noul(answers["contradicts"]), noul(answers["own_result"]), used

    try:
        scores = await asyncio.gather(*(_ask(doc) for doc in docs))
    except Exception as exc:  # the claim check that follows still decides
        logger.warning("Checking single papers failed: %s: %s", type(exc).__name__, exc)
        return "", set()
    unused = {
        str(doc["paper_id"])
        for doc, (_, _, used) in zip(docs, scores, strict=True)
        if used < USED_ABOVE
    }
    if any(contradicts >= CONTRADICTS_ABOVE for contradicts, _, _ in scores):
        return "contradicts_paper", unused
    own = sum(result >= OWN_RESULT_ABOVE and used >= USED_ABOVE for _, result, used in scores)
    unread = len(evidence_docs) - len(docs)
    return "" if own + unread >= 2 else "not_independent", unused


async def _told_by(
    pairs: Sequence[tuple[str, str]], decision_service: DecisionService | None
) -> list[float]:
    """For each ``(statement, other)``: how likely ``other`` already tells what ``statement`` says."""
    if decision_service is None or not pairs:
        return [0.0] * len(pairs)
    questions = {
        f"q{i}": {
            "type": "noul",
            "instructions": f'STATEMENT A: "{other}"\nSTATEMENT B: "{statement}"\n'
            "Does a reader who knows STATEMENT A already know the finding of STATEMENT B?",
            "criteria": {
                "true_description": "Statement A reports the same finding as statement B. At most "
                "small details are missing.",
                "false_description": "Statement B reports a result, a comparison or a condition "
                "that statement A does not mention.",
            },
        }
        for i, (statement, other) in enumerate(pairs)
    }
    try:
        answers = await decision_service.answer_questions(
            state=["Compare statements about research findings."],
            questions=questions,
            timeout_s=DECISION_TIMEOUT_SECONDS,
        )
        return [noul(answers[f"q{i}"]) for i in range(len(pairs))]
    except Exception as exc:  # a possible repeat is better than losing a fact
        logger.warning("Comparing statements failed: %s: %s", type(exc).__name__, exc)
        return [0.0] * len(pairs)


async def _repeats_card(
    pairs: Sequence[tuple[str, str]], decision_service: DecisionService | None
) -> list[float]:
    """For each pair of statements: how likely a reader feels that one card repeats the other."""
    if decision_service is None or not pairs:
        return [0.0] * len(pairs)
    questions = {
        f"q{i}": {
            "type": "noul",
            "instructions": f'CARD A: "{first}"\nCARD B: "{second}"\n'
            "Both cards come from the same paper. Would a reader feel that the second card repeats "
            "the first, because both report the same test in the same group?",
            "criteria": {
                "true_description": "Both compare the same things in the same group. They restate "
                "one result, or give closely related outcomes of that one comparison, so one "
                "sentence could report both.",
                "false_description": "They answer different questions: another comparison, group, "
                "condition or cause, or an outcome of a clearly different kind, such as safety "
                "instead of benefit or cost instead of accuracy.",
            },
        }
        for i, (first, second) in enumerate(pairs)
    }
    try:
        answers = await decision_service.answer_questions(
            state=["Compare fact cards made from one research paper."],
            questions=questions,
            timeout_s=DECISION_TIMEOUT_SECONDS,
        )
        return [noul(answers[f"q{i}"]) for i in range(len(pairs))]
    except Exception as exc:  # a possible repeat is better than losing a fact
        logger.warning("Comparing cards failed: %s: %s", type(exc).__name__, exc)
        return [0.0] * len(pairs)


async def _says_the_same(
    pairs: Sequence[tuple[PaperFact, PaperFact]], decision_service: DecisionService | None
) -> list[bool]:
    texts = [(a.claim_text, b.claim_text) for a, b in pairs]
    scores = await _told_by([*texts, *((b, a) for a, b in texts)], decision_service)
    half = len(pairs)
    return [max(scores[i], scores[half + i]) >= REPEATS_ABOVE for i in range(half)]


async def find_repeats(
    new: Sequence[PaperFact],
    existing: Sequence[PaperFact],
    decision_service: DecisionService | None,
) -> set[str]:
    """Ids of new combined facts that say the same as another one and add no paper to it."""
    pairs = [
        (fact, other)
        for index, fact in enumerate(new)
        for other in (*existing, *new[:index], *new[index + 1 :])
        if all_papers(fact) <= all_papers(other)
        # Two new facts on the same papers: only the later one can be the repeat.
        and (other not in new[index + 1 :] or all_papers(fact) != all_papers(other))
    ]
    same = await _says_the_same(pairs, decision_service)
    return {fact.fact_id for (fact, _), repeat in zip(pairs, same, strict=True) if repeat}


async def find_replaced(
    combined: Sequence[PaperFact],
    single_facts: Sequence[PaperFact],
    older_combined: Sequence[PaperFact],
    decision_service: DecisionService | None,
) -> dict[str, list[str]]:
    """For each new combined fact, the ids of current facts a reader no longer needs.

    An older combined fact is replaced only if the new one covers all of its papers. A single fact of
    the paper that was just added is also replaced if the combined one repeats it.
    """
    singles = [
        (old, new) for new in combined for old in single_facts if old.paper_id in all_papers(new)
    ]
    older = [
        (old, new) for new in combined for old in older_combined if all_papers(old) <= all_papers(new)
    ]
    own = [(old, new) for old, new in singles if old.paper_id == new.paper_id]
    single_scores, own_scores, older_same = await asyncio.gather(
        _told_by([(old.claim_text, new.claim_text) for old, new in singles], decision_service),
        _repeats_card([(new.claim_text, old.claim_text) for old, new in own], decision_service),
        _says_the_same(older, decision_service),
    )
    replaced: dict[str, list[str]] = {fact.fact_id: [] for fact in combined}
    taken: set[str] = set()
    hits = [
        *(pair for pair, same in zip(older, older_same, strict=True) if same),
        *(p for p, score in zip(singles, single_scores, strict=True) if score >= INCLUDED_ABOVE),
        *(p for p, score in zip(own, own_scores, strict=True) if score >= REPEATS_OWN_ABOVE),
    ]
    for old, new in hits:
        if old.fact_id not in taken:
            taken.add(old.fact_id)
            replaced[new.fact_id].append(old.fact_id)
    return replaced
