"""5-stage + temporal adversarial fact-challenging engine (Stages 3A, 3B, 3C, 4A, 4B, 5).

Separates two orthogonal axes of trust on every ``PaperFact``:
1. Source fidelity (``verification_status``): verified against the source PDF/XML in Stage 2.
2. Epistemic robustness (``challenge_status``): stress-tested against both internal library
   papers (Stage 3A) and external scholarly literature via free deterministic APIs (Stage 3B),
   batch-screened with zero-output-token ``gemini-decision-2`` (Stage 3C), adjudicated for
   comparative rigor with structured JSON (Stage 4A), and grounded against challenger text
   via ``gemini-decision-2`` (Stage 4B).

Late-arriving evidence is handled in two ways:
- Event-driven bidirectional check: when any new paper enters the library, its findings
  adversarially query older facts in ``FACT#GLOBAL`` and append ``trigger="new_library_paper"``
  challenges.
- Temporal delta sweeper: ``check_fact_external_deltas`` uses ``$0``-LLM OpenAlex/Crossref
  date-filtered forward-citation and retraction checks so Stage 3C/4 only runs when new
  world literature actually appears.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from datetime import UTC, datetime
from difflib import SequenceMatcher
from typing import Any

import httpx
from paper_core.card_text import NO_DASHES_RULE, without_em_dashes
from paper_core.feed import (
    ChallengeCheckLog,
    ChallengeScope,
    ChallengeStatus,
    ChallengeTier,
    ChallengeTrigger,
    FactChallengeEntry,
    FactStore,
    FactWatchEntry,
    PaperFact,
    format_short_citation,
    truncate_at_word_boundary,
)
from paper_core.models import PaperDocument, _normalize_study_design
from pydantic import BaseModel, Field

from app.agents.decisions import DecisionService
from app.agents.fact_extractor import _call_structured_json_llm
from app.agents.models import ModelProviderFactory
from app.config import Settings
from app.loop.working_memory import SharedWorkingMemory

logger = logging.getLogger("app.fact_challenger")

FACT_CHALLENGER_AGENT_NAME = "fact_challenger"

HIGH_TIER_REFRESH_DAYS = 30
STANDARD_TIER_REFRESH_DAYS = 90
MAX_CHALLENGES_PER_FACT = 6
MAX_CHALLENGE_HISTORY = 10
MAX_SCREENING_CANDIDATES = 16
MAX_ADJUDICATION_CANDIDATES = 6
DEFAULT_TENSION_MIN_PROB = 0.40
CHALLENGE_GROUNDING_REJECT_THRESHOLD = 0.35

_DOI_PREFIX_RE = re.compile(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", re.IGNORECASE)
_PREPRINT_HOSTS = (
    "arxiv.org",
    "biorxiv.org",
    "medrxiv.org",
    "openrxiv",
    "ssrn.com",
    "researchsquare.com",
    "preprints.org",
    "osf.io",
)

FACT_CHALLENGE_ADJUDICATION_SYSTEM_PROMPT = (
    "You are a rigorous, fair scientific referee stress-testing an extracted research claim against "
    "candidate counter-evidence, boundary-condition studies, methodological critiques, or newer consensus.\n\n"
    "Core Scientific Referee Rules:\n"
    "1. **Anti-overcorrection (CRITICAL)**: NEVER blindly overturn a strong claim just because a single "
    "small trial, observational paper, or unreviewed preprint disagrees. Explicitly weigh:\n"
    "   - Study design hierarchy: `meta_analysis` > `causal_experiment` (RCT) > `quasi_experimental` > "
    "`correlational` > `real_world_experiment` / `benchmark_simulation` / `theoretical_review` / `qualitative_case_study`.\n"
    "   - Sample size (`n` / trial count), peer-reviewed vs. preprint status, recency, and whether the "
    "challenger actually tests the SAME endpoint/question or a DIFFERENT outcome/population.\n"
    "2. **Only emit genuine challenges**: Ignore candidates that are off-topic OR merely corroborate/repeat "
    "the target claim without adding contradiction, critique, boundary limits, or conflicting nuance. "
    "If NO candidate genuinely challenges or nuances the claim, return `{\"challenge_status\": \"robust\", "
    "\"challenges\": [], \"reconciled_takeaway\": \"\"}`.\n"
    "3. **Classify every genuine challenge accurately (`challenge_type`)**:\n"
    "   - `direct_contradiction`: Tests the SAME question & endpoint and reaches an opposing conclusion "
    "(e.g., continuous dose-response up to 3.5 g/kg/day vs. hard plateau at 1.62 g/kg/day).\n"
    "   - `methodological_critique`: Directly questions the statistical model, breakpoint assumptions, "
    "measurement instrument, confounding, or analytical validity.\n"
    "   - `scope_boundary`: Original claim holds in condition/population A, but shifts in condition B "
    "(e.g., caloric deficit, injury/immobilization, elite athletes, older adults).\n"
    "   - `different_outcome`: Does NOT refute the original endpoint, but shows meaningful benefits/risks "
    "on a different outcome (e.g., fat-mass loss even when FFM gain is similar).\n"
    "   - `newer_consensus`: Broader or more recent consensus statement / scoping review / meta-analysis "
    "updating the recommended range.\n"
    "   - `integrity_alert`: Source paper retraction, erratum, or formal expression of concern.\n"
    "4. **Classify overall `challenge_status`**:\n"
    "   - `robust`: Challenged with no credible contradiction or meaningful scope exception found.\n"
    "   - `nuanced`: Original finding holds in its core scope, but meaningful `scope_boundary`, "
    "`different_outcome`, or `newer_consensus` context bounds how broadly it applies.\n"
    "   - `contested`: At least one credible `comparable` or `stronger` `direct_contradiction` or major "
    "`methodological_critique` conflicts on the same core question.\n"
    "   - `weakened`: Overturned by a decisively stronger newer consensus/meta-analysis or an `integrity_alert`.\n"
    "5. **Strict grounding**: Copy `candidate_id` verbatim from the input candidates. Every `why_it_challenges` "
    "and `evidence_snippet` MUST be strictly faithful to the provided candidate text/abstract (never invent "
    "numbers, sample sizes, or contradictions not present in the snippet).\n"
    "6. **Plain-English synthesis (`reconciled_takeaway`)**: Whenever `challenge_status` is `nuanced`, "
    "`contested`, or `weakened`, write 1–2 crisp, balanced everyday sentences synthesizing BOTH sides "
    "(e.g., '~1.6 g/kg/day is a solid practical floor rather than a proven hard ceiling; larger spline "
    "models and athlete/deficit studies suggest smaller but nonzero benefits at higher intakes').\n"
    f"7. {NO_DASHES_RULE}\n"
    "8. Return STRICT JSON ONLY, no prose or markdown fences outside JSON."
)


class FactChallengeResult(BaseModel):
    """Outcome of running the adversarial challenge workflow on a single PaperFact."""

    fact: PaperFact
    previous_status: ChallengeStatus
    new_status: ChallengeStatus
    candidates_scanned: int = 0
    candidates_shortlisted: int = 0
    new_challenges_added: int = 0
    retraction_detected: bool = False
    used_external_search: bool = False
    screening_latency_ms: int = 0


class PaperChallengeBatchResult(BaseModel):
    """Summary of challenging facts for a paper (both its own facts and older impacted facts)."""

    paper_id: str
    facts_checked: int = 0
    facts_updated: int = 0
    existing_facts_challenged: int = 0
    updated_fact_ids: list[str] = Field(default_factory=list)
    external_facts_queued: list[str] = Field(default_factory=list)
    summaries: list[dict[str, Any]] = Field(default_factory=list)


def _clean_doi(raw: str | None) -> str:
    if not raw:
        return ""
    return _DOI_PREFIX_RE.sub("", str(raw).strip()).strip(" .;,/)").lower()


def _norm_title_key(title: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def _is_same_work(paper_title: str, found_title: str | None, *, searched_by_title: bool) -> bool:
    """Check that an OpenAlex hit is the fact's own paper.

    A title search returns the nearest paper even when ours is not indexed, so it needs a full
    match. A lookup by stored DOI or id only has to be plausible, because titles are often edited.
    """
    ours = _norm_title_key(paper_title)
    found = re.sub(r"^(?:retracted(?: article)?|withdrawn) ", "", _norm_title_key(found_title))
    if not ours or not found:
        return not searched_by_title
    shorter, longer = sorted((ours, found), key=len)
    if ours == found or (len(shorter.split()) >= 4 and longer.startswith(shorter + " ")):
        return True
    if searched_by_title:
        return False
    return shorter in longer or SequenceMatcher(None, ours, found).ratio() >= 0.6


def _reconstruct_openalex_abstract(inverted_index: Any) -> str:
    """Reconstruct readable abstract text from OpenAlex's ``abstract_inverted_index``."""
    if not isinstance(inverted_index, dict) or not inverted_index:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inverted_index.items():
        if not isinstance(idxs, list):
            continue
        for pos in idxs:
            if isinstance(pos, int) and pos >= 0:
                positions.append((pos, str(word)))
    if not positions:
        return ""
    positions.sort(key=lambda item: item[0])
    return truncate_at_word_boundary(" ".join(w for _, w in positions), 1500)


def _infer_challenge_tier(fact: PaperFact) -> ChallengeTier:
    if fact.falsifiability and fact.falsifiability.challenge_tier in {"high", "standard", "low"}:
        return fact.falsifiability.challenge_tier
    if fact.evidence_rating >= 4 or fact.proves_causation or fact.study_design == "meta_analysis":
        return "high"
    if fact.evidence_rating <= 2 and fact.study_design in {"qualitative_case_study", "correlational"}:
        return "low"
    return "standard"


def compute_next_challenge_after_ms(
    fact: PaperFact,
    *,
    now_ms: int | None = None,
) -> int | None:
    """Compute the next temporal delta-sweep timestamp based on claim volatility tier."""
    if fact.fact_status == "superseded" or fact.verification_status == "rejected":
        return None
    tier = _infer_challenge_tier(fact)
    if tier == "low":
        return None
    base = now_ms if now_ms is not None else int(time.time() * 1000)
    days = HIGH_TIER_REFRESH_DAYS if tier == "high" else STANDARD_TIER_REFRESH_DAYS
    return base + days * 86_400_000


def build_adversarial_queries(fact: PaperFact) -> list[str]:
    """Return 2-3 counter-evidence search queries from FalsifiabilityFrame or deterministic heuristics."""
    queries: list[str] = []
    seen: set[str] = set()

    def _add(q: str) -> None:
        cleaned = " ".join((q or "").split()).strip()[:180]
        key = cleaned.lower()
        if len(cleaned) >= 10 and key not in seen:
            seen.add(key)
            queries.append(cleaned)

    if fact.falsifiability and fact.falsifiability.adversarial_queries:
        for q in fact.falsifiability.adversarial_queries[:3]:
            _add(q)

    # Deterministic fallback / supplement so legacy facts without FalsifiabilityFrame still challenge cleanly.
    topic_str = " ".join(fact.topics[:3]).strip()
    core_words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-/\.]{2,}", fact.claim_text or "")
    core_snippet = " ".join(core_words[:12]).strip()
    if len(queries) < 2 and core_snippet:
        _add(f"{core_snippet} conflicting meta-analysis dose-response no plateau")
    if len(queries) < 3 and (topic_str or core_snippet):
        _add(f"{topic_str or core_snippet} no significant effect limitation exception critique")
    return queries[:3]


def _openalex_work_to_candidate(
    work: dict[str, Any],
    *,
    source_label: str,
    idx: int,
) -> dict[str, Any] | None:
    title = str(work.get("title") or "").strip()
    if not title:
        return None
    abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
    if not abstract:
        # Still allow high-signal reviews/meta-analyses or citing papers even if abstract is absent
        concepts = ", ".join(
            str(c.get("display_name") or "")
            for c in (work.get("topics") or work.get("concepts") or [])[:4]
            if isinstance(c, dict)
        )
        abstract = f"Title: {title}. Topics: {concepts}." if concepts else f"Title: {title}."

    ids = work.get("ids") or {}
    doi = _clean_doi(ids.get("doi") or work.get("doi"))
    oa_id = str(work.get("id") or "").rsplit("/", 1)[-1]
    year = work.get("publication_year")
    pub_year = int(year) if isinstance(year, int) and 1900 <= year <= 2100 else None

    authors: list[str] = []
    for auth in (work.get("authorships") or [])[:5]:
        if isinstance(auth, dict):
            author_obj = auth.get("author") or {}
            name = str(author_obj.get("display_name") or "").strip()
            if name:
                authors.append(name)

    primary_loc = work.get("primary_location") or {}
    src_obj = primary_loc.get("source") if isinstance(primary_loc, dict) else {}
    venue = str(src_obj.get("display_name") or "").strip() if isinstance(src_obj, dict) else ""

    oa_info = work.get("open_access") or {}
    best_oa = work.get("best_oa_location") or {}
    oa_url = str(
        (best_oa.get("pdf_url") if isinstance(best_oa, dict) else "")
        or (oa_info.get("oa_url") if isinstance(oa_info, dict) else "")
        or (f"https://doi.org/{doi}" if doi else "")
    ).strip()

    work_type = str(work.get("type") or "").lower()
    lower_venue = venue.lower()
    lower_url = oa_url.lower()
    is_preprint = (
        work_type == "preprint"
        or "preprint" in lower_venue
        or any(h in lower_url or h in lower_venue for h in _PREPRINT_HOSTS)
    )
    cited_by = int(work.get("cited_by_count") or 0)
    citation_short = format_short_citation(
        authors=authors,
        journal=venue or ("Preprint" if is_preprint else ""),
        publication_year=pub_year,
        fallback_title=title,
    )
    return {
        "candidate_id": f"ext_oa_{idx}",
        "source_scope": "external_abstract",
        "source": source_label,
        "paper_id": None,
        "title": truncate_at_word_boundary(title, 220),
        "citation_short": citation_short,
        "doi": doi,
        "openalex_id": oa_id,
        "publication_year": pub_year,
        "is_preprint": is_preprint,
        "cited_by_count": cited_by,
        "open_access_url": oa_url,
        "text": truncate_at_word_boundary(
            f"{title} ({venue or 'Unknown venue'}, {pub_year or '?'}, cited_by={cited_by}, preprint={is_preprint}). "
            f"{abstract}",
            1400,
        ),
    }


async def _retrieve_internal_challenge_candidates(
    *,
    fact: PaperFact,
    paper_store: Any,
    fact_store: FactStore,
    max_results_per_query: int = 5,
) -> list[dict[str, Any]]:
    """Stage 3A: Query our own library adversarially (excluding the source paper)."""
    search_fn = getattr(paper_store, "asearch_memory", None)
    if not callable(search_fn):
        return []

    queries = build_adversarial_queries(fact)
    # Also include the core claim text once so direct topic matches in other papers are never missed.
    all_queries = [*queries, truncate_at_word_boundary(fact.claim_text, 220)]
    excluded = [fact.paper_id] if fact.paper_id else []

    by_paper: dict[str, dict[str, Any]] = {}
    paper_facts_cache: dict[str, list[PaperFact]] = {}

    async def _facts_for(pid: str) -> list[PaperFact]:
        if pid not in paper_facts_cache:
            loaded: list[PaperFact] = []
            with contextlib.suppress(Exception):
                loaded = [
                    ef
                    for ef in await asyncio.to_thread(fact_store.list_facts_for_paper, pid)
                    if ef.fact_status != "superseded" and ef.verification_status != "rejected"
                ]
            paper_facts_cache[pid] = loaded
        return paper_facts_cache[pid]

    for query in all_queries[:4]:
        if not query.strip():
            continue
        try:
            hits = await search_fn(
                query,
                max_search_results=max_results_per_query,
                mode="hybrid",
                excluded_paper_ids=excluded,
                trace_source="fact_challenge",
                record_trace=False,
            )
        except Exception as exc:
            logger.warning("Internal adversarial search failed for fact=%s: %s", fact.fact_id, exc)
            continue

        for hit in hits or []:
            meta = getattr(hit, "metadata", None) or {}
            pid = str(meta.get("paper_id") or "").strip()
            if not pid or pid == fact.paper_id:
                continue
            raw_text = str(getattr(hit, "content", None) or getattr(hit, "text", None) or "").strip()
            if not raw_text:
                continue
            entry = by_paper.get(pid)
            if entry is None:
                title = str(meta.get("title") or pid).strip()
                entry = {
                    "candidate_id": f"lib_{pid}",
                    "source_scope": "in_library",
                    "source": "library_hybrid",
                    "paper_id": pid,
                    "title": truncate_at_word_boundary(title, 220),
                    "citation_short": "",
                    "doi": "",
                    "openalex_id": "",
                    "publication_year": None,
                    "is_preprint": False,
                    "open_access_url": "",
                    "snippets": [],
                }
                by_paper[pid] = entry
            if len(entry["snippets"]) < 3:
                entry["snippets"].append(truncate_at_word_boundary(raw_text, 550))

    candidates: list[dict[str, Any]] = []
    for pid, entry in list(by_paper.items())[:8]:
        other_facts = await _facts_for(pid)
        doc_obj = None
        if hasattr(paper_store, "aget"):
            with contextlib.suppress(Exception):
                doc_obj = await paper_store.aget(pid)
        if doc_obj is not None:
            meta = doc_obj.metadata
            analysis = meta.analysis
            entry["title"] = truncate_at_word_boundary(meta.title or entry["title"], 220)
            entry["doi"] = _clean_doi(meta.doi)
            pub_yr = analysis.publication_year if analysis else None
            entry["publication_year"] = pub_yr
            entry["study_design"] = _normalize_study_design(analysis.study_type if analysis else "correlational")
            entry["sample_size"] = (analysis.sample_size or "") if analysis else ""
            entry["citation_short"] = format_short_citation(
                authors=analysis.authors if analysis else [],
                journal=analysis.journal if analysis else "",
                publication_year=pub_yr,
                fallback_title=meta.title,
            )
            src_ref = str(meta.source_ref or "").lower()
            entry["is_preprint"] = any(h in src_ref for h in _PREPRINT_HOSTS)
            entry["open_access_url"] = str(meta.source_ref or "")
        elif other_facts:
            f0 = other_facts[0]
            entry["citation_short"] = f0.citation_short
            entry["study_design"] = f0.study_design
            entry["sample_size"] = f0.sample_size

        fact_lines = [f"- Fact: {ef.claim_text}" for ef in other_facts[:3]]
        snippet_lines = [f"- Passage: {s}" for s in entry.pop("snippets", [])]
        entry["text"] = truncate_at_word_boundary(
            "\n".join([*fact_lines, *snippet_lines]),
            1500,
        )
        if entry["text"]:
            candidates.append(entry)

    return candidates


async def check_fact_external_deltas(
    *,
    fact: PaperFact,
    since_ms: int | None = None,
    timeout: float = 15.0,
    http_client: httpx.AsyncClient | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stage 3B / Stage 5 ($0-LLM): Deterministic OpenAlex & EuropePMC retrieval + retraction/delta check.

    When ``since_ms`` is provided (temporal sweeper delta mode), restricts OpenAlex forward
    citations and topic queries to works published after ``since_ms`` so unchanged claims incur
    zero LLM cost.
    """
    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(
        follow_redirects=True,
        timeout=timeout,
        headers={"User-Agent": "paper-qa-agent/1.0"},
    )
    candidates: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    source_doi = _clean_doi(fact.source_doi)
    source_oa_id = (fact.source_openalex_id or "").strip()
    source_title_key = _norm_title_key(fact.paper_title)
    retraction_detected = False

    since_date: str | None = None
    if since_ms is not None and since_ms > 0:
        since_date = datetime.fromtimestamp(since_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")

    def _add_candidate(cand: dict[str, Any] | None) -> None:
        if not cand:
            return
        cand_doi = _clean_doi(cand.get("doi"))
        cand_title_key = _norm_title_key(cand.get("title"))
        # Never challenge a paper with itself (except explicit integrity_alert).
        if cand.get("source") != "openalex_retraction":
            if source_doi and cand_doi and cand_doi == source_doi:
                return
            if source_title_key and cand_title_key and cand_title_key == source_title_key:
                return
        dedup_key = cand_doi or cand_title_key
        if not dedup_key or dedup_key in seen_keys:
            return
        seen_keys.add(dedup_key)
        candidates.append(cand)

    try:
        # 1. Resolve source work on OpenAlex (retraction check + source_openalex_id for forward citations)
        work_lookup_url: str | None = None
        work_lookup_params: dict[str, Any] | None = None
        if source_oa_id:
            work_lookup_url = f"https://api.openalex.org/works/{source_oa_id}"
        elif source_doi:
            work_lookup_url = f"https://api.openalex.org/works/https://doi.org/{source_doi}"
        elif fact.paper_title.strip():
            work_lookup_url = "https://api.openalex.org/works"
            work_lookup_params = {"search": fact.paper_title.strip()[:160], "per-page": 1}

        if work_lookup_url:
            with contextlib.suppress(Exception):
                resp = await client.get(work_lookup_url, params=work_lookup_params)
                if resp.status_code == 200:
                    data = resp.json()
                    work = (
                        (data.get("results") or [None])[0]
                        if work_lookup_params is not None
                        else data
                    )
                    if isinstance(work, dict) and not _is_same_work(
                        fact.paper_title,
                        work.get("title") or work.get("display_name"),
                        searched_by_title=work_lookup_params is not None,
                    ):
                        # Another paper: its DOI, citations and retraction flag must not be used.
                        source_oa_id = ""
                        work = None
                    if isinstance(work, dict):
                        oa_full = str(work.get("id") or "")
                        if oa_full:
                            source_oa_id = oa_full.rsplit("/", 1)[-1]
                        ids = work.get("ids") or {}
                        if not source_doi and ids.get("doi"):
                            source_doi = _clean_doi(ids.get("doi"))
                        if bool(work.get("is_retracted")):
                            retraction_detected = True
                            _add_candidate(
                                {
                                    "candidate_id": "ext_retraction_0",
                                    "source_scope": "external_abstract",
                                    "source": "openalex_retraction",
                                    "paper_id": None,
                                    "title": f"Retraction notice for: {fact.paper_title}",
                                    "citation_short": fact.citation_short,
                                    "doi": source_doi,
                                    "openalex_id": source_oa_id,
                                    "publication_year": datetime.now(UTC).year,
                                    "is_preprint": False,
                                    "open_access_url": f"https://doi.org/{source_doi}" if source_doi else "",
                                    "text": (
                                        f"OpenAlex metadata flags the source work '{fact.paper_title}' "
                                        f"(DOI: {source_doi or 'unknown'}, OpenAlex: {source_oa_id}) "
                                        "as RETRACTED (is_retracted=true)."
                                    ),
                                    "is_integrity_alert": True,
                                }
                            )

        # 2. Forward-citation search on OpenAlex (newer reviews, meta-analyses, critiques citing this paper)
        if source_oa_id:
            filter_parts = [f"cites:{source_oa_id}"]
            if since_date:
                filter_parts.append(f"from_publication_date:{since_date}")
            with contextlib.suppress(Exception):
                resp = await client.get(
                    "https://api.openalex.org/works",
                    params={
                        "filter": ",".join(filter_parts),
                        "sort": "cited_by_count:desc",
                        "per-page": 5,
                    },
                )
                if resp.status_code == 200:
                    for idx, w in enumerate(resp.json().get("results") or []):
                        if isinstance(w, dict):
                            _add_candidate(
                                _openalex_work_to_candidate(w, source_label="openalex_citing", idx=idx)
                            )

        # 3. Adversarial query search on OpenAlex (and EuropePMC for biomedical abstracts)
        adv_queries = build_adversarial_queries(fact)[:2]
        for q_idx, q in enumerate(adv_queries):
            oa_params: dict[str, Any] = {"search": q, "per-page": 4}
            if since_date:
                oa_params["filter"] = f"from_publication_date:{since_date}"
            with contextlib.suppress(Exception):
                resp = await client.get("https://api.openalex.org/works", params=oa_params)
                if resp.status_code == 200:
                    for w_idx, w in enumerate(resp.json().get("results") or []):
                        if isinstance(w, dict):
                            _add_candidate(
                                _openalex_work_to_candidate(
                                    w,
                                    source_label="openalex_adversarial",
                                    idx=100 + q_idx * 10 + w_idx,
                                )
                            )

        # 4. EuropePMC search for the top adversarial query (rich structured abstracts for biomedical/nutrition)
        if adv_queries:
            epmc_q = adv_queries[0]
            if since_date:
                epmc_q = f"({epmc_q}) AND FIRST_PDATE:[{since_date} TO 2099-12-31]"
            with contextlib.suppress(Exception):
                resp = await client.get(
                    "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                    params={"query": epmc_q, "format": "json", "resultType": "core", "pageSize": 4},
                )
                if resp.status_code == 200:
                    hits = (resp.json().get("resultList") or {}).get("result") or []
                    for idx, hit in enumerate(hits):
                        if not isinstance(hit, dict):
                            continue
                        title = str(hit.get("title") or "").strip()
                        abstract = str(hit.get("abstractText") or "").strip()
                        if not title or not abstract:
                            continue
                        doi = _clean_doi(hit.get("doi"))
                        pub_yr_raw = str(hit.get("pubYear") or "")
                        pub_year = int(pub_yr_raw) if pub_yr_raw.isdigit() else None
                        journal = str(
                            (hit.get("journalInfo") or {}).get("journal", {}).get("title")
                            if isinstance(hit.get("journalInfo"), dict)
                            else hit.get("journalTitle") or ""
                        ).strip()
                        author_str = str(hit.get("authorString") or "").strip()
                        authors = [a.strip() for a in author_str.split(",")[:4] if a.strip()]
                        pmcid = str(hit.get("pmcid") or "").strip()
                        is_preprint = str(hit.get("pubType") or "").lower() == "preprint" or str(
                            hit.get("source") or ""
                        ).upper() == "PPR"
                        oa_url = (
                            f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id={pmcid}&retmode=xml"
                            if pmcid
                            else (f"https://doi.org/{doi}" if doi else "")
                        )
                        _add_candidate(
                            {
                                "candidate_id": f"ext_epmc_{idx}",
                                "source_scope": "external_abstract",
                                "source": "europepmc_adversarial",
                                "paper_id": None,
                                "title": truncate_at_word_boundary(title, 220),
                                "citation_short": format_short_citation(
                                    authors=authors,
                                    journal=journal or ("Preprint" if is_preprint else ""),
                                    publication_year=pub_year,
                                    fallback_title=title,
                                ),
                                "doi": doi,
                                "openalex_id": "",
                                "publication_year": pub_year,
                                "is_preprint": is_preprint,
                                "cited_by_count": int(hit.get("citedByCount") or 0),
                                "open_access_url": oa_url,
                                "text": truncate_at_word_boundary(
                                    f"{title} ({journal or 'EuropePMC'}, {pub_year or '?'}, preprint={is_preprint}). "
                                    f"{abstract}",
                                    1400,
                                ),
                            }
                        )
    finally:
        if owns_client:
            await client.aclose()

    meta_out = {
        "source_doi": source_doi,
        "source_openalex_id": source_oa_id,
        "retraction_detected": retraction_detected,
        "since_date": since_date,
    }
    return candidates[:10], meta_out


async def _screen_candidates_stage_3c(
    *,
    fact: PaperFact,
    candidates: list[dict[str, Any]],
    decision_service: DecisionService | None,
    wm: SharedWorkingMemory | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Stage 3C: Batch-screen candidates via zero-output-token gemini-decision-2 to drop non-challengers."""
    if not candidates:
        return [], 0

    integrity_alerts = [c for c in candidates if c.get("is_integrity_alert")]
    normal_candidates = [c for c in candidates if not c.get("is_integrity_alert")][:MAX_SCREENING_CANDIDATES]

    screen_fn = getattr(decision_service, "screen_challenge_candidates", None) if decision_service else None
    if not callable(screen_fn) or not normal_candidates:
        return [*integrity_alerts, *normal_candidates[:MAX_ADJUDICATION_CANDIDATES]], 0

    scope_cond = fact.falsifiability.scope_conditions if fact.falsifiability else (fact.sample_size or fact.framing)
    try:
        summary = await screen_fn(
            claim_text=fact.claim_text,
            scope_conditions=scope_cond,
            candidates=normal_candidates,
            min_tension_prob=DEFAULT_TENSION_MIN_PROB,
        )
    except Exception as exc:
        logger.warning(
            "Stage 3C challenge screening failed for fact=%s (%s): %s",
            fact.fact_id,
            type(exc).__name__,
            exc,
        )
        return [*integrity_alerts, *normal_candidates[:MAX_ADJUDICATION_CANDIDATES]], 0

    if summary is None:
        return [*integrity_alerts, *normal_candidates[:MAX_ADJUDICATION_CANDIDATES]], 0

    if wm is not None:
        wm.record_trace(
            "decision_model",
            "middleware",
            "FactChallengeScreening",
            fact_id=fact.fact_id,
            **summary.to_dict(),
        )

    by_id = {str(c["candidate_id"]): c for c in normal_candidates}
    score_by_id = {s.candidate_id: s.tension_probability for s in summary.scores}
    shortlisted: list[dict[str, Any]] = list(integrity_alerts)
    for cid in summary.shortlisted_ids[:MAX_ADJUDICATION_CANDIDATES]:
        cand = by_id.get(cid)
        if cand is not None:
            shortlisted.append({**cand, "screening_tension_prob": round(score_by_id.get(cid, 0.0), 4)})
    return shortlisted[:MAX_ADJUDICATION_CANDIDATES], int(summary.latency_ms)


def _merge_challenges(
    existing: list[FactChallengeEntry],
    incoming: list[FactChallengeEntry],
) -> tuple[list[FactChallengeEntry], int]:
    """Deduplicate challenges by (paper_id, doi, normalized title) and keep top rigor entries."""
    by_key: dict[str, FactChallengeEntry] = {}

    def _key(c: FactChallengeEntry) -> str:
        if c.paper_id:
            return f"pid:{c.paper_id}"
        d = _clean_doi(c.doi)
        if d:
            return f"doi:{d}"
        return f"title:{_norm_title_key(c.title)}"

    for c in existing:
        by_key[_key(c)] = c

    added = 0
    for c in incoming:
        k = _key(c)
        prev = by_key.get(k)
        if prev is None:
            by_key[k] = c
            added += 1
        else:
            # Upgrade an external_abstract entry if the challenger was later ingested into the library!
            if prev.source_scope == "external_abstract" and c.source_scope == "in_library":
                by_key[k] = c.model_copy(update={"challenge_id": prev.challenge_id})
                added += 1

    strength_rank = {"stronger": 4, "comparable": 3, "different_scope": 2, "weaker": 1}
    type_rank = {
        "integrity_alert": 6,
        "direct_contradiction": 5,
        "methodological_critique": 4,
        "newer_consensus": 3,
        "scope_boundary": 2,
        "different_outcome": 1,
    }
    merged = sorted(
        by_key.values(),
        key=lambda c: (
            type_rank.get(c.challenge_type, 0),
            strength_rank.get(c.relative_strength, 0),
            0 if c.is_preprint else 1,
            c.detected_at_ms,
        ),
        reverse=True,
    )
    return merged[:MAX_CHALLENGES_PER_FACT], added


def _derive_challenge_status(
    proposed_status: str,
    challenges: list[FactChallengeEntry],
    *,
    retraction_detected: bool,
) -> ChallengeStatus:
    """Enforce consistent epistemic status invariants (anti-overcorrection guard)."""
    if retraction_detected or any(c.challenge_type == "integrity_alert" for c in challenges):
        return "weakened"
    if not challenges:
        return "robust"

    has_strong_direct = any(
        c.challenge_type in {"direct_contradiction", "methodological_critique"}
        and c.relative_strength in {"stronger", "comparable"}
        for c in challenges
    )
    has_stronger_consensus = any(
        c.challenge_type == "newer_consensus" and c.relative_strength == "stronger"
        for c in challenges
    )
    cleaned = (proposed_status or "").strip().lower()
    if cleaned == "weakened" and (has_stronger_consensus or has_strong_direct):
        return "weakened"
    if has_strong_direct:
        return "contested"
    if cleaned in {"nuanced", "contested"}:
        # A single weaker preprint should not escalate beyond 'nuanced' unless comparable/stronger.
        if cleaned == "contested" and not has_strong_direct:
            return "nuanced"
        return cleaned  # type: ignore[return-value]
    return "nuanced"


async def _verify_challenger_grounding_stage_4b(
    *,
    proposed_entries: list[tuple[FactChallengeEntry, dict[str, Any]]],
    decision_service: DecisionService | None,
    target_fact: PaperFact | None = None,
    paper_store: Any | None = None,
    wm: SharedWorkingMemory | None = None,
) -> list[FactChallengeEntry]:
    """Stage 4B: Ground-check each proposed challenge summary against challenger + target context."""
    if not proposed_entries:
        return []
    verify_fn = getattr(decision_service, "verify_claims_list", None) if decision_service else None
    if not callable(verify_fn):
        return [entry for entry, _ in proposed_entries]

    target_doc: dict[str, Any] | None = None
    if target_fact is not None:
        target_doc = {
            "paper_id": target_fact.paper_id or "target",
            "title": target_fact.paper_title,
            "text": (
                f"Target paper: {target_fact.paper_title} ({target_fact.citation_short}).\n"
                f"Target claim: {target_fact.claim_text}\n"
                f"Sample size: {target_fact.sample_size}\n"
                f"Caveat: {target_fact.key_caveat}"
            ),
        }

    grounded: list[FactChallengeEntry] = []
    for entry, cand in proposed_entries:
        if cand.get("is_integrity_alert"):
            grounded.append(entry.model_copy(update={"grounding_probability": 1.0}))
            continue
        snippet_text = str(cand.get("text") or "").strip()
        if not snippet_text or not entry.why_it_challenges.strip():
            grounded.append(entry)
            continue

        # For in-library challengers, enrich the grounding doc with up to 12k chars of the paper's
        # stored text so numbers/sample sizes/results cited in why_it_challenges are verified faithfully.
        grounding_text = snippet_text
        if entry.paper_id and paper_store is not None and hasattr(paper_store, "aget"):
            with contextlib.suppress(Exception):
                doc_obj = await paper_store.aget(entry.paper_id)
                if doc_obj is not None and getattr(doc_obj, "full_text", ""):
                    grounding_text = f"{snippet_text}\n\n[Source paper excerpt]\n{doc_obj.full_text[:12000]}"

        evidence_docs: list[dict[str, Any]] = [
            {
                "paper_id": str(entry.paper_id or entry.doi or cand.get("candidate_id") or "ext"),
                "title": entry.title,
                "text": grounding_text,
            }
        ]
        if target_doc is not None:
            evidence_docs.append(target_doc)

        try:
            summary = await verify_fn(
                claims=[entry.why_it_challenges],
                evidence_docs=evidence_docs,
            )
        except Exception as exc:
            logger.debug("Stage 4B challenger grounding skipped for %s: %s", entry.title[:60], exc)
            grounded.append(entry)
            continue

        if summary is None or not summary.claims:
            grounded.append(entry)
            continue
        prob = round(float(summary.claims[0].supported_probability), 4)
        if wm is not None:
            wm.record_trace(
                "decision_model",
                "middleware",
                "FactChallengeGrounding",
                challenger_title=entry.title[:100],
                grounding_probability=prob,
                verdict=summary.claims[0].verdict,
            )
        if prob < CHALLENGE_GROUNDING_REJECT_THRESHOLD:
            logger.info(
                "Filtered ungrounded challenger '%s' (p=%.3f < %.2f)",
                entry.title[:80],
                prob,
                CHALLENGE_GROUNDING_REJECT_THRESHOLD,
            )
            continue
        grounded.append(entry.model_copy(update={"grounding_probability": prob}))
    return grounded


async def challenge_single_fact(
    *,
    fact: PaperFact,
    paper_store: Any,
    fact_store: FactStore,
    settings: Settings,
    model_factory: ModelProviderFactory,
    decision_service: DecisionService | None = None,
    include_external: bool = True,
    trigger: ChallengeTrigger = "initial",
    delta_only: bool = False,
    extra_candidates: list[dict[str, Any]] | None = None,
    http_client: httpx.AsyncClient | None = None,
    use_llm: bool = True,
    wm: SharedWorkingMemory | None = None,
) -> FactChallengeResult:
    """Run Stages 3A -> 3B -> 3C -> 4A -> 4B -> 5 watchlist update on one PaperFact."""
    now_ms = int(time.time() * 1000)
    prev_status: ChallengeStatus = fact.challenge_status
    scope: ChallengeScope = "library_and_external" if include_external else "library_only"

    # Stage 3A: Internal adversarial retrieval
    candidates: list[dict[str, Any]] = list(extra_candidates or [])
    if not delta_only:
        internal_cands = await _retrieve_internal_challenge_candidates(
            fact=fact,
            paper_store=paper_store,
            fact_store=fact_store,
        )
        candidates.extend(internal_cands)

    # Stage 3B: External deterministic scholarly retrieval ($0 LLM)
    retraction_detected = False
    resolved_doi = fact.source_doi
    resolved_oa_id = fact.source_openalex_id
    if include_external:
        since_ms = fact.last_challenged_at_ms if delta_only else None
        ext_cands, ext_meta = await check_fact_external_deltas(
            fact=fact,
            since_ms=since_ms,
            http_client=http_client,
        )
        candidates.extend(ext_cands)
        retraction_detected = bool(ext_meta.get("retraction_detected"))
        if ext_meta.get("source_doi"):
            resolved_doi = str(ext_meta["source_doi"])
        if ext_meta.get("source_openalex_id"):
            resolved_oa_id = str(ext_meta["source_openalex_id"])

    # Deduplicate candidate pool by candidate_id and DOI/title before Stage 3C
    dedup_cands: list[dict[str, Any]] = []
    seen_ckeys: set[str] = set()
    for c in candidates:
        ck = (
            f"pid:{c['paper_id']}"
            if c.get("paper_id")
            else f"doi:{_clean_doi(c.get('doi'))}"
            if _clean_doi(c.get("doi"))
            else f"t:{_norm_title_key(c.get('title'))}"
        )
        if ck in seen_ckeys:
            continue
        seen_ckeys.add(ck)
        dedup_cands.append(c)

    # Stage 3C: Batched zero-output-token tension screening via gemini-decision-2
    shortlisted, screening_ms = await _screen_candidates_stage_3c(
        fact=fact,
        candidates=dedup_cands,
        decision_service=decision_service,
        wm=wm,
    )

    # Fast path: 0 shortlisted candidates -> skip Stage 4A ($0 generative tokens!)
    new_entries: list[FactChallengeEntry] = []
    proposed_status = "robust"
    reconciled_takeaway = fact.reconciled_takeaway

    if shortlisted and use_llm:
        cand_by_id = {str(c["candidate_id"]): c for c in shortlisted}
        adjudication_payload = {
            "target_fact": {
                "fact_id": fact.fact_id,
                "paper_id": fact.paper_id,
                "paper_title": fact.paper_title,
                "citation_short": fact.citation_short,
                "study_design": fact.study_design,
                "evidence_rating": fact.evidence_rating,
                "sample_size": fact.sample_size,
                "claim_text": fact.claim_text,
                "key_caveat": fact.key_caveat,
                "scope_conditions": fact.falsifiability.scope_conditions if fact.falsifiability else "",
            },
            "existing_challenges": [
                {
                    "title": ec.title,
                    "challenge_type": ec.challenge_type,
                    "relative_strength": ec.relative_strength,
                    "why_it_challenges": ec.why_it_challenges,
                }
                for ec in fact.challenges
            ],
            "shortlisted_candidates": [
                {
                    "candidate_id": c["candidate_id"],
                    "source_scope": c.get("source_scope", "external_abstract"),
                    "title": c.get("title", ""),
                    "citation_short": c.get("citation_short", ""),
                    "publication_year": c.get("publication_year"),
                    "is_preprint": bool(c.get("is_preprint", False)),
                    "study_design": c.get("study_design", ""),
                    "sample_size": c.get("sample_size", ""),
                    "text": c.get("text", ""),
                }
                for c in shortlisted
            ],
        }
        user_prompt = (
            "Evaluate whether any `shortlisted_candidates` genuinely challenge, contradict, critique, "
            "or bound the `target_fact`. Output strict JSON ONLY with shape:\n"
            '{"challenge_status": "robust|nuanced|contested|weakened", '
            '"reconciled_takeaway": "1-2 balanced plain-English sentences synthesizing both sides (empty string if robust)", '
            '"challenges": [{"candidate_id": "exact candidate_id from input", '
            '"challenge_type": "direct_contradiction|methodological_critique|scope_boundary|different_outcome|newer_consensus|integrity_alert", '
            '"study_design": "meta_analysis|causal_experiment|quasi_experimental|correlational|benchmark_simulation|qualitative_case_study|theoretical_review|real_world_experiment|mathematical_proof", '
            '"sample_size": "sample/trial count if stated else empty string", '
            '"relative_strength": "stronger|comparable|weaker|different_scope", '
            '"why_it_challenges": "1-2 plain-English sentences strictly grounded in candidate text", '
            '"why_they_differ": "1 crisp sentence explaining model, population, dose, or endpoint difference", '
            '"evidence_snippet": "short verbatim quote from candidate text"}]}\n\n'
            f"ADJUDICATION INPUT:\n{json.dumps(adjudication_payload, ensure_ascii=False)}"
        )

        parsed = await _call_structured_json_llm(
            system_prompt=FACT_CHALLENGE_ADJUDICATION_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            title_header="Fact Challenge Adjudicator",
            context_id=fact.fact_id,
            settings=settings,
            model_factory=model_factory,
            http_client=http_client,
        )
        if isinstance(parsed, dict):
            proposed_status = str(parsed.get("challenge_status") or "robust").strip().lower()
            raw_takeaway = str(parsed.get("reconciled_takeaway") or "").strip()
            if raw_takeaway:
                reconciled_takeaway = truncate_at_word_boundary(raw_takeaway, 600)

            proposed_pairs: list[tuple[FactChallengeEntry, dict[str, Any]]] = []
            for raw_item in (parsed.get("challenges") or [])[:MAX_ADJUDICATION_CANDIDATES]:
                if not isinstance(raw_item, dict):
                    continue
                cid = str(raw_item.get("candidate_id") or "").strip()
                cand = cand_by_id.get(cid)
                if cand is None:
                    continue
                why = truncate_at_word_boundary(str(raw_item.get("why_it_challenges") or ""), 420)
                if len(why) < 15:
                    continue
                raw_type = str(raw_item.get("challenge_type") or "scope_boundary").strip().lower()
                if raw_type not in {
                    "direct_contradiction",
                    "methodological_critique",
                    "scope_boundary",
                    "different_outcome",
                    "newer_consensus",
                    "integrity_alert",
                }:
                    raw_type = "scope_boundary"
                raw_rel = str(raw_item.get("relative_strength") or "comparable").strip().lower()
                if raw_rel not in {"stronger", "comparable", "weaker", "different_scope"}:
                    raw_rel = "comparable"

                entry = FactChallengeEntry(
                    challenge_type=raw_type,  # type: ignore[arg-type]
                    source_scope=cand.get("source_scope", "external_abstract"),
                    trigger=trigger,
                    detected_at_ms=now_ms,
                    paper_id=cand.get("paper_id"),
                    title=str(cand.get("title") or ""),
                    citation_short=str(cand.get("citation_short") or ""),
                    doi=str(cand.get("doi") or ""),
                    openalex_id=str(cand.get("openalex_id") or ""),
                    publication_year=cand.get("publication_year"),
                    study_design=_normalize_study_design(
                        raw_item.get("study_design") or cand.get("study_design") or "correlational"
                    ),
                    sample_size=truncate_at_word_boundary(
                        str(raw_item.get("sample_size") or cand.get("sample_size") or ""),
                        120,
                    ),
                    is_preprint=bool(cand.get("is_preprint", False)),
                    open_access_url=str(cand.get("open_access_url") or ""),
                    why_it_challenges=why,
                    why_they_differ=truncate_at_word_boundary(
                        str(raw_item.get("why_they_differ") or ""),
                        300,
                    ),
                    relative_strength=raw_rel,  # type: ignore[arg-type]
                    evidence_snippet=truncate_at_word_boundary(
                        str(raw_item.get("evidence_snippet") or ""),
                        320,
                    ),
                )
                proposed_pairs.append((entry, cand))

            # Stage 4B: Ground-check each proposed challenger against challenger + target fact context
            new_entries = await _verify_challenger_grounding_stage_4b(
                proposed_entries=proposed_pairs,
                decision_service=decision_service,
                target_fact=fact,
                paper_store=paper_store,
                wm=wm,
            )

    # Guarantee an explicit integrity alert entry if OpenAlex flagged retraction even if LLM skipped it.
    if retraction_detected and not any(c.challenge_type == "integrity_alert" for c in [*fact.challenges, *new_entries]):
        new_entries.insert(
            0,
            FactChallengeEntry(
                challenge_type="integrity_alert",
                source_scope="external_abstract",
                trigger=trigger,
                detected_at_ms=now_ms,
                title=f"Retraction notice for: {fact.paper_title}",
                citation_short=fact.citation_short,
                doi=resolved_doi,
                openalex_id=resolved_oa_id,
                why_it_challenges="OpenAlex scholarly metadata flags the source paper for this fact as retracted.",
                relative_strength="stronger",
                grounding_probability=1.0,
            ),
        )

    merged_challenges, added_count = _merge_challenges(fact.challenges, new_entries)
    if delta_only and added_count == 0 and not retraction_detected and prev_status == "unchallenged":
        new_status: ChallengeStatus = "unchallenged"
    else:
        new_status = _derive_challenge_status(
            proposed_status,
            merged_challenges,
            retraction_detected=retraction_detected,
        )
    if new_status == "robust":
        reconciled_takeaway = ""

    status_changed = new_status != prev_status
    changed_materially = status_changed or added_count > 0
    next_challenge_version = fact.challenge_version + (1 if changed_materially else 0)
    next_due_ms = compute_next_challenge_after_ms(fact, now_ms=now_ms)

    # Sync contradicting_paper_ids for in-library direct contradictions (disjoint from supporting_paper_ids)
    in_lib_contra = [
        c.paper_id
        for c in merged_challenges
        if c.paper_id
        and c.paper_id != fact.paper_id
        and c.challenge_type in {"direct_contradiction", "methodological_critique"}
    ]
    merged_contra = list(dict.fromkeys([*fact.contradicting_paper_ids, *in_lib_contra]))
    contra_set = set(merged_contra)
    clean_supporting = [
        pid for pid in (fact.supporting_paper_ids or [fact.paper_id]) if pid not in contra_set
    ]
    if fact.paper_id and fact.paper_id not in clean_supporting:
        clean_supporting.insert(0, fact.paper_id)

    updated_fact_status = fact.fact_status
    if new_status == "contested" and fact.fact_status in {"active", "updated"}:
        updated_fact_status = "contested"

    history_entry = ChallengeCheckLog(
        checked_at_ms=now_ms,
        trigger=trigger,
        scope=scope,
        candidates_scanned=len(dedup_cands),
        new_challenges_added=added_count,
        previous_status=prev_status,
        new_status=new_status,
        note=(
            f"Found {added_count} new challenge(s); status {prev_status} -> {new_status}."
            if added_count > 0
            else f"Scanned {len(dedup_cands)} candidate(s); status={new_status}."
        ),
    )
    updated_history = [*fact.challenge_history, history_entry][-MAX_CHALLENGE_HISTORY:]

    next_scope: ChallengeScope = (
        "library_and_external"
        if (include_external or fact.challenge_scope == "library_and_external")
        else (
            fact.challenge_scope
            if (delta_only and added_count == 0 and prev_status == "unchallenged")
            else "library_only"
        )
    )

    updated_fact = fact.model_copy(
        update={
            "source_doi": resolved_doi,
            "source_openalex_id": resolved_oa_id,
            "challenge_status": new_status,
            "challenge_scope": next_scope,
            "challenge_version": next_challenge_version,
            "challenges": merged_challenges,
            "reconciled_takeaway": without_em_dashes(reconciled_takeaway),
            "last_challenged_at_ms": now_ms,
            "next_challenge_after_ms": next_due_ms,
            "status_changed_at_ms": now_ms if status_changed else fact.status_changed_at_ms,
            "challenge_history": updated_history,
            "contradicting_paper_ids": merged_contra,
            "supporting_paper_ids": clean_supporting,
            "fact_status": updated_fact_status,
        }
    ).ensure_defaults()

    saved_fact = await asyncio.to_thread(fact_store.upsert_fact, updated_fact)

    # Update Stage 5 temporal watchlist (FACT_WATCH#DUE)
    if next_due_ms is not None:
        watch_entry = FactWatchEntry(
            fact_id=saved_fact.fact_id,
            paper_id=saved_fact.paper_id,
            due_at_ms=next_due_ms,
            challenge_tier=_infer_challenge_tier(saved_fact),
            source_doi=saved_fact.source_doi,
            source_openalex_id=saved_fact.source_openalex_id,
            last_challenged_at_ms=now_ms,
        )
        with contextlib.suppress(Exception):
            await asyncio.to_thread(fact_store.schedule_fact_watch, watch_entry)

    if wm is not None:
        wm.record_trace(
            FACT_CHALLENGER_AGENT_NAME,
            "pipeline",
            "FactChallengeCompleted",
            fact_id=saved_fact.fact_id,
            paper_id=saved_fact.paper_id,
            trigger=trigger,
            scope=scope,
            candidates_scanned=len(dedup_cands),
            candidates_shortlisted=len(shortlisted),
            new_challenges_added=added_count,
            previous_status=prev_status,
            new_status=new_status,
        )

    return FactChallengeResult(
        fact=saved_fact,
        previous_status=prev_status,
        new_status=new_status,
        candidates_scanned=len(dedup_cands),
        candidates_shortlisted=len(shortlisted),
        new_challenges_added=added_count,
        retraction_detected=retraction_detected,
        used_external_search=include_external,
        screening_latency_ms=screening_ms,
    )


async def challenge_existing_facts_with_new_paper(
    *,
    new_doc: PaperDocument,
    new_facts: list[PaperFact],
    paper_store: Any,
    fact_store: FactStore,
    settings: Settings,
    model_factory: ModelProviderFactory,
    decision_service: DecisionService | None = None,
    http_client: httpx.AsyncClient | None = None,
    use_llm: bool = True,
    wm: SharedWorkingMemory | None = None,
    max_existing_facts: int = 4,
) -> list[FactChallengeResult]:
    """Event-driven late-arrival check: let a newly ingested paper challenge *older* library facts."""
    search_fn = getattr(paper_store, "asearch_memory", None)
    if not callable(search_fn) or not new_facts:
        return []

    new_pid = new_doc.metadata.paper_id
    analysis = new_doc.metadata.analysis
    pub_year = analysis.publication_year if analysis else None
    new_citation = format_short_citation(
        authors=analysis.authors if analysis else [],
        journal=analysis.journal if analysis else "",
        publication_year=pub_year,
        fallback_title=new_doc.metadata.title,
    )
    src_ref = str(new_doc.metadata.source_ref or "")
    new_paper_candidate: dict[str, Any] = {
        "candidate_id": f"lib_{new_pid}",
        "source_scope": "in_library",
        "source": "new_library_paper",
        "paper_id": new_pid,
        "title": truncate_at_word_boundary(new_doc.metadata.title, 220),
        "citation_short": new_citation,
        "doi": _clean_doi(new_doc.metadata.doi),
        "openalex_id": "",
        "publication_year": pub_year,
        "study_design": _normalize_study_design(analysis.study_type if analysis else "correlational"),
        "sample_size": (analysis.sample_size or "") if analysis else "",
        "is_preprint": any(h in src_ref.lower() for h in _PREPRINT_HOSTS),
        "open_access_url": src_ref,
        "text": truncate_at_word_boundary(
            "\n".join(
                [
                    f"Paper: {new_doc.metadata.title} ({new_citation})",
                    *[f"- Finding: {f.claim_text} (Caveat: {f.key_caveat})" for f in new_facts[:5]],
                ]
            ),
            1600,
        ),
    }

    # Find older facts from OTHER papers whose topic/claims overlap with the new paper's findings.
    candidate_old_facts: dict[str, PaperFact] = {}
    for nf in new_facts[:4]:
        if nf.verification_status == "rejected":
            continue
        queries = [nf.claim_text, *build_adversarial_queries(nf)[:1]]
        for q in queries:
            try:
                hits = await search_fn(
                    q,
                    max_search_results=4,
                    mode="hybrid",
                    excluded_paper_ids=[new_pid],
                    trace_source="fact_challenge_reverse",
                    record_trace=False,
                )
            except Exception:
                continue
            for hit in hits or []:
                meta = getattr(hit, "metadata", None) or {}
                hit_pid = str(meta.get("paper_id") or "").strip()
                if not hit_pid or hit_pid == new_pid:
                    continue
                with contextlib.suppress(Exception):
                    for ef in await asyncio.to_thread(fact_store.list_facts_for_paper, hit_pid):
                        if ef.fact_status == "superseded" or ef.verification_status == "rejected":
                            continue
                        if any(c.paper_id == new_pid for c in ef.challenges):
                            continue
                        candidate_old_facts[ef.fact_id] = ef
                        if len(candidate_old_facts) >= max_existing_facts * 2:
                            break

    results: list[FactChallengeResult] = []
    for old_fact in list(candidate_old_facts.values())[:max_existing_facts]:
        res = await challenge_single_fact(
            fact=old_fact,
            paper_store=paper_store,
            fact_store=fact_store,
            settings=settings,
            model_factory=model_factory,
            decision_service=decision_service,
            include_external=False,
            trigger="new_library_paper",
            delta_only=True,
            extra_candidates=[new_paper_candidate],
            http_client=http_client,
            use_llm=use_llm,
            wm=wm,
        )
        results.append(res)
    return results


async def challenge_paper_facts(
    *,
    paper_doc: PaperDocument,
    paper_facts: list[PaperFact],
    paper_store: Any,
    fact_store: FactStore,
    settings: Settings,
    model_factory: ModelProviderFactory,
    decision_service: DecisionService | None = None,
    include_external: bool = False,
    trigger: ChallengeTrigger = "initial",
    http_client: httpx.AsyncClient | None = None,
    use_llm: bool = True,
    wm: SharedWorkingMemory | None = None,
) -> PaperChallengeBatchResult:
    """Challenge a paper's eligible facts (internal + optional external) and run reverse check on older facts."""
    out = PaperChallengeBatchResult(paper_id=paper_doc.metadata.paper_id)
    eligible = [
        f
        for f in (paper_facts or [])
        if f.fact_status != "superseded" and f.verification_status != "rejected"
    ]

    for fact in eligible[:5]:
        res = await challenge_single_fact(
            fact=fact,
            paper_store=paper_store,
            fact_store=fact_store,
            settings=settings,
            model_factory=model_factory,
            decision_service=decision_service,
            include_external=include_external,
            trigger=trigger,
            http_client=http_client,
            use_llm=use_llm,
            wm=wm,
        )
        out.facts_checked += 1
        if res.new_challenges_added > 0 or res.new_status != res.previous_status:
            out.facts_updated += 1
            out.updated_fact_ids.append(res.fact.fact_id)
        if not include_external and _infer_challenge_tier(res.fact) == "high":
            out.external_facts_queued.append(res.fact.fact_id)
        out.summaries.append(
            {
                "fact_id": res.fact.fact_id,
                "direction": "forward",
                "previous_status": res.previous_status,
                "new_status": res.new_status,
                "candidates_scanned": res.candidates_scanned,
                "candidates_shortlisted": res.candidates_shortlisted,
                "new_challenges_added": res.new_challenges_added,
            }
        )

    # Bidirectional late-arrival check: let this newly ingested paper challenge older library facts.
    if trigger in {"initial", "new_library_paper"} and eligible:
        reverse_results = await challenge_existing_facts_with_new_paper(
            new_doc=paper_doc,
            new_facts=eligible,
            paper_store=paper_store,
            fact_store=fact_store,
            settings=settings,
            model_factory=model_factory,
            decision_service=decision_service,
            http_client=http_client,
            use_llm=use_llm,
            wm=wm,
        )
        for res in reverse_results:
            if res.new_challenges_added > 0:
                out.existing_facts_challenged += 1
                out.updated_fact_ids.append(res.fact.fact_id)
                out.summaries.append(
                    {
                        "fact_id": res.fact.fact_id,
                        "direction": "reverse",
                        "previous_status": res.previous_status,
                        "new_status": res.new_status,
                        "new_challenges_added": res.new_challenges_added,
                    }
                )

    return out
