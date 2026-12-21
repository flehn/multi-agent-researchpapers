"""Compact, TTL-cached library overview builder shared across agents and services.

Produces a high-level summary of the shared paper library and extracted facts
(paper totals/statuses, most recent additions, fact totals/breakdown/recent items,
and top themes/topics) for on-demand inspection without pre-injecting library
metadata into every model turn.

Security/privacy invariant:
    Every paper record is sanitized via ``sanitize_paper_for_user`` before output;
    ``added_by_user_ids`` and other users' identifiers are never emitted.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from paper_core.feed import (
    FactStore,
    PaperFact,
    extract_topics_from_paper,
    infer_visual_theme,
    normalize_topic_slug,
)
from paper_core.models import PaperMetadata, sanitize_paper_for_user

logger = logging.getLogger("paper_core.library_overview")

# Tuned to keep the serialized JSON response compact (~300-500 tokens on default calls)
# while staying cost-bounded on DynamoDB regardless of total fact volume.
DEFAULT_LIBRARY_OVERVIEW_CACHE_TTL_SECONDS = 45.0
DEFAULT_RECENT_PAPERS_LIMIT = 10
MAX_RECENT_PAPERS_LIMIT = 25
DEFAULT_RECENT_FACTS_LIMIT = 5
MAX_RECENT_FACTS_LIMIT = 15
DEFAULT_TOP_THEMES_LIMIT = 10
DEFAULT_TOP_TOPICS_LIMIT = 10
FACT_BREAKDOWN_SAMPLE_LIMIT = 200
MAX_TITLE_CHARS = 160
MAX_CLAIM_CHARS = 200


def _ms_to_iso_utc(timestamp_ms: int | None) -> str:
    """Format an epoch-millisecond timestamp as an ISO-8601 UTC string."""
    if not timestamp_ms or timestamp_ms <= 0:
        return ""
    return datetime.fromtimestamp(timestamp_ms / 1000.0, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _truncate_text(text: str, max_chars: int) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return f"{cleaned[: max_chars - 1].rstrip()}…"


def _is_cross_paper_synthesis(fact: PaperFact) -> bool:
    """Return True when a fact synthesizes or reconciles evidence across 2+ papers."""
    linked_papers = {
        pid
        for pid in (
            [fact.paper_id]
            + list(fact.supporting_paper_ids or [])
            + list(fact.contradicting_paper_ids or [])
        )
        if pid
    }
    return len(linked_papers) > 1 or fact.version > 1 or bool(fact.supersedes_fact_id)


def _paper_theme_and_topics(paper: PaperMetadata) -> tuple[str, list[str]]:
    """Derive canonical visual theme and display topics for a paper metadata record."""
    topics = extract_topics_from_paper(paper)
    summary_text = paper.analysis.summary if paper.analysis and paper.analysis.summary else ""
    theme = infer_visual_theme(topics, summary_text, title=paper.title)
    return str(theme), topics


@dataclass(slots=True)
class _CachedLibrarySnapshot:
    """Process-local snapshot of shared (non-user-scoped) library metadata and fact stats."""

    papers: list[PaperMetadata]
    fact_store_available: bool
    fact_total: int
    sampled_facts: list[PaperFact]
    fetched_at_mono: float
    as_of_iso: str
    paper_store_version: int = 0
    fact_store_version: int = 0


def _store_versions(paper_store: Any, fact_store: FactStore | None) -> tuple[int, int]:
    p_ver = int(getattr(paper_store, "library_mutation_version", 0) or 0)
    f_ver = int(getattr(fact_store, "mutation_version", 0) or 0) if fact_store is not None else 0
    return p_ver, f_ver


class LibraryOverviewCache:
    """Thread-safe, event-loop-agnostic TTL cache for high-level library snapshots.

    Caches raw shared paper metadata and bounded fact samples for ``ttl_seconds`` so
    repeated agent checks hit memory directly, while per-user ``added_by_me`` fields
    are computed fresh on every render and never shared across users.
    """

    def __init__(self, *, ttl_seconds: float = DEFAULT_LIBRARY_OVERVIEW_CACHE_TTL_SECONDS) -> None:
        self._ttl_seconds = max(0.0, float(ttl_seconds))
        self._lock = threading.RLock()
        self._snapshot: _CachedLibrarySnapshot | None = None

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    def invalidate(self) -> None:
        """Clear the cached snapshot immediately (e.g. after paper or fact mutations)."""
        with self._lock:
            self._snapshot = None

    def _get_fresh_snapshot(
        self,
        *,
        paper_store_version: int,
        fact_store_version: int,
    ) -> _CachedLibrarySnapshot | None:
        if self._ttl_seconds <= 0.0:
            return None
        now_mono = time.monotonic()
        with self._lock:
            snap = self._snapshot
            if (
                snap is not None
                and (now_mono - snap.fetched_at_mono) < self._ttl_seconds
                and snap.paper_store_version == paper_store_version
                and snap.fact_store_version == fact_store_version
            ):
                return snap
        return None

    async def get_snapshot(
        self,
        *,
        paper_store: Any,
        fact_store: FactStore | None = None,
        force_refresh: bool = False,
    ) -> tuple[_CachedLibrarySnapshot, bool]:
        """Return ``(snapshot, cache_hit)``, fetching from stores lazily on cache miss."""
        p_ver, f_ver = _store_versions(paper_store, fact_store)
        if not force_refresh:
            cached = self._get_fresh_snapshot(
                paper_store_version=p_ver,
                fact_store_version=f_ver,
            )
            if cached is not None:
                return cached, True

        papers = await _load_all_papers(paper_store)
        papers.sort(key=lambda m: m.created_at_ms, reverse=True)

        fact_available = fact_store is not None
        fact_total = 0
        sampled_facts: list[PaperFact] = []
        if fact_store is not None:
            try:
                fact_total, sampled_facts = await asyncio.gather(
                    asyncio.to_thread(fact_store.count_facts),
                    asyncio.to_thread(fact_store.list_facts, FACT_BREAKDOWN_SAMPLE_LIMIT),
                )
            except Exception as exc:
                logger.warning("library_overview_fact_fetch_failed err=%s", exc)
                fact_available = False
                fact_total = 0
                sampled_facts = []

        p_ver_after, f_ver_after = _store_versions(paper_store, fact_store)
        snap = _CachedLibrarySnapshot(
            papers=papers,
            fact_store_available=fact_available,
            fact_total=max(0, int(fact_total)),
            sampled_facts=list(sampled_facts),
            fetched_at_mono=time.monotonic(),
            as_of_iso=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            paper_store_version=p_ver_after,
            fact_store_version=f_ver_after,
        )
        if self._ttl_seconds > 0.0:
            with self._lock:
                self._snapshot = snap
        return snap, False


async def _load_all_papers(paper_store: Any) -> list[PaperMetadata]:
    """Load paper metadata from either async ``alist_papers`` or sync ``list_papers``."""
    if paper_store is None:
        return []
    alist_fn = getattr(paper_store, "alist_papers", None)
    if callable(alist_fn):
        result = await alist_fn()
        return list(result or [])
    list_fn = getattr(paper_store, "list_papers", None)
    if callable(list_fn):
        result = await asyncio.to_thread(list_fn)
        return list(result or [])
    return []


def render_library_overview(
    *,
    papers: list[PaperMetadata],
    fact_store_available: bool,
    fact_total: int,
    sampled_facts: list[PaperFact],
    as_of: str,
    user_id: str | None = None,
    recent_papers_limit: int = DEFAULT_RECENT_PAPERS_LIMIT,
    recent_facts_limit: int = DEFAULT_RECENT_FACTS_LIMIT,
    top_themes_limit: int = DEFAULT_TOP_THEMES_LIMIT,
    top_topics_limit: int = DEFAULT_TOP_TOPICS_LIMIT,
    mine_only: bool = False,
    scoped_paper_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Build the compact, privacy-sanitized library overview dictionary."""
    papers_cap = max(1, min(int(recent_papers_limit), MAX_RECENT_PAPERS_LIMIT))
    facts_cap = max(0, min(int(recent_facts_limit), MAX_RECENT_FACTS_LIMIT))
    themes_cap = max(1, min(int(top_themes_limit), 20))
    topics_cap = max(1, min(int(top_topics_limit), 20))

    sorted_papers = sorted(papers, key=lambda m: m.created_at_ms, reverse=True)

    status_counts = {"processed": 0, "parsed": 0, "failed": 0}
    added_by_me_count = 0
    theme_counts: Counter[str] = Counter()
    topic_slug_counts: Counter[str] = Counter()
    topic_display_names: dict[str, str] = {}
    sanitized_with_theme: list[tuple[PaperMetadata, str]] = []

    for raw_paper in sorted_papers:
        safe_paper = sanitize_paper_for_user(raw_paper, user_id)
        if safe_paper.status in status_counts:
            status_counts[safe_paper.status] += 1
        if safe_paper.added_by_me:
            added_by_me_count += 1

        theme, topics = _paper_theme_and_topics(safe_paper)
        theme_counts[theme] += 1
        seen_slugs_for_paper: set[str] = set()
        for topic_label in topics:
            slug = normalize_topic_slug(topic_label)
            if not slug or slug in seen_slugs_for_paper:
                continue
            seen_slugs_for_paper.add(slug)
            topic_slug_counts[slug] += 1
            topic_display_names.setdefault(slug, topic_label)

        sanitized_with_theme.append((safe_paper, theme))

    recent_candidates = (
        [(p, t) for p, t in sanitized_with_theme if p.added_by_me]
        if mine_only
        else sanitized_with_theme
    )
    recent_papers: list[dict[str, Any]] = [
        {
            "paper_id": paper.paper_id,
            "title": _truncate_text(paper.title, MAX_TITLE_CHARS),
            "created_at": _ms_to_iso_utc(paper.created_at_ms),
            "source_type": paper.source_type,
            "page_count": int(paper.page_count),
            "theme": theme,
            "added_by_me": bool(paper.added_by_me),
        }
        for paper, theme in recent_candidates[:papers_cap]
    ]

    if fact_store_available:
        normalized_facts = [f.ensure_defaults() for f in sampled_facts]
        normalized_facts.sort(key=lambda f: f.created_at_ms, reverse=True)
        active_facts = [f for f in normalized_facts if f.fact_status != "superseded"]
        verified_count = sum(1 for f in active_facts if f.verification_status == "verified")
        challenged_count = sum(1 for f in active_facts if f.challenge_status != "unchallenged")
        synthesis_count = sum(1 for f in active_facts if _is_cross_paper_synthesis(f))
        superseded_count = len(normalized_facts) - len(active_facts)
        effective_total = max(int(fact_total), len(normalized_facts))
        breakdown_scope = (
            "exact"
            if effective_total <= len(normalized_facts)
            else f"recent_{len(normalized_facts)}"
        )

        recent_facts: list[dict[str, Any]] = []
        if facts_cap > 0:
            for fact in active_facts[:facts_cap]:
                recent_facts.append(
                    {
                        "fact_id": fact.fact_id,
                        "paper_id": fact.paper_id,
                        "paper_title": _truncate_text(fact.paper_title, MAX_TITLE_CHARS),
                        "claim_text": _truncate_text(fact.claim_text, MAX_CLAIM_CHARS),
                        "theme": str(fact.visual_theme),
                        "verification_status": fact.verification_status,
                        "challenge_status": fact.challenge_status,
                        "is_cross_paper_synthesis": _is_cross_paper_synthesis(fact),
                        "created_at": _ms_to_iso_utc(fact.created_at_ms),
                    }
                )

        facts_payload: dict[str, Any] = {
            "total": effective_total,
            "verified": verified_count,
            "challenged": challenged_count,
            "cross_paper_synthesis": synthesis_count,
            "superseded": superseded_count,
            "breakdown_scope": breakdown_scope,
            "recent_facts": recent_facts,
        }
    else:
        facts_payload = {
            "total": 0,
            "available": False,
            "recent_facts": [],
        }

    top_themes = [
        {"theme": theme, "paper_count": count}
        for theme, count in theme_counts.most_common(themes_cap)
    ]
    top_topics = [
        {"topic": topic_display_names[slug], "paper_count": count}
        for slug, count in topic_slug_counts.most_common(topics_cap)
    ]

    payload: dict[str, Any] = {
        "as_of": as_of,
        "papers": {
            "total": len(sorted_papers),
            "processed": status_counts["processed"],
            "parsed": status_counts["parsed"],
            "failed": status_counts["failed"],
            "added_by_me_count": added_by_me_count,
        },
        "recent_papers": recent_papers,
        "facts": facts_payload,
        "top_themes": top_themes,
        "top_topics": top_topics,
    }
    if mine_only:
        payload["filter"] = "mine_only"
    cleaned_scoped = [pid for pid in (scoped_paper_ids or []) if str(pid).strip()]
    if cleaned_scoped:
        payload["chat_scoped_paper_ids_count"] = len(cleaned_scoped)
    return payload


async def build_library_overview(
    *,
    paper_store: Any,
    fact_store: FactStore | None = None,
    cache: LibraryOverviewCache | None = None,
    user_id: str | None = None,
    recent_papers_limit: int = DEFAULT_RECENT_PAPERS_LIMIT,
    recent_facts_limit: int = DEFAULT_RECENT_FACTS_LIMIT,
    top_themes_limit: int = DEFAULT_TOP_THEMES_LIMIT,
    top_topics_limit: int = DEFAULT_TOP_TOPICS_LIMIT,
    mine_only: bool = False,
    scoped_paper_ids: list[str] | None = None,
    force_refresh: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Fetch (with optional TTL cache) and render a compact library overview.

    Returns:
        ``(overview_dict, cache_hit)``
    """
    active_cache = cache if cache is not None else LibraryOverviewCache(ttl_seconds=0.0)
    snapshot, cache_hit = await active_cache.get_snapshot(
        paper_store=paper_store,
        fact_store=fact_store,
        force_refresh=force_refresh,
    )
    overview = render_library_overview(
        papers=snapshot.papers,
        fact_store_available=snapshot.fact_store_available,
        fact_total=snapshot.fact_total,
        sampled_facts=snapshot.sampled_facts,
        as_of=snapshot.as_of_iso,
        user_id=user_id,
        recent_papers_limit=recent_papers_limit,
        recent_facts_limit=recent_facts_limit,
        top_themes_limit=top_themes_limit,
        top_topics_limit=top_topics_limit,
        mine_only=mine_only,
        scoped_paper_ids=scoped_paper_ids,
    )
    return overview, cache_hit
