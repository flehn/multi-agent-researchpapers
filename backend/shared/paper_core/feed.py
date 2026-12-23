"""Paper-backed Knowledge Feed: verified atomic PaperFacts, User Interest Profiles, and ranking.

Storage follows the existing single-table pattern on ``SessionsTable`` (and local JSON for dev/tests):
- Global verified facts (shared across all users, deduplicated per paper):
    PK = ``FACT#GLOBAL``
    SK = ``FACT#<created_at_ms:013d>#<fact_id>``
    GSI1PK = ``PAPER_FACT#<paper_id>``
    GSI1SK = ``FACT#<fact_id>``
- Strictly user-isolated interest profiles & feed state:
    PK = ``USER#<user_id>``
    SK = ``PROFILE#INTERESTS``
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path
from typing import Literal

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError
from pydantic import BaseModel, Field, PrivateAttr, computed_field, field_validator

from paper_core.card_text import CardText
from paper_core.chat_challenges import ChatFactChallenge
from paper_core.models import (
    CausalStrength,
    PaperMetadata,
    _normalize_study_design,
)

InterestSource = Literal["explicit", "paper", "chat", "feedback"]
FactVerificationStatus = Literal["verified", "unverified", "rejected"]
FactLifecycleStatus = Literal["active", "updated", "contested", "superseded"]
ChallengeStatus = Literal["unchallenged", "robust", "nuanced", "contested", "weakened"]
ChallengeType = Literal[
    "direct_contradiction",
    "methodological_critique",
    "scope_boundary",
    "different_outcome",
    "newer_consensus",
    "integrity_alert",
]
ChallengeTrigger = Literal[
    "initial",
    "new_library_paper",
    "scheduled_delta",
    "user_requested",
]
RelativeStrength = Literal["stronger", "comparable", "weaker", "different_scope"]
ChallengeScope = Literal["none", "library_only", "library_and_external"]
ChallengeTier = Literal["high", "standard", "low"]
FeedCategory = Literal["health", "ai", "neuroscience", "others"]
FeedDomain = Literal[
    "ai",
    "neuroscience",
    "nutrition",
    "medicine",
    "psychology",
    "biology",
    "physics",
    "climate",
    "economics",
    "other",
]
VisualTheme = Literal[
    "nutrition",
    "medicine",
    "neuroscience",
    "ai",
    "climate",
    "psychology",
    "biology",
    "physics",
    "editorial",
]

CANONICAL_DOMAINS: tuple[tuple[FeedDomain, str], ...] = (
    ("ai", "AI & Robotics"),
    ("neuroscience", "Neuroscience"),
    ("nutrition", "Nutrition & Metabolism"),
    ("medicine", "Medicine & Clinical"),
    ("psychology", "Psychology & Behavior"),
    ("biology", "Biology & Genetics"),
    ("physics", "Physics & Engineering"),
    ("climate", "Climate & Energy"),
    ("economics", "Economics & Policy"),
    ("other", "Other"),
)

DOMAIN_LABELS: dict[str, str] = dict(CANONICAL_DOMAINS)
_VALID_DOMAINS: frozenset[str] = frozenset(DOMAIN_LABELS.keys())
_VALID_VISUAL_THEMES: frozenset[str] = frozenset(
    {
        "nutrition",
        "medicine",
        "neuroscience",
        "ai",
        "climate",
        "psychology",
        "biology",
        "physics",
        "editorial",
    }
)

_DOMAIN_ALIASES: dict[str, FeedDomain] = {
    "ai": "ai",
    "ai & robotics": "ai",
    "ai and robotics": "ai",
    "artificial intelligence": "ai",
    "machine learning": "ai",
    "robotics": "ai",
    "computer science": "ai",
    "neuroscience": "neuroscience",
    "neuro": "neuroscience",
    "nutrition": "nutrition",
    "nutrition & metabolism": "nutrition",
    "nutrition and metabolism": "nutrition",
    "metabolism": "nutrition",
    "medicine": "medicine",
    "medicine & clinical": "medicine",
    "medicine and clinical": "medicine",
    "clinical": "medicine",
    "health": "medicine",
    "psychology": "psychology",
    "psychology & behavior": "psychology",
    "psychology and behavior": "psychology",
    "behavioral science": "psychology",
    "biology": "biology",
    "biology & genetics": "biology",
    "biology and genetics": "biology",
    "genetics": "biology",
    "biotechnology": "biology",
    "physics": "physics",
    "physics & engineering": "physics",
    "physics and engineering": "physics",
    "engineering": "physics",
    "materials science": "physics",
    "chemistry": "physics",
    "climate": "climate",
    "climate & energy": "climate",
    "climate and energy": "climate",
    "energy": "climate",
    "environment": "climate",
    "economics": "economics",
    "economics & policy": "economics",
    "economics and policy": "economics",
    "policy": "economics",
    "social science": "economics",
    "other": "other",
    "others": "other",
    "editorial": "other",
}

STUDY_DESIGN_LABELS: dict[str, str] = {
    "meta_analysis": "Meta-Analysis",
    "causal_experiment": "Controlled Experiment",
    "quasi_experimental": "Quasi-Experimental",
    "correlational": "Observational",
    "benchmark_simulation": "Benchmark / Simulation",
    "qualitative_case_study": "Case Study",
    "theoretical_review": "Review / Theory",
    "real_world_experiment": "Real-World Test",
    "mathematical_proof": "Mathematical Proof",
}


# Shared by the writer and the checker of facts, so both mean the same by each study type.
STUDY_DESIGN_DEFINITIONS = (
    "meta_analysis (Meta-Analysis) = results of several studies are pooled, or a systematic review "
    "compares them, for this finding; not a model that only uses such results as input; "
    "causal_experiment (Controlled Experiment) = the researchers set the conditions and compared "
    "them, for example a randomized trial or a lab or brain-scan test in which the same people do "
    "every task; "
    "quasi_experimental (Quasi-Experimental) = conditions differed, but not by the researchers' "
    "assignment, such as before and after a new law; "
    "correlational (Observational) = groups, habits or measurements were only observed, including "
    "surveys and estimates modelled from such data; "
    "benchmark_simulation (Benchmark / Simulation) = software or a model was tested on datasets, "
    "standard tests or simulated data; "
    "qualitative_case_study (Case Study) = a few cases, systems or interviews were examined in depth; "
    "theoretical_review (Review / Theory) = an argument, a proposed method without a test, or a "
    "summary of earlier work without pooling; "
    "real_world_experiment (Real-World Test) = a physical system, such as a robot, was tested outside "
    "a simulation; "
    "mathematical_proof (Mathematical Proof) = the authors derive or prove it. "
    "If a finding rests on several papers, use the type of the study behind its main result"
)


def normalize_domain_slug(raw: str | None) -> FeedDomain | None:
    """Map a raw domain label or slug to a canonical FeedDomain via exact lookup (zero regex)."""
    cleaned = " ".join((raw or "").strip().lower().split())
    if not cleaned:
        return None
    if cleaned in _DOMAIN_ALIASES:
        return _DOMAIN_ALIASES[cleaned]
    if cleaned in _VALID_DOMAINS:
        return cleaned  # type: ignore[return-value]
    return None


def normalize_domains(
    raw_domains: list[str] | tuple[str, ...] | None = None,
    *,
    fallback_theme: str | None = None,
    max_items: int = 2,
) -> list[FeedDomain]:
    """Normalize 1-2 canonical domains with pure lookup and legacy visual_theme fallback."""
    out: list[FeedDomain] = []
    seen: set[str] = set()
    for item in raw_domains or ():
        slug = normalize_domain_slug(str(item))
        if slug and slug not in seen:
            seen.add(slug)
            out.append(slug)
            if len(out) >= max_items:
                break
    if len(out) > 1 and "other" in out:
        out = [d for d in out if d != "other"]
    if not out and fallback_theme:
        fb = normalize_domain_slug(fallback_theme)
        if fb:
            out.append(fb)
    if not out:
        out.append("other")
    return out[:max_items]


def primary_visual_theme(
    domains: list[str] | tuple[str, ...] | None = None,
    *,
    fallback: str = "editorial",
) -> VisualTheme:
    """Derive a valid VisualTheme deterministically from canonical domains (zero regex)."""
    for item in domains or ():
        slug = normalize_domain_slug(str(item))
        if slug and slug in _VALID_VISUAL_THEMES:
            return slug  # type: ignore[return-value]
    cleaned_fb = (fallback or "").strip().lower()
    if cleaned_fb in _VALID_VISUAL_THEMES:
        return cleaned_fb  # type: ignore[return-value]
    return "editorial"


def domain_label(slug: str) -> str:
    """Return the human-readable label for a canonical domain slug."""
    norm = normalize_domain_slug(slug)
    return DOMAIN_LABELS.get(norm or "other", "Other")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "about",
        "across",
        "after",
        "again",
        "against",
        "also",
        "among",
        "analysis",
        "and",
        "another",
        "answer",
        "approach",
        "are",
        "based",
        "between",
        "both",
        "can",
        "compare",
        "could",
        "data",
        "does",
        "effect",
        "effects",
        "english",
        "evaluate",
        "everyday",
        "evidence",
        "explain",
        "finding",
        "findings",
        "for",
        "from",
        "give",
        "have",
        "here",
        "how",
        "idea",
        "impact",
        "into",
        "limitations",
        "main",
        "many",
        "method",
        "methods",
        "model",
        "more",
        "most",
        "only",
        "other",
        "over",
        "paper",
        "papers",
        "plain",
        "please",
        "question",
        "research",
        "result",
        "results",
        "review",
        "sample",
        "show",
        "simple",
        "size",
        "some",
        "strong",
        "studies",
        "study",
        "summarize",
        "summary",
        "tell",
        "than",
        "that",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "under",
        "using",
        "very",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "would",
        "your",
    }
)

_KNOWN_DOMAIN_PHRASES: tuple[str, ...] = (
    "nutrition",
    "protein",
    "blood sugar",
    "glycemic control",
    "metabolic health",
    "intermittent fasting",
    "gut microbiome",
    "longevity",
    "sleep",
    "cardiovascular health",
    "exercise physiology",
    "strength training",
    "neuroscience",
    "cognitive health",
    "mental health",
    "clinical trials",
    "machine learning",
    "large language models",
    "multi-agent systems",
    "retrieval augmented generation",
    "reinforcement learning",
    "ai safety",
    "climate science",
    "renewable energy",
    "biotechnology",
    "genomics",
    "immunology",
    "oncology",
    "psychology",
    "behavioral science",
)

MAX_USER_INTERESTS = 60
MAX_FEEDBACK_IDS = 500


_NON_SENTENCE_ABBREVS: frozenset[str] = frozenset(
    {
        "u.s",
        "u.k",
        "e.u",
        "e.g",
        "i.e",
        "vs",
        "al",
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "fig",
        "figs",
        "tab",
        "no",
        "nos",
        "vol",
        "p",
        "pp",
        "st",
        "approx",
        "est",
        "inc",
        "ltd",
        "co",
        "jr",
        "sr",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)


def _is_sentence_end_dot(text: str, dot_idx: int) -> bool:
    """Return False when a period at ``dot_idx`` belongs to an abbreviation or initial."""
    if dot_idx < 0 or dot_idx >= len(text) or text[dot_idx] != ".":
        return True
    # Capture the token immediately preceding the period (including internal dots like "U.S").
    start = dot_idx
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] == "."):
        start -= 1
    token = text[start:dot_idx].lower().strip(".")
    if not token:
        return False
    # Single-letter initials (e.g. "J." or "U.S.") or dotted acronyms (e.g. "U.S.", "Ph.D.").
    if len(token) == 1 and token.isalpha():
        return False
    if "." in token and all(len(part) <= 2 for part in token.split(".") if part):
        return False
    return token not in _NON_SENTENCE_ABBREVS


def truncate_at_word_boundary(text: str, max_chars: int) -> str:
    """Truncate text cleanly on sentence or word boundaries (never slicing mid-word)."""
    cleaned = " ".join((text or "").split()).strip()
    if max_chars <= 0 or len(cleaned) <= max_chars:
        return cleaned

    window = cleaned[: max_chars + 1]
    min_sentence_cut = int(max_chars * 0.55)
    # 1. Prefer ending at a complete sentence boundary within [55%, 100%] of max_chars,
    # skipping abbreviation periods like "U.S.", "et al.", "e.g.", or "Fig.".
    best_sent_end = -1
    for match in re.finditer(r"[.!?](?:\s|$)", window):
        dot_idx = match.start()
        if window[dot_idx] == "." and not _is_sentence_end_dot(cleaned, dot_idx):
            continue
        pos = dot_idx + 1
        if min_sentence_cut <= pos <= max_chars:
            best_sent_end = pos
    if best_sent_end != -1:
        return cleaned[:best_sent_end].strip()

    # 2. Fall back to the last complete word boundary within max_chars (reserving 3 chars for "...").
    budget = max(1, max_chars - 3)
    cut = cleaned[: budget + 1]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    else:
        return cleaned[:max_chars].strip()
    cut = cut.rstrip(" ,;:-/\\|([{")
    if cut.count("(") > cut.count(")"):
        cut = cut[: cut.rfind("(")].rstrip(" ,;:-")
    if cut.count("[") > cut.count("]"):
        cut = cut[: cut.rfind("[")].rstrip(" ,;:-")
    if not cut:
        return cleaned[:max_chars].strip()
    if cut.endswith(("!", "?")) or (cut.endswith(".") and _is_sentence_end_dot(cut, len(cut) - 1)):
        return cut
    return f"{cut}..."


def normalize_topic_slug(raw: str) -> str:
    """Convert any topic label into a stable lowercase kebab-case slug."""
    cleaned = re.sub(r"[^a-z0-9]+", "-", (raw or "").strip().lower()).strip("-")
    if len(cleaned) <= 64:
        return cleaned
    trimmed = cleaned[:65].rsplit("-", 1)[0] if "-" in cleaned[:65] else cleaned[:64]
    return trimmed.strip("-")


def prettify_topic_label(raw: str) -> str:
    """Format a topic label cleanly for UI display while preserving acronyms."""
    text = " ".join((raw or "").replace("_", " ").replace("-", " ").split()).strip()
    if not text:
        return ""
    acronyms = {"ai", "llm", "llms", "rag", "ml", "nlp", "rct", "rcts", "dna", "rna", "vo2", "mri", "glp"}
    words: list[str] = []
    for token in text.split():
        low = token.lower()
        if low in acronyms:
            words.append(low.upper())
        elif any(ch.isupper() for ch in token[1:]):
            words.append(token)
        else:
            words.append(token.capitalize())
    joined = " ".join(words)
    if len(joined) <= 64:
        return joined
    cut = joined[:65].rsplit(" ", 1)[0] if " " in joined[:65] else joined[:64]
    return cut.rstrip(" ,;:-")


def normalize_topic_list(
    raw_topics: list[str] | tuple[str, ...] | None,
    *,
    max_items: int = 8,
) -> list[str]:
    """Deduplicate topic labels by kebab-case slug and format consistently for display."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in raw_topics or []:
        text = str(raw or "").strip()
        if not text:
            continue
        slug = normalize_topic_slug(text)
        if not slug or slug in seen or len(slug) < 2:
            continue
        seen.add(slug)
        label = prettify_topic_label(text)
        if label:
            cleaned.append(label)
        if len(cleaned) >= max_items:
            break
    return cleaned


_CORPORATE_AUTHOR_WORDS: frozenset[str] = frozenset(
    {
        "team",
        "group",
        "collaboration",
        "consortium",
        "committee",
        "institute",
        "organization",
        "organisation",
        "foundation",
        "labs",
        "lab",
        "research",
        "ai",
        "deepmind",
        "openai",
        "anthropic",
        "google",
        "meta",
        "microsoft",
        "nvidia",
        "mistral",
        "qwen",
        "deepseek",
        "huggingface",
        "stability",
        "cohere",
        "allenai",
    }
)


def _clean_citation_segment(text: str, max_len: int) -> str:
    """Truncate a citation segment cleanly on word boundaries without unclosed parens or trailing punctuation."""
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) > max_len:
        cut = cleaned[: max_len + 1]
        cleaned = cut.rsplit(" ", 1)[0] if " " in cut else cleaned[:max_len]
    # Strip any trailing unclosed opening paren/bracket segment like "(v2" or "[preprint"
    if cleaned.count("(") > cleaned.count(")"):
        cleaned = cleaned[: cleaned.rfind("(")]
    if cleaned.count("[") > cleaned.count("]"):
        cleaned = cleaned[: cleaned.rfind("[")]
    cleaned = cleaned.strip(" ,;:-/\\|(")
    return cleaned


def _is_corporate_author(author: str) -> bool:
    tokens = [re.sub(r"[^a-z0-9]", "", tok.lower()) for tok in author.split()]
    tokens = [t for t in tokens if t]
    if not tokens:
        return False
    return any(tok in _CORPORATE_AUTHOR_WORDS for tok in tokens)


def format_short_citation(
    *,
    authors: list[str] | None = None,
    journal: str = "",
    publication_year: int | None = None,
    fallback_title: str = "",
) -> str:
    """Build a crisp uppercase citation line like ``KHALIL ET AL., AM J CLIN NUTR, 2023``."""
    parts: list[str] = []
    clean_authors = [a.strip() for a in (authors or []) if a and a.strip()]
    if clean_authors:
        first = clean_authors[0]
        if _is_corporate_author(first):
            team_label = _clean_citation_segment(re.sub(r"[^A-Za-z0-9\s\-&']", "", first), 32)
            if team_label:
                if len(clean_authors) > 1:
                    parts.append(f"{team_label.upper()} ET AL.")
                else:
                    parts.append(team_label.upper())
        else:
            if "," in first:
                surname = first.split(",", 1)[0].strip()
            else:
                tokens = first.split()
                if (
                    len(tokens) >= 2
                    and len(tokens[-1].rstrip(".")) <= 2
                    and tokens[-1].rstrip(".").isalpha()
                ):
                    surname = tokens[0].strip()
                else:
                    surname = tokens[-1].strip()
            surname = re.sub(r"[^A-Za-z0-9\-']", "", surname) or _clean_citation_segment(first, 24)
            if len(clean_authors) > 1:
                parts.append(f"{surname.upper()} ET AL.")
            else:
                parts.append(surname.upper())
    elif fallback_title.strip():
        cleaned_title = _clean_citation_segment(fallback_title, 36)
        if cleaned_title:
            parts.append(cleaned_title.upper())

    clean_journal = _clean_citation_segment(journal, 42)
    if clean_journal:
        parts.append(clean_journal.upper())

    if publication_year and 1900 <= publication_year <= 2100:
        parts.append(str(publication_year))

    return ", ".join(parts) if parts else "RESEARCH ARCHIVE"


def extract_topics_from_paper(paper: PaperMetadata) -> list[str]:
    """Extract clean interest topic labels from an ingested paper's analysis/title."""
    topics: list[str] = []
    seen: set[str] = set()
    analysis = paper.analysis
    if analysis and analysis.topics:
        for raw in analysis.topics[:8]:
            slug = normalize_topic_slug(raw)
            if slug and slug not in seen and len(slug) >= 2:
                seen.add(slug)
                topics.append(prettify_topic_label(raw))
    if len(topics) < 2 and paper.title:
        lower_title = paper.title.lower()
        for phrase in _KNOWN_DOMAIN_PHRASES:
            if phrase in lower_title:
                slug = normalize_topic_slug(phrase)
                if slug not in seen:
                    seen.add(slug)
                    topics.append(prettify_topic_label(phrase))
    return topics[:6]


def extract_topics_from_chat_turn(
    prompt: str,
    *,
    cited_papers: list[PaperMetadata] | None = None,
    known_topics: list[str] | None = None,
) -> list[str]:
    """Passively infer user topic interests from a chat question and its cited papers."""
    inferred: list[str] = []
    seen: set[str] = set()

    def _add(label: str) -> None:
        slug = normalize_topic_slug(label)
        if not slug or slug in seen or slug in _STOPWORDS or len(slug) < 3:
            return
        seen.add(slug)
        inferred.append(prettify_topic_label(label))

    # 1. Topics from papers actually cited/evaluated in the assistant's response (highest signal)
    for paper in (cited_papers or [])[:4]:
        for t in extract_topics_from_paper(paper)[:3]:
            _add(t)

    # 2. Match user prompt against known domain taxonomy and existing corpus topics
    lower_prompt = f" {' '.join((prompt or '').lower().split())} "
    candidates = [*_KNOWN_DOMAIN_PHRASES, *(known_topics or [])]
    for phrase in candidates:
        cleaned = " ".join(phrase.lower().split())
        if len(cleaned) < 3:
            continue
        if re.search(rf"\b{re.escape(cleaned)}\b", lower_prompt):
            _add(phrase)

    return inferred[:6]


class FactGlossaryTerm(BaseModel):
    """Plain-English explanation of a technical/scientific term referenced in a PaperFact."""

    term: str
    plain_meaning: CardText


_STUDY_METHOD_GLOSSARY: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("randomized crossover", "randomised crossover"),
        "Randomized crossover trial",
        "A clinical experiment where every participant receives both the intervention and the control in a randomized order (separated by a washout period), so each person serves as their own control and individual differences cancel out.",
    ),
    (
        ("bayesian meta-analysis",),
        "Bayesian meta-analysis",
        "A statistical synthesis combining data from multiple independent studies using Bayesian probability, producing credible intervals that estimate the direct probability of an effect size given the evidence.",
    ),
    (
        ("meta-analysis",),
        "Meta-analysis",
        "A quantitative review that pools data across multiple independent studies on the same question to estimate an overall effect size with higher statistical precision than any single trial.",
    ),
    (
        ("randomized controlled trial", "randomised controlled trial", "rcts", "rct"),
        "Randomized controlled trial (RCT)",
        "An experiment that randomly assigns participants to an active intervention or a control group, minimizing bias so differences in outcomes can be attributed to the intervention itself.",
    ),
    (
        ("quasi-experimental",),
        "Quasi-experimental study",
        "A study comparing intervention and control groups without full random assignment (for example via natural experiments or matched cohorts), offering stronger causal clues than pure correlation but with some residual confounding risk.",
    ),
    (
        ("observational", "cohort study", "correlational", "cross-sectional"),
        "Observational study",
        "A study that tracks people or data without assigning an intervention; it reveals real-world associations, but cannot by itself prove cause and effect because other lifestyle or baseline factors may differ.",
    ),
    (
        ("benchmark evaluation", "benchmark"),
        "Benchmark evaluation",
        "A standardized performance test comparing models or algorithms on fixed datasets and metrics under controlled conditions; results depend on how representative those benchmarks are of real-world tasks.",
    ),
    (
        ("theoretical review", "conceptual framework", "literature review"),
        "Theoretical review",
        "A scholarly synthesis that organizes prior empirical studies into an overarching framework or model without reporting a single new experiment.",
    ),
)

_STUDY_DESIGN_FALLBACK_GLOSSARY: dict[str, tuple[str, str]] = {
    "meta_analysis": (
        "Meta-analysis",
        "A statistical synthesis pooling results from multiple independent studies to produce a more reliable overall estimate than any single study alone.",
    ),
    "causal_experiment": (
        "Controlled experiment",
        "A study where researchers deliberately change one factor and compare the outcome with a control condition.",
    ),
    "quasi_experimental": (
        "Quasi-experimental study",
        "A study estimating causal effects without full randomization (such as matched cohorts or natural experiments), stronger than simple correlation but more susceptible to confounding than an RCT.",
    ),
    "correlational": (
        "Observational study",
        "A non-randomized study measuring associations between variables in the real world; useful for spotting patterns, though it cannot alone prove causation.",
    ),
    "benchmark_simulation": (
        "Benchmark evaluation",
        "A controlled test comparing models or systems on standardized datasets and metrics rather than randomized human trials.",
    ),
    "qualitative_case_study": (
        "Case study",
        "An in-depth examination of specific instances or participants that offers rich context but limited statistical generalizability.",
    ),
    "theoretical_review": (
        "Theoretical review",
        "A synthesis of existing research proposing a conceptual model or research agenda rather than presenting new experimental data.",
    ),
    "real_world_experiment": (
        "Real-world test",
        "A test on physical systems, such as real robots, rather than in a simulation; results depend on the tasks and settings that were tried.",
    ),
    "mathematical_proof": (
        "Mathematical proof",
        "A result derived by logic from stated assumptions; it holds whenever those assumptions hold, without needing measurements.",
    ),
}

_OUTCOME_GLOSSARY: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("post-meal glucose", "postprandial glucose", "blood sugar peak", "peak glucose"),
        "Post-meal glucose peak",
        "The highest blood sugar concentration reached after eating a meal (typically 30–60 minutes post-meal), measured in mg/dL or mmol/L. Lowering this peak means a gentler blood-sugar rise rather than a sharp spike.",
    ),
    (
        ("area under the curve", "glucose auc", "iauc"),
        "Glucose area under the curve (AUC)",
        "Total blood sugar exposure over the hours after a meal (combining both how high the spike goes and how long it stays elevated); a lower AUC reflects a smaller overall glycemic load.",
    ),
    (
        ("gastric emptying",),
        "Gastric emptying rate",
        "How quickly food moves from the stomach into the small intestine; slower gastric emptying releases carbohydrates more gradually, which helps flatten post-meal blood sugar spikes.",
    ),
    (
        ("glp-1",),
        "GLP-1 (Glucagon-like peptide-1)",
        "A gut hormone released after eating that stimulates insulin secretion, slows stomach emptying, and signals fullness to the brain.",
    ),
    (
        ("smd =", "smd:", "standardized mean difference"),
        "Standardized mean difference (SMD)",
        "A unit-free effect-size measure expressed in standard deviations so studies using different scales can be pooled; roughly 0.2 is small, 0.5 is moderate, and 0.8+ is large.",
    ),
    (
        ("exact match",),
        "Exact Match (EM)",
        "A strict QA accuracy metric counting the percentage of model answers that match the reference ground-truth answer word-for-word.",
    ),
    (
        ("bleu",),
        "BLEU score",
        "An automatic machine-translation quality score (0–100) measuring n-gram overlap between a model's output and human reference translations; gains of 1–2+ points are typically noticeable.",
    ),
)

_OUTCOME_PRACTICAL_MEANINGS: tuple[tuple[tuple[str, ...], str], ...] = (
    (
        ("post-meal glucose", "postprandial glucose", "blood sugar peak", "peak glucose"),
        "Reducing the post-meal glucose peak means blood sugar rises more gradually after eating rather than spiking sharply, placing less acute demand on insulin production and supporting steadier energy and metabolic health.",
    ),
    (
        ("area under the curve", "glucose auc", "iauc"),
        "Lowering glucose AUC means the body experiences less total blood-sugar exposure across the hours after a meal, reducing overall glycemic load.",
    ),
    (
        ("gastric emptying",),
        "Slower gastric emptying delivers nutrients from the stomach into the bloodstream more gradually, helping prevent abrupt post-meal glucose spikes and prolonging fullness.",
    ),
)


_STUDY_DESIGN_METHOD_FALLBACKS: dict[str, str] = {
    "meta_analysis": "Researchers pooled and re-analyzed data from multiple independent studies to look for an overall pattern.",
    "causal_experiment": "Researchers ran a controlled experiment (such as assigning participants to treatment vs. control groups) to test cause and effect.",
    "quasi_experimental": "Researchers compared naturally occurring or matched groups without full random assignment.",
    "correlational": "Researchers observed existing groups or survey/real-world data without assigning an intervention, which shows associations rather than proving cause and effect.",
    "benchmark_simulation": "Researchers evaluated systems or models on standardized tests or simulations under controlled conditions.",
    "qualitative_case_study": "Researchers examined specific cases or participants in depth rather than running a large statistical trial.",
    "theoretical_review": "Authors synthesized existing research and theory without collecting new experimental data.",
    "real_world_experiment": "Researchers tested the system on physical equipment in real settings rather than in a simulation.",
    "mathematical_proof": "Authors derived the result mathematically from stated assumptions.",
}


def _infer_plain_description(existing: str, *, claim_text: str, framing: str) -> str:
    """Return existing plain_description or synthesize a practical outcome explanation for known biomarkers."""
    cleaned = " ".join((existing or "").split()).strip()
    if cleaned:
        return cleaned
    haystack = f"{framing} {claim_text}".lower()
    for triggers, explanation in _OUTCOME_PRACTICAL_MEANINGS:
        if any(t in haystack for t in triggers):
            return explanation
    return ""


def _infer_methodology_summary(
    existing: str,
    *,
    study_design: str,
    sample_size: str = "",
) -> str:
    """Return existing methodology_summary or a plain-English fallback based on study design."""
    cleaned = " ".join((existing or "").split()).strip()
    if cleaned:
        return cleaned
    base = _STUDY_DESIGN_METHOD_FALLBACKS.get(study_design, "")
    if base and sample_size.strip():
        return f"{base} Sample: {sample_size.strip()}."
    return base


_STUDY_DESIGN_FAMILY_STEMS: tuple[tuple[str, ...], ...] = (
    (
        "randomized",
        "randomised",
        "rct",
        "field experiment",
        "controlled trial",
        "clinical trial",
        "crossover",
        "cluster trial",
    ),
    ("meta analysis", "systematic review", "bayesian meta"),
    (
        "quasi experimental",
        "difference in differences",
        "regression discontinuity",
        "instrumental variable",
        "natural experiment",
        "matched cohort",
    ),
    ("observational", "cohort", "cross sectional", "correlational", "longitudinal"),
    ("benchmark", "ablation", "simulation"),
    ("theoretical review", "conceptual framework", "literature review"),
)


def _study_design_family_index(norm_term: str) -> int | None:
    for idx, stems in enumerate(_STUDY_DESIGN_FAMILY_STEMS):
        if any(stem in norm_term for stem in stems):
            return idx
    return None


def _enrich_fact_glossary(
    existing: list[FactGlossaryTerm],
    *,
    claim_text: str,
    framing: str,
    study_design: str,
) -> list[FactGlossaryTerm]:
    """Ensure specialized terms mentioned in a PaperFact are explained in plain English."""
    out: list[FactGlossaryTerm] = []
    seen: set[str] = set()
    covered_design_families: set[int] = set()
    for item in existing:
        key = re.sub(r"[^a-z0-9]+", " ", item.term.lower()).strip()
        if key and key not in seen:
            seen.add(key)
            fam = _study_design_family_index(key)
            if fam is not None:
                covered_design_families.add(fam)
            out.append(item)

    haystack = f"{framing} {claim_text}".lower()

    def _already_covered(label: str, triggers: tuple[str, ...]) -> bool:
        norm_label = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
        if norm_label in seen:
            return True
        fam = _study_design_family_index(norm_label)
        if fam is not None and fam in covered_design_families:
            return True
        for s in seen:
            if norm_label in s or s in norm_label:
                return True
            if any(t in s for t in triggers if len(t) >= 5):
                return True
        return False

    # 1. Include study-methodology term if explicitly referenced or when glossary is empty
    matched_method = False
    for triggers, label, meaning in _STUDY_METHOD_GLOSSARY:
        if any(t in haystack for t in triggers):
            matched_method = True
            if not _already_covered(label, triggers):
                out.insert(0, FactGlossaryTerm(term=label, plain_meaning=meaning))
                norm_l = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
                seen.add(norm_l)
                fam = _study_design_family_index(norm_l)
                if fam is not None:
                    covered_design_families.add(fam)
            break
    if not matched_method and not out and study_design in _STUDY_DESIGN_FALLBACK_GLOSSARY:
        label, meaning = _STUDY_DESIGN_FALLBACK_GLOSSARY[study_design]
        if not _already_covered(label, (label.lower(),)):
            out.insert(0, FactGlossaryTerm(term=label, plain_meaning=meaning))
            norm_l = re.sub(r"[^a-z0-9]+", " ", label.lower()).strip()
            seen.add(norm_l)
            fam = _study_design_family_index(norm_l)
            if fam is not None:
                covered_design_families.add(fam)

    # 2. Fill recognized outcome / technical terms if the card has fewer than 5 terms
    for triggers, label, meaning in _OUTCOME_GLOSSARY:
        if len(out) >= 5:
            break
        if any(t in haystack for t in triggers) and not _already_covered(label, triggers):
            out.append(FactGlossaryTerm(term=label, plain_meaning=meaning))
            seen.add(re.sub(r"[^a-z0-9]+", " ", label.lower()).strip())

    return out[:6]


class FalsifiabilityFrame(BaseModel):
    """Structured falsifiability spec emitted during extraction to drive adversarial challenge queries."""

    core_proposition: str = ""
    scope_conditions: str = ""
    adversarial_queries: list[str] = Field(default_factory=list)
    challenge_tier: ChallengeTier = "standard"


class FactChallengeEntry(BaseModel):
    """One structured counter-evidence or boundary-condition record attached to a PaperFact."""

    challenge_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    challenge_type: ChallengeType = "scope_boundary"
    source_scope: Literal["in_library", "external_abstract"] = "in_library"
    trigger: ChallengeTrigger = "initial"
    detected_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    paper_id: str | None = None
    title: str
    citation_short: str = ""
    doi: str = ""
    openalex_id: str = ""
    publication_year: int | None = None
    study_design: CausalStrength = "correlational"
    sample_size: str = ""
    is_preprint: bool = False
    open_access_url: str = ""
    why_it_challenges: CardText = ""
    why_they_differ: CardText = ""
    relative_strength: RelativeStrength = "comparable"
    evidence_snippet: str = ""
    grounding_probability: float = 0.0

    @field_validator("study_design", mode="before")
    @classmethod
    def _v_challenge_design(cls, value: object) -> str:
        return _normalize_study_design(value)


class ChallengeCheckLog(BaseModel):
    """Lightweight append-only audit entry recording each challenge/sweep pass on a fact."""

    checked_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    trigger: ChallengeTrigger = "initial"
    scope: ChallengeScope = "library_only"
    candidates_scanned: int = 0
    new_challenges_added: int = 0
    previous_status: ChallengeStatus = "unchallenged"
    new_status: ChallengeStatus = "unchallenged"
    note: str = ""


class FactWatchEntry(BaseModel):
    """Scheduled temporal re-challenge pointer stored under ``PK = FACT_WATCH#DUE``."""

    fact_id: str
    paper_id: str
    due_at_ms: int
    challenge_tier: ChallengeTier = "standard"
    source_doi: str = ""
    source_openalex_id: str = ""
    last_challenged_at_ms: int | None = None


class PaperFact(BaseModel):
    """Plain-English, paper-backed research fact with structured context subsections."""

    fact_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:14])
    paper_id: str
    paper_title: str
    framing: CardText = ""
    claim_text: CardText
    highlight_phrase: CardText = ""
    # Plain opening, set only after a model checked all three texts against the paper (fact_intro.py).
    intro_question: CardText = ""
    intro_background: CardText = ""
    simple_finding: CardText = ""
    plain_description: CardText = ""
    methodology_summary: CardText = ""
    glossary: list[FactGlossaryTerm] = Field(default_factory=list)
    citation_short: str = ""
    supporting_paper_ids: list[str] = Field(default_factory=list)
    supporting_citations: list[str] = Field(default_factory=list)
    study_design: CausalStrength = "correlational"
    study_design_label: str = ""
    evidence_rating: int = Field(default=3, ge=1, le=5)
    proves_causation: bool = False
    sample_size: CardText = ""
    key_caveat: CardText = ""
    evidence_quote: str = ""
    citation_pages: list[int] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    domains: list[FeedDomain] = Field(default_factory=list)
    visual_asset_id: str | None = None
    visual_theme: VisualTheme = "editorial"
    verification_status: FactVerificationStatus = "unverified"
    verification_probability: float = 0.0
    verification_confidence: float = 0.0
    verification_model_id: str = ""
    fact_status: FactLifecycleStatus = "active"
    version: int = Field(default=1, ge=1)
    supersedes_fact_id: str | None = None
    superseded_by_fact_id: str | None = None
    contradicting_paper_ids: list[str] = Field(default_factory=list)
    revision_note: CardText = ""
    # 5-stage + temporal adversarial challenge fields (all optional/defaulted for backward compatibility)
    falsifiability: FalsifiabilityFrame | None = None
    source_doi: str = ""
    source_openalex_id: str = ""
    challenge_status: ChallengeStatus = "unchallenged"
    challenge_scope: ChallengeScope = "none"
    challenge_version: int = Field(default=0, ge=0)
    challenges: list[FactChallengeEntry] = Field(default_factory=list)
    reconciled_takeaway: CardText = ""
    last_challenged_at_ms: int | None = None
    next_challenge_after_ms: int | None = None
    status_changed_at_ms: int | None = None
    challenge_history: list[ChallengeCheckLog] = Field(default_factory=list)
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))

    _defaults_ensured: bool = PrivateAttr(default=False)
    _cached_slugs: frozenset[str] | None = PrivateAttr(default=None)
    _cached_tokens: frozenset[str] | None = PrivateAttr(default=None)

    @field_validator("study_design", mode="before")
    @classmethod
    def _v_design(cls, value: object) -> str:
        return _normalize_study_design(value)

    @field_validator("domains", mode="before")
    @classmethod
    def _v_domains(cls, value: object) -> list[FeedDomain]:
        if not isinstance(value, (list, tuple)):
            return []
        out: list[FeedDomain] = []
        seen: set[str] = set()
        for item in value:
            slug = normalize_domain_slug(str(item))
            if slug and slug not in seen:
                seen.add(slug)
                out.append(slug)
                if len(out) >= 2:
                    break
        return out

    @field_validator("evidence_rating", mode="before")
    @classmethod
    def _v_rating(cls, value: object) -> int:
        try:
            num = int(round(float(value)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 3
        return max(1, min(5, num))

    def get_match_slugs(self) -> frozenset[str]:
        if self._cached_slugs is None:
            slugs = {normalize_topic_slug(t) for t in self.topics}
            for d in self.domains:
                slugs.add(normalize_topic_slug(d))
            slugs.add(normalize_topic_slug(self.visual_theme))
            slugs.discard("")
            self._cached_slugs = frozenset(slugs)
        return self._cached_slugs

    def get_match_tokens(self) -> frozenset[str]:
        if self._cached_tokens is None:
            self._cached_tokens = frozenset(
                _tokenize_for_match(
                    f"{' '.join(self.topics)} {self.paper_title} {self.claim_text} {self.framing}"
                )
            )
        return self._cached_tokens

    def ensure_defaults(self) -> PaperFact:
        """Normalize derived display fields, canonical domains, and visual_theme (zero regex)."""
        if self._defaults_ensured:
            return self
        design_label = self.study_design_label.strip() or STUDY_DESIGN_LABELS.get(
            self.study_design, "Research Study"
        )
        domains = normalize_domains(self.domains, fallback_theme=self.visual_theme)
        theme = primary_visual_theme(domains, fallback=self.visual_theme)
        clean_topics: list[str] = []
        seen: set[str] = set()
        for t in self.topics:
            slug = normalize_topic_slug(t)
            if slug and slug not in seen:
                seen.add(slug)
                clean_topics.append(prettify_topic_label(t))
        supporting_ids = list(
            dict.fromkeys([p for p in ([self.paper_id] + list(self.supporting_paper_ids)) if p])
        )
        raw_cites = list(self.supporting_citations) if self.supporting_citations else (
            [self.citation_short] if self.citation_short else []
        )
        supporting_cites = list(dict.fromkeys([c for c in raw_cites if c]))
        enriched_glossary = _enrich_fact_glossary(
            self.glossary,
            claim_text=self.claim_text,
            framing=self.framing,
            study_design=self.study_design,
        )
        plain_desc = truncate_at_word_boundary(
            _infer_plain_description(
                self.plain_description,
                claim_text=self.claim_text,
                framing=self.framing,
            ),
            640,
        )
        method_summary = truncate_at_word_boundary(
            _infer_methodology_summary(
                self.methodology_summary,
                study_design=self.study_design,
                sample_size=self.sample_size,
            ),
            520,
        )
        clean_claim = truncate_at_word_boundary(self.claim_text, 420)
        clean_highlight = self.highlight_phrase.strip()
        if clean_highlight and clean_highlight not in clean_claim:
            clean_highlight = ""
        normalized = self.model_copy(
            update={
                "framing": truncate_at_word_boundary(self.framing, 140),
                "claim_text": clean_claim,
                "highlight_phrase": clean_highlight,
                "citation_short": truncate_at_word_boundary(self.citation_short, 140),
                "sample_size": truncate_at_word_boundary(self.sample_size, 160),
                "key_caveat": truncate_at_word_boundary(self.key_caveat, 420),
                "evidence_quote": truncate_at_word_boundary(self.evidence_quote, 380),
                "revision_note": truncate_at_word_boundary(self.revision_note, 360),
                "reconciled_takeaway": truncate_at_word_boundary(self.reconciled_takeaway, 600),
                "study_design_label": design_label,
                "domains": domains,
                "visual_theme": theme,
                "topics": clean_topics[:8],
                "supporting_paper_ids": supporting_ids,
                "supporting_citations": supporting_cites,
                "plain_description": plain_desc,
                "methodology_summary": method_summary,
                "glossary": enriched_glossary,
            }
        )
        normalized._defaults_ensured = True
        return normalized


class UserInterest(BaseModel):
    """Single user area of interest, either explicitly added or passively inferred over time."""

    slug: str
    label: str
    source: InterestSource = "explicit"
    weight: float = Field(default=1.0, ge=0.05, le=20.0)
    pinned: bool = False
    muted: bool = False
    signal_count: int = Field(default=1, ge=1)
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))
    updated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class UserInterestProfile(BaseModel):
    """Strictly user-scoped interest profile and feed interaction state."""

    interests: list[UserInterest] = Field(default_factory=list)
    saved_fact_ids: list[str] = Field(default_factory=list)
    saved_fact_versions: dict[str, int] = Field(default_factory=dict)
    liked_fact_ids: list[str] = Field(default_factory=list)
    dismissed_fact_ids: list[str] = Field(default_factory=list)
    updated_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


def feed_category(theme: VisualTheme | str) -> FeedCategory:
    """Group canonical domain/theme into legacy 4-bucket FeedCategory for backward compatibility."""
    if theme in {"nutrition", "medicine", "psychology"}:
        return "health"
    if theme == "ai":
        return "ai"
    if theme == "neuroscience":
        return "neuroscience"
    return "others"


def fact_matches_category(fact: PaperFact, category: FeedCategory) -> bool:
    """Return True if any of the fact's canonical domains (or visual_theme) maps to ``category``."""
    domains = fact.domains or normalize_domains(None, fallback_theme=fact.visual_theme)
    return any(feed_category(d) == category for d in domains)


class FeedDomainCount(BaseModel):
    """Domain pill metadata returned in GET /api/feed for dynamic filter rendering."""

    slug: FeedDomain
    label: str
    count: int = 0


def compute_available_domains(
    facts: list[PaperFact],
    *,
    include_unverified: bool = False,
    include_superseded: bool = False,
) -> list[FeedDomainCount]:
    """Count visible facts per canonical domain, sorted by count descending with 'other' last."""
    counts: dict[str, int] = {}
    for raw_fact in facts:
        fact = raw_fact.ensure_defaults()
        if fact.verification_status == "rejected":
            continue
        if not include_unverified and fact.verification_status != "verified":
            continue
        if fact.fact_status == "superseded" and not include_superseded:
            continue
        for dom in fact.domains:
            counts[dom] = counts.get(dom, 0) + 1

    order_index = {slug: idx for idx, (slug, _) in enumerate(CANONICAL_DOMAINS)}
    items = [
        FeedDomainCount(slug=slug, label=DOMAIN_LABELS[slug], count=counts[slug])
        for slug, _ in CANONICAL_DOMAINS
        if counts.get(slug, 0) > 0
    ]
    items.sort(
        key=lambda item: (
            1 if item.slug == "other" else 0,
            -item.count,
            order_index.get(item.slug, 999),
        )
    )
    return items


class FeedFactCard(PaperFact):
    """Personalized view of a PaperFact served to a user's timeline."""

    relevance_score: float = 0.0
    published_year: int = 0
    related_count: int = 0
    matched_interests: list[str] = Field(default_factory=list)
    saved: bool = False
    liked: bool = False
    evidence_updated: bool = False
    visual_image_url: str = ""

    @computed_field
    @property
    def category(self) -> FeedCategory:
        return feed_category(self.domains[0] if self.domains else self.visual_theme)


class FeedResponse(BaseModel):
    """Full personalized Knowledge Feed payload returned by GET /api/feed."""

    items: list[FeedFactCard] = Field(default_factory=list)
    profile: UserInterestProfile = Field(default_factory=UserInterestProfile)
    available_domains: list[FeedDomainCount] = Field(default_factory=list)
    total_verified_facts: int = 0
    papers_total: int = 0
    papers_with_facts: int = 0
    papers_needing_backfill: int = 0
    next_cursor: str | None = None
    has_more: bool = False


class BackfillFactsResult(BaseModel):
    """Summary returned after backfilling PaperFact cards for existing library papers."""

    papers_scanned: int = 0
    papers_processed: int = 0
    papers_skipped_existing: int = 0
    facts_created: int = 0
    facts_verified: int = 0
    facts_rejected: int = 0
    errors: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Personalized Feed Ranking
# ---------------------------------------------------------------------------

_CITATION_YEAR_RE = re.compile(r"\b(?:19|20)[0-9]{2}\b")

_DESIGN_RIGOR_BONUS: dict[str, float] = {
    "meta_analysis": 1.0,
    "causal_experiment": 0.9,
    "quasi_experimental": 0.65,
    "benchmark_simulation": 0.55,
    "correlational": 0.4,
    "theoretical_review": 0.35,
    "real_world_experiment": 0.6,
    "mathematical_proof": 0.55,
    "qualitative_case_study": 0.25,
}


def effective_interest_weight(interest: UserInterest, now_ms: int | None = None) -> float:
    """Compute time-decayed weight for an interest (explicit/pinned interests do not decay)."""
    if interest.muted:
        return 0.0
    if interest.pinned or interest.source == "explicit":
        return interest.weight * (1.35 if interest.pinned else 1.0)
    now = now_ms or int(time.time() * 1000)
    age_days = max(0.0, (now - interest.updated_at_ms) / 86_400_000.0)
    decay = math.pow(0.5, age_days / 45.0)
    return interest.weight * decay


def _tokenize_for_match(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        if tok not in _STOPWORDS
    }


def _score_fact_search_match(fact: PaperFact, query: str) -> float:
    """Score a PaperFact against a search query using fact content fields only.

    Intentionally excludes paper-level metadata (paper_title, citation_short,
    supporting_citations, paper_id) so feed search matches verified facts only.
    """
    q_clean = " ".join((query or "").lower().split())
    if not q_clean:
        return 0.0
    terms = re.findall(r"[a-z0-9]+", q_clean)
    if not terms:
        terms = q_clean.split()
    if not terms:
        return 0.0

    claim_blob = " ".join(
        part
        for part in (
            fact.claim_text,
            fact.highlight_phrase,
            fact.framing,
            fact.intro_question,
            fact.simple_finding,
        )
        if part
    ).lower()
    context_blob = " ".join(
        part
        for part in (
            fact.plain_description,
            fact.intro_background,
            fact.key_caveat,
            fact.methodology_summary,
            fact.evidence_quote,
            fact.revision_note,
            fact.sample_size,
            fact.study_design_label,
        )
        if part
    ).lower()
    meta_parts: list[str] = list(fact.topics or [])
    for entry in fact.glossary or []:
        if entry.term:
            meta_parts.append(entry.term)
        if entry.plain_meaning:
            meta_parts.append(entry.plain_meaning)
    meta_blob = " ".join(meta_parts).lower()

    combined_blob = f"{claim_blob}\n{context_blob}\n{meta_blob}"
    if not all(term in combined_blob for term in terms):
        return 0.0

    score = 0.5
    if q_clean in claim_blob:
        score += 6.0
    elif q_clean in context_blob:
        score += 3.5
    elif q_clean in meta_blob:
        score += 2.5

    denom = max(1, len(terms))
    claim_hits = sum(1 for t in terms if t in claim_blob)
    context_hits = sum(1 for t in terms if t in context_blob)
    meta_hits = sum(1 for t in terms if t in meta_blob)
    score += 2.5 * (claim_hits / denom)
    score += 1.2 * (context_hits / denom)
    score += 0.8 * (meta_hits / denom)
    return round(score, 4)


def fact_published_year(fact: PaperFact, *, now_ms: int) -> int:
    """Newest publication year among the papers behind a fact, or 0 when none is known.

    A citation ends with its year; an earlier number can belong to the journal name. Papers under
    review can name next year's venue, so the year is capped at the current one.
    """
    citations = fact.supporting_citations or [fact.citation_short]
    years = [int(found[-1]) for c in citations if (found := _CITATION_YEAR_RE.findall(c or ""))]
    return min(max(years, default=0), time.gmtime(now_ms / 1000).tm_year)


def rank_feed_facts(
    facts: list[PaperFact],
    profile: UserInterestProfile,
    *,
    domain: str | None = None,
    category: FeedCategory | None = None,
    topic_filter: str | None = None,
    query: str | None = None,
    saved_only: bool = False,
    include_unverified: bool = False,
    include_superseded: bool = False,
    one_per_paper: bool = False,
    limit: int = 40,
    now_ms: int | None = None,
) -> list[FeedFactCard]:
    """Filter the timeline and annotate relevance, newest publication year first, then newest added.

    With ``one_per_paper``, only the most relevant matching fact of each paper stays.
    """
    now = now_ms or int(time.time() * 1000)
    saved_set = set(profile.saved_fact_ids)
    liked_set = set(profile.liked_fact_ids)
    dismissed_set = set(profile.dismissed_fact_ids)
    muted_slugs = {i.slug for i in profile.interests if i.muted}
    raw_domain = (domain or "").strip().lower()
    domain_filter = normalize_domain_slug(raw_domain) if raw_domain and raw_domain != "all" else None
    has_invalid_domain = bool(raw_domain and raw_domain != "all" and domain_filter is None)
    filter_slug = normalize_topic_slug(topic_filter or "")
    filter_tokens = _tokenize_for_match(topic_filter or "") if filter_slug else set()
    cleaned_query = " ".join((query or "").split())

    if has_invalid_domain:
        return []

    # Precompute active interest weights and token sets once per request.
    active_interest_specs: list[tuple[str, str, float, set[str]]] = []
    for interest in profile.interests:
        if interest.muted:
            continue
        eff_w = effective_interest_weight(interest, now)
        if eff_w <= 0.0:
            continue
        active_interest_specs.append(
            (interest.slug, interest.label, eff_w, _tokenize_for_match(interest.label))
        )

    need_slugs = bool(
        filter_slug
        or active_interest_specs
        or (muted_slugs and not saved_only and not cleaned_query)
    )
    need_tokens = bool(filter_tokens or active_interest_specs)

    # Score lightweight tuples first and only construct FeedFactCard for the final top-K slice.
    scored: list[tuple[float, int, PaperFact, list[str]]] = []  # (score, year, fact, labels)
    for raw_fact in facts:
        fact = raw_fact.ensure_defaults()
        if domain_filter and domain_filter not in fact.domains:
            continue
        if category and not fact_matches_category(fact, category):
            continue
        fid = fact.fact_id
        if fid in dismissed_set and not saved_only:
            continue
        if fact.fact_status == "superseded" and not saved_only and not include_superseded:
            continue
        if fact.verification_status == "rejected":
            continue
        if not include_unverified and fact.verification_status != "verified":
            continue
        if saved_only and fid not in saved_set:
            continue

        query_score = 0.0
        if cleaned_query:
            query_score = _score_fact_search_match(fact, cleaned_query)
            if query_score <= 0.0:
                continue

        fact_slugs = fact.get_match_slugs() if need_slugs else frozenset()
        fact_tokens = fact.get_match_tokens() if need_tokens else frozenset()

        if (
            filter_slug
            and filter_slug not in fact_slugs
            and not (filter_tokens and filter_tokens <= fact_tokens)
        ):
            continue

        # Suppress facts whose primary topics are explicitly muted (unless explicitly filtered/searched/saved)
        if (
            muted_slugs
            and not saved_only
            and not filter_slug
            and not cleaned_query
            and (fact_slugs & muted_slugs)
        ):
            continue

        interest_score = 0.0
        matched_labels: list[str] = []
        for i_slug, i_label, eff_w, i_tokens in active_interest_specs:
            if i_slug in fact_slugs:
                interest_score += eff_w * 2.2
                matched_labels.append(i_label)
            elif i_tokens and (i_tokens & fact_tokens):
                overlap = len(i_tokens & fact_tokens) / max(1, len(i_tokens))
                if overlap >= 0.5:
                    interest_score += eff_w * (1.2 * overlap)
                    matched_labels.append(i_label)

        rigor_score = (
            (fact.evidence_rating / 5.0) * 1.1
            + _DESIGN_RIGOR_BONUS.get(fact.study_design, 0.4) * 0.7
            + (fact.verification_probability * 0.6)
        )
        age_days = max(0.0, (now - fact.created_at_ms) / 86_400_000.0)
        freshness_score = math.pow(0.5, age_days / 21.0) * 0.85
        saved_boost = 0.25 if fid in saved_set else 0.0

        if cleaned_query:
            total_score = round(
                query_score + (interest_score * 0.25) + rigor_score + freshness_score + saved_boost,
                4,
            )
        else:
            total_score = round(interest_score + rigor_score + freshness_score + saved_boost, 4)

        scored.append((total_score, fact_published_year(fact, now_ms=now), fact, matched_labels))

    shown_of_paper: Counter[str] = Counter()
    if one_per_paper:
        # Best fact first, then the first one of each paper stays.
        scored.sort(key=lambda item: (item[0], item[2].created_at_ms, item[2].fact_id), reverse=True)
        best: dict[str, tuple[float, int, PaperFact, list[str]]] = {}
        for item in scored:
            best.setdefault(item[2].paper_id, item)
        scored = list(best.values())
        shown_of_paper.update(
            f.paper_id
            for f in facts
            if f.verification_status == "verified"
            and f.fact_status != "superseded"
            and f.fact_id not in dismissed_set
        )

    # The fact ID keeps the order stable for facts created in the same millisecond.
    scored.sort(key=lambda item: (item[1], item[2].created_at_ms, item[2].fact_id), reverse=True)

    saved_versions = profile.saved_fact_versions or {}

    def _to_card(
        total_score: float, year: int, fact: PaperFact, matched_labels: list[str]
    ) -> FeedFactCard:
        visual_url = (
            f"/api/papers/{fact.paper_id}/visuals/{fact.visual_asset_id}"
            if fact.visual_asset_id
            else ""
        )
        is_saved = fact.fact_id in saved_set
        is_liked = fact.fact_id in liked_set
        seen_version = saved_versions.get(fact.fact_id)
        evidence_updated = bool(
            (is_saved or is_liked)
            and seen_version is not None
            and fact.challenge_version > seen_version
        )
        return FeedFactCard(
            **fact.model_dump(),
            relevance_score=total_score,
            published_year=year,
            related_count=max(0, shown_of_paper[fact.paper_id] - 1),
            matched_interests=list(dict.fromkeys(matched_labels))[:3],
            saved=is_saved,
            liked=is_liked,
            evidence_updated=evidence_updated,
            visual_image_url=visual_url,
        )

    return [_to_card(*item) for item in scored[:limit]]


# ---------------------------------------------------------------------------
# FactStore (Global Shared Paper Facts)
# ---------------------------------------------------------------------------


class FactStore(ABC):
    """Persistence contract for shared paper-backed facts."""

    @abstractmethod
    def save_facts_for_paper(self, paper_id: str, facts: list[PaperFact]) -> list[PaperFact]:
        raise NotImplementedError

    @abstractmethod
    def upsert_fact(self, fact: PaperFact) -> PaperFact:
        """Insert or update a single fact in place without overwriting other facts for its paper."""
        raise NotImplementedError

    @abstractmethod
    def list_facts(self, limit: int | None = 200) -> list[PaperFact]:
        raise NotImplementedError

    def list_all_facts(self, *, max_items: int = 10_000) -> list[PaperFact]:
        """Return all persisted facts via paginated retrieval (bounded by ``max_items``)."""
        return self.list_facts(limit=max_items)

    def count_facts(self) -> int:
        """Return the total number of stored fact records."""
        return len(self.list_all_facts())

    @abstractmethod
    def list_facts_for_paper(self, paper_id: str) -> list[PaperFact]:
        raise NotImplementedError

    @abstractmethod
    def get_fact(self, fact_id: str) -> PaperFact | None:
        raise NotImplementedError

    @abstractmethod
    def delete_facts_for_paper(self, paper_id: str) -> int:
        raise NotImplementedError

    def schedule_fact_watch(self, entry: FactWatchEntry) -> FactWatchEntry:
        """Schedule or reschedule a fact on the ``FACT_WATCH#DUE`` temporal challenge watchlist."""
        return entry

    def list_due_fact_watches(
        self,
        *,
        now_ms: int | None = None,
        limit: int = 50,
    ) -> list[FactWatchEntry]:
        """Return scheduled watchlist entries due at or before ``now_ms``."""
        return []

    def remove_fact_watch(self, fact_id: str) -> bool:
        """Remove a fact from the temporal challenge watchlist."""
        return False

    def save_chat_challenge(self, challenge: ChatFactChallenge) -> ChatFactChallenge:
        """Store a challenge confirmed in chat for later review, without touching the fact."""
        raise NotImplementedError

    def list_pending_chat_challenges(self, fact_id: str | None = None) -> list[ChatFactChallenge]:
        """Return all chat challenges awaiting review, grouped by fact (or for one fact)."""
        raise NotImplementedError


class LocalFactStore(FactStore):
    """Filesystem-backed global FactStore for local development and tests."""

    def __init__(self, data_dir: str | Path) -> None:
        self._root = Path(data_dir) / "facts"
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._mutation_version: int = 0

    @property
    def mutation_version(self) -> int:
        """Monotonic counter bumped on local fact mutations for cache invalidation."""
        return self._mutation_version

    def _paper_path(self, paper_id: str) -> Path:
        safe = "".join(ch for ch in paper_id if ch.isalnum() or ch in ("-", "_"))
        if not safe:
            safe = hashlib.sha256(paper_id.encode("utf-8")).hexdigest()[:24]
        return self._root / f"{safe}.json"

    def save_facts_for_paper(self, paper_id: str, facts: list[PaperFact]) -> list[PaperFact]:
        normalized = [f.model_copy(update={"paper_id": paper_id}).ensure_defaults() for f in facts]
        with self._lock:
            path = self._paper_path(paper_id)
            payload = {"paper_id": paper_id, "facts": [f.model_dump() for f in normalized]}
            import json

            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._mutation_version += 1
        return normalized

    def upsert_fact(self, fact: PaperFact) -> PaperFact:
        import json

        normalized = fact.ensure_defaults()
        with self._lock:
            existing = self.list_facts_for_paper(normalized.paper_id)
            updated_list: list[PaperFact] = []
            replaced = False
            for item in existing:
                if item.fact_id == normalized.fact_id:
                    updated_list.append(normalized)
                    replaced = True
                else:
                    updated_list.append(item)
            if not replaced:
                updated_list.append(normalized)
            path = self._paper_path(normalized.paper_id)
            payload = {
                "paper_id": normalized.paper_id,
                "facts": [f.model_dump() for f in updated_list],
            }
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self._mutation_version += 1
        return normalized

    def list_facts(self, limit: int | None = 200) -> list[PaperFact]:
        import json

        with self._lock:
            all_facts: list[PaperFact] = []
            for path in self._root.glob("*.json"):
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                    for item in raw.get("facts") or []:
                        all_facts.append(PaperFact.model_validate(item).ensure_defaults())
                except Exception:
                    continue
            all_facts.sort(key=lambda f: f.created_at_ms, reverse=True)
            if limit is None:
                return all_facts
            return all_facts[:limit]

    def list_all_facts(self, *, max_items: int = 10_000) -> list[PaperFact]:
        return self.list_facts(limit=max_items)

    def list_facts_for_paper(self, paper_id: str) -> list[PaperFact]:
        import json

        with self._lock:
            path = self._paper_path(paper_id)
            if not path.is_file():
                return []
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                return [
                    PaperFact.model_validate(item).ensure_defaults()
                    for item in (raw.get("facts") or [])
                ]
            except Exception:
                return []

    def get_fact(self, fact_id: str) -> PaperFact | None:
        for fact in self.list_all_facts():
            if fact.fact_id == fact_id:
                return fact
        return None

    def delete_facts_for_paper(self, paper_id: str) -> int:
        with self._lock:
            existing = self.list_facts_for_paper(paper_id)
            path = self._paper_path(paper_id)
            if path.is_file():
                path.unlink()
            for fact in existing:
                self.remove_fact_watch(fact.fact_id)
            if existing:
                self._mutation_version += 1
            return len(existing)

    def _watch_path(self) -> Path:
        return self._root / "_fact_watchlist.json"

    def _load_watch_map(self) -> dict[str, dict[str, object]]:
        import json

        path = self._watch_path()
        if not path.is_file():
            return {}
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except Exception:
            return {}

    def _save_watch_map(self, data: dict[str, dict[str, object]]) -> None:
        import json

        self._watch_path().write_text(json.dumps(data, indent=2), encoding="utf-8")

    def schedule_fact_watch(self, entry: FactWatchEntry) -> FactWatchEntry:
        with self._lock:
            data = self._load_watch_map()
            data[entry.fact_id] = entry.model_dump()
            self._save_watch_map(data)
        return entry

    def list_due_fact_watches(
        self,
        *,
        now_ms: int | None = None,
        limit: int = 50,
    ) -> list[FactWatchEntry]:
        cutoff = now_ms if now_ms is not None else int(time.time() * 1000)
        with self._lock:
            data = self._load_watch_map()
        due: list[FactWatchEntry] = []
        for raw in data.values():
            try:
                entry = FactWatchEntry.model_validate(raw)
            except Exception:
                continue
            if entry.due_at_ms <= cutoff:
                due.append(entry)
        due.sort(key=lambda e: (e.due_at_ms, e.fact_id))
        return due[: max(1, limit)]

    def remove_fact_watch(self, fact_id: str) -> bool:
        with self._lock:
            data = self._load_watch_map()
            if fact_id not in data:
                return False
            data.pop(fact_id, None)
            self._save_watch_map(data)
            return True

    def _chat_challenges_dir(self) -> Path:
        # A subdirectory, so the fact files in ``_root`` never include these records.
        return self._root / "chat_challenges"

    def save_chat_challenge(self, challenge: ChatFactChallenge) -> ChatFactChallenge:
        with self._lock:
            folder = self._chat_challenges_dir()
            folder.mkdir(exist_ok=True)
            path = folder / f"{challenge.challenge_id}.json"
            path.write_text(challenge.model_dump_json(indent=2), encoding="utf-8")
        return challenge

    def list_pending_chat_challenges(self, fact_id: str | None = None) -> list[ChatFactChallenge]:
        with self._lock:
            records = [
                ChatFactChallenge.model_validate_json(p.read_text(encoding="utf-8"))
                for p in self._chat_challenges_dir().glob("*.json")
            ]
        if fact_id is not None:
            records = [r for r in records if r.fact_id == fact_id]
        return sorted(records, key=lambda r: (r.fact_id, r.challenge_id))


class DynamoDBFactStore(FactStore):
    """Single-table DynamoDB FactStore backed by ``SessionsTable`` (PK/SK + GSI1)."""

    def __init__(
        self,
        table_name: str,
        *,
        region_name: str = "us-east-1",
        dynamodb_resource: object | None = None,
    ) -> None:
        ddb = dynamodb_resource or boto3.resource("dynamodb", region_name=region_name)
        self._table = ddb.Table(table_name)  # type: ignore[attr-defined]
        self._mutation_version: int = 0

    @property
    def mutation_version(self) -> int:
        """Monotonic counter bumped on local fact mutations for cache invalidation."""
        return self._mutation_version

    def save_facts_for_paper(self, paper_id: str, facts: list[PaperFact]) -> list[PaperFact]:
        self.delete_facts_for_paper(paper_id)
        normalized = [f.model_copy(update={"paper_id": paper_id}).ensure_defaults() for f in facts]
        with self._table.batch_writer() as batch:
            for fact in normalized:
                batch.put_item(
                    Item={
                        "PK": "FACT#GLOBAL",
                        "SK": f"FACT#{fact.created_at_ms:013d}#{fact.fact_id}",
                        "GSI1PK": f"PAPER_FACT#{paper_id}",
                        "GSI1SK": f"FACT#{fact.fact_id}",
                        "fact_id": fact.fact_id,
                        "paper_id": paper_id,
                        "payload": fact.model_dump_json(),
                    }
                )
        self._mutation_version += 1
        return normalized

    def upsert_fact(self, fact: PaperFact) -> PaperFact:
        normalized = fact.ensure_defaults()
        sk = f"FACT#{normalized.created_at_ms:013d}#{normalized.fact_id}"
        resp = self._table.query(
            IndexName="GSI1",
            KeyConditionExpression=Key("GSI1PK").eq(f"PAPER_FACT#{normalized.paper_id}")
            & Key("GSI1SK").eq(f"FACT#{normalized.fact_id}"),
        )
        existing_items = resp.get("Items") or []
        if existing_items and existing_items[0].get("SK"):
            sk = str(existing_items[0]["SK"])
        self._table.put_item(
            Item={
                "PK": "FACT#GLOBAL",
                "SK": sk,
                "GSI1PK": f"PAPER_FACT#{normalized.paper_id}",
                "GSI1SK": f"FACT#{normalized.fact_id}",
                "fact_id": normalized.fact_id,
                "paper_id": normalized.paper_id,
                "payload": normalized.model_dump_json(),
            }
        )
        self._mutation_version += 1
        return normalized

    def list_facts(self, limit: int | None = 200) -> list[PaperFact]:
        cap = 10_000 if limit is None else max(1, int(limit))
        facts: list[PaperFact] = []
        last_key = None
        while len(facts) < cap:
            remaining = cap - len(facts)
            query_kwargs: dict[str, object] = {
                "KeyConditionExpression": Key("PK").eq("FACT#GLOBAL"),
                "ScanIndexForward": False,
                "Limit": min(remaining, 500),
                "ProjectionExpression": "payload",
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key
            resp = self._table.query(**query_kwargs)
            for item in resp.get("Items") or []:
                payload = item.get("payload")
                if isinstance(payload, str) and payload:
                    try:
                        facts.append(PaperFact.model_validate_json(payload).ensure_defaults())
                    except Exception:
                        continue
                if len(facts) >= cap:
                    break
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        return facts

    def list_all_facts(self, *, max_items: int = 10_000) -> list[PaperFact]:
        """Paginate across the full FACT#GLOBAL partition (never stopping at 400/500)."""
        return self.list_facts(limit=max_items)

    def count_facts(self) -> int:
        """Return exact total fact count via DynamoDB Select='COUNT' without reading payloads."""
        total = 0
        last_key = None
        while True:
            query_kwargs: dict[str, object] = {
                "KeyConditionExpression": Key("PK").eq("FACT#GLOBAL"),
                "Select": "COUNT",
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key
            resp = self._table.query(**query_kwargs)
            total += int(resp.get("Count") or 0)
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        return total

    def list_facts_for_paper(self, paper_id: str) -> list[PaperFact]:
        facts: list[PaperFact] = []
        last_key = None
        while True:
            query_kwargs: dict[str, object] = {
                "IndexName": "GSI1",
                "KeyConditionExpression": Key("GSI1PK").eq(f"PAPER_FACT#{paper_id}"),
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key
            resp = self._table.query(**query_kwargs)
            for item in resp.get("Items") or []:
                payload = item.get("payload")
                if isinstance(payload, str) and payload:
                    try:
                        facts.append(PaperFact.model_validate_json(payload).ensure_defaults())
                    except Exception:
                        continue
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        facts.sort(key=lambda f: f.created_at_ms, reverse=True)
        return facts

    def get_fact(self, fact_id: str) -> PaperFact | None:
        """Find a fact through the index, or by reading FACT#GLOBAL while the index is missing."""
        target = (fact_id or "").strip()
        if not target:
            return None
        try:
            keys = self._table.query(
                IndexName="FactIdIndex",
                KeyConditionExpression=Key("fact_id").eq(target) & Key("PK").eq("FACT#GLOBAL"),
                Limit=1,
            ).get("Items")
        except ClientError:
            # Not deployed or still filling.
            pass
        else:
            if not keys:
                return None
            row = self._table.get_item(Key={"PK": keys[0]["PK"], "SK": keys[0]["SK"]}).get("Item")
            payload = (row or {}).get("payload")
            return PaperFact.model_validate_json(payload).ensure_defaults() if payload else None
        last_key = None
        scanned = 0
        max_scan = 20_000
        while scanned < max_scan:
            query_kwargs: dict[str, object] = {
                "KeyConditionExpression": Key("PK").eq("FACT#GLOBAL"),
                "ScanIndexForward": False,
                "Limit": 500,
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key
            resp = self._table.query(**query_kwargs)
            items = resp.get("Items") or []
            scanned += len(items)
            for item in items:
                item_fid = str(item.get("fact_id") or "")
                if item_fid and item_fid != target:
                    continue
                payload = item.get("payload")
                if isinstance(payload, str) and payload:
                    if not item_fid and target not in payload:
                        continue
                    try:
                        fact = PaperFact.model_validate_json(payload).ensure_defaults()
                    except Exception:
                        continue
                    if fact.fact_id == target:
                        return fact
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        return None

    def delete_facts_for_paper(self, paper_id: str) -> int:
        items: list[dict[str, object]] = []
        last_key = None
        while True:
            query_kwargs: dict[str, object] = {
                "IndexName": "GSI1",
                "KeyConditionExpression": Key("GSI1PK").eq(f"PAPER_FACT#{paper_id}"),
            }
            if last_key is not None:
                query_kwargs["ExclusiveStartKey"] = last_key
            resp = self._table.query(**query_kwargs)
            items.extend(resp.get("Items") or [])
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                break
        if not items:
            return 0
        with self._table.batch_writer() as batch:
            for item in items:
                batch.delete_item(Key={"PK": item["PK"], "SK": item["SK"]})
        for item in items:
            fid = str(item.get("fact_id") or "")
            if fid:
                self.remove_fact_watch(fid)
        self._mutation_version += 1
        return len(items)

    def schedule_fact_watch(self, entry: FactWatchEntry) -> FactWatchEntry:
        """Schedule or reschedule a fact under ``PK = FACT_WATCH#DUE`` (O(1) remove+put via GSI1)."""
        self.remove_fact_watch(entry.fact_id)
        sk = f"DUE#{int(entry.due_at_ms):013d}#{entry.fact_id}"
        self._table.put_item(
            Item={
                "PK": "FACT_WATCH#DUE",
                "SK": sk,
                "GSI1PK": f"FACT_WATCH_ID#{entry.fact_id}",
                "GSI1SK": "WATCH",
                "fact_id": entry.fact_id,
                "paper_id": entry.paper_id,
                "due_at_ms": int(entry.due_at_ms),
                "challenge_tier": entry.challenge_tier,
                "source_doi": entry.source_doi,
                "source_openalex_id": entry.source_openalex_id,
                "last_challenged_at_ms": int(entry.last_challenged_at_ms or 0),
                "payload": entry.model_dump_json(),
            }
        )
        return entry

    def list_due_fact_watches(
        self,
        *,
        now_ms: int | None = None,
        limit: int = 50,
    ) -> list[FactWatchEntry]:
        cutoff = now_ms if now_ms is not None else int(time.time() * 1000)
        cap = max(1, min(int(limit), 200))
        resp = self._table.query(
            KeyConditionExpression=Key("PK").eq("FACT_WATCH#DUE")
            & Key("SK").lte(f"DUE#{cutoff:013d}~"),
            ScanIndexForward=True,
            Limit=cap,
        )
        out: list[FactWatchEntry] = []
        for item in resp.get("Items") or []:
            payload = item.get("payload")
            if isinstance(payload, str) and payload:
                try:
                    out.append(FactWatchEntry.model_validate_json(payload))
                except Exception:
                    continue
        return out

    def remove_fact_watch(self, fact_id: str) -> bool:
        target = (fact_id or "").strip()
        if not target:
            return False
        resp = self._table.query(
            IndexName="GSI1",
            KeyConditionExpression=Key("GSI1PK").eq(f"FACT_WATCH_ID#{target}"),
        )
        items = resp.get("Items") or []
        if not items:
            return False
        for item in items:
            self._table.delete_item(Key={"PK": item["PK"], "SK": item["SK"]})
        return True

    def save_chat_challenge(self, challenge: ChatFactChallenge) -> ChatFactChallenge:
        """Store under ``PK = FACT_CHAT_CHALLENGE#PENDING``, apart from ``FACT#GLOBAL``."""
        self._table.put_item(
            Item={
                "PK": "FACT_CHAT_CHALLENGE#PENDING",
                "SK": f"FACT#{challenge.fact_id}#{challenge.challenge_id}",
                "fact_id": challenge.fact_id,
                "payload": challenge.model_dump_json(),
            }
        )
        return challenge

    def list_pending_chat_challenges(self, fact_id: str | None = None) -> list[ChatFactChallenge]:
        condition = Key("PK").eq("FACT_CHAT_CHALLENGE#PENDING")
        if fact_id is not None:
            condition = condition & Key("SK").begins_with(f"FACT#{fact_id}#")
        query_kwargs: dict[str, object] = {"KeyConditionExpression": condition}
        out: list[ChatFactChallenge] = []
        while True:
            resp = self._table.query(**query_kwargs)
            for item in resp.get("Items") or []:
                out.append(ChatFactChallenge.model_validate_json(str(item["payload"])))
            last_key = resp.get("LastEvaluatedKey")
            if not last_key:
                return out
            query_kwargs["ExclusiveStartKey"] = last_key


# ---------------------------------------------------------------------------
# InterestStore (Strictly User-Scoped Interest Profiles & Feed State)
# ---------------------------------------------------------------------------


def _apply_topic_signals(
    profile: UserInterestProfile,
    topics: list[str],
    *,
    source: InterestSource,
    weight_delta: float,
    pinned: bool | None = None,
    muted: bool | None = None,
    now_ms: int | None = None,
) -> UserInterestProfile:
    now = now_ms or int(time.time() * 1000)
    by_slug: dict[str, UserInterest] = {item.slug: item for item in profile.interests}

    for raw in topics:
        slug = normalize_topic_slug(raw)
        label = prettify_topic_label(raw)
        if not slug or not label:
            continue
        existing = by_slug.get(slug)
        if existing is not None:
            new_weight = max(0.1, min(20.0, existing.weight + weight_delta))
            # Explicit always overrides passive source labels
            new_source: InterestSource = (
                "explicit"
                if (existing.source == "explicit" or source == "explicit")
                else source
            )
            by_slug[slug] = existing.model_copy(
                update={
                    "label": label if source == "explicit" else existing.label,
                    "source": new_source,
                    "weight": round(new_weight, 3),
                    "pinned": existing.pinned if pinned is None else pinned,
                    "muted": existing.muted if muted is None else muted,
                    "signal_count": existing.signal_count + 1,
                    "updated_at_ms": now,
                }
            )
        else:
            initial_weight = max(0.25, min(20.0, weight_delta if weight_delta > 0 else 0.5))
            by_slug[slug] = UserInterest(
                slug=slug,
                label=label,
                source=source,
                weight=round(initial_weight, 3),
                pinned=bool(pinned) if pinned is not None else False,
                muted=bool(muted) if muted is not None else False,
                signal_count=1,
                created_at_ms=now,
                updated_at_ms=now,
            )

    items = list(by_slug.values())
    items.sort(
        key=lambda it: (
            0 if it.muted else 1,
            1 if it.pinned else 0,
            1 if it.source == "explicit" else 0,
            effective_interest_weight(it, now),
            it.updated_at_ms,
        ),
        reverse=True,
    )
    if len(items) > MAX_USER_INTERESTS:
        # Keep all explicit/pinned/muted items and top passive items up to cap
        protected = [it for it in items if it.pinned or it.source == "explicit" or it.muted]
        passive = [it for it in items if it not in protected]
        slots = max(0, MAX_USER_INTERESTS - len(protected))
        items = [*protected[:MAX_USER_INTERESTS], *passive[:slots]]

    return profile.model_copy(update={"interests": items, "updated_at_ms": now})


class InterestStore(ABC):
    """Persistence contract for strictly user-isolated interest profiles & feed feedback."""

    @abstractmethod
    def get_profile(self, user_id: str) -> UserInterestProfile:
        raise NotImplementedError

    @abstractmethod
    def save_profile(self, user_id: str, profile: UserInterestProfile) -> UserInterestProfile:
        raise NotImplementedError

    @abstractmethod
    def delete_profile(self, user_id: str) -> bool:
        raise NotImplementedError

    def add_explicit_interest(
        self,
        user_id: str,
        label: str,
        *,
        pinned: bool = False,
    ) -> UserInterestProfile:
        profile = self.get_profile(user_id)
        updated = _apply_topic_signals(
            profile,
            [label],
            source="explicit",
            weight_delta=2.0,
            pinned=pinned,
            muted=False,
        )
        return self.save_profile(user_id, updated)

    def update_interest(
        self,
        user_id: str,
        slug: str,
        *,
        pinned: bool | None = None,
        muted: bool | None = None,
    ) -> UserInterestProfile:
        profile = self.get_profile(user_id)
        norm_slug = normalize_topic_slug(slug)
        now = int(time.time() * 1000)
        new_items: list[UserInterest] = []
        for item in profile.interests:
            if item.slug == norm_slug:
                new_items.append(
                    item.model_copy(
                        update={
                            "pinned": item.pinned if pinned is None else pinned,
                            "muted": item.muted if muted is None else muted,
                            "updated_at_ms": now,
                        }
                    )
                )
            else:
                new_items.append(item)
        updated = profile.model_copy(update={"interests": new_items, "updated_at_ms": now})
        return self.save_profile(user_id, updated)

    def remove_interest(self, user_id: str, slug: str) -> UserInterestProfile:
        profile = self.get_profile(user_id)
        norm_slug = normalize_topic_slug(slug)
        remaining = [item for item in profile.interests if item.slug != norm_slug]
        updated = profile.model_copy(
            update={"interests": remaining, "updated_at_ms": int(time.time() * 1000)}
        )
        return self.save_profile(user_id, updated)

    def record_passive_signals(
        self,
        user_id: str,
        topics: list[str],
        *,
        source: Literal["paper", "chat", "feedback"],
        weight_delta: float | None = None,
    ) -> UserInterestProfile:
        if not topics or not (user_id or "").strip():
            return self.get_profile(user_id)
        default_delta = {"paper": 0.9, "chat": 0.5, "feedback": 0.6}[source]
        profile = self.get_profile(user_id)
        updated = _apply_topic_signals(
            profile,
            topics,
            source=source,
            weight_delta=default_delta if weight_delta is None else weight_delta,
        )
        return self.save_profile(user_id, updated)

    def record_fact_feedback(
        self,
        user_id: str,
        fact: PaperFact,
        action: Literal["save", "unsave", "like", "unlike", "dismiss"],
    ) -> UserInterestProfile:
        profile = self.get_profile(user_id)
        saved = list(profile.saved_fact_ids)
        saved_versions = dict(profile.saved_fact_versions or {})
        liked = list(profile.liked_fact_ids)
        dismissed = list(profile.dismissed_fact_ids)
        topic_delta = 0.0

        if action == "save":
            if fact.fact_id not in saved:
                saved.insert(0, fact.fact_id)
            saved_versions[fact.fact_id] = int(fact.challenge_version)
            dismissed = [fid for fid in dismissed if fid != fact.fact_id]
            topic_delta = 0.65
        elif action == "unsave":
            saved = [fid for fid in saved if fid != fact.fact_id]
            if fact.fact_id not in liked:
                saved_versions.pop(fact.fact_id, None)
        elif action == "like":
            if fact.fact_id not in liked:
                liked.insert(0, fact.fact_id)
            saved_versions[fact.fact_id] = int(fact.challenge_version)
            dismissed = [fid for fid in dismissed if fid != fact.fact_id]
            topic_delta = 0.55
        elif action == "unlike":
            liked = [fid for fid in liked if fid != fact.fact_id]
            if fact.fact_id not in saved:
                saved_versions.pop(fact.fact_id, None)
        elif action == "dismiss":
            if fact.fact_id not in dismissed:
                dismissed.insert(0, fact.fact_id)
            liked = [fid for fid in liked if fid != fact.fact_id]
            if fact.fact_id not in saved:
                saved_versions.pop(fact.fact_id, None)
            topic_delta = -0.35

        kept_ids = set(saved[:MAX_FEEDBACK_IDS]) | set(liked[:MAX_FEEDBACK_IDS])
        trimmed_versions = {k: v for k, v in saved_versions.items() if k in kept_ids}

        updated = profile.model_copy(
            update={
                "saved_fact_ids": saved[:MAX_FEEDBACK_IDS],
                "saved_fact_versions": trimmed_versions,
                "liked_fact_ids": liked[:MAX_FEEDBACK_IDS],
                "dismissed_fact_ids": dismissed[:MAX_FEEDBACK_IDS],
                "updated_at_ms": int(time.time() * 1000),
            }
        )
        if topic_delta != 0.0 and fact.topics:
            updated = _apply_topic_signals(
                updated,
                fact.topics[:4],
                source="feedback",
                weight_delta=topic_delta,
            )
        return self.save_profile(user_id, updated)


class LocalInterestStore(InterestStore):
    """Filesystem-backed InterestStore partitioned by hashed user_id."""

    def __init__(self, data_dir: str | Path) -> None:
        self._root = Path(data_dir) / "interests"
        self._root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _profile_path(self, user_id: str) -> Path:
        digest = hashlib.sha256((user_id or "anonymous").encode("utf-8")).hexdigest()[:24]
        return self._root / f"{digest}.json"

    def get_profile(self, user_id: str) -> UserInterestProfile:
        with self._lock:
            path = self._profile_path(user_id)
            if not path.is_file():
                return UserInterestProfile()
            try:
                return UserInterestProfile.model_validate_json(path.read_text(encoding="utf-8"))
            except Exception:
                return UserInterestProfile()

    def save_profile(self, user_id: str, profile: UserInterestProfile) -> UserInterestProfile:
        with self._lock:
            path = self._profile_path(user_id)
            path.write_text(profile.model_dump_json(indent=2), encoding="utf-8")
            return profile

    def delete_profile(self, user_id: str) -> bool:
        with self._lock:
            path = self._profile_path(user_id)
            if not path.exists():
                return False
            path.unlink()
            return True


class DynamoDBInterestStore(InterestStore):
    """Single-table DynamoDB InterestStore partitioned by ``PK = USER#<user_id>``."""

    def __init__(self, table_name: str, *, region_name: str = "us-east-1") -> None:
        ddb = boto3.resource("dynamodb", region_name=region_name)
        self._table = ddb.Table(table_name)

    def get_profile(self, user_id: str) -> UserInterestProfile:
        resp = self._table.get_item(
            Key={"PK": f"USER#{user_id}", "SK": "PROFILE#INTERESTS"}
        )
        item = resp.get("Item")
        if not item:
            return UserInterestProfile()
        payload = item.get("payload")
        if isinstance(payload, str) and payload:
            try:
                return UserInterestProfile.model_validate_json(payload)
            except Exception:
                return UserInterestProfile()
        return UserInterestProfile()

    def save_profile(self, user_id: str, profile: UserInterestProfile) -> UserInterestProfile:
        self._table.put_item(
            Item={
                "PK": f"USER#{user_id}",
                "SK": "PROFILE#INTERESTS",
                "updated_at_ms": profile.updated_at_ms,
                "payload": profile.model_dump_json(),
            }
        )
        return profile

    def delete_profile(self, user_id: str) -> bool:
        resp = self._table.delete_item(
            Key={"PK": f"USER#{user_id}", "SK": "PROFILE#INTERESTS"},
            ReturnValues="ALL_OLD",
        )
        return bool(resp.get("Attributes"))
