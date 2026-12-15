"""Extract, verify, and cross-paper synthesize plain-English PaperFact cards.

Pipeline:
1. Read the full main body of a parsed ``PaperDocument`` (up to 80,000 chars before References/Appendix,
   with section-aware budgeting across Abstract/Intro, Methods, Results/Tables, Discussion, and Limitations
   if a paper exceeds the budget).
2. Extract 2-5 clear, intuitive, plain-English facts with 4 explicit subsections:
   (1) Caveats & limitations (``key_caveat``),
   (2) What this means in general / implications (``plain_description``),
   (3) How the research was done (``methodology_summary``),
   (4) Specific terms explained (``glossary``).
3. Verify every candidate fact directly against the source PDF/text via ``gemini-decision-1``.
4. After single-paper facts are generated, run hybrid retrieval across *other* papers in the library
   to find similar facts and passages, evaluate whether a combined multi-paper fact adds real value
   (corroborating, refining, or noting conflicting evidence), verify any combined claim against all
   contributing papers, and update superseded fact lifecycles cleanly.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from typing import Any

import httpx
from paper_core.feed import (
    STUDY_DESIGN_LABELS,
    FactGlossaryTerm,
    FactStore,
    PaperFact,
    extract_topics_from_paper,
    format_short_citation,
    infer_visual_theme,
    normalize_topic_slug,
    prettify_topic_label,
)
from paper_core.models import PaperDocument, _normalize_study_design
from pydantic import BaseModel, Field

from app.agents.decisions import ClaimVerificationSummary, DecisionService
from app.agents.models import ModelProviderFactory
from app.config import Settings

logger = logging.getLogger("app.fact_extractor")

MIN_FACTS_PER_PAPER = 2
MAX_FACTS_PER_PAPER = 5
MAX_COMBINED_FACTS_PER_PAPER = 3
DEFAULT_PAPER_EXCERPT_MAX_CHARS = 80_000
FACT_VERIFICATION_SUPPORTED_THRESHOLD = 0.70
FACT_VERIFICATION_REJECTED_THRESHOLD = 0.35

_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_ARXIV_ID_RE = re.compile(r"(?:arxiv[:/\s]+(?:abs/|pdf/)?)(\d{2})(0[1-9]|1[0-2])\.\d{4,5}", re.IGNORECASE)
_PUBLISHED_YEAR_RE = re.compile(
    r"(?:published|accepted|copyright|©|neurips|nips|icml|iclr|acl|emnlp|cvpr|nature|science|lancet|jama|nutrients|ajcn)[^.\n]{0,40}\b(19[89]\d|20[0-2]\d)\b",
    re.IGNORECASE,
)
_REF_OR_APPENDIX_LINE_RE = re.compile(
    r"^\s*(?:(?:\d+\.?\s+)?(?:references|bibliography|works cited)|appendix\b|a\s+appendix\b)",
    re.IGNORECASE,
)
_QUANT_RE = re.compile(
    r"(?:\b\d+(?:\.\d+)?\s*(?:%|mg/dL|mmol/L|kg|g|mg|ml|mmHg|ms|sec|min|hours?|days?|weeks?|months?|years?|x|fold)\b"
    r"|\bp\s*[<≤=]\s*0?\.\d+\b|\b(?:reduced|increased|improved|lowered|higher|lower|faster|outperformed|decreased)\b)",
    re.IGNORECASE,
)
_RESULTS_PAGE_SIGNALS: tuple[tuple[str, float], ...] = (
    ("table 1", 3.5),
    ("table 2", 3.0),
    ("table 3", 2.5),
    ("results", 2.5),
    ("experiments", 2.5),
    ("main findings", 3.0),
    ("discussion", 2.0),
    ("conclusion", 2.0),
    ("limitations", 2.5),
    ("caveats", 2.0),
    ("95% ci", 2.5),
    ("p <", 2.0),
    ("smd", 2.0),
    ("bleu", 2.0),
    ("exact match", 2.0),
    ("accuracy", 1.5),
    ("subgroup", 2.0),
    ("meta-regression", 2.0),
    ("ablation", 1.8),
    ("outperform", 1.5),
    ("significant", 1.2),
)
_METHODS_PAGE_SIGNALS: tuple[tuple[str, float], ...] = (
    ("methods", 3.0),
    ("methodology", 3.0),
    ("study design", 3.0),
    ("participants", 2.5),
    ("control group", 2.5),
    ("placebo", 2.5),
    ("randomized", 2.2),
    ("randomised", 2.2),
    ("questionnaire", 2.5),
    ("survey", 2.0),
    ("self-reported", 2.0),
    ("inclusion criteria", 2.0),
    ("protocol", 1.8),
    ("dataset", 1.5),
    ("experimental setup", 2.5),
)
_CAUSAL_STUDY_DESIGNS = frozenset({"meta_analysis", "causal_experiment", "quasi_experimental"})

FACT_EXTRACTION_SYSTEM_PROMPT = (
    "You are a clear, accurate science communicator turning research papers into simple, "
    "intuitive knowledge facts that anyone can understand without needing a PhD.\n\n"
    "Writing Style Rules:\n"
    "- Extract 2 to 5 distinct, high-value MAIN findings from across the entire paper (Methods, "
    "Results, Tables, Discussion, and Limitations) — do NOT repeat the same abstract sentence "
    "multiple times or focus on trivial side details.\n"
    "- Write `claim_text` in simple, intuitive everyday English (1-2 crisp sentences, ~18-45 words) "
    "that explains the core finding clearly without unnecessary jargon or stiff academic phrasing.\n"
    "- Keep every number, percentage, and unit faithful to the paper (never invent unit conversions "
    "or exaggerate strength beyond what the paper actually found).\n"
    "- Provide `highlight_phrase`: an EXACT contiguous substring of `claim_text` (6-18 words) "
    "capturing the most important takeaway.\n"
    "- Provide `framing`: a brief plain-English study context label (e.g., 'Across 12 clinical trials', "
    "'In an 8-week controlled study', 'In a survey of 4,200 adults', 'In AI benchmark tests').\n\n"
    "Required 4 Subsections for EVERY fact:\n"
    "1. `key_caveat` (Caveats & limitations): 1-3 honest, plain-English sentences explaining the main "
    "limits of this finding — such as small sample size, who was studied, short follow-up duration, "
    "self-reported data, conflicts/funding, or why it cannot prove cause and effect.\n"
    "2. `plain_description` (What this means in general / implications): 2-3 clear everyday sentences "
    "explaining what this finding actually means in practice, why it matters, and what broader "
    "implications it has for everyday life, decisions, or the wider field.\n"
    "3. `methodology_summary` (How the research was done, if applicable): 1-3 plain-English sentences "
    "explaining HOW the study was carried out — for example, whether researchers randomly split people "
    "into a test group vs. a control/placebo group, tracked people over time without intervening, "
    "relied on a questionnaire/survey, pooled results from earlier trials, or tested software on "
    "standard benchmarks. Leave empty (`\"\"`) ONLY if not applicable (e.g. a pure opinion/editorial piece).\n"
    "4. `glossary` (Specific terms explained): a list of 0-5 objects "
    "`[{\"term\": \"...\", \"plain_meaning\": \"...\"}]` explaining ONLY the specialized scientific, "
    "medical, statistical, or technical terms that still appear in the fact or its subsections, in "
    "1-2 simple everyday sentences each. Do not define ordinary everyday words.\n\n"
    "Verification & Classification Rules:\n"
    "- Provide `evidence_quote`: a VERBATIM quote copied directly from `paper_excerpt` supporting the claim.\n"
    "- Set `proves_causation` to `true` ONLY for randomized controlled experiments, causal meta-analyses "
    "of randomized trials, or strong quasi-experimental designs — NEVER `true` for observational/survey "
    "studies, benchmark evaluations, or theoretical reviews.\n"
    "- Return STRICT JSON ONLY (an object with key `facts` containing a list of 2-5 objects), "
    "with no markdown or prose outside JSON."
)

CROSS_PAPER_SYNTHESIS_SYSTEM_PROMPT = (
    "You are a careful research synthesizer checking whether newly extracted facts from a newly added "
    "paper should be combined with similar existing facts or passages from OTHER papers in the library.\n\n"
    "When to combine (be selective — quality over quantity):\n"
    "- ONLY create a combined multi-paper fact when 2 or more papers genuinely study the SAME or "
    "directly connected question, intervention, mechanism, or outcome, AND combining them gives a "
    "clearer, stronger, more nuanced, or updated takeaway than either paper alone.\n"
    "- Good reasons to combine:\n"
    "  * `corroborated`: Multiple papers find consistent results (e.g., strengthening confidence across "
    "different groups, settings, or study designs).\n"
    "  * `refined`: A newer, larger, or higher-rigor study (like a meta-analysis or larger RCT) refines, "
    "narrows, or updates an earlier finding (e.g., clarifying dose, population, or magnitude).\n"
    "  * `contested`: Papers reach conflicting or meaningfully different results on the same question "
    "(explain both sides clearly and note why they may differ, such as study design or population).\n"
    "- Do NOT force a merge if the papers merely share broad keywords or cover different sub-questions. "
    "If no genuinely useful combination exists, return `{\"combined_facts\": []}`.\n"
    "- Return at most 3 combined facts.\n\n"
    "Style & Structure for each combined fact:\n"
    "- Write `claim_text` in simple, intuitive everyday English (1-2 crisp sentences) clearly stating "
    "what the combined evidence across the papers shows (using ONLY numbers/findings actually present "
    "in the provided papers — never invent pooled statistics that weren't reported).\n"
    "- Provide `highlight_phrase`: an EXACT contiguous substring of `claim_text` (6-18 words).\n"
    "- Include ALL 4 plain-English subsections:\n"
    "  1. `key_caveat`: Limitations across the combined studies (gaps, differences in methods, what remains uncertain).\n"
    "  2. `plain_description`: What this combined picture means in general and its practical implications.\n"
    "  3. `methodology_summary`: Plain-English comparison of how the contributing studies were done "
    "(e.g., one used a randomized control group while another relied on a survey).\n"
    "  4. `glossary`: Specific technical terms explained in simple everyday English (0-5 items).\n"
    "- `supporting_paper_ids`: MUST contain the new paper's ID plus at least one OTHER provided paper ID.\n"
    "- `contradicting_paper_ids`: List paper IDs that disagree if `relationship` is `\"contested\"`, else `[]`.\n"
    "- `supersedes_fact_ids`: List any existing `fact_id`(s) from `related_existing_facts` that are "
    "directly replaced/updated by this combined fact (ALWAYS supersede an older combined fact on the same claim; "
    "only supersede single-paper facts when the combined fact fully captures and updates that exact claim).\n"
    "- `revision_note`: 1 plain-English sentence explaining how the new paper strengthens, refines, or "
    "challenges the earlier paper(s).\n"
    "- Return STRICT JSON ONLY: `{\"combined_facts\": [...]}`."
)


class CrossPaperSynthesisResult(BaseModel):
    """Outcome of post-extraction retrieval & cross-paper fact synthesis."""

    combined_facts: list[PaperFact] = Field(default_factory=list)
    superseded_fact_ids: list[str] = Field(default_factory=list)
    updated_paper_ids: list[str] = Field(default_factory=list)
    retrieved_candidate_count: int = 0
    other_paper_ids_considered: list[str] = Field(default_factory=list)
    other_papers_considered: list[dict[str, str]] = Field(default_factory=list)
    combined_fact_summaries: list[dict[str, Any]] = Field(default_factory=list)


def _infer_publication_year(doc: PaperDocument) -> int | None:
    analysis = doc.metadata.analysis
    if analysis and analysis.publication_year:
        return analysis.publication_year
    first_page = doc.pages[0].text[:3000] if doc.pages else ""
    header_haystack = f"{doc.metadata.title} {doc.metadata.source_ref} {first_page}"

    # 1. Explicit venue / publication / copyright year on page 1
    pub_match = _PUBLISHED_YEAR_RE.search(header_haystack)
    if pub_match:
        yr = int(pub_match.group(1))
        if 1990 <= yr <= 2030:
            return yr

    # 2. arXiv identifier year (e.g. 2005.11401 -> 2020, 2106.09685 -> 2021)
    arxiv_match = _ARXIV_ID_RE.search(header_haystack)
    if arxiv_match:
        yr = 2000 + int(arxiv_match.group(1))
        if 2007 <= yr <= 2030:
            return yr

    candidates = [int(y) for y in _YEAR_RE.findall(header_haystack)]
    valid = [y for y in candidates if 1990 <= y <= 2027]
    return min(valid) if valid else None


def _find_references_start_index(doc: PaperDocument) -> int:
    """Return the 0-based page index where References/Bibliography/Appendix starts (or len(pages))."""
    total = len(doc.pages)
    if total <= 3:
        return total
    for idx in range(2, total):
        for line in (doc.pages[idx].text or "").splitlines():
            if _REF_OR_APPENDIX_LINE_RE.match(line.strip()):
                return idx
    return total


def _score_results_page(text: str) -> float:
    """Score a main-body page for primary Results, Tables, Discussion, Conclusion, or Limitations."""
    lower = (text or "").lower()
    if not lower.strip():
        return 0.0
    score = 0.0
    for kw, weight in _RESULTS_PAGE_SIGNALS:
        if kw in lower:
            score += weight
    quant_hits = len(_QUANT_RE.findall(text))
    score += min(4.0, quant_hits * 0.25)
    return score


def _score_methods_page(text: str) -> float:
    """Score a main-body page for study methodology (design, control groups, surveys, participants)."""
    lower = (text or "").lower()
    if not lower.strip():
        return 0.0
    score = 0.0
    for kw, weight in _METHODS_PAGE_SIGNALS:
        if kw in lower:
            score += weight
    return score


def _build_paper_excerpt(
    doc: PaperDocument,
    max_chars: int = DEFAULT_PAPER_EXCERPT_MAX_CHARS,
) -> str:
    """Build full main-body text (stopping before References/Appendix) up to ``max_chars``.

    Most research papers fit entirely within the 80,000-character budget, so every page of the
    main body (Abstract, Intro, Methods, Results, Discussion, Limitations) is read in full.
    Only very long papers that exceed ``max_chars`` fall back to section-aware page selection
    guaranteeing coverage of opening pages, Methods, Results/Tables, and Conclusion/Limitations.
    """
    if not doc.pages:
        return ""

    ref_start = _find_references_start_index(doc)
    body_pages = doc.pages[:ref_start] if ref_start >= 2 else doc.pages

    # Fast path: entire main body fits in budget — read every single main-body page in order.
    formatted_body = [f"[Page {p.page_number}]\n{p.text.strip()}" for p in body_pages]
    full_body = "\n\n".join(formatted_body)
    if len(full_body) <= max_chars:
        return full_body

    selected_indices: list[int] = []
    used = 0
    head_budget = int(max_chars * 0.28)

    # 1. Include opening pages (Abstract + Introduction, up to pages 1-2)
    for idx in range(min(2, len(body_pages))):
        chunk = formatted_body[idx]
        if used + len(chunk) <= head_budget or idx == 0:
            selected_indices.append(idx)
            used += min(len(chunk), head_budget if idx == 0 else len(chunk))

    remaining_budget = max_chars - used
    if len(body_pages) > len(selected_indices) and remaining_budget > 800:
        selected_set = set(selected_indices)

        # 2. Guarantee at least the top Methods page(s) so "how the research was done" is accurate
        methods_candidates = [
            (_score_methods_page(body_pages[idx].text), idx)
            for idx in range(len(selected_indices), len(body_pages))
        ]
        methods_candidates.sort(key=lambda item: (-item[0], item[1]))
        picked_body: list[int] = []
        methods_budget = int(remaining_budget * 0.30)
        methods_used = 0
        for score, idx in methods_candidates:
            if score < 2.0:
                break
            page_len = len(formatted_body[idx]) + 2
            if methods_used + page_len <= methods_budget or not picked_body:
                picked_body.append(idx)
                selected_set.add(idx)
                methods_used += page_len
                remaining_budget -= page_len
            if methods_used >= methods_budget or remaining_budget < 800:
                break

        # 3. Fill remaining budget with highest-scoring Results / Tables / Discussion / Limitations pages
        scored_candidates: list[tuple[float, int]] = []
        for idx in range(len(body_pages)):
            if idx in selected_set:
                continue
            page_score = _score_results_page(body_pages[idx].text) + 0.35 * _score_methods_page(
                body_pages[idx].text
            )
            if idx >= len(body_pages) - 2:
                page_score += 2.0  # Boost Conclusion / Limitations pages
            scored_candidates.append((page_score, idx))
        scored_candidates.sort(key=lambda item: (-item[0], item[1]))

        for _, idx in scored_candidates:
            page_len = len(formatted_body[idx]) + 2
            if page_len <= remaining_budget:
                picked_body.append(idx)
                remaining_budget -= page_len
            elif remaining_budget > 1200 and not picked_body:
                picked_body.append(idx)
                remaining_budget = 0
            if remaining_budget < 800:
                break
        selected_indices.extend(sorted(picked_body))

    parts: list[str] = []
    budget_left = max_chars
    for idx in sorted(set(selected_indices)):
        chunk = formatted_body[idx]
        if len(chunk) > budget_left:
            if budget_left > 500:
                parts.append(chunk[:budget_left])
            break
        parts.append(chunk)
        budget_left -= len(chunk) + 2

    return "\n\n".join(parts)


def _extract_json_payload(raw_text: str) -> dict[str, Any] | list[Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    start_obj = text.find("{")
    end_obj = text.rfind("}")
    if start_obj != -1 and end_obj > start_obj:
        try:
            return json.loads(text[start_obj : end_obj + 1])
        except Exception:
            pass
    start_arr = text.find("[")
    end_arr = text.rfind("]")
    if start_arr != -1 and end_arr > start_arr:
        try:
            return json.loads(text[start_arr : end_arr + 1])
        except Exception:
            pass
    return None


def _pick_highlight_phrase(claim_text: str, framing: str = "") -> str:
    """Choose a punchy exact substring of claim_text to bold if LLM omitted or altered it."""
    text = " ".join(claim_text.split()).strip()
    if not text:
        return ""
    body = text
    if framing and text.lower().startswith(framing.lower()):
        body = text[len(framing) :].lstrip(" ,;:-")
    elif "," in text[:90]:
        body = text.split(",", 1)[1].strip()
    body = body.rstrip(".")
    words = body.split()
    if len(words) <= 16:
        candidate = body
    else:
        match = _QUANT_RE.search(body)
        if match:
            char_idx = match.start()
            prefix_words = body[:char_idx].split()
            start_w = max(0, len(prefix_words) - 6)
            candidate = " ".join(words[start_w : start_w + 15])
        else:
            candidate = " ".join(words[:14])
    return candidate if candidate and candidate in text else ""


def _build_citation_for_doc(doc: PaperDocument, override: str = "") -> str:
    cleaned_override = " ".join((override or "").split()).strip()
    if cleaned_override and len(cleaned_override) >= 6:
        return cleaned_override.upper()[:96]
    analysis = doc.metadata.analysis
    return format_short_citation(
        authors=analysis.authors if analysis else [],
        journal=analysis.journal if analysis else "",
        publication_year=_infer_publication_year(doc),
        fallback_title=doc.metadata.title,
    )


async def _call_structured_json_llm(
    *,
    system_prompt: str,
    user_prompt: str,
    title_header: str,
    context_id: str,
    settings: Settings,
    model_factory: ModelProviderFactory,
    http_client: httpx.AsyncClient | None = None,
    timeout: float = 60.0,
) -> dict[str, Any] | list[Any] | None:
    """Invoke OpenRouter (preferred) or Gemini and parse strict JSON output."""
    openrouter_key = model_factory.resolve_openrouter_api_key()
    if openrouter_key:
        model_id = settings.openrouter_model_id or "meta/muse-ember-1.1:free"
        endpoint = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/flehn/multi-agent-researchpapers",
            "X-Title": title_header,
        }
        body = {
            "model": model_id,
            "temperature": 0.15,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            if http_client is not None:
                resp = await http_client.post(endpoint, headers=headers, json=body, timeout=timeout)
            else:
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(endpoint, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            parsed = _extract_json_payload(str(content))
            if parsed is not None:
                return parsed
        except Exception as exc:
            logger.warning("OpenRouter %s failed for %s: %s", title_header, context_id, exc)

    try:
        gemini_key = model_factory.resolve_gemini_api_key()
    except Exception:
        gemini_key = ""
    if gemini_key:
        try:
            from google import genai

            client = genai.Client(api_key=gemini_key)
            resp = await client.aio.models.generate_content(
                model=settings.gemini_model_id,
                contents=f"{system_prompt}\n\n{user_prompt}",
            )
            parsed = _extract_json_payload(getattr(resp, "text", "") or "")
            if parsed is not None:
                return parsed
        except Exception as exc:
            logger.warning("Gemini %s failed for %s: %s", title_header, context_id, exc)

    return None


def _build_fallback_facts(doc: PaperDocument) -> list[PaperFact]:
    """Deterministic fallback when no LLM API key is available or LLM extraction fails."""
    analysis = doc.metadata.analysis
    study_design = _normalize_study_design(analysis.study_type if analysis else "correlational")
    design_label = STUDY_DESIGN_LABELS.get(study_design, "Research Study")
    framing_map = {
        "meta_analysis": "Across multiple combined studies",
        "causal_experiment": "In a controlled experiment",
        "quasi_experimental": "In a quasi-experimental study",
        "benchmark_simulation": "In standardized benchmark tests",
        "qualitative_case_study": "In a case study",
        "theoretical_review": "In a research review",
        "correlational": "In an observational study",
    }
    default_framing = framing_map.get(study_design, "In this study")
    citation_short = _build_citation_for_doc(doc)
    base_topics = extract_topics_from_paper(doc.metadata) or ["Research"]
    sample_size = (analysis.sample_size if analysis else "") or ""
    caveat = (
        analysis.limitations[0]
        if (analysis and analysis.limitations)
        else f"Single-paper finding ({design_label}); inspect the full study for methodology and scope."
    )
    proves_causation = study_design in {"meta_analysis", "causal_experiment"}
    base_rating = 4 if proves_causation else 3

    raw_sentences: list[str] = []
    if analysis and analysis.key_findings:
        raw_sentences.extend(f.strip() for f in analysis.key_findings if f and f.strip())
    if len(raw_sentences) < MIN_FACTS_PER_PAPER and analysis and analysis.summary:
        for sent in re.split(r"(?<=[.!?])\s+", analysis.summary.strip()):
            if len(sent.split()) >= 7:
                raw_sentences.append(sent.strip())
    if len(raw_sentences) < MIN_FACTS_PER_PAPER:
        for page in doc.pages[:5]:
            for sent in re.split(r"(?<=[.!?])\s+", " ".join(page.text.split())):
                words = sent.split()
                if 10 <= len(words) <= 45 and _QUANT_RE.search(sent):
                    raw_sentences.append(sent.strip())
                if len(raw_sentences) >= MAX_FACTS_PER_PAPER * 2:
                    break
            if len(raw_sentences) >= MAX_FACTS_PER_PAPER * 2:
                break

    deduped: list[str] = []
    seen_norm: set[str] = set()
    for sent in raw_sentences:
        norm = re.sub(r"[^a-z0-9]+", " ", sent.lower()).strip()
        if len(norm) < 24 or norm in seen_norm:
            continue
        seen_norm.add(norm)
        deduped.append(sent)
        if len(deduped) >= MAX_FACTS_PER_PAPER:
            break

    visual_asset_id = doc.visual_assets[0].asset_id if doc.visual_assets else None
    facts: list[PaperFact] = []
    for idx, sentence in enumerate(deduped[:MAX_FACTS_PER_PAPER]):
        clean = sentence.strip()
        if not clean.endswith((".", "!", "?")):
            clean += "."
        highlight = _pick_highlight_phrase(clean, default_framing)
        fact = PaperFact(
            paper_id=doc.metadata.paper_id,
            paper_title=doc.metadata.title,
            framing=default_framing,
            claim_text=clean,
            highlight_phrase=highlight,
            citation_short=citation_short,
            study_design=study_design,
            study_design_label=design_label,
            evidence_rating=base_rating,
            proves_causation=proves_causation,
            sample_size=sample_size,
            key_caveat=caveat[:320],
            evidence_quote=sentence[:360],
            citation_pages=[1],
            topics=base_topics,
            visual_asset_id=visual_asset_id if idx == 0 else None,
            visual_theme=infer_visual_theme(base_topics, f"{doc.metadata.title} {clean}"),
            verification_status="unverified",
        ).ensure_defaults()
        facts.append(fact)

    return facts


async def _call_llm_for_fact_candidates(
    doc: PaperDocument,
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    http_client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]] | None:
    """Invoke OpenRouter (preferred) or Gemini to extract structured JSON PaperFact candidates."""
    analysis = doc.metadata.analysis
    excerpt = _build_paper_excerpt(doc)
    user_payload = {
        "title": doc.metadata.title,
        "authors": analysis.authors if analysis else [],
        "journal": analysis.journal if analysis else "",
        "publication_year": _infer_publication_year(doc),
        "study_type": analysis.study_type if analysis else "",
        "sample_size": analysis.sample_size if analysis else "",
        "summary": analysis.summary if analysis else "",
        "key_findings": analysis.key_findings if analysis else [],
        "topics": analysis.topics if analysis else [],
        "limitations": analysis.limitations if analysis else [],
        "paper_excerpt": excerpt,
    }
    user_prompt = (
        "Extract 2 to 5 clear, simple, intuitive plain-English MAIN findings from the research paper "
        "below, with all 4 required subsections (caveats/limitations, what this means in general, "
        "how the research was done, and specific terms explained). Output strict JSON with shape:\n"
        '{"facts": [{"framing": "brief plain-English study context", '
        '"claim_text": "1-2 simple intuitive plain-English sentences explaining the main finding accurately", '
        '"highlight_phrase": "exact contiguous 6-18 word takeaway from claim_text", '
        '"key_caveat": "1-3 plain-English sentences on caveats and limitations", '
        '"plain_description": "2-3 plain-English sentences on what this means in general and practical implications", '
        '"methodology_summary": "1-3 plain-English sentences on how the research was done (control groups, questionnaire, pooled trials, etc.), or empty string if not applicable", '
        '"glossary": [{"term": "specialized term", "plain_meaning": "simple everyday explanation"}], '
        '"citation_short": "AUTHOR ET AL., JOURNAL, YEAR", '
        '"study_design": "meta_analysis|causal_experiment|quasi_experimental|correlational|benchmark_simulation|qualitative_case_study|theoretical_review", '
        '"evidence_rating": 1-5, "proves_causation": true|false, "sample_size": "...", '
        '"evidence_quote": "verbatim quote from paper_excerpt", "citation_pages": [1], "topics": ["..."]}]}\n\n'
        f"PAPER DATA:\n{json.dumps(user_payload, ensure_ascii=False)}"
    )

    parsed = await _call_structured_json_llm(
        system_prompt=FACT_EXTRACTION_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        title_header="Paper Fact Extractor",
        context_id=doc.metadata.paper_id,
        settings=settings,
        model_factory=model_factory,
        http_client=http_client,
    )
    if isinstance(parsed, dict) and isinstance(parsed.get("facts"), list):
        return [item for item in parsed["facts"] if isinstance(item, dict)]
    if isinstance(parsed, list):
        return [item for item in parsed if isinstance(item, dict)]
    return None


def _parse_glossary_items(raw_glossary: Any) -> list[FactGlossaryTerm]:
    glossary: list[FactGlossaryTerm] = []
    seen_terms: set[str] = set()
    if isinstance(raw_glossary, list):
        for entry in raw_glossary[:6]:
            if not isinstance(entry, dict):
                continue
            term = " ".join(str(entry.get("term") or "").split()).strip()[:80]
            meaning = " ".join(
                str(entry.get("plain_meaning") or entry.get("definition") or "").split()
            ).strip()[:280]
            key_t = term.lower()
            if term and meaning and key_t not in seen_terms:
                seen_terms.add(key_t)
                glossary.append(FactGlossaryTerm(term=term, plain_meaning=meaning))
    return glossary


def _coerce_candidate_facts(doc: PaperDocument, raw_items: list[dict[str, Any]]) -> list[PaperFact]:
    analysis = doc.metadata.analysis
    base_topics = extract_topics_from_paper(doc.metadata)
    visual_asset_id = doc.visual_assets[0].asset_id if doc.visual_assets else None
    facts: list[PaperFact] = []
    seen_claims: set[str] = set()

    for idx, item in enumerate(raw_items[:MAX_FACTS_PER_PAPER]):
        claim_text = " ".join(str(item.get("claim_text") or "").split()).strip()
        if len(claim_text) < 20:
            continue
        norm_key = re.sub(r"[^a-z0-9]+", " ", claim_text.lower()).strip()
        if norm_key in seen_claims:
            continue
        seen_claims.add(norm_key)

        framing = " ".join(str(item.get("framing") or "").split()).strip()
        highlight = " ".join(str(item.get("highlight_phrase") or "").split()).strip()
        if not highlight or highlight not in claim_text:
            highlight = _pick_highlight_phrase(claim_text, framing)

        raw_topics = item.get("topics")
        topics: list[str] = []
        seen_slugs: set[str] = set()
        for t in [*(raw_topics if isinstance(raw_topics, list) else []), *base_topics]:
            slug = normalize_topic_slug(str(t))
            if slug and slug not in seen_slugs:
                seen_slugs.add(slug)
                topics.append(prettify_topic_label(str(t)))
        if not topics:
            topics = ["Research"]

        raw_pages = item.get("citation_pages")
        pages: list[int] = []
        if isinstance(raw_pages, list):
            for p in raw_pages[:4]:
                try:
                    num = int(p)
                    if num >= 1:
                        pages.append(num)
                except (TypeError, ValueError):
                    continue
        if not pages:
            pages = [1]

        design = _normalize_study_design(
            item.get("study_design") or (analysis.study_type if analysis else "correlational")
        )
        raw_causal = (
            bool(item.get("proves_causation"))
            if item.get("proves_causation") is not None
            else design in {"meta_analysis", "causal_experiment"}
        )
        proves_causation = raw_causal and (design in _CAUSAL_STUDY_DESIGNS)
        citation_short = _build_citation_for_doc(doc, str(item.get("citation_short") or ""))

        plain_description = " ".join(str(item.get("plain_description") or "").split()).strip()[:640]
        methodology_summary = " ".join(
            str(item.get("methodology_summary") or item.get("how_it_was_done") or "").split()
        ).strip()[:520]
        glossary = _parse_glossary_items(item.get("glossary"))

        fact = PaperFact(
            paper_id=doc.metadata.paper_id,
            paper_title=doc.metadata.title,
            framing=framing,
            claim_text=claim_text,
            highlight_phrase=highlight,
            plain_description=plain_description,
            methodology_summary=methodology_summary,
            glossary=glossary,
            citation_short=citation_short,
            study_design=design,
            study_design_label=STUDY_DESIGN_LABELS.get(design, "Research Study"),
            evidence_rating=item.get("evidence_rating", 4 if proves_causation else 3),
            proves_causation=proves_causation,
            sample_size=str(item.get("sample_size") or (analysis.sample_size if analysis else "")).strip()[:160],
            key_caveat=str(
                item.get("key_caveat")
                or (analysis.limitations[0] if analysis and analysis.limitations else "")
            ).strip()[:420],
            evidence_quote=str(item.get("evidence_quote") or "").strip()[:380],
            citation_pages=pages,
            topics=topics[:6],
            visual_asset_id=visual_asset_id if idx == 0 else None,
            visual_theme=infer_visual_theme(topics, f"{doc.metadata.title} {claim_text}"),
            verification_status="unverified",
        ).ensure_defaults()
        facts.append(fact)

    return facts


async def _verify_facts_against_evidence_docs(
    facts: list[PaperFact],
    *,
    evidence_docs: list[dict[str, Any]],
    context_label: str,
    decision_service: DecisionService | None,
) -> list[PaperFact]:
    """Score candidate PaperFacts against one or more source paper documents via gemini-decision-1."""
    if not facts or not evidence_docs or decision_service is None:
        return facts

    claims = [fact.claim_text for fact in facts]
    summary: ClaimVerificationSummary | None = None
    try:
        verify_list_fn = getattr(decision_service, "verify_claims_list", None)
        if callable(verify_list_fn):
            summary = await verify_list_fn(claims=claims, evidence_docs=evidence_docs)
        else:
            summary = await decision_service.verify_answer_claims(
                answer="\n".join(claims),
                evidence_docs=evidence_docs,
            )
    except Exception as exc:
        logger.warning(
            "gemini-decision-1 fact verification failed for %s: %s",
            context_label,
            exc,
        )
        return facts

    if summary is None or not summary.claims:
        return facts

    by_claim = {item.claim.strip(): item for item in summary.claims}
    updated: list[PaperFact] = []
    for idx, fact in enumerate(facts):
        matched = by_claim.get(fact.claim_text.strip())
        if matched is None and idx < len(summary.claims):
            matched = summary.claims[idx]
        if matched is None:
            updated.append(fact)
            continue

        prob = round(float(matched.supported_probability), 4)
        conf = round(float(matched.confidence), 4)
        if matched.verdict == "supported" or prob >= FACT_VERIFICATION_SUPPORTED_THRESHOLD:
            status = "verified"
        elif matched.verdict == "unsupported" or prob < FACT_VERIFICATION_REJECTED_THRESHOLD:
            status = "rejected"
        else:
            status = "unverified"

        updated.append(
            fact.model_copy(
                update={
                    "verification_status": status,
                    "verification_probability": prob,
                    "verification_confidence": conf,
                    "verification_model_id": summary.model_id,
                }
            )
        )
    return updated


async def _verify_facts_with_decision_model(
    facts: list[PaperFact],
    *,
    doc: PaperDocument,
    raw_pdf_bytes: bytes | None,
    decision_service: DecisionService | None,
) -> list[PaperFact]:
    """Score every candidate PaperFact against its source paper using gemini-decision-1."""
    if not facts or decision_service is None:
        return facts

    evidence_doc: dict[str, Any] = {
        "paper_id": doc.metadata.paper_id,
        "title": doc.metadata.title,
        "text": doc.full_text[:60000],
    }
    if raw_pdf_bytes and doc.metadata.has_raw_pdf:
        evidence_doc["pdf_bytes"] = raw_pdf_bytes
    elif raw_pdf_bytes and doc.metadata.has_raw_image:
        evidence_doc["image_bytes"] = raw_pdf_bytes
        evidence_doc["image_mime_type"] = doc.metadata.content_type

    return await _verify_facts_against_evidence_docs(
        facts,
        evidence_docs=[evidence_doc],
        context_label=doc.metadata.paper_id,
        decision_service=decision_service,
    )


async def extract_and_verify_paper_facts(
    doc: PaperDocument,
    *,
    settings: Settings,
    model_factory: ModelProviderFactory,
    decision_service: DecisionService | None = None,
    raw_pdf_bytes: bytes | None = None,
    http_client: httpx.AsyncClient | None = None,
    use_llm: bool = True,
) -> list[PaperFact]:
    """Extract 2-5 plain-English PaperFacts for a paper and verify them with gemini-decision-1."""
    candidates: list[PaperFact] = []
    if use_llm:
        raw_items = await _call_llm_for_fact_candidates(
            doc,
            settings=settings,
            model_factory=model_factory,
            http_client=http_client,
        )
        if raw_items:
            candidates = _coerce_candidate_facts(doc, raw_items)

    if len(candidates) < MIN_FACTS_PER_PAPER:
        fallback = _build_fallback_facts(doc)
        existing_norms = {
            re.sub(r"[^a-z0-9]+", " ", f.claim_text.lower()).strip() for f in candidates
        }
        for fb in fallback:
            norm = re.sub(r"[^a-z0-9]+", " ", fb.claim_text.lower()).strip()
            if norm not in existing_norms:
                candidates.append(fb)
                existing_norms.add(norm)
            if len(candidates) >= MAX_FACTS_PER_PAPER:
                break

    if not candidates:
        return []

    verified = await _verify_facts_with_decision_model(
        candidates[:MAX_FACTS_PER_PAPER],
        doc=doc,
        raw_pdf_bytes=raw_pdf_bytes,
        decision_service=decision_service,
    )
    return verified


# ---------------------------------------------------------------------------
# Stage 2: Retrieval-Backed Cross-Paper Fact Synthesis
# ---------------------------------------------------------------------------


def _build_citation_map_for_candidates(
    new_doc: PaperDocument,
    related_facts: list[PaperFact],
    other_docs: dict[str, PaperDocument],
) -> dict[str, str]:
    citations: dict[str, str] = {
        new_doc.metadata.paper_id: _build_citation_for_doc(new_doc),
    }
    for fact in related_facts:
        for idx, pid in enumerate(fact.supporting_paper_ids):
            if (
                pid
                and pid not in citations
                and idx < len(fact.supporting_citations)
                and fact.supporting_citations[idx]
            ):
                citations[pid] = fact.supporting_citations[idx]
        if fact.paper_id and fact.paper_id not in citations and fact.citation_short:
            citations[fact.paper_id] = fact.citation_short
    for pid, doc in other_docs.items():
        if pid not in citations:
            citations[pid] = _build_citation_for_doc(doc)
    return citations


async def _retrieve_similar_other_paper_content(
    *,
    new_doc: PaperDocument,
    new_facts: list[PaperFact],
    paper_store: Any,
    fact_store: FactStore,
    max_results_per_fact: int = 5,
) -> tuple[list[PaperFact], list[dict[str, Any]], set[str]]:
    """Use hybrid retrieval (vector + BM25) to find similar facts and passages from OTHER papers."""
    new_pid = new_doc.metadata.paper_id
    search_fn = getattr(paper_store, "asearch_memory", None)
    if not callable(search_fn):
        return [], [], set()

    all_existing_facts = await asyncio.to_thread(fact_store.list_facts, limit=300)
    active_by_id: dict[str, PaperFact] = {}
    active_by_paper: dict[str, list[PaperFact]] = {}
    for ef in all_existing_facts:
        if ef.fact_status == "superseded" or ef.verification_status == "rejected":
            continue
        if ef.paper_id == new_pid and set(ef.supporting_paper_ids or [ef.paper_id]) == {new_pid}:
            continue
        active_by_id[ef.fact_id] = ef
        for pid in ef.supporting_paper_ids or [ef.paper_id]:
            if pid and pid != new_pid:
                active_by_paper.setdefault(pid, []).append(ef)

    related_facts_by_id: dict[str, PaperFact] = {}
    related_passages: list[dict[str, Any]] = []
    seen_passages: set[tuple[str, int, str]] = set()
    other_paper_ids: set[str] = set()

    for fact in new_facts[:MAX_FACTS_PER_PAPER]:
        if fact.verification_status == "rejected":
            continue
        query = f"{fact.claim_text} {fact.plain_description}".strip()
        if not query:
            continue
        try:
            hits = await search_fn(
                query,
                max_search_results=max_results_per_fact,
                mode="hybrid",
                excluded_paper_ids=[new_pid],
                trace_source="fact_synthesis",
                record_trace=True,
            )
        except Exception as exc:
            logger.warning("Cross-paper retrieval failed for %s: %s", new_pid, exc)
            continue

        for hit in hits or []:
            meta = getattr(hit, "metadata", None) or {}
            hit_pid = str(meta.get("paper_id") or "").strip()
            if not hit_pid or hit_pid == new_pid:
                continue
            other_paper_ids.add(hit_pid)

            chunk_type = str(meta.get("chunk_type") or "")
            if chunk_type == "verified_fact":
                fid = str(meta.get("fact_id") or "").strip()
                matched_fact = active_by_id.get(fid)
                if matched_fact is not None:
                    related_facts_by_id[matched_fact.fact_id] = matched_fact
                continue

            # Raw paper passage from another paper
            page_num = int(meta.get("page_number") or 1)
            text = " ".join(str(getattr(hit, "text", "") or "").split()).strip()[:900]
            sig = (hit_pid, page_num, text[:80])
            if text and sig not in seen_passages:
                seen_passages.add(sig)
                related_passages.append(
                    {
                        "paper_id": hit_pid,
                        "title": str(meta.get("title") or hit_pid),
                        "page_number": page_num,
                        "text": text,
                    }
                )
            # Also surface active facts from that retrieved paper so synthesis can link/update them
            for ef in active_by_paper.get(hit_pid, [])[:3]:
                related_facts_by_id[ef.fact_id] = ef

    return (
        list(related_facts_by_id.values())[:12],
        related_passages[:12],
        other_paper_ids,
    )


async def synthesize_cross_paper_facts(
    *,
    new_doc: PaperDocument,
    new_facts: list[PaperFact],
    paper_store: Any,
    fact_store: FactStore,
    settings: Settings,
    model_factory: ModelProviderFactory,
    decision_service: DecisionService | None = None,
    raw_pdf_bytes: bytes | None = None,
    http_client: httpx.AsyncClient | None = None,
    use_llm: bool = True,
) -> CrossPaperSynthesisResult:
    """After single-paper fact extraction, retrieve similar other-paper content and build combined facts."""
    result = CrossPaperSynthesisResult()
    eligible_new_facts = [
        f
        for f in (new_facts or [])
        if f.verification_status != "rejected" and f.fact_status != "superseded"
    ]
    if not eligible_new_facts:
        return result

    related_facts, related_passages, other_paper_ids = await _retrieve_similar_other_paper_content(
        new_doc=new_doc,
        new_facts=eligible_new_facts,
        paper_store=paper_store,
        fact_store=fact_store,
    )
    result.retrieved_candidate_count = len(related_facts) + len(related_passages)
    result.other_paper_ids_considered = sorted(other_paper_ids)

    if not other_paper_ids or (not related_facts and not related_passages) or not use_llm:
        return result

    new_pid = new_doc.metadata.paper_id
    new_citation = _build_citation_for_doc(new_doc)

    # Load metadata for retrieved other papers so we always have accurate titles & citations
    other_docs: dict[str, PaperDocument] = {}
    for pid in sorted(other_paper_ids)[:8]:
        with contextlib.suppress(Exception):
            loaded = await paper_store.aget(pid)
            if loaded is not None:
                other_docs[pid] = loaded

    citation_map = _build_citation_map_for_candidates(new_doc, related_facts, other_docs)
    title_map: dict[str, str] = {new_pid: new_doc.metadata.title}
    for pid, d_obj in other_docs.items():
        title_map[pid] = d_obj.metadata.title
    for rf in related_facts:
        if rf.paper_id and rf.paper_id not in title_map and rf.paper_title:
            title_map[rf.paper_id] = rf.paper_title
    for rp in related_passages:
        rpid = str(rp.get("paper_id") or "")
        if rpid and rpid not in title_map and rp.get("title"):
            title_map[rpid] = str(rp["title"])

    valid_other_ids = set(other_paper_ids) | set(other_docs.keys())
    for rf in related_facts:
        valid_other_ids.update(p for p in rf.supporting_paper_ids if p and p != new_pid)

    result.other_papers_considered = [
        {
            "paper_id": pid,
            "title": title_map.get(pid, pid)[:160],
            "citation": citation_map.get(pid, pid)[:100],
        }
        for pid in sorted(other_paper_ids)[:12]
    ]

    synthesis_payload = {
        "new_paper": {
            "paper_id": new_pid,
            "title": new_doc.metadata.title,
            "citation": new_citation,
            "facts": [
                {
                    "fact_id": f.fact_id,
                    "claim_text": f.claim_text,
                    "plain_description": f.plain_description,
                    "methodology_summary": f.methodology_summary,
                    "key_caveat": f.key_caveat,
                    "study_design": f.study_design,
                    "sample_size": f.sample_size,
                    "topics": f.topics,
                }
                for f in eligible_new_facts
            ],
        },
        "related_existing_facts": [
            {
                "fact_id": rf.fact_id,
                "paper_id": rf.paper_id,
                "paper_title": rf.paper_title,
                "supporting_paper_ids": rf.supporting_paper_ids,
                "supporting_citations": rf.supporting_citations,
                "version": rf.version,
                "claim_text": rf.claim_text,
                "plain_description": rf.plain_description,
                "methodology_summary": rf.methodology_summary,
                "key_caveat": rf.key_caveat,
                "study_design": rf.study_design,
                "sample_size": rf.sample_size,
                "topics": rf.topics,
            }
            for rf in related_facts
        ],
        "related_paper_passages": [
            {
                **p,
                "citation": citation_map.get(p["paper_id"], p["title"]),
            }
            for p in related_passages
        ],
    }

    user_prompt = (
        "Review the newly extracted facts from `new_paper` alongside the retrieved similar facts and "
        "passages from OTHER papers in the library. Decide if it genuinely makes sense to create "
        "1 to 3 combined multi-paper facts (or return `{\"combined_facts\": []}` if they don't meaningfully "
        "connect). Output strict JSON with shape:\n"
        '{"combined_facts": [{"relationship": "corroborated|refined|contested", '
        '"framing": "brief plain-English multi-study context (e.g., Across 2 studies)", '
        '"claim_text": "1-2 simple intuitive plain-English sentences combining what the papers show", '
        '"highlight_phrase": "exact contiguous 6-18 word takeaway from claim_text", '
        '"key_caveat": "1-3 plain-English sentences on caveats and limitations across these studies", '
        '"plain_description": "2-3 plain-English sentences on what this means in general and practical implications", '
        '"methodology_summary": "1-3 plain-English sentences explaining how these studies were done", '
        '"glossary": [{"term": "specialized term", "plain_meaning": "simple everyday explanation"}], '
        '"supporting_paper_ids": ["new_paper_id", "other_paper_id"], '
        '"contradicting_paper_ids": [], '
        '"supersedes_fact_ids": ["optional_existing_fact_id"], '
        '"revision_note": "1 plain-English sentence explaining how the new paper updates or compares with earlier evidence", '
        '"study_design": "meta_analysis|causal_experiment|quasi_experimental|correlational|benchmark_simulation|qualitative_case_study|theoretical_review", '
        '"evidence_rating": 1-5, "proves_causation": true|false, "sample_size": "...", '
        '"evidence_quote": "short verbatim quote from new_paper or related_paper_passages", '
        '"topics": ["..."]}]}\n\n'
        f"SYNTHESIS INPUT:\n{json.dumps(synthesis_payload, ensure_ascii=False)}"
    )

    parsed = await _call_structured_json_llm(
        system_prompt=CROSS_PAPER_SYNTHESIS_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        title_header="Cross-Paper Fact Synthesizer",
        context_id=new_pid,
        settings=settings,
        model_factory=model_factory,
        http_client=http_client,
    )
    raw_combined: list[dict[str, Any]] = []
    if isinstance(parsed, dict) and isinstance(parsed.get("combined_facts"), list):
        raw_combined = [item for item in parsed["combined_facts"] if isinstance(item, dict)]
    elif isinstance(parsed, list):
        raw_combined = [item for item in parsed if isinstance(item, dict)]

    if not raw_combined:
        return result

    related_facts_map = {rf.fact_id: rf for rf in related_facts}
    new_facts_map = {nf.fact_id: nf for nf in eligible_new_facts}
    base_topics = extract_topics_from_paper(new_doc.metadata)

    candidates: list[tuple[PaperFact, list[str]]] = []
    seen_claims: set[str] = set()

    for item in raw_combined[:MAX_COMBINED_FACTS_PER_PAPER]:
        claim_text = " ".join(str(item.get("claim_text") or "").split()).strip()
        if len(claim_text) < 20:
            continue
        norm_key = re.sub(r"[^a-z0-9]+", " ", claim_text.lower()).strip()
        if norm_key in seen_claims:
            continue

        raw_supp = [str(p).strip() for p in (item.get("supporting_paper_ids") or []) if str(p).strip()]
        raw_contra = [str(p).strip() for p in (item.get("contradicting_paper_ids") or []) if str(p).strip()]

        # Validate paper IDs: must include new_pid + at least one real other paper from retrieved candidates
        valid_others = [p for p in raw_supp if p != new_pid and p in valid_other_ids]
        valid_contra = [p for p in raw_contra if p != new_pid and p in valid_other_ids]
        combined_other_ids = list(dict.fromkeys([*valid_others, *valid_contra]))
        if not combined_other_ids:
            continue
        supporting_ids = list(dict.fromkeys([new_pid, *combined_other_ids]))
        if len(supporting_ids) < 2:
            continue

        seen_claims.add(norm_key)

        supporting_citations = [
            citation_map.get(pid, pid) for pid in supporting_ids
        ]
        citation_short = " + ".join(supporting_citations[:3])
        if len(supporting_citations) > 3:
            citation_short = f"{citation_short} (+{len(supporting_citations) - 3} more)"

        relationship = str(item.get("relationship") or "corroborated").strip().lower()
        fact_status = "contested" if relationship == "contested" or valid_contra else "updated"

        # Resolve superseded existing facts and compute next version number
        raw_supersedes = [str(fid).strip() for fid in (item.get("supersedes_fact_ids") or []) if str(fid).strip()]
        valid_supersedes = [fid for fid in raw_supersedes if fid in related_facts_map or fid in new_facts_map]
        prev_versions = [
            related_facts_map[fid].version
            for fid in valid_supersedes
            if fid in related_facts_map
        ]
        next_version = max(prev_versions, default=1) + 1
        primary_supersedes_id = next((fid for fid in valid_supersedes if fid in related_facts_map), None)

        framing = " ".join(str(item.get("framing") or "").split()).strip() or (
            f"Across {len(supporting_ids)} papers"
        )
        highlight = " ".join(str(item.get("highlight_phrase") or "").split()).strip()
        if not highlight or highlight not in claim_text:
            highlight = _pick_highlight_phrase(claim_text, framing)

        design = _normalize_study_design(item.get("study_design") or "correlational")
        raw_causal = bool(item.get("proves_causation")) if item.get("proves_causation") is not None else False
        proves_causation = raw_causal and (design in _CAUSAL_STUDY_DESIGNS) and fact_status != "contested"

        raw_topics = item.get("topics")
        topics: list[str] = []
        seen_slugs: set[str] = set()
        for t in [*(raw_topics if isinstance(raw_topics, list) else []), *base_topics]:
            slug = normalize_topic_slug(str(t))
            if slug and slug not in seen_slugs:
                seen_slugs.add(slug)
                topics.append(prettify_topic_label(str(t)))
        if not topics:
            topics = ["Research"]

        combined_fact = PaperFact(
            paper_id=new_pid,
            paper_title=new_doc.metadata.title,
            framing=framing,
            claim_text=claim_text,
            highlight_phrase=highlight,
            plain_description=" ".join(str(item.get("plain_description") or "").split()).strip()[:640],
            methodology_summary=" ".join(
                str(item.get("methodology_summary") or "").split()
            ).strip()[:520],
            glossary=_parse_glossary_items(item.get("glossary")),
            citation_short=citation_short[:140],
            supporting_paper_ids=supporting_ids,
            supporting_citations=supporting_citations,
            contradicting_paper_ids=valid_contra,
            study_design=design,
            study_design_label=STUDY_DESIGN_LABELS.get(design, "Multi-Study Synthesis"),
            evidence_rating=item.get("evidence_rating", 4 if len(supporting_ids) >= 2 else 3),
            proves_causation=proves_causation,
            sample_size=str(item.get("sample_size") or "").strip()[:160],
            key_caveat=str(item.get("key_caveat") or "").strip()[:420],
            evidence_quote=str(item.get("evidence_quote") or "").strip()[:380],
            citation_pages=[],
            topics=topics[:6],
            visual_theme=infer_visual_theme(topics, f"{new_doc.metadata.title} {claim_text}"),
            verification_status="unverified",
            fact_status=fact_status,  # type: ignore[arg-type]
            version=next_version,
            supersedes_fact_id=primary_supersedes_id,
            revision_note=" ".join(str(item.get("revision_note") or "").split()).strip()[:360],
        ).ensure_defaults()
        candidates.append((combined_fact, valid_supersedes))

    if not candidates:
        return result

    # Verify each combined fact against ALL contributing papers via gemini-decision-1
    accepted: list[tuple[PaperFact, list[str]]] = []
    for candidate_fact, supersedes_ids in candidates:
        evidence_docs: list[dict[str, Any]] = []
        per_doc_text_budget = max(12_000, 48_000 // max(1, len(candidate_fact.supporting_paper_ids)))
        for pid in candidate_fact.supporting_paper_ids:
            doc_obj = new_doc if pid == new_pid else other_docs.get(pid)
            if doc_obj is None:
                with contextlib.suppress(Exception):
                    doc_obj = await paper_store.aget(pid)
            if doc_obj is None:
                continue
            ev: dict[str, Any] = {
                "paper_id": pid,
                "title": doc_obj.metadata.title,
                "text": doc_obj.full_text[:per_doc_text_budget],
            }
            if pid == new_pid and raw_pdf_bytes and doc_obj.metadata.has_raw_pdf:
                ev["pdf_bytes"] = raw_pdf_bytes
            elif pid != new_pid and doc_obj.metadata.has_raw_pdf:
                with contextlib.suppress(Exception):
                    other_bytes = await paper_store.aget_raw_bytes(pid)
                    if other_bytes:
                        ev["pdf_bytes"] = other_bytes
            evidence_docs.append(ev)

        verified_list = await _verify_facts_against_evidence_docs(
            [candidate_fact],
            evidence_docs=evidence_docs,
            context_label=f"synthesis:{'+'.join(candidate_fact.supporting_paper_ids[:3])}",
            decision_service=decision_service,
        )
        final_fact = verified_list[0] if verified_list else candidate_fact
        if final_fact.verification_status == "rejected":
            continue
        accepted.append((final_fact, supersedes_ids))

    if not accepted:
        return result

    affected_paper_ids: set[str] = {new_pid}
    for combined_fact, supersedes_ids in accepted:
        saved_combined = await asyncio.to_thread(fact_store.upsert_fact, combined_fact)
        result.combined_facts.append(saved_combined)
        superseded_for_fact: list[str] = []
        for old_fid in supersedes_ids:
            old_fact = related_facts_map.get(old_fid) or new_facts_map.get(old_fid)
            if old_fact is None or old_fact.fact_id == saved_combined.fact_id:
                continue
            updated_old = old_fact.model_copy(
                update={
                    "fact_status": "superseded",
                    "superseded_by_fact_id": saved_combined.fact_id,
                }
            )
            await asyncio.to_thread(fact_store.upsert_fact, updated_old)
            result.superseded_fact_ids.append(old_fid)
            superseded_for_fact.append(old_fid)
            affected_paper_ids.add(updated_old.paper_id)

        supporting_papers_info = [
            {
                "paper_id": pid,
                "title": title_map.get(pid, pid)[:160],
                "citation": (
                    saved_combined.supporting_citations[idx]
                    if idx < len(saved_combined.supporting_citations)
                    else citation_map.get(pid, pid)
                )[:100],
            }
            for idx, pid in enumerate(saved_combined.supporting_paper_ids)
        ]
        result.combined_fact_summaries.append(
            {
                "fact_id": saved_combined.fact_id,
                "fact_status": saved_combined.fact_status,
                "version": saved_combined.version,
                "claim_text": saved_combined.claim_text[:280],
                "revision_note": saved_combined.revision_note[:260],
                "verification_status": saved_combined.verification_status,
                "verification_probability": saved_combined.verification_probability,
                "supporting_papers": supporting_papers_info,
                "added_other_papers": [p for p in supporting_papers_info if p["paper_id"] != new_pid],
                "contradicting_paper_ids": list(saved_combined.contradicting_paper_ids),
                "superseded_fact_ids": superseded_for_fact,
            }
        )

    result.updated_paper_ids = sorted(affected_paper_ids)
    return result
