"""Extract and verify 2-5 Qualia-style atomic PaperFact cards per research paper.

Pipeline:
1. Extract 2-5 concise, quantitative, methodologically framed facts from a parsed
   ``PaperDocument`` using the configured LLM (OpenRouter or Gemini) with structured JSON output,
   falling back cleanly to deterministic extraction from ``PaperAnalysis`` / paper text when
   no model key is configured (e.g., offline dev/tests).
2. Validate every candidate fact directly against the raw PDF/text via ``gemini-decision-1``
   (``verify_claims_list`` / ``verify_answer_claims``), marking supported claims as ``verified``,
   unsupported claims as ``rejected``, and recording exact calibrated probabilities.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import httpx
from paper_core.feed import (
    STUDY_DESIGN_LABELS,
    FactGlossaryTerm,
    PaperFact,
    extract_topics_from_paper,
    format_short_citation,
    infer_visual_theme,
    normalize_topic_slug,
    prettify_topic_label,
)
from paper_core.models import PaperDocument, _normalize_study_design

from app.agents.decisions import ClaimVerificationSummary, DecisionService
from app.agents.models import ModelProviderFactory
from app.config import Settings

logger = logging.getLogger("app.fact_extractor")

MIN_FACTS_PER_PAPER = 2
MAX_FACTS_PER_PAPER = 5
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
_CAUSAL_STUDY_DESIGNS = frozenset({"meta_analysis", "causal_experiment", "quasi_experimental"})

FACT_EXTRACTION_SYSTEM_PROMPT = (
    "You are a scientific editor turning research papers into concise, accurate, "
    "Qualia-style editorial knowledge cards.\n\n"
    "Rules:\n"
    "- Extract 2 to 5 distinct, atomic, high-value MAIN findings from the paper's core Results, "
    "Tables, and Discussion — do NOT produce duplicate paraphrases of the abstract or pull minor "
    "appendix edge cases when primary results are available.\n"
    "- Every fact MUST start with honest methodological framing (e.g., 'In a meta-analysis of "
    "randomized crossover trials,', 'In a randomized controlled trial of 120 adults,', "
    "'In a benchmark evaluation across 6 datasets,', 'In an observational cohort study,').\n"
    "- Every fact MUST be 1 crisp sentence (18-38 words) with exact quantitative findings "
    "using ONLY units and numbers reported in the paper (do not invent unit conversions not in the text).\n"
    "- Provide `highlight_phrase`: an EXACT contiguous substring of `claim_text` (6-18 words) "
    "capturing the bold core takeaway.\n"
    "- Provide `plain_description`: 2-3 clear plain-English sentences explicitly explaining WHAT "
    "the measured outcome means in practical everyday terms (for example, if a biomarker or metric "
    "increases or decreases, explain what that actually means for health, performance, or real-world "
    "use and why it matters to a non-specialist reader).\n"
    "- Provide `glossary`: a list of 2-5 objects `[{\"term\": \"...\", \"plain_meaning\": \"...\"}]` "
    "that ALWAYS includes: (1) the study methodology mentioned in the framing (e.g., 'Randomized "
    "crossover trial', 'Bayesian meta-analysis', 'Benchmark evaluation') explaining how it works and "
    "why its evidence is strong or limited, AND (2) every specialized outcome metric, biomarker, "
    "statistical term, or technical concept in `claim_text` (e.g., 'Post-meal glucose peak', "
    "'Standardized mean difference (SMD)', 'Exact Match') explaining what it measures and what "
    "changing it means in 1-2 crisp sentences each.\n"
    "- Provide `evidence_quote`: a VERBATIM quote copied directly from `paper_excerpt` supporting the claim.\n"
    "- Set `proves_causation` to `true` ONLY for randomized experiments, causal meta-analyses of RCTs, "
    "or quasi-experimental causal designs — NEVER `true` for benchmark evaluations, observational studies, "
    "or theoretical reviews.\n"
    "- Provide an honest 1-sentence `key_caveat` (sample size, population, duration, or scope limit).\n"
    "- Return STRICT JSON ONLY (an object with key `facts` containing a list of 2-5 objects), "
    "no markdown prose outside JSON."
)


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
    """Score a main-body page for how likely it contains primary Results, Tables, or Conclusions."""
    lower = (text or "").lower()
    if not lower.strip():
        return 0.0
    score = 0.0
    for kw, weight in _RESULTS_PAGE_SIGNALS:
        if kw in lower:
            score += weight
    # Bonus for dense quantitative results
    quant_hits = len(_QUANT_RE.findall(text))
    score += min(4.0, quant_hits * 0.25)
    return score


def _build_paper_excerpt(doc: PaperDocument, max_chars: int = 24_000) -> str:
    """Select high-signal main-body pages (Abstract/Intro + top Results/Tables/Discussion/Conclusion).

    Explicitly stops before References and Appendix pages so primary paper results are never
    crowded out by bibliography or appendix tables.
    """
    if not doc.pages:
        return ""

    ref_start = _find_references_start_index(doc)
    body_pages = doc.pages[:ref_start] if ref_start >= 2 else doc.pages

    selected_indices: list[int] = []
    used = 0
    head_budget = int(max_chars * 0.38)

    # 1. Include opening pages (Abstract + Introduction, up to pages 1-2)
    for idx in range(min(2, len(body_pages))):
        chunk = f"[Page {body_pages[idx].page_number}]\n{body_pages[idx].text.strip()}"
        if used + len(chunk) <= head_budget or idx == 0:
            selected_indices.append(idx)
            used += min(len(chunk), head_budget if idx == 0 else len(chunk))

    # 2. Score remaining main-body pages for Results / Tables / Discussion / Conclusion
    remaining_budget = max_chars - used
    if len(body_pages) > len(selected_indices) and remaining_budget > 800:
        scored_candidates: list[tuple[float, int]] = []
        for idx in range(len(selected_indices), len(body_pages)):
            page_score = _score_results_page(body_pages[idx].text)
            # Slight boost for the final 1-2 pages of the main body (Conclusion / Limitations)
            if idx >= len(body_pages) - 2:
                page_score += 1.5
            scored_candidates.append((page_score, idx))
        scored_candidates.sort(key=lambda item: (-item[0], item[1]))

        picked_body: list[int] = []
        for _, idx in scored_candidates:
            page_len = len(body_pages[idx].text.strip()) + 16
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
        page = body_pages[idx]
        chunk = f"[Page {page.page_number}]\n{page.text.strip()}"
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
        # Center around first quantitative token if present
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


def _build_fallback_facts(doc: PaperDocument) -> list[PaperFact]:
    """Deterministic fallback when no LLM API key is available or LLM extraction fails."""
    analysis = doc.metadata.analysis
    study_design = _normalize_study_design(analysis.study_type if analysis else "correlational")
    design_label = STUDY_DESIGN_LABELS.get(study_design, "Research Study")
    framing_map = {
        "meta_analysis": "In a meta-analysis of clinical studies,",
        "causal_experiment": "In a controlled experimental study,",
        "quasi_experimental": "In a quasi-experimental study,",
        "benchmark_simulation": "In an empirical benchmark evaluation,",
        "qualitative_case_study": "In a qualitative case study,",
        "theoretical_review": "In a literature review,",
        "correlational": "In an observational study,",
    }
    default_framing = framing_map.get(study_design, "In this research paper,")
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
        if not clean.lower().startswith(("in a ", "in an ", "in this ", "across ")):
            lowered_first = clean[0].lower() + clean[1:] if len(clean) > 1 else clean
            claim_text = f"{default_framing} {lowered_first}"
            framing = default_framing
        else:
            claim_text = clean
            framing = clean.split(",", 1)[0] + "," if "," in clean[:80] else ""
        highlight = _pick_highlight_phrase(claim_text, framing)
        fact = PaperFact(
            paper_id=doc.metadata.paper_id,
            paper_title=doc.metadata.title,
            framing=framing,
            claim_text=claim_text,
            highlight_phrase=highlight,
            citation_short=citation_short,
            study_design=study_design,
            study_design_label=design_label,
            evidence_rating=base_rating,
            proves_causation=proves_causation,
            sample_size=sample_size,
            key_caveat=caveat[:260],
            evidence_quote=sentence[:360],
            citation_pages=[1],
            topics=base_topics,
            visual_asset_id=visual_asset_id if idx == 0 else None,
            visual_theme=infer_visual_theme(base_topics, f"{doc.metadata.title} {claim_text}"),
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
        "Extract 2 to 5 verified, atomic, Qualia-style MAIN knowledge facts from the research paper "
        "below. Output strict JSON with shape:\n"
        '{"facts": [{"framing": "...", "claim_text": "...", "highlight_phrase": "...", '
        '"plain_description": "2-3 sentences of accessible plain-English context and why this matters.", '
        '"glossary": [{"term": "technical term", "plain_meaning": "1-sentence plain-English explanation"}], '
        '"citation_short": "AUTHOR ET AL., JOURNAL, YEAR", "study_design": "meta_analysis|causal_experiment|quasi_experimental|correlational|benchmark_simulation|qualitative_case_study|theoretical_review", '
        '"evidence_rating": 1-5, "proves_causation": true|false, "sample_size": "...", '
        '"key_caveat": "...", "evidence_quote": "verbatim quote from paper_excerpt", "citation_pages": [1], "topics": ["..."]}]}\n\n'
        f"PAPER DATA:\n{json.dumps(user_payload, ensure_ascii=False)}"
    )

    openrouter_key = model_factory.resolve_openrouter_api_key()
    if openrouter_key:
        model_id = settings.openrouter_model_id or "meta/muse-ember-1.1:free"
        endpoint = f"{settings.openrouter_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {openrouter_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/flehn/multi-agent-researchpapers",
            "X-Title": "Paper Fact Extractor",
        }
        body = {
            "model": model_id,
            "temperature": 0.15,
            "messages": [
                {"role": "system", "content": FACT_EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        }
        try:
            if http_client is not None:
                resp = await http_client.post(endpoint, headers=headers, json=body, timeout=45.0)
            else:
                async with httpx.AsyncClient(timeout=45.0) as client:
                    resp = await client.post(endpoint, headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
            content = (
                (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            )
            parsed = _extract_json_payload(str(content))
            if isinstance(parsed, dict) and isinstance(parsed.get("facts"), list):
                return [item for item in parsed["facts"] if isinstance(item, dict)]
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except Exception as exc:
            logger.warning("OpenRouter fact extraction failed for %s: %s", doc.metadata.paper_id, exc)

    # Secondary fallback: Gemini API if key configured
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
                contents=f"{FACT_EXTRACTION_SYSTEM_PROMPT}\n\n{user_prompt}",
            )
            parsed = _extract_json_payload(getattr(resp, "text", "") or "")
            if isinstance(parsed, dict) and isinstance(parsed.get("facts"), list):
                return [item for item in parsed["facts"] if isinstance(item, dict)]
            if isinstance(parsed, list):
                return [item for item in parsed if isinstance(item, dict)]
        except Exception as exc:
            logger.warning("Gemini fact extraction failed for %s: %s", doc.metadata.paper_id, exc)

    return None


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
        # Never claim causation for benchmark simulations, observational studies, or theoretical reviews.
        proves_causation = raw_causal and (design in _CAUSAL_STUDY_DESIGNS)
        citation_short = _build_citation_for_doc(doc, str(item.get("citation_short") or ""))

        plain_description = " ".join(str(item.get("plain_description") or "").split()).strip()[:520]
        raw_glossary = item.get("glossary")
        glossary: list[FactGlossaryTerm] = []
        seen_terms: set[str] = set()
        if isinstance(raw_glossary, list):
            for entry in raw_glossary[:6]:
                if not isinstance(entry, dict):
                    continue
                term = " ".join(str(entry.get("term") or "").split()).strip()[:80]
                meaning = " ".join(
                    str(entry.get("plain_meaning") or entry.get("definition") or "").split()
                ).strip()[:260]
                key_t = term.lower()
                if term and meaning and key_t not in seen_terms:
                    seen_terms.add(key_t)
                    glossary.append(FactGlossaryTerm(term=term, plain_meaning=meaning))

        fact = PaperFact(
            paper_id=doc.metadata.paper_id,
            paper_title=doc.metadata.title,
            framing=framing,
            claim_text=claim_text,
            highlight_phrase=highlight,
            plain_description=plain_description,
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
            ).strip()[:280],
            evidence_quote=str(item.get("evidence_quote") or "").strip()[:380],
            citation_pages=pages,
            topics=topics[:6],
            visual_asset_id=visual_asset_id if idx == 0 else None,
            visual_theme=infer_visual_theme(topics, f"{doc.metadata.title} {claim_text}"),
            verification_status="unverified",
        ).ensure_defaults()
        facts.append(fact)

    return facts


async def _verify_facts_with_decision_model(
    facts: list[PaperFact],
    *,
    doc: PaperDocument,
    raw_pdf_bytes: bytes | None,
    decision_service: DecisionService | None,
) -> list[PaperFact]:
    """Score every candidate PaperFact against the source paper using gemini-decision-1."""
    if not facts or decision_service is None:
        return facts

    evidence_doc: dict[str, Any] = {
        "paper_id": doc.metadata.paper_id,
        "title": doc.metadata.title,
        "text": doc.full_text[:40000],
    }
    if raw_pdf_bytes and doc.metadata.has_raw_pdf:
        evidence_doc["pdf_bytes"] = raw_pdf_bytes
    elif raw_pdf_bytes and doc.metadata.has_raw_image:
        evidence_doc["image_bytes"] = raw_pdf_bytes
        evidence_doc["image_mime_type"] = doc.metadata.content_type

    claims = [fact.claim_text for fact in facts]
    summary: ClaimVerificationSummary | None = None
    try:
        verify_list_fn = getattr(decision_service, "verify_claims_list", None)
        if callable(verify_list_fn):
            summary = await verify_list_fn(claims=claims, evidence_docs=[evidence_doc])
        else:
            summary = await decision_service.verify_answer_claims(
                answer="\n".join(claims),
                evidence_docs=[evidence_doc],
            )
    except Exception as exc:
        logger.warning(
            "gemini-decision-1 fact verification failed for %s: %s",
            doc.metadata.paper_id,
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
    """Extract 2-5 atomic PaperFacts for a paper and verify them with gemini-decision-1."""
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
