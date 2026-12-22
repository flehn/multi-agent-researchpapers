"""Data models for parsed papers, agent-generated analysis, and ingestion results."""

from __future__ import annotations

import re
import time
from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, field_validator

EvidenceLevel = Literal["strong", "moderate", "preliminary", "mixed", "insufficient"]
CausalStrength = Literal[
    "causal_experiment",
    "quasi_experimental",
    "correlational",
    "meta_analysis",
    "benchmark_simulation",
    "qualitative_case_study",
    "theoretical_review",
    "unknown",
]
SampleAdequacy = Literal["large", "moderate", "small", "not_applicable"]
ClaimStance = Literal["supports", "partially_supports", "contradicts", "contextual"]
ModelProviderName = Literal["openrouter", "gemini", "bedrock"]

DEFAULT_MAIN_MODEL_ID = "meta/muse-ember-1.1"
NEMOTRON_SUPER_VL_MODEL_ID = "nvidia/nemotron-3.5-super-vl"
NEMOTRON_ULTRA_MODEL_ID = NEMOTRON_SUPER_VL_MODEL_ID  # backward-compatible alias
GEMINI_NEON_MODEL_ID = "gemini-4-neon"


DEFAULT_CONTEXT_WINDOW_LIMIT = 1_048_576
BEDROCK_CLAUDE_CONTEXT_WINDOW_LIMIT = 200_000


class SelectableModelOption(BaseModel):
    """User-selectable main LLM option exposed in the UI and /api/config."""

    id: str
    label: str
    provider: ModelProviderName
    badge: str = ""
    description: str = ""
    context_window_limit: int = DEFAULT_CONTEXT_WINDOW_LIMIT
    is_default: bool = False


AVAILABLE_MAIN_MODELS: tuple[SelectableModelOption, ...] = (
    SelectableModelOption(
        id=DEFAULT_MAIN_MODEL_ID,
        label="Muse Ember 1.1",
        provider="openrouter",
        badge="OpenRouter",
        description="Default fast OpenRouter model for paper Q&A and synthesis.",
        context_window_limit=1_048_576,
        is_default=True,
    ),
    SelectableModelOption(
        id=NEMOTRON_SUPER_VL_MODEL_ID,
        label="Nemotron 3.5 Super VL",
        provider="openrouter",
        badge="OpenRouter · Multimodal · 120B",
        description=(
            "NVIDIA Nemotron 3.5 Super VL (120B-A12B) multimodal reasoning model via OpenRouter."
        ),
        context_window_limit=1_048_576,
    ),
    SelectableModelOption(
        id=GEMINI_NEON_MODEL_ID,
        label="Gemini 4 Neon",
        provider="gemini",
        badge="Google Gemini · Multimodal PDF",
        description="Multimodal Gemini 4 Neon with native PDF inspection and Google Search.",
        context_window_limit=1_048_576,
    ),
)

AVAILABLE_MAIN_MODEL_MAP: dict[str, SelectableModelOption] = {
    opt.id: opt for opt in AVAILABLE_MAIN_MODELS
}

_MODEL_ID_ALIASES: dict[str, str] = {
    "meta/muse-ember-1.1": DEFAULT_MAIN_MODEL_ID,
    "https://openrouter.ai/meta/muse-ember-1.1": DEFAULT_MAIN_MODEL_ID,
    "meta/muse-ember-1.1:free": DEFAULT_MAIN_MODEL_ID,
    "https://openrouter.ai/meta/muse-ember-1.1:free": DEFAULT_MAIN_MODEL_ID,
    "nvidia/nemotron-3.5-super-vl": NEMOTRON_SUPER_VL_MODEL_ID,
    "https://openrouter.ai/nvidia/nemotron-3.5-super-vl": NEMOTRON_SUPER_VL_MODEL_ID,
    "nvidia/nemotron-3.5-super-vl:free": NEMOTRON_SUPER_VL_MODEL_ID,
    "https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free": NEMOTRON_SUPER_VL_MODEL_ID,
    "nvidia/nemotron-3-ultra-550b-a55b": NEMOTRON_SUPER_VL_MODEL_ID,
    "https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b": NEMOTRON_SUPER_VL_MODEL_ID,
    "nvidia/nemotron-3-ultra-550b-a55b:free": NEMOTRON_SUPER_VL_MODEL_ID,
    "https://openrouter.ai/nvidia/nemotron-3-ultra-550b-a55b:free": NEMOTRON_SUPER_VL_MODEL_ID,
    "gemini-4-neon": GEMINI_NEON_MODEL_ID,
}


def canonicalize_model_id(raw: str | None) -> str:
    """Map retired/URL model aliases (e.g. :free slugs) to their active slug."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return ""
    return _MODEL_ID_ALIASES.get(cleaned.lower()) or _MODEL_ID_ALIASES.get(cleaned) or cleaned


def normalize_selectable_model_id(raw: str | None) -> str | None:
    """Validate and normalize a user-selected model ID (or OpenRouter URL) against the allowlist."""
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    normalized = _MODEL_ID_ALIASES.get(cleaned.lower()) or _MODEL_ID_ALIASES.get(cleaned)
    if normalized:
        return normalized
    if cleaned in AVAILABLE_MAIN_MODEL_MAP:
        return cleaned
    allowed = ", ".join(AVAILABLE_MAIN_MODEL_MAP)
    raise ValueError(f"Unsupported model_id '{cleaned}'. Allowed models: {allowed}.")


def get_model_context_window_limit(
    model_id: str | None,
    *,
    fallback: int = DEFAULT_CONTEXT_WINDOW_LIMIT,
) -> int:
    """Return the native context window limit (in tokens) for a model ID."""
    canonical = canonicalize_model_id(model_id)
    if not canonical:
        return int(fallback)
    option = AVAILABLE_MAIN_MODEL_MAP.get(canonical)
    if option is not None:
        return int(option.context_window_limit)
    lower = canonical.lower()
    if lower.startswith("gemini") or "muse-ember" in lower or "nemotron-3.5-super" in lower or "inkling-2" in lower:
        return DEFAULT_CONTEXT_WINDOW_LIMIT
    if "claude" in lower:
        return BEDROCK_CLAUDE_CONTEXT_WINDOW_LIMIT
    return int(fallback)


def infer_provider_for_model_id(
    model_id: str | None,
    default_provider: ModelProviderName = "openrouter",
) -> ModelProviderName:
    """Resolve the backend provider for a given model ID."""
    cleaned = (model_id or "").strip()
    if not cleaned:
        return default_provider
    canonical = canonicalize_model_id(cleaned)
    option = AVAILABLE_MAIN_MODEL_MAP.get(canonical)
    if option is not None:
        return option.provider
    lower = canonical.lower()
    if lower.startswith("gemini"):
        return "gemini"
    if "/" in canonical:
        return "openrouter"
    if lower.startswith(("us.", "eu.", "apac.", "anthropic.", "amazon.", "meta.llama")):
        return "bedrock"
    return default_provider


def _normalize_evidence_level(value: object) -> str:
    raw = str(value or "moderate").strip().lower().replace(" ", "_").replace("-", "_")
    mapping = {
        "high": "strong",
        "very_strong": "strong",
        "strong": "strong",
        "medium": "moderate",
        "moderate": "moderate",
        "low": "preliminary",
        "weak": "preliminary",
        "early": "preliminary",
        "preliminary": "preliminary",
        "mixed": "mixed",
        "conflicting": "mixed",
        "inconclusive": "mixed",
        "none": "insufficient",
        "not_covered": "insufficient",
        "insufficient": "insufficient",
    }
    return mapping.get(raw, "moderate")


_STUDY_DESIGNS: frozenset[str] = frozenset(get_args(CausalStrength))

# "randomized <up to 5 words> trial/study/...", but not computational uses such as
# "randomized algorithm", nor papers *about* trials ("simulation of randomized trials").
_RANDOM_ASSIGNMENT_RE = re.compile(
    r"(?<!non )(?<!not )(?<!without )(?<!of )(?<!for )\brandomi[sz]ed "
    r"(?!algorithm|benchmark|smoothing|numerical|linear algebra|search|svd)"
    r"(?:[a-z0-9]+ ){0,5}?(?:trials?|stud(?:y|ies)|experiments?|crossover|controlled|design)\b"
    r"|(?<!not )\brandomi[sz]ed (?:in)?to\b"
    r"|(?<!not )\brandomly (?:assigned|allocated)\b"
    r"|(?<!no )(?<!without )\brandom (?:assignment|allocation)\b"
    r"|(?<!of )(?<!for )(?<!no )\brcts?\b"
)
_CONTROLLED_EXPERIMENT_RE = re.compile(
    r"(?<!non )\b(?:controlled (?:clinical )?(?:experiment|trial)|"
    r"(?:placebo|sham) controlled|causal experiment)"
)


def states_random_assignment(*texts: str) -> bool:
    """Return True only when a text explicitly says subjects were randomly assigned."""
    return any(
        _RANDOM_ASSIGNMENT_RE.search(re.sub(r"[^a-z0-9]+", " ", (text or "").lower()))
        for text in texts
    )


def _normalize_study_design(value: object) -> str:
    """Map a slug or free-text study type to a design; ``unknown`` when it is not stated.

    The bare word "experiment(al)" says nothing about the design (simulations, recordings and
    benchmarks all use it), so ``causal_experiment`` needs explicit trial or control wording.
    """
    text = re.sub(r"[^a-z0-9]+", " ", str(value or "").lower()).strip()
    slug = text.replace(" ", "_")
    if slug in _STUDY_DESIGNS:
        return slug
    text = text.replace("peer review", "")

    def has(*needles: str) -> bool:
        return any(n in text for n in needles)

    if has("meta analy", "metaanaly", "systematic review"):
        return "meta_analysis"
    if has(
        "quasi exp",
        "natural exp",
        "diff in diff",
        "difference in diff",
        "instrumental var",
        "regression discontinuity",
        "non randomized",
        "non randomised",
        "nonrandomized",
        "nonrandomised",
    ):
        return "quasi_experimental"
    if text in {"randomized", "randomised"} or states_random_assignment(text):
        return "causal_experiment"
    if has("benchmark", "simulation", "ablation", "computational", "in silico", "empirical eval"):
        return "benchmark_simulation"
    if _CONTROLLED_EXPERIMENT_RE.search(text):
        return "causal_experiment"
    if has("qualitative", "case study", "interview", "ethnog"):
        return "qualitative_case_study"
    if has("theory", "theoretical", "conceptual", "review", "survey paper", "opinion", "position paper"):
        return "theoretical_review"
    if has(
        "observational",
        "correlation",
        "cross sectional",
        "cohort",
        "case control",
        "longitudinal",
        "epidemiolog",
        "survey",
    ):
        return "correlational"
    return "unknown"


def _normalize_sample_adequacy(value: object) -> str:
    raw = str(value or "moderate").strip().lower().replace(" ", "_").replace("-", "_")
    mapping = {
        "large": "large",
        "high": "large",
        "well_powered": "large",
        "strong": "large",
        "adequate": "moderate",
        "medium": "moderate",
        "moderate": "moderate",
        "small": "small",
        "low": "small",
        "limited": "small",
        "underpowered": "small",
        "tiny": "small",
        "n/a": "not_applicable",
        "na": "not_applicable",
        "none": "not_applicable",
        "not_reported": "not_applicable",
        "not_applicable": "not_applicable",
    }
    return mapping.get(raw, "moderate")


def _normalize_claim_stance(value: object) -> str:
    raw = str(value or "supports").strip().lower().replace(" ", "_").replace("-", "_")
    mapping = {
        "supports": "supports",
        "support": "supports",
        "supporting": "supports",
        "confirms": "supports",
        "partially_supports": "partially_supports",
        "partial": "partially_supports",
        "mixed": "partially_supports",
        "nuanced": "partially_supports",
        "contradicts": "contradicts",
        "refutes": "contradicts",
        "opposes": "contradicts",
        "challenges": "contradicts",
        "contextual": "contextual",
        "context": "contextual",
        "background": "contextual",
        "neutral": "contextual",
    }
    return mapping.get(raw, "supports")


class PaperPageBlock(BaseModel):
    """Ordered content block on a parsed paper page (prose paragraph, cropped figure, or table)."""

    block_type: Literal["paragraph", "figure_image", "table_image"] = "paragraph"
    text: str = ""
    asset_id: str = ""
    caption: str = ""
    markdown_table: str = ""
    bbox: list[float] = Field(default_factory=list)


class PaperPage(BaseModel):
    """Single page (or logical section page for text/HTML) of a parsed paper."""

    page_number: int = Field(..., ge=1)
    text: str
    blocks: list[PaperPageBlock] = Field(default_factory=list)


class PaperAnalysis(BaseModel):
    """Structured intelligence produced by the Paper Ingestion Agent (VLM)."""

    title: str | None = None
    authors: list[str] = Field(default_factory=list)
    journal: str = ""
    publication_year: int | None = None
    summary: str = ""
    key_findings: list[str] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    study_type: str = ""
    sample_size: str = ""
    main_approach: str = ""
    limitations: list[str] = Field(default_factory=list)


class ExplanationStep(BaseModel):
    """Single bite-sized plain-English step explaining a concept with zero assumed prior knowledge."""

    title: str
    explanation: str


class GlossaryTerm(BaseModel):
    """Plain-English explanation of any technical or scientific term mentioned in the answer."""

    term: str
    plain_meaning: str


class PaperEvidenceEvaluation(BaseModel):
    """Structured scientific quality appraisal of a single paper for a specific claim/question."""

    paper_id: str = ""
    paper_title: str
    authors_or_year: str = ""
    relevance_stance: ClaimStance = "supports"
    evidence_rating: int = Field(default=3, ge=1, le=5)
    evidence_rating_label: str = ""
    study_design: CausalStrength = "unknown"
    study_design_label: str = ""
    proves_causation: bool = False
    sample_size: str = ""
    sample_adequacy: SampleAdequacy = "moderate"
    sample_adequacy_note: str = ""
    main_approach: str = ""
    main_findings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    rating_rationale: str = ""
    citation_pages: list[str] = Field(default_factory=list)
    citation_quote: str = ""

    @field_validator("relevance_stance", mode="before")
    @classmethod
    def _v_stance(cls, v: object) -> str:
        return _normalize_claim_stance(v)

    @field_validator("study_design", mode="before")
    @classmethod
    def _v_design(cls, v: object) -> str:
        return _normalize_study_design(v)

    @field_validator("sample_adequacy", mode="before")
    @classmethod
    def _v_sample(cls, v: object) -> str:
        return _normalize_sample_adequacy(v)

    @field_validator("evidence_rating", mode="before")
    @classmethod
    def _v_rating(cls, v: object) -> int:
        try:
            num = int(round(float(v)))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 3
        return max(1, min(5, num))


class PaperVisualAsset(BaseModel):
    """Image, chart, graph, table, or figure page extracted from a paper for multimodal embedding & display."""

    asset_id: str
    paper_id: str = ""
    page_number: int = Field(default=1, ge=1)
    kind: Literal["embedded_image", "figure_page", "table_image", "uploaded_image"] = "embedded_image"
    mime_type: Literal["image/png", "image/jpeg"] = "image/png"
    width: int = 0
    height: int = 0
    caption: str = ""
    storage_key: str = ""
    bbox: list[float] = Field(default_factory=list)
    markdown_table: str = ""


class VisualEvidence(BaseModel):
    """Relevant figure, graph, chart, or generated plot returned inside an answer."""

    paper_id: str = ""
    asset_id: str = ""
    paper_title: str = ""
    page_number: int = Field(default=1, ge=1)
    caption: str = ""
    kind: str = "embedded_image"
    mime_type: str = "image/png"
    image_url: str = ""
    image_data_url: str = ""
    relevance_note: str = ""


class StructuredAnswer(BaseModel):
    """UI-first plain-English summary paired with evidence strength, caveats, glossary, and cited papers."""

    short_answer: str
    confidence_level: EvidenceLevel = "moderate"
    confidence_summary: str = ""
    caveats: list[str] = Field(default_factory=list)
    simple_explanation: list[ExplanationStep] = Field(default_factory=list)
    everyday_analogy: str = ""
    key_takeaways: list[str] = Field(default_factory=list)
    glossary: list[GlossaryTerm] = Field(default_factory=list)
    paper_evaluations: list[PaperEvidenceEvaluation] = Field(default_factory=list)
    visuals: list[VisualEvidence] = Field(default_factory=list)
    follow_up_questions: list[str] = Field(default_factory=list)

    @field_validator("confidence_level", mode="before")
    @classmethod
    def _v_confidence(cls, v: object) -> str:
        return _normalize_evidence_level(v)


class PaperMetadata(BaseModel):
    """Lightweight paper catalog record stored in DynamoDB."""

    paper_id: str
    title: str
    source_type: Literal["upload", "link"]
    source_ref: str
    content_type: str
    page_count: int = Field(..., ge=0)
    char_count: int = Field(..., ge=0)
    has_raw_pdf: bool = False
    has_raw_image: bool = False
    visual_asset_count: int = 0
    visual_extraction_version: int = 0
    raw_size_bytes: int = 0
    raw_storage_key: str | None = None
    document_storage_key: str | None = None
    content_sha256: str = ""
    doi: str = ""
    arxiv_id: str = ""
    tenant_id: str = "default"
    added_by_user_ids: list[str] = Field(default_factory=list)
    added_by_me: bool = False
    status: Literal["parsed", "processed", "failed"] = "parsed"
    analysis: PaperAnalysis | None = None
    created_at_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


def sanitize_paper_for_user(paper: PaperMetadata, user_id: str | None) -> PaperMetadata:
    """Return a copy of PaperMetadata with ``added_by_me`` computed and all uploader IDs stripped.

    Every paper is shared across all users, while ensuring no user can see who added a paper.
    """
    uid = (user_id or "").strip()
    is_mine = bool(uid and uid in paper.added_by_user_ids)
    return paper.model_copy(
        update={
            "added_by_me": is_mine,
            "added_by_user_ids": [],
        }
    )


class PaperDocument(BaseModel):
    """Complete paper representation (metadata, full pages, and extracted visual figures/graphs)."""

    metadata: PaperMetadata
    pages: list[PaperPage] = Field(default_factory=list)
    visual_assets: list[PaperVisualAsset] = Field(default_factory=list)

    @property
    def full_text(self) -> str:
        return "\n\n".join(f"[Page {p.page_number}]\n{p.text}" for p in self.pages if p.text.strip())


class IngestionResult(BaseModel):
    """Structured outcome returned by the unified Paper Ingestion Agent."""

    status: Literal["ingested", "queued", "rejected", "paywalled", "failed"]
    paper: PaperMetadata | None = None
    papers: list[PaperMetadata] = Field(default_factory=list)
    batch_job: dict[str, Any] | None = None
    resolved_url: str | None = None
    method: str = ""
    message: str = ""
    warnings: list[str] = Field(default_factory=list)


ImageStyle = Literal["auto", "explanatory", "knowledge_card"]


class ImageGenerationAttempt(BaseModel):
    """Metadata for a single OpenRouter FLUX generation attempt during iterative refinement."""

    image_id: str
    attempt: int = Field(..., ge=1)
    prompt: str
    aspect_ratio: str = "16:9"
    resolution: str = "1K"
    mime_type: str = "image/png"
    bytes_size: int = 0
    cost_usd: float | None = None
    reference_image_id: str | None = None


class ImageGenerationRequest(BaseModel):
    """Service-agnostic request to generate an explanatory visual or knowledge-card background."""

    prompt: str = Field(..., min_length=3, max_length=4000)
    style: ImageStyle = "auto"
    aspect_ratio: str = Field(default="16:9", max_length=16)
    resolution: str = Field(default="1K", max_length=16)
    output_format: Literal["webp", "png", "jpeg"] = "webp"
    context: str = Field(default="", max_length=4000)
    max_iterations: int | None = Field(default=None, ge=1, le=6)
    include_b64: bool = False
    session_id: str | None = None
    user_id: str | None = None


class ImageGenerationResponse(BaseModel):
    """Structured output from the Image Generation Specialist Agent."""

    status: Literal["generated", "failed"]
    image_id: str = ""
    mime_type: str = "image/webp"
    storage_key: str = ""
    image_url: str = ""
    image_b64: str = ""
    image_data_url: str = ""
    caption: str = ""
    prompt_used: str = ""
    style: ImageStyle = "auto"
    aspect_ratio: str = "16:9"
    resolution: str = "1K"
    attempts: int = 0
    quality_score: int | None = Field(default=None, ge=1, le=5)
    critique: str = ""
    message: str = ""
    flux_model: str = "black-forest-labs/flux-3-image"
    critic_model: str = ""
    total_cost_usd: float = 0.0
    history: list[ImageGenerationAttempt] = Field(default_factory=list)
    error: str | None = None

