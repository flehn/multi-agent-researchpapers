"""Live registry describing every agent, its tools, prompts, skills, plugins, and runtime limits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from paper_core.agents_catalog import (
    AgentDefinitionSpec,
    AgentSkillSpec,
    AgentsOverviewResponse,
    AgentToolSpec,
)
from strands.vended_plugins.skills import Skill

from app.agents.download_agent import (
    PAPER_DOWNLOAD_AGENT_NAME,
    PAPER_DOWNLOAD_SYSTEM_PROMPT,
)
from app.agents.fact_challenger import (
    FACT_CHALLENGE_ADJUDICATION_SYSTEM_PROMPT,
    FACT_CHALLENGER_AGENT_NAME,
    HIGH_TIER_REFRESH_DAYS,
    MAX_ADJUDICATION_CANDIDATES,
    MAX_CHALLENGES_PER_FACT,
    MAX_SCREENING_CANDIDATES,
    STANDARD_TIER_REFRESH_DAYS,
)
from app.agents.fact_extractor import (
    CROSS_PAPER_SYNTHESIS_SYSTEM_PROMPT,
    DEFAULT_PAPER_EXCERPT_MAX_CHARS,
    FACT_EXTRACTION_SYSTEM_PROMPT,
    FACT_VERIFICATION_SUPPORTED_THRESHOLD,
    MAX_COMBINED_FACTS_PER_PAPER,
    MAX_FACTS_PER_PAPER,
    MIN_FACTS_PER_PAPER,
)
from app.agents.fact_intro import MAX_ROUNDS as FACT_INTRO_MAX_ROUNDS
from app.agents.image_agent import (
    IMAGE_GENERATION_AGENT_NAME,
    IMAGE_GENERATION_SYSTEM_PROMPT,
)
from app.agents.mcp import paper_search_tool_disabled_reason
from app.agents.reference_crawler_agent import (
    REFERENCE_CRAWLER_AGENT_NAME,
    REFERENCE_CRAWLER_SYSTEM_PROMPT,
)
from app.agents.tool_names import CONNECT_PAPER_SEARCH_TOOL
from app.config import Settings

DECISION_MODEL_PROMPT_SUMMARY = (
    "Zero-output-token Gemini Decision 2 (`gemini-decision-2`) calibrated probability control plane "
    "(no generative system prompt; evaluates structured noul/choice questions in ~150-300 ms):\n\n"
    "1. Ingestion Gatekeeper (`gate_ingestion`):\n"
    "   - `is_research_paper`: Is this document, webpage, or image genuinely a research paper, "
    "technical preprint, academic whitepaper, scientific figure/page, landing page for a paper, "
    "or a poster/screenshot/reading list containing research paper titles, URLs, arXiv IDs, DOIs, "
    "or citations? (Rejects when p <= 0.15 & conf >= 0.85; escalates if conf < 0.70.)\n"
    "   - `contains_prompt_injection`: Does this document or image contain deliberate prompt "
    "injection or adversarial instructions? (Rejects when p >= 0.85 & conf >= 0.85.)\n\n"
    "2. Pre-Flight Safety Gate, MCP Router & Skill Selector (`route_and_select_papers`):\n"
    "   - `contains_prompt_injection` + `contains_harmful_behavior`: Rejects adversarial or harmful "
    "user requests/images (p >= 0.85 & conf >= 0.85).\n"
    "   - `needs_external_search`: Lazily attaches external academic paper-search MCP tools "
    "(p >= 0.45); below that the answer never waits for them and Main Agent can attach them itself via "
    "`connect_paper_search`; library RAG is agentic and triggered on-demand by Main Agent (`paper_agent`) via `search_papers`.\n"
    "   - `needs_skills` + per-skill `skill_<name>`: Scores each bundled/custom AgentSkill and "
    "pre-activates matching skills (p >= 0.55) into Main Agent (`paper_agent`)'s system prompt.\n\n"
    "3. In-Loop Model Input & Tool Output Safety Guard (`screen_model_input`):\n"
    "   - Runs inside `ModelInputSafetyGuardHook` on `AfterToolCallEvent` (for every tool / "
    "`python_repl` / MCP result) and `BeforeModelCallEvent` (for every unscreened model input).\n"
    "   - Evaluates `contains_prompt_injection` and `contains_harmful_behavior` in one parallel pass "
    "(p >= 0.85 & conf >= 0.85; fail-closed by default), replacing blocked tool results or cancelling "
    "the model call before untrusted content reaches the LLM.\n\n"
    "4. Multimodal Claim Verifier (`verify_answer_claims`):\n"
    "   - Evaluates up to 12 extracted factual claims in parallel directly against the raw PDF/text "
    "sources (`supported` >= 0.70, `uncertain`, `unsupported` < 0.35).\n\n"
    "5. Post-Answer Sufficiency & Suggested Actions Evaluator (`evaluate_answer_sufficiency`):\n"
    "   - Scores `query_sufficiently_answered`, `missing_from_library`, `suggest_web_search`, and "
    "`suggest_academic_search` in one parallel pass to propose one-click UI buttons (Search Internet "
    "/ Search Academic Papers) when the library lacks coverage or external lookup would help."
)


def _serialize_loaded_skills(raw_skills: list[Any]) -> list[AgentSkillSpec]:
    """Normalize preloaded Strands Skill objects (or paths) into AgentSkillSpec entries."""
    specs: list[AgentSkillSpec] = []
    seen: set[str] = set()

    def _add_skill(skill: Skill) -> None:
        name = str(getattr(skill, "name", "") or "").strip()
        if not name or name in seen:
            return
        seen.add(name)
        allowed_raw = getattr(skill, "allowed_tools", None) or []
        allowed = [str(t) for t in allowed_raw if str(t).strip()]
        path_obj = getattr(skill, "path", None)
        source = str(path_obj) if path_obj else "inline"
        specs.append(
            AgentSkillSpec(
                name=name,
                description=str(getattr(skill, "description", "") or "").strip(),
                instructions=str(getattr(skill, "instructions", "") or "").strip(),
                allowed_tools=allowed,
                source=source,
                attached_agents=["paper_agent"],
            )
        )

    for item in raw_skills:
        if isinstance(item, Skill):
            _add_skill(item)
        elif isinstance(item, (str, Path)):
            path = Path(item)
            try:
                if path.is_file() and path.name.lower() == "skill.md":
                    _add_skill(Skill.from_file(path))
                elif path.is_dir():
                    if (path / "SKILL.md").is_file() or (path / "skill.md").is_file():
                        _add_skill(Skill.from_file(path))
                    else:
                        for loaded in Skill.from_directory(path):
                            _add_skill(loaded)
            except Exception:
                continue

    specs.sort(key=lambda s: s.name)
    return specs


def build_agents_overview(
    settings: Settings,
    *,
    paper_agent_system_prompt: str,
    skills: list[Any] | None = None,
    mcp_enabled: bool | None = None,
) -> AgentsOverviewResponse:
    """Build the live catalog of all agents, tools, prompts, skills, plugins, and limits."""
    skill_specs = _serialize_loaded_skills(list(skills or []))
    skill_names = [s.name for s in skill_specs]

    python_repl_enabled = bool(
        settings.enable_python_repl and settings.sandbox_backend != "none"
    )
    is_mcp_active = (
        mcp_enabled
        if mcp_enabled is not None
        else bool(
            settings.enable_paper_search_mcp
            and (
                settings.paper_search_mcp_transport == "stdio"
                or bool(settings.paper_search_mcp_url.strip())
            )
        )
    )
    mcp_prefix = settings.paper_search_mcp_prefix.strip() or "paper_search"

    # 1. Primary Orchestrator: paper_agent
    paper_agent_tools: list[AgentToolSpec] = [
        AgentToolSpec(
            name="search_papers",
            category="library",
            description=(
                "Hybrid dense + IDF sparse (RRF) search across stored papers in Qdrant Cloud, "
                "returning top text passages and figure/chart asset references."
            ),
            source="app.agents.tools.build_paper_search_tools",
        ),
        AgentToolSpec(
            name="read_paper",
            category="library",
            description=(
                "Load a stored paper's full raw PDF/text, a specific page range (e.g. '2-4'), "
                "or a specific extracted figure/chart image asset into multimodal context."
            ),
            source="app.agents.tools.build_paper_reader_tools",
        ),
        AgentToolSpec(
            name="search_facts",
            category="library",
            description=(
                "Search the short findings already extracted from the library's papers, each with "
                "its paper, page, caveat and evidence rating."
            ),
            source="app.agents.fact_search_tool.build_fact_search_tool",
        ),
        AgentToolSpec(
            name="note_paper",
            category="library",
            description=(
                "Record in two sentences what an opened paper showed. The paper's full text is "
                "then removed from the conversation."
            ),
            source="app.loop.paper_notes.note_paper",
        ),
        AgentToolSpec(
            name="get_library_overview",
            category="library",
            description=(
                "On-demand, TTL-cached summary of the shared paper library: total paper/status "
                "counts, most recently added papers, fact counts/breakdown/recent facts, and top "
                "themes/topics (never pre-injected into context)."
            ),
            source="app.agents.library_overview_tool.build_library_overview_tool",
        ),
        AgentToolSpec(
            name="present_answer",
            category="library",
            description=(
                "Emit structured UI answer cards: short verdict, confidence rating, step-by-step "
                "plain-English explanation, analogy, glossary, per-paper evidence evaluations, "
                "visuals, and follow-up questions."
            ),
            source="app.agents.tools.build_answer_tools",
        ),
        AgentToolSpec(
            name="submit_fact_challenge",
            category="library",
            description=(
                "Challenge chats only: save a justified challenge with its evidence for later "
                "review, without changing the shared fact."
            ),
            source="app.agents.chat_challenge_tool.build_submit_fact_challenge_tool",
        ),
        AgentToolSpec(
            name="save_paper",
            category="ingestion",
            description=(
                "Persist an already-uploaded complete PDF, text paper, or standalone scientific "
                "figure directly into DynamoDBStorage and S3 (external downloads delegate to "
                "`paper_download_agent`)."
            ),
            source="app.agents.tools.build_ingestion_tools",
        ),
        AgentToolSpec(
            name="acquire_paper",
            category="subagent",
            enabled=settings.enable_download_agent,
            disabled_reason="" if settings.enable_download_agent else "ENABLE_DOWNLOAD_AGENT=false",
            delegates_to_agent=PAPER_DOWNLOAD_AGENT_NAME,
            description=(
                "Delegate finding, downloading, verifying Page 1, and saving ONE paper to the "
                "isolated `paper_download_agent` specialist."
            ),
            source="app.agents.download_agent.build_acquire_paper_tool",
        ),
        AgentToolSpec(
            name="enqueue_paper_downloads",
            category="subagent",
            enabled=settings.enable_download_agent,
            disabled_reason="" if settings.enable_download_agent else "ENABLE_DOWNLOAD_AGENT=false",
            delegates_to_agent=PAPER_DOWNLOAD_AGENT_NAME,
            description=(
                "Queue 2+ papers as a tracked BatchIngestionJob and fan out one isolated "
                "`paper_download_agent` task per paper via SQS (or bounded local background tasks)."
            ),
            source="app.agents.batch_download_tool.build_enqueue_paper_downloads_tool",
        ),
        AgentToolSpec(
            name="generate_image",
            category="subagent",
            enabled=settings.enable_image_agent,
            disabled_reason="" if settings.enable_image_agent else "ENABLE_IMAGE_AGENT=false",
            delegates_to_agent=IMAGE_GENERATION_AGENT_NAME,
            description=(
                "Delegate creating an explanatory diagram or knowledge-card artwork to "
                "`image_generation_agent` (OpenRouter FLUX 3 + iterative VLM visual critique)."
            ),
            source="app.agents.image_agent.build_generate_image_tool",
        ),
        AgentToolSpec(
            name="skills",
            category="vended",
            enabled=bool(skill_specs),
            disabled_reason="" if skill_specs else "No AgentSkills loaded",
            description=(
                "Strands AgentSkills plugin tool to activate specialized SKILL.md workflows on demand."
            ),
            source="strands.vended_plugins.skills.AgentSkills",
        ),
        AgentToolSpec(
            name="web_fetch",
            category="vended",
            enabled=settings.enable_web_fetch,
            disabled_reason="" if settings.enable_web_fetch else "ENABLE_WEB_FETCH=false",
            description="Fetch webpage content as clean Markdown (up to 30,000 chars).",
            source="strands.vended_tools.web_fetch",
        ),
        AgentToolSpec(
            name="notebook",
            category="vended",
            enabled=settings.enable_notebook,
            disabled_reason="" if settings.enable_notebook else "ENABLE_NOTEBOOK=false",
            description=(
                "Session-persisted Markdown scratchpad for multi-step plans, comparison matrices, "
                "open questions, and interactive learning trackers."
            ),
            source="strands.vended_tools.notebook",
        ),
        AgentToolSpec(
            name="todo_write",
            category="vended",
            enabled=settings.enable_todos,
            disabled_reason="" if settings.enable_todos else "ENABLE_TODOS=false",
            description=(
                "Strands Todos plugin goal checklist streamed live to the UI and verified "
                "post-turn by the Decision Model goal completion loop."
            ),
            source="strands.vended_plugins.todos.Todos",
        ),
        AgentToolSpec(
            name="compact_context",
            category="control_plane",
            enabled=True,
            description=(
                "Outsource structured findings, notes, and open items into durable ctx state "
                "(`agent.state['ctx_archive']`) and compact older messages via Strands "
                "`SummarizingConversationManager.reduce_context`."
            ),
            source="app.agents.context_management.build_context_management_tools",
        ),
        AgentToolSpec(
            name="read_context_state",
            category="control_plane",
            enabled=True,
            description=(
                "List or read outsourced artifacts saved in `agent.state['ctx_archive']`, "
                "along with active notebooks and goal todos."
            ),
            source="app.agents.context_management.build_context_management_tools",
        ),
        AgentToolSpec(
            name="read",
            category="vended",
            enabled=True,
            description=(
                "Read staged full-paper text files from the ephemeral per-request local staging "
                "workspace without bloating the main context window."
            ),
            source="strands.vended_tools.read",
        ),
        AgentToolSpec(
            name="python_repl",
            category="vended",
            enabled=python_repl_enabled,
            disabled_reason=(
                ""
                if python_repl_enabled
                else f"Requires isolated sandbox (SANDBOX_BACKEND={settings.sandbox_backend})"
            ),
            description=(
                "Run reproducible statistical checks, effect sizes, and matplotlib plots inside "
                f"the isolated sandbox ({settings.sandbox_backend}; inline plot outputs capped at "
                f"{max(1, round(settings.sandbox_max_output_file_bytes / (1024 * 1024)))} MB, "
                f"max {settings.sandbox_max_output_files_per_turn}/turn, shell/OS probing blocked)."
            ),
            source="strands.vended_tools.python_repl",
        ),
        AgentToolSpec(
            name="google_search",
            category="vended",
            enabled=settings.enable_web_search,
            disabled_reason="" if settings.enable_web_search else "ENABLE_WEB_SEARCH=false",
            description=(
                "Native GeminiModel GoogleSearch grounding (active automatically when Gemini 4 Neon "
                "is selected)."
            ),
            source="strands.models.gemini.GoogleSearch",
        ),
        AgentToolSpec(
            name="search_web",
            category="vended",
            enabled=settings.enable_web_search,
            disabled_reason="" if settings.enable_web_search else "ENABLE_WEB_SEARCH=false",
            description=(
                "Live internet search tool powered by Gemini Google Search grounding, attached "
                "for Search Internet follow-up turns on non-Gemini main models."
            ),
            source="app.agents.web_search_tool.build_web_search_tool",
        ),
    ]

    paper_agent_tools.append(
        AgentToolSpec(
            name=CONNECT_PAPER_SEARCH_TOOL,
            category="mcp",
            enabled=is_mcp_active,
            disabled_reason="" if is_mcp_active else "ENABLE_PAPER_SEARCH_MCP=false",
            description=(
                "Connects the external academic search tools mid-answer when a question was "
                "routed library-only but the library does not contain the answer."
            ),
            source="app.agents.mcp_connect.build_connect_paper_search_tool",
        )
    )
    for mcp_tool in settings.paper_search_mcp_allowed_tools_list:
        cred_disabled_reason = (
            paper_search_tool_disabled_reason(mcp_tool) if is_mcp_active else ""
        )
        tool_enabled = is_mcp_active and not cred_disabled_reason
        disabled_reason = (
            ""
            if tool_enabled
            else (cred_disabled_reason or "ENABLE_PAPER_SEARCH_MCP=false")
        )
        paper_agent_tools.append(
            AgentToolSpec(
                name=f"{mcp_prefix}_{mcp_tool}",
                category="mcp",
                enabled=tool_enabled,
                disabled_reason=disabled_reason,
                description=(
                    f"External academic paper search MCP tool `{mcp_tool}` via openags/paper-search-mcp "
                    f"({settings.paper_search_mcp_transport})."
                ),
                source="openags/paper-search-mcp",
            )
        )
    paper_agent_plugins = [
        "ContextInjector (CurrentTime)",
        "ContextInjector (ContextBudget)",
        "AgentLoopTracerPlugin",
        "ToolQuotaHook",
        "McpToolResultCompactorHook",
        "FollowUpHook",
        "SummarizingConversationManager",
        "SnapshotSessionManager",
    ]
    if python_repl_enabled and settings.enable_python_repl_guard:
        paper_agent_plugins.insert(3, "PythonReplGuardHook")
    if settings.enable_decision_model and settings.enable_model_input_safety_guard:
        paper_agent_plugins.insert(3, "ModelInputSafetyGuardHook")
    if skill_specs:
        paper_agent_plugins.insert(0, f"AgentSkills ({len(skill_specs)} skills)")
    if settings.enable_todos:
        paper_agent_plugins.append("Todos")
    if settings.enable_goal_completion_check:
        paper_agent_plugins.append("GoalLoop (DecisionModel)")

    paper_agent = AgentDefinitionSpec(
        agent_id="paper_agent",
        display_name="Main Agent",
        role="orchestrator",
        summary=(
            "Primary multimodal VLM orchestrator handling interactive paper Q&A, structured UI "
            "answers, uploaded PDF/image ingestion, skill-driven workflows, and specialist delegation."
        ),
        enabled=True,
        model_id=settings.active_model_id,
        provider=settings.model_provider,
        actions=["ask", "ingest_upload", "ingest_link"],
        invoked_by=["POST /api/invocations", "POST /api/invocations/stream", "POST /api/papers/upload"],
        system_prompt=paper_agent_system_prompt,
        dynamic_prompt_notes=[
            "Injects live `<context_budget>` token usage, context window %, turn budget, and ctx archive pointers before every model call.",
            "Appends Deep / Long-Running mode task-list & compaction directives when `deep_mode=true` (up to 80+ turns).",
            "Appends ephemeral local staging directory instructions when ingesting multi-paper files/links.",
            "Injects `<active_skill name=\"...\">` blocks upfront for skills selected by the Decision Model.",
            "Appends `<available_skills>` catalog via Strands `AgentSkills` plugin for on-demand activation.",
        ],
        tools=paper_agent_tools,
        skill_names=skill_names,
        skill_notes=(
            "Loads all bundled and custom `SKILL.md` skills via Strands `AgentSkills`. Matching "
            "skills are pre-activated by `decision_model` or activated on demand via `skills`."
        ),
        plugins=paper_agent_plugins,
        limits={
            "max_turns": settings.orchestrator_max_turns,
            "deep_mode_max_turns": settings.deep_mode_max_turns,
            "ingestion_max_turns": settings.ingestion_max_turns,
            "max_total_tokens": settings.max_total_tokens,
            "deep_mode_max_total_tokens": settings.deep_mode_max_total_tokens,
            "max_tool_calls": settings.max_tool_calls_per_invocation,
            "deep_mode_max_tool_calls": settings.deep_mode_max_tool_calls,
            "timeout_seconds": settings.request_timeout_seconds,
            "deep_mode_timeout_seconds": settings.deep_mode_request_timeout_seconds,
            "context_window_limit": settings.model_context_window_limit,
            "compression_threshold": settings.context_compression_threshold,
            "advisory_compaction_threshold": settings.context_compaction_advisory_threshold,
        },
    )

    # 2. Specialist: paper_download_agent
    download_model = (
        settings.download_agent_model_id
        if settings.download_agent_provider == "openrouter"
        else settings.active_model_id
    )
    download_tools = [
        AgentToolSpec(
            name="inspect_webpage",
            category="ingestion",
            description="Inspect a URL for direct PDF links, metadata, or paywall indicators.",
            source="app.agents.tools.build_ingestion_tools",
        ),
        AgentToolSpec(
            name="lookup_open_access_pdf",
            category="ingestion",
            description="Search arXiv and OpenAlex for an open-access PDF candidate by title or DOI.",
            source="app.agents.tools.build_ingestion_tools",
        ),
        AgentToolSpec(
            name="download_and_preview_paper",
            category="ingestion",
            description="Download full PDF into ephemeral local staging outside context and return Page 1 preview.",
            source="app.agents.tools.build_ingestion_tools",
        ),
        AgentToolSpec(
            name="save_paper",
            category="ingestion",
            description="Validate, chunk, embed, and save the verified paper to DynamoDBStorage + S3.",
            source="app.agents.tools.build_ingestion_tools",
        ),
        AgentToolSpec(
            name="get_library_overview",
            category="library",
            description=(
                "On-demand, TTL-cached summary of the shared paper library (paper totals, recent "
                "additions, fact counts, and top themes/topics)."
            ),
            source="app.agents.library_overview_tool.build_library_overview_tool",
        ),
        AgentToolSpec(
            name="web_fetch",
            category="vended",
            enabled=settings.enable_web_fetch,
            disabled_reason="" if settings.enable_web_fetch else "ENABLE_WEB_FETCH=false",
            description="Fetch webpage markdown for landing pages when inspecting links.",
            source="strands.vended_tools.web_fetch",
        ),
        AgentToolSpec(
            name="read",
            category="vended",
            description="Read deeper pages from the staged `full_text.md` only if Page 1 looks suspicious.",
            source="strands.vended_tools.read",
        ),
    ]
    download_agent = AgentDefinitionSpec(
        agent_id=PAPER_DOWNLOAD_AGENT_NAME,
        display_name="Paper Download Specialist",
        role="specialist",
        summary=(
            "Isolated specialist for single-paper discovery, open-access PDF download into local staging, "
            "Page-1 verification, and persistence with automatic OpenRouter fallback."
        ),
        enabled=settings.enable_download_agent,
        model_id=download_model,
        provider=settings.download_agent_provider,
        fallback_model_id=(
            settings.download_agent_fallback_model_id
            if settings.download_agent_provider == "openrouter"
            else ""
        ),
        actions=["ingest_link", "acquire_paper"],
        invoked_by=[
            "Main Agent (`paper_agent`) via acquire_paper & enqueue_paper_downloads",
            "POST /api/papers/link",
            "SQS batch & crawl worker",
        ],
        system_prompt=PAPER_DOWNLOAD_SYSTEM_PROMPT,
        dynamic_prompt_notes=[
            "Appends the ephemeral local staging directory path (`Your local paper staging directory is ...`).",
        ],
        tools=download_tools,
        skill_names=[],
        skill_notes="Purpose-built specialist prompt; delegated to by Main Agent (`paper_agent`) during the `paper-ingestion` skill.",
        plugins=[
            "ContextInjector (CurrentTime)",
            "LocalStagingWorkspace (ephemeral temp dir)",
            "AgentLoopTracerPlugin",
            "ToolQuotaHook",
            *(
                ["ModelInputSafetyGuardHook"]
                if (settings.enable_decision_model and settings.enable_model_input_safety_guard)
                else []
            ),
        ],
        limits={
            "max_turns": settings.download_agent_max_turns,
            "max_total_tokens": settings.download_agent_max_total_tokens,
            "max_tool_calls": settings.download_agent_max_tool_calls,
            "timeout_seconds": settings.download_agent_timeout_seconds,
        },
    )

    # 3. Specialist: reference_crawler_agent
    crawler_model = (
        settings.reference_crawler_model_id
        if settings.reference_crawler_provider == "openrouter"
        else settings.active_model_id
    )
    crawler_tools = [
        AgentToolSpec(
            name="load_paper_references",
            category="ingestion",
            description=(
                "Extract an ingested paper's references section into local staging (`references.md` + "
                "`references_candidates.json`) and return a compact preview."
            ),
            source="app.agents.reference_crawler_agent.build_reference_crawler_tools",
        ),
        AgentToolSpec(
            name="lookup_open_access_pdf",
            category="ingestion",
            description="Resolve missing open-access URLs/PDFs for cited papers via arXiv and OpenAlex.",
            source="app.agents.reference_crawler_agent.build_reference_crawler_tools",
        ),
        AgentToolSpec(
            name="inspect_webpage",
            category="ingestion",
            description="Check candidate citation URLs for direct PDF links or paywall markers.",
            source="app.agents.reference_crawler_agent.build_reference_crawler_tools",
        ),
        AgentToolSpec(
            name="record_discovered_references",
            category="ingestion",
            description="Commit curated, deduplicated reference candidates to local staging and the crawl frontier.",
            source="app.agents.reference_crawler_agent.build_reference_crawler_tools",
        ),
        AgentToolSpec(
            name="get_library_overview",
            category="library",
            description=(
                "On-demand, TTL-cached summary of the shared paper library (paper totals, recent "
                "additions, fact counts, and top themes/topics)."
            ),
            source="app.agents.library_overview_tool.build_library_overview_tool",
        ),
        AgentToolSpec(
            name="web_fetch",
            category="vended",
            enabled=settings.enable_web_fetch,
            disabled_reason="" if settings.enable_web_fetch else "ENABLE_WEB_FETCH=false",
            description="Fetch webpage markdown when resolving citation landing pages.",
            source="strands.vended_tools.web_fetch",
        ),
        AgentToolSpec(
            name="read",
            category="vended",
            description="Read full staged `references.md` if the initial preview is truncated.",
            source="strands.vended_tools.read",
        ),
        AgentToolSpec(
            name="todo_write",
            category="vended",
            enabled=settings.enable_todos,
            disabled_reason="" if settings.enable_todos else "ENABLE_TODOS=false",
            description="Track reference extraction, link resolution, and recording steps via Todos.",
            source="strands.vended_plugins.todos.Todos",
        ),
        AgentToolSpec(
            name="acquire_paper",
            category="subagent",
            enabled=settings.enable_download_agent,
            disabled_reason="" if settings.enable_download_agent else "ENABLE_DOWNLOAD_AGENT=false",
            delegates_to_agent=PAPER_DOWNLOAD_AGENT_NAME,
            description=(
                "Optional direct subagent delegation to `paper_download_agent` when `allow_acquire=True`."
            ),
            source="app.agents.download_agent.build_acquire_paper_tool",
        ),
    ]
    crawler_plugins = [
        "ContextInjector (CurrentTime)",
        "LocalStagingWorkspace (ephemeral temp dir)",
        "AgentLoopTracerPlugin",
        "ToolQuotaHook",
    ]
    if settings.enable_decision_model and settings.enable_model_input_safety_guard:
        crawler_plugins.append("ModelInputSafetyGuardHook")
    if settings.enable_todos:
        crawler_plugins.append("Todos")

    reference_crawler_agent = AgentDefinitionSpec(
        agent_id=REFERENCE_CRAWLER_AGENT_NAME,
        display_name="Reference Crawler Specialist",
        role="specialist",
        summary=(
            "Inspects bibliographies of newly ingested papers in ephemeral local staging, resolves open-access DOIs/arXiv "
            "links, and feeds deduplicated citation candidates into the durable multi-hop crawl frontier."
        ),
        enabled=settings.enable_reference_crawler,
        model_id=crawler_model,
        provider=settings.reference_crawler_provider,
        fallback_model_id=(
            settings.reference_crawler_fallback_model_id
            if settings.reference_crawler_provider == "openrouter"
            else ""
        ),
        actions=["crawl_references"],
        invoked_by=["Auto-crawl after paper ingestion", "SQS crawl frontier worker"],
        system_prompt=REFERENCE_CRAWLER_SYSTEM_PROMPT,
        dynamic_prompt_notes=[
            "Appends `max_refs` cap and ephemeral local staging workspace directory path.",
            "Falls back to deterministic bibliography extraction if LLM attempts fail.",
        ],
        tools=crawler_tools,
        skill_names=[],
        skill_notes="Purpose-built specialist using ephemeral local staging + Todos checklist; no external SKILL.md skills.",
        plugins=crawler_plugins,
        limits={
            "max_depth": settings.reference_crawler_max_depth,
            "max_papers": settings.reference_crawler_max_papers,
            "max_refs_per_paper": settings.reference_crawler_max_refs_per_paper,
            "max_turns": settings.reference_crawler_max_turns,
            "max_total_tokens": settings.reference_crawler_max_total_tokens,
            "max_tool_calls": settings.reference_crawler_max_tool_calls,
            "timeout_seconds": settings.reference_crawler_timeout_seconds,
        },
    )

    # 4. Specialist: image_generation_agent
    image_critic_model = settings.image_agent_model_id.strip() or settings.active_model_id
    image_tools = [
        AgentToolSpec(
            name="generate_flux_image",
            category="subagent",
            description=(
                f"Generate an image via OpenRouter ({settings.image_agent_flux_model_id}) and "
                "return the rendered image directly into the VLM critic's multimodal context."
            ),
            source="app.agents.image_agent.build_image_generation_tools",
        ),
        AgentToolSpec(
            name="select_final_image",
            category="subagent",
            description=(
                "Commit the best generated `image_id` after visual inspection with quality score "
                "(1-5), critique, resolved style, and user-facing caption."
            ),
            source="app.agents.image_agent.build_image_generation_tools",
        ),
    ]
    image_agent = AgentDefinitionSpec(
        agent_id=IMAGE_GENERATION_AGENT_NAME,
        display_name="Image Generation Specialist",
        role="specialist",
        summary=(
            "Art director and multimodal VLM critic that iteratively prompts OpenRouter FLUX 3, "
            "visually inspects each rendered image, refines flaws, and commits the best visual."
        ),
        enabled=settings.enable_image_agent,
        model_id=image_critic_model,
        provider=settings.model_provider,
        secondary_model_id=settings.image_agent_flux_model_id,
        actions=["generate_image"],
        invoked_by=[
            "Main Agent (`paper_agent`) via generate_image tool",
            "POST /api/images/generate",
            "POST /invocations (action=generate_image)",
        ],
        system_prompt=IMAGE_GENERATION_SYSTEM_PROMPT,
        dynamic_prompt_notes=[
            "Supports two archetypes: `explanatory` (conceptual diagrams/illustrations) and `knowledge_card` (text-free editorial art).",
            "Per-iteration timeout resets from scratch whenever the critic starts a new refinement pass (capped below the 300s HTTP ceiling) and preserves completed attempts on timeout.",
        ],
        tools=image_tools,
        skill_names=[],
        skill_notes="Invoked by Main Agent (`paper_agent`) when the `image-generation` skill guides visual creation.",
        plugins=[
            "ContextInjector (CurrentTime)",
            "AgentLoopTracerPlugin",
            "ToolQuotaHook",
            *(
                ["ModelInputSafetyGuardHook"]
                if (settings.enable_decision_model and settings.enable_model_input_safety_guard)
                else []
            ),
            "GeneratedImageStore (S3/local)",
        ],
        limits={
            "max_iterations": settings.image_agent_max_iterations,
            "default_resolution": settings.image_agent_default_resolution,
            "default_aspect_ratio": settings.image_agent_default_aspect_ratio,
            "default_output_format": settings.image_agent_default_output_format,
            "max_turns": settings.image_agent_max_turns,
            "max_total_tokens": settings.image_agent_max_total_tokens,
            "max_tool_calls": settings.image_agent_max_tool_calls,
            "timeout_seconds": settings.image_agent_timeout_seconds,
        },
    )

    # 5. Pipeline Agent: fact_extractor
    fact_extractor = AgentDefinitionSpec(
        agent_id="fact_extractor",
        display_name="Paper Fact Extractor",
        role="pipeline",
        summary=(
            "Extracts 1-5 plain-English knowledge feed facts with 4 structured subsections "
            "(caveats, implications, methodology, glossary) from each paper and verifies them against the PDF."
        ),
        enabled=True,
        model_id=settings.active_model_id,
        provider=settings.model_provider,
        secondary_model_id=(
            settings.gemini_decision_model_id if settings.enable_decision_model else ""
        ),
        actions=["extract_facts", "backfill_facts", "ingest_upload", "ingest_link"],
        invoked_by=["SQS async fact worker", "Post-ingestion pipeline hook", "POST /api/feed/backfill"],
        system_prompt=FACT_EXTRACTION_SYSTEM_PROMPT,
        dynamic_prompt_notes=[
            f"Builds a section-aware main-body excerpt (up to {DEFAULT_PAPER_EXCERPT_MAX_CHARS:,} chars before References/Appendix).",
            "Every extracted candidate fact is verified against the source PDF/text via `decision_model` before saving.",
            "Each card can open with a question, background and plain answer, written from the paper text and saved only if the decision model, asked many narrow questions, finds it accurate; failed answers become feedback for a rewrite.",
        ],
        tools=[
            AgentToolSpec(
                name="merge_similar_facts",
                category="pipeline",
                enabled=settings.enable_decision_model,
                disabled_reason="" if settings.enable_decision_model else "ENABLE_DECISION_MODEL=false",
                description="Compares the new facts of a paper with each other and merges those that report the same comparison into one card.",
                source="app.agents.fact_merge.merge_similar_facts",
            ),
            AgentToolSpec(
                name="repair_doubtful_facts",
                category="pipeline",
                enabled=settings.enable_fact_repair and settings.enable_decision_model,
                disabled_reason=(
                    ""
                    if settings.enable_fact_repair and settings.enable_decision_model
                    else "ENABLE_FACT_REPAIR=false or ENABLE_DECISION_MODEL=false"
                ),
                description="Sends facts whose claim, study type, causation label, evidence rating, limits or method look wrong back to the writer once, with the objections. Combined facts must also report on every paper they list.",
                source="app.agents.fact_repair.repair_doubtful_facts",
            ),
            AgentToolSpec(
                name="write_checked_fact_intro",
                category="pipeline",
                enabled=settings.enable_fact_intros and settings.enable_decision_model,
                disabled_reason=(
                    ""
                    if settings.enable_fact_intros and settings.enable_decision_model
                    else "ENABLE_FACT_INTROS=false or ENABLE_DECISION_MODEL=false"
                ),
                description=f"Writes the opening of each card, which names the topic with the terms of its field and explains them, and checks it against the paper with {settings.gemini_decision_model_id}.",
                source="app.agents.fact_intro.add_checked_intros",
            ),
            AgentToolSpec(
                name="structured_json_extraction",
                category="pipeline",
                description="Single-shot structured JSON extraction of 1-5 main findings, each about a different question, with verbatim evidence quotes.",
                source="app.agents.fact_extractor.extract_and_verify_paper_facts",
            ),
            AgentToolSpec(
                name="verify_answer_claims",
                category="control_plane",
                enabled=settings.enable_decision_model,
                disabled_reason="" if settings.enable_decision_model else "ENABLE_DECISION_MODEL=false",
                delegates_to_agent="decision_model",
                description="Verifies every extracted fact claim against the raw PDF/text via Gemini Decision 2.",
                source="app.agents.decisions.GeminiDecisionService.verify_answer_claims",
            ),
        ],
        skill_names=[],
        skill_notes="Structured pipeline prompt (no tool-calling loop or AgentSkills).",
        plugins=["FactStore (DynamoDB/local)", "Verified-Fact RAG Indexing"],
        limits={
            "min_facts_per_paper": MIN_FACTS_PER_PAPER,
            "max_facts_per_paper": MAX_FACTS_PER_PAPER,
            "excerpt_max_chars": DEFAULT_PAPER_EXCERPT_MAX_CHARS,
            "repair_timeout_seconds": settings.fact_repair_timeout_seconds,
            "intro_max_rounds": FACT_INTRO_MAX_ROUNDS,
            "intro_timeout_seconds": settings.fact_intro_timeout_seconds,
            "verification_supported_threshold": FACT_VERIFICATION_SUPPORTED_THRESHOLD,
        },
    )

    # 6. Pipeline Agent: fact_synthesizer
    fact_synthesizer = AgentDefinitionSpec(
        agent_id="fact_synthesizer",
        display_name="Cross-Paper Fact Synthesizer",
        role="pipeline",
        summary=(
            "Retrieves related facts and passages from other papers in the library via hybrid RAG, "
            "synthesizes corroborating/refined/contested multi-paper facts, and updates superseded lifecycles."
        ),
        enabled=True,
        model_id=settings.active_model_id,
        provider=settings.model_provider,
        secondary_model_id=(
            settings.gemini_decision_model_id if settings.enable_decision_model else ""
        ),
        actions=["cross_paper_synthesis", "extract_facts", "backfill_facts", "ingest_upload", "ingest_link"],
        invoked_by=[
            "Background SQS worker (task_type=cross_paper_synthesis, isolated session)",
            "SQS async fact worker",
            "Detached async background task (local fallback)",
            "POST /api/feed/backfill",
        ],
        system_prompt=CROSS_PAPER_SYNTHESIS_SYSTEM_PROMPT,
        dynamic_prompt_notes=[
            "Runs asynchronously in the background after single-paper fact extraction so user ingestion and chat requests never wait on cross-paper checks.",
            "Queries hybrid RAG excluding the new paper to find related prior facts and evidence chunks.",
            "Verifies any combined claim against all contributing papers via `decision_model` and marks superseded facts.",
        ],
        tools=[
            AgentToolSpec(
                name="hybrid_cross_paper_retrieval",
                category="pipeline",
                description="Hybrid dense and sparse search across other library papers to surface related facts and passages.",
                source="app.agents.fact_matching.find_related_evidence",
            ),
            AgentToolSpec(
                name="check_combined_facts",
                category="control_plane",
                enabled=settings.enable_decision_model,
                disabled_reason="" if settings.enable_decision_model else "ENABLE_DECISION_MODEL=false",
                delegates_to_agent="decision_model",
                description="Scores which facts address the same question, and drops combined facts that are loose lists, repeats, or not backed by each paper on its own. Papers a fact does not use are removed from it.",
                source="app.agents.fact_matching",
            ),
            AgentToolSpec(
                name="verify_answer_claims",
                category="control_plane",
                enabled=settings.enable_decision_model,
                disabled_reason="" if settings.enable_decision_model else "ENABLE_DECISION_MODEL=false",
                delegates_to_agent="decision_model",
                description="Verifies synthesized multi-paper claims against all contributing paper PDFs/texts.",
                source="app.agents.decisions.GeminiDecisionService.verify_answer_claims",
            ),
        ],
        skill_names=[],
        skill_notes="Structured cross-paper synthesis prompt (no tool-calling loop or AgentSkills).",
        plugins=["DynamoDBPaperStore (Hybrid RAG)", "FactStore Lifecycle Manager"],
        limits={
            "max_combined_facts_per_paper": MAX_COMBINED_FACTS_PER_PAPER,
            "verification_supported_threshold": FACT_VERIFICATION_SUPPORTED_THRESHOLD,
        },
    )

    # 7. Pipeline Agent: fact_challenger
    fact_challenger = AgentDefinitionSpec(
        agent_id=FACT_CHALLENGER_AGENT_NAME,
        display_name="Adversarial Fact Challenger",
        role="pipeline",
        summary=(
            "Stress-tests extracted facts against internal library papers and external scholarly "
            "APIs (OpenAlex, EuropePMC, Crossref), batch-screens candidates with Gemini Decision 2, "
            "adjudicates study rigor/preprints/endpoints, and grounds every challenge before saving."
        ),
        enabled=True,
        model_id=settings.active_model_id,
        provider=settings.model_provider,
        secondary_model_id=(
            settings.gemini_decision_model_id if settings.enable_decision_model else ""
        ),
        actions=["challenge_facts", "cross_paper_synthesis"],
        invoked_by=[
            "Background SQS worker (task_type=challenge_facts, isolated session)",
            "Post-synthesis internal adversarial check & bidirectional late-arrival check",
            "Weekly $0-LLM Fact Challenge Delta Sweeper (FACT_WATCH#DUE)",
            "POST /api/feed/{fact_id}/challenge (user on-demand re-check)",
        ],
        system_prompt=FACT_CHALLENGE_ADJUDICATION_SYSTEM_PROMPT,
        dynamic_prompt_notes=[
            "Stage 3A queries internal hybrid RAG with Stage 1 adversarial queries (excluding source paper).",
            "Stage 3B queries OpenAlex (forward citations, search, is_retracted), EuropePMC, and Crossref at $0 LLM cost.",
            "Stage 3C batch-screens up to 16 candidates with zero-output-token `gemini-decision-2` before Stage 4A adjudication.",
            "Stage 4B verifies every generated `why_it_challenges` against challenger text/abstract via `decision_model`.",
        ],
        tools=[
            AgentToolSpec(
                name="internal_adversarial_retrieval",
                category="pipeline",
                description="Hybrid dense and sparse search across other library papers using falsifiability adversarial queries.",
                source="app.agents.fact_challenger._retrieve_internal_challenge_candidates",
            ),
            AgentToolSpec(
                name="external_scholarly_delta_lookup",
                category="pipeline",
                description="Deterministic OpenAlex, EuropePMC, and Crossref retrieval for counter-evidence, forward citations, and retractions.",
                source="app.agents.fact_challenger.check_fact_external_deltas",
            ),
            AgentToolSpec(
                name="screen_challenge_candidates",
                category="control_plane",
                enabled=settings.enable_decision_model,
                disabled_reason="" if settings.enable_decision_model else "ENABLE_DECISION_MODEL=false",
                delegates_to_agent="decision_model",
                description="Batched zero-output-token Gemini Decision 2 screening for genuine contradiction, critique, or scope tension.",
                source="app.agents.decisions.GeminiDecisionService.screen_challenge_candidates",
            ),
            AgentToolSpec(
                name="verify_answer_claims",
                category="control_plane",
                enabled=settings.enable_decision_model,
                disabled_reason="" if settings.enable_decision_model else "ENABLE_DECISION_MODEL=false",
                delegates_to_agent="decision_model",
                description="Ground-checks each proposed challenger summary against the retrieved challenger snippet.",
                source="app.agents.decisions.GeminiDecisionService.verify_claims_list",
            ),
        ],
        skill_names=[],
        skill_notes="Deterministic multi-stage pipeline with single-shot JSON referee adjudication (no ReAct loop).",
        plugins=["DynamoDBPaperStore (Hybrid RAG)", "FactStore Temporal Watchlist (FACT_WATCH#DUE)"],
        limits={
            "max_screening_candidates": MAX_SCREENING_CANDIDATES,
            "max_adjudication_candidates": MAX_ADJUDICATION_CANDIDATES,
            "max_challenges_per_fact": MAX_CHALLENGES_PER_FACT,
            "high_tier_refresh_days": HIGH_TIER_REFRESH_DAYS,
            "standard_tier_refresh_days": STANDARD_TIER_REFRESH_DAYS,
        },
    )

    # 8. Control Plane: decision_model
    decision_agent = AgentDefinitionSpec(
        agent_id="decision_model",
        display_name="Decision Control Plane (Guardian + Gemini + Jev)",
        role="control_plane",
        summary=(
            "Zero-output-token calibrated probability control plane: Perplexity Guardian 1 Decider "
            "for all security/prompt-injection/harmful-behavior gates, Gemini Decision 2 for routing, "
            "paper classification, challenge screening, and claim verification, with TypeSafe Jev 1.16 "
            "as automatic OpenRouter Decisions fallback."
        ),
        enabled=settings.enable_decision_model,
        model_id=(
            f"security={settings.security_decision_model_id}, "
            f"general={settings.gemini_decision_model_id}, "
            f"fallback={settings.fallback_decision_model_id}"
        ),
        provider="openrouter",
        actions=[
            "ask",
            "ingest_upload",
            "ingest_link",
            "extract_facts",
            "backfill_facts",
            "cross_paper_synthesis",
            "challenge_facts",
        ],
        invoked_by=[
            "Pre-ingestion gatekeeper (Guardian for prompt-injection + Gemini/Jev for paper check)",
            "Pre-flight query router & skill selector (Guardian for safety + Gemini/Jev for routing)",
            "In-loop ModelInputSafetyGuardHook (Guardian primary, Jev fallback — every tool output & unscreened model input)",
            "Adversarial fact-challenge tension screener & grounding verifier (Gemini primary, Jev fallback)",
            "Post-answer & post-fact claim verifier (Gemini primary, Jev fallback)",
            "Post-answer sufficiency & suggested follow-up action evaluator (Gemini primary, Jev fallback)",
        ],
        system_prompt=DECISION_MODEL_PROMPT_SUMMARY,
        dynamic_prompt_notes=[
            "Dynamically generates one `skill_<name>` binary probability question per loaded AgentSkill.",
            "All security decisions (prompt injection & harmful behavior) route to `perplexity/guardian-1-decider` on OpenRouter Decisions API with `typesafe/jev-1.16` fallback (fail-closed by default).",
            "Non-security routing, classification, and verification decisions route to `gemini-decision-2` with automatic fallback to `typesafe/jev-1.16` if Gemini fails or times out.",
        ],
        tools=[
            AgentToolSpec(
                name="gate_ingestion",
                category="control_plane",
                enabled=settings.enable_decision_model,
                description="Screens incoming PDFs, webpages, and images for prompt injection (Guardian) and genuine research paper status (Gemini / Jev fallback).",
                source="app.agents.decisions.GeminiDecisionService.gate_ingestion",
            ),
            AgentToolSpec(
                name="route_and_select_papers",
                category="control_plane",
                enabled=settings.enable_decision_model,
                description="Parallel pass scoring prompt injection & harmful behavior (Guardian) alongside external search & per-skill relevance probabilities (Gemini / Jev fallback).",
                source="app.agents.decisions.GeminiDecisionService.route_and_select_papers",
            ),
            AgentToolSpec(
                name="screen_model_input",
                category="control_plane",
                enabled=bool(settings.enable_decision_model and settings.enable_model_input_safety_guard),
                disabled_reason=""
                if (settings.enable_decision_model and settings.enable_model_input_safety_guard)
                else "ENABLE_MODEL_INPUT_SAFETY_GUARD=false",
                description="Screens every tool / python_repl / MCP output and unscreened model input via Perplexity Guardian 1 Decider (Jev 1.16 fallback) before it reaches the LLM.",
                source="app.agents.decisions.GeminiDecisionService.screen_model_input",
            ),
            AgentToolSpec(
                name="screen_challenge_candidates",
                category="control_plane",
                enabled=settings.enable_decision_model,
                description="Batched zero-output-token screening of candidate counter-evidence abstracts/passages against a research fact (Gemini / Jev fallback).",
                source="app.agents.decisions.GeminiDecisionService.screen_challenge_candidates",
            ),
            AgentToolSpec(
                name="verify_answer_claims",
                category="control_plane",
                enabled=settings.enable_decision_model,
                description="Batched multimodal entailment verifying up to 12 factual claims against source PDFs (Gemini / Jev fallback).",
                source="app.agents.decisions.GeminiDecisionService.verify_answer_claims",
            ),
            AgentToolSpec(
                name="evaluate_answer_sufficiency",
                category="control_plane",
                enabled=bool(
                    settings.enable_decision_model and settings.enable_answer_sufficiency_check
                ),
                disabled_reason=""
                if (settings.enable_decision_model and settings.enable_answer_sufficiency_check)
                else "ENABLE_ANSWER_SUFFICIENCY_CHECK=false",
                description=(
                    "Evaluates whether the user's question was sufficiently answered or lacked "
                    "library coverage, and proposes one-click Search Internet / Search Academic "
                    "Papers follow-up buttons (Gemini / Jev fallback)."
                ),
                source="app.agents.decisions.GeminiDecisionService.evaluate_answer_sufficiency",
            ),
        ],
        skill_names=skill_names,
        skill_notes=(
            "Scores relevance of every loaded AgentSkill in a single pre-flight pass to pre-activate "
            "matching skills on Main Agent (`paper_agent`)."
        ),
        plugins=[
            "OpenRouter Decisions API (perplexity/guardian-1-decider + typesafe/jev-1.16)",
            "Gemini Decisions API (v1beta/decisions)",
            "ModelInputSafetyGuardHook",
        ],
        limits={
            "timeout_seconds": settings.decision_timeout_seconds,
            "security_decision_model_id": settings.security_decision_model_id,
            "fallback_decision_model_id": settings.fallback_decision_model_id,
            "safety_guard_threshold": settings.safety_guard_threshold,
            "safety_guard_confidence_threshold": settings.safety_guard_confidence_threshold,
            "safety_guard_fail_closed": settings.safety_guard_fail_closed,
            "max_claims_per_batch": 12,
            "max_pdf_mb": 45,
        },
    )

    return AgentsOverviewResponse(
        agents=[
            paper_agent,
            download_agent,
            reference_crawler_agent,
            image_agent,
            fact_extractor,
            fact_synthesizer,
            fact_challenger,
            decision_agent,
        ],
        skills=skill_specs,
    )
