export type ZoneId = "edge_client" | "edge_api" | "compute" | "storage" | "models";

export type NodeId =
  | "spa"
  | "cognito"
  | "waf_alb"
  | "bff"
  | "runtime"
  | "mcp_search"
  | "s3"
  | "agent_ddb"
  | "traces_ddb"
  | "decision_model"
  | "vlm"
  | "embed_model"
  | "reranker";

export type PacketTone = "teal" | "blue" | "amber" | "green" | "crimson" | "slate";

export interface ArchZone {
  id: ZoneId;
  label: string;
  sublabel: string;
  x: number;
  y: number;
  width: number;
  height: number;
  accent: string;
}

export interface ArchNode {
  id: NodeId;
  zone: ZoneId;
  title: string;
  subtitle: string;
  badge: string;
  icon:
    | "browser"
    | "shield_key"
    | "firewall"
    | "server"
    | "cpu"
    | "globe"
    | "bucket"
    | "database"
    | "trace"
    | "router"
    | "spark"
    | "vector"
    | "rank";
  x: number;
  y: number;
  width: number;
  height: number;
  description: string;
  techStack: string[];
  endpointsOrTools: string[];
  securityNote: string;
}

export interface ArchEdge {
  id: string;
  from: NodeId;
  to: NodeId;
  label?: string;
  dashed?: boolean;
  /** Optional control-point offset for curved bezier routing */
  curveOffset?: { dx: number; dy: number };
}

export interface StepPacket {
  from: NodeId;
  to: NodeId;
  protocol: string;
  label: string;
  tone: PacketTone;
  /** Optional relative start delay inside the step (0..0.45) */
  delay?: number;
}

export interface SimulationStep {
  id: string;
  title: string;
  summary: string;
  detail: string;
  protocol: string;
  latencyMs: number;
  activeNodes: NodeId[];
  processingNodes?: NodeId[];
  packets: StepPacket[];
  payloadTitle: string;
  payload: string;
  uiStateLabel: string;
  uiStateDetail: string;
  tone: PacketTone;
}

export type ScenarioId = "login" | "image_upload" | "ask_question" | "search_download";

export interface SimulationScenario {
  id: ScenarioId;
  title: string;
  shortTitle: string;
  tagline: string;
  userAction: string;
  badge: string;
  accentTone: PacketTone;
  steps: SimulationStep[];
}

export const ARCH_CANVAS_WIDTH = 1160;
export const ARCH_CANVAS_HEIGHT = 690;

export const ARCH_ZONES: ArchZone[] = [
  {
    id: "edge_client",
    label: "Client & Identity",
    sublabel: "Browser SPA · Cognito OAuth 2.0 PKCE",
    x: 20,
    y: 20,
    width: 224,
    height: 310,
    accent: "#141413",
  },
  {
    id: "edge_api",
    label: "Edge & BFF Layer",
    sublabel: "AWS WAFv2 · ALB · ECS Fargate ARM64",
    x: 268,
    y: 20,
    width: 236,
    height: 310,
    accent: "#36495c",
  },
  {
    id: "compute",
    label: "AgentCore Runtime & MCP",
    sublabel: "Bedrock AgentCore ARM64 · Strands VLM Agent",
    x: 528,
    y: 20,
    width: 318,
    height: 310,
    accent: "#2d5a43",
  },
  {
    id: "models",
    label: "Model & Reranking APIs",
    sublabel: "VLM · Decision Model · Bedrock Cohere Rerank · Embeddings",
    x: 870,
    y: 20,
    width: 270,
    height: 650,
    accent: "#8c562c",
  },
  {
    id: "storage",
    label: "Storage & Hybrid Search",
    sublabel: "S3 Offload · Amazon OpenSearch (k-NN + BM25) + DynamoDB · SQS/Lambda Async · Traces",
    x: 20,
    y: 356,
    width: 826,
    height: 314,
    accent: "#15803d",
  },
];

export const ARCH_NODES: ArchNode[] = [
  // Client & Identity
  {
    id: "spa",
    zone: "edge_client",
    title: "React SPA",
    subtitle: "CloudFront + S3 OAC",
    badge: "Client",
    icon: "browser",
    x: 36,
    y: 78,
    width: 192,
    height: 92,
    description:
      "Single-page React 19 + Vite workspace served via Amazon CloudFront (with SPA rewrite CloudFront Function) and S3 OAC. Manages Cognito PKCE sessions, direct S3 presigned uploads, and SSE streaming.",
    techStack: ["React 19", "TypeScript", "CloudFront Function", "S3 OAC", "Web Crypto API"],
    endpointsOrTools: ["Feed", "Chat", "Papers", "Lab / Ops (Observability, RAG Evals, Architecture)"],
    securityNote: "Stores 7-day persistent session in localStorage; silently refreshes short-lived 1h JWTs via Cognito REFRESH_TOKEN_AUTH and auto-logs out only when refresh expires or is revoked.",
  },
  {
    id: "cognito",
    zone: "edge_client",
    title: "Amazon Cognito",
    subtitle: "OAuth 2.0 PKCE · JWKS",
    badge: "Identity",
    icon: "shield_key",
    x: 36,
    y: 214,
    width: 192,
    height: 92,
    description:
      "Managed user directory supporting self-signup, optional TOTP MFA, Authorization Code + PKCE (S256), and public RS256 JWKS key distribution.",
    techStack: ["Cognito User Pool", "OAuth 2.0 PKCE", "RS256 JWT", "JWKS"],
    endpointsOrTools: ["/oauth2/authorize", "/oauth2/token", "/.well-known/jwks.json", "/logout"],
    securityNote: "Zero client secrets in browser; PKCE code_verifier prevents authorization code interception.",
  },

  // Edge & BFF
  {
    id: "waf_alb",
    zone: "edge_api",
    title: "AWS WAFv2 + ALB",
    subtitle: "L7 Edge Filtering · TLS",
    badge: "Edge",
    icon: "firewall",
    x: 284,
    y: 78,
    width: 204,
    height: 92,
    description:
      "Application Load Balancer protected by AWS WAFv2 managed rule sets. Terminates TLS, rate-limits /api/* traffic, and routes streaming SSE connections with keepalives to the Edge BFF.",
    techStack: ["AWS WAFv2", "Application Load Balancer", "HTTPS / SSE"],
    endpointsOrTools: ["/api/* routing", "WAF Rate Limiting", "Health Checks (/health)"],
    securityNote: "Large binary uploads bypass ALB/WAF body caps via presigned S3 PUT URLs.",
  },
  {
    id: "bff",
    zone: "edge_api",
    title: "Edge BFF",
    subtitle: "ECS Fargate ARM64 (2 GiB)",
    badge: "API Gateway",
    icon: "server",
    x: 284,
    y: 214,
    width: 204,
    height: 92,
    description:
      "FastAPI Backend-for-Frontend running on ECS Fargate ARM64 (min 2 tasks, 2 GiB RAM). Verifies Cognito RS256 JWTs, enforces per-user ownership on jobs/traces/deletes, issues presigned S3 URLs, queries OpenSearch/DynamoDB, and invokes AgentCore over IAM SigV4.",
    techStack: ["FastAPI", "ECS Fargate ARM64", "PyJWT + JWKS", "boto3 SigV4", "SSE Keepalive"],
    endpointsOrTools: [
      "GET /api/feed (cursor paginated)",
      "POST /api/papers/upload-url",
      "POST /api/invocations/stream",
      "GET /api/traces (server-filtered)",
      "GET /api/ingestion-jobs",
    ],
    securityNote: "Enforces RS256 JWT auth and per-user IDOR ownership checks on traces, crawl jobs, and paper deletions.",
  },

  // AgentCore Compute & MCP
  {
    id: "runtime",
    zone: "compute",
    title: "AgentCore Runtime",
    subtitle: "Strands VLM · Ephemeral Staging",
    badge: "ARM64 Agent",
    icon: "cpu",
    x: 546,
    y: 78,
    width: 282,
    height: 102,
    description:
      "Amazon Bedrock AgentCore Runtime hosting the Strands VLM Main Agent container (port 8080, linux/arm64). Uses a lightweight ephemeral local staging workspace (no Strands Stash), Working Memory, AgentSkills, and dispatches async fact extraction & reference crawls to SQS/Lambda.",
    techStack: [
      "Bedrock AgentCore",
      "Strands Agents SDK",
      "PyMuPDF",
      "LocalStagingWorkspace",
      "SQS Async Hooks",
    ],
    endpointsOrTools: [
      "POST /invocations",
      "search_papers",
      "read_paper",
      "download_and_preview_paper",
      "save_paper",
      "present_answer",
    ],
    securityNote: "Only callable by BFF and Batch Worker via IAM SigV4; ephemeral temp staging is reliably cleaned up after every run.",
  },
  {
    id: "mcp_search",
    zone: "compute",
    title: "Paper Search MCP",
    subtitle: "arXiv · PubMed · Semantic · Crossref",
    badge: "External MCP",
    icon: "globe",
    x: 546,
    y: 214,
    width: 282,
    height: 92,
    description:
      "Managed Strands MCPClient wrapping openags/paper-search-mcp (stdio or Streamable HTTP) plus web_fetch for discovering open-access papers across 14+ academic indices.",
    techStack: ["MCPClient", "openags/paper-search-mcp", "ToolFilters", "httpx"],
    endpointsOrTools: [
      "paper_search_search_arxiv",
      "paper_search_search_semantic",
      "paper_search_search_crossref",
      "paper_search_search_openalex",
      "web_fetch",
    ],
    securityNote: "Curated read-only allowlist; download_scihub and disk-writing tools are unconditionally rejected.",
  },

  // Storage & Hybrid Retrieval
  {
    id: "s3",
    zone: "storage",
    title: "Amazon S3",
    subtitle: "PapersBucket · staging/ & Offload",
    badge: "Object Store",
    icon: "bucket",
    x: 42,
    y: 432,
    width: 230,
    height: 104,
    description:
      "Encrypted S3 bucket storing direct browser presigned uploads under staging/ and automatic >380 KB binary offloads (raw PDFs, high-res posters, extracted figure PNGs) with streaming/presigned delivery.",
    techStack: ["Amazon S3", "Presigned PUT/GET URLs", "Auto-Offload >380 KB", "SSE-S3"],
    endpointsOrTools: ["PUT staging/<id>.pdf", "GET offload/<key>", "GET visuals/<asset_id>"],
    securityNote: "Private bucket with short-lived presigned URLs scoped to exact key and Content-Type.",
  },
  {
    id: "agent_ddb",
    zone: "storage",
    title: "OpenSearch + DynamoDB",
    subtitle: "VPC Hybrid k-NN/BM25 · Metadata Store",
    badge: "Hybrid Search",
    icon: "database",
    x: 310,
    y: 432,
    width: 274,
    height: 104,
    description:
      "In-VPC Amazon OpenSearch 2.17 domain executing sub-100ms hybrid HNSW k-NN (2048-d cosine) + BM25 search with native pre-filtering over paper_id, paired with DynamoDB AgentStorageTable for durable paper metadata, chunks, and figures.",
    techStack: [
      "Amazon OpenSearch 2.17",
      "HNSW FAISS k-NN + BM25",
      "SigV4 Auth",
      "Amazon DynamoDB",
      "RRF Fusion",
    ],
    endpointsOrTools: [
      "POST /paper_chunks/_search (hybrid)",
      "POST /_bulk upsert",
      "DynamoDB catalog/doc reads",
    ],
    securityNote: "In-VPC OpenSearch domain locked to TLS 443 from AgentCore & BFF security groups only via IAM SigV4.",
  },
  {
    id: "traces_ddb",
    zone: "storage",
    title: "Sessions · SQS Worker",
    subtitle: "Traces · Feed Facts · Async Crawls",
    badge: "Obs & Async",
    icon: "trace",
    x: 620,
    y: 432,
    width: 208,
    height: 104,
    description:
      "DynamoDB SessionsTable (server-filtered traces, verified feed facts, crawl jobs) paired with Amazon SQS + Lambda Batch Worker for non-blocking async fact extraction and bounded reference crawls.",
    techStack: [
      "Amazon DynamoDB GSI1",
      "Amazon SQS + DLQ",
      "AWS Lambda Worker",
      "CloudWatch Timeline",
    ],
    endpointsOrTools: [
      "SQS task: extract_facts",
      "SQS task: crawl_references",
      "GET /api/traces (filtered)",
      "GET /api/ingestion-jobs",
    ],
    securityNote: "Bounded active crawl caps and per-user ownership checks; CloudWatch timeline merges BFF, AgentCore, and Lambda logs.",
  },

  // Model & Embedding APIs
  {
    id: "decision_model",
    zone: "models",
    title: "gemini-decision-2",
    subtitle: "Gatekeeper · Router · Verifier",
    badge: "Fast Decision",
    icon: "router",
    x: 888,
    y: 78,
    width: 234,
    height: 104,
    description:
      "Low-latency specialist decision model executing three critical control planes: Ingestion Gatekeeper, Query Complexity Router, and Post-Answer / Fact Multimodal Claim Verifier.",
    techStack: ["gemini-decision-2", "Structured JSON Output", "Multimodal Audit"],
    endpointsOrTools: ["gate_ingestion()", "route_query()", "verify_claims()", "verify_fact()"],
    securityNote: "Prevents off-topic spam ingestion and audits every answer & feed fact against source PDFs.",
  },
  {
    id: "vlm",
    zone: "models",
    title: "Multimodal VLM",
    subtitle: "Muse Ember / Nemotron / Gemini 4",
    badge: "Reasoning",
    icon: "spark",
    x: 888,
    y: 222,
    width: 234,
    height: 104,
    description:
      "Primary vision-language reasoning engine powering the Main Agent. Reads raw PDF pages, scientific posters, charts, and user-attached screenshots with selectable OpenRouter or Gemini models.",
    techStack: ["Muse Ember 1.1", "Nemotron 3.5 Super VL", "Gemini 4 Neon", "Tool Calling"],
    endpointsOrTools: ["Streaming Thinking", "Tool Invocation", "Structured Answer Synthesis"],
    securityNote: "Grounded in retrieved papers and audited by post-answer claim verification.",
  },
  {
    id: "embed_model",
    zone: "models",
    title: "Multimodal Embedder",
    subtitle: "2048-d Text & Figure Vectors",
    badge: "Embeddings",
    icon: "vector",
    x: 888,
    y: 366,
    width: 234,
    height: 104,
    description:
      "Produces 2048-dimensional multimodal vectors for paper profiles, non-reference text chunks, extracted figure images, and normalized cached queries.",
    techStack: ["2048-d COSINE", "Parallel Batch Embed", "Normalized Query Cache", "Skip Reference Chunks"],
    endpointsOrTools: ["embed_text()", "embed_multimodal_figure()", "embed_query()"],
    securityNote: "API keys injected via AWS Secrets Manager; skips noisy reference bibliography chunks by default.",
  },
  {
    id: "reranker",
    zone: "models",
    title: "Cohere Rerank v3.5",
    subtitle: "Bedrock · Gemma/Gemini Fallback",
    badge: "Precision",
    icon: "rank",
    x: 888,
    y: 510,
    width: 234,
    height: 104,
    description:
      "Two-stage ChainedReranker: invokes Amazon Bedrock Cohere Rerank v3.5 (auto-routed to supported Bedrock region like eu-central-1) with automatic fallback to Gemma / Gemini embedding cosine rescoring (never mixing index spaces).",
    techStack: [
      "Amazon Bedrock Rerank",
      "cohere.rerank-v3-5:0",
      "Gemma / Gemini Fallback",
      "Pre-Boost Skip Margin",
    ],
    endpointsOrTools: ["ChainedReranker.rerank()", "BedrockReranker", "EmbeddingReranker"],
    securityNote: "Eliminates OpenRouter free-tier 429 outages with IAM-authenticated Bedrock primary and embedding fallback.",
  },
];

export const ARCH_NODES_BY_ID: Record<NodeId, ArchNode> = ARCH_NODES.reduce(
  (acc, node) => {
    acc[node.id] = node;
    return acc;
  },
  {} as Record<NodeId, ArchNode>
);

export const ARCH_EDGES: ArchEdge[] = [
  { id: "spa-cognito", from: "spa", to: "cognito", label: "PKCE OAuth2" },
  { id: "spa-waf", from: "spa", to: "waf_alb", label: "/api/* JWT + SSE" },
  { id: "spa-s3", from: "spa", to: "s3", label: "Direct PUT", dashed: true, curveOffset: { dx: -75, dy: 20 } },
  { id: "waf-bff", from: "waf_alb", to: "bff", label: "Forward" },
  { id: "bff-cognito", from: "bff", to: "cognito", label: "RS256 JWKS" },
  { id: "bff-runtime", from: "bff", to: "runtime", label: "IAM SigV4" },
  { id: "bff-s3", from: "bff", to: "s3", label: "Presign", curveOffset: { dx: -24, dy: 20 } },
  { id: "bff-ddb", from: "bff", to: "agent_ddb", label: "Direct Reads" },
  { id: "bff-traces", from: "bff", to: "traces_ddb", label: "Traces", curveOffset: { dx: 35, dy: 30 } },
  { id: "runtime-mcp", from: "runtime", to: "mcp_search", label: "MCP Tools" },
  { id: "runtime-s3", from: "runtime", to: "s3", label: "Staged Read", dashed: true, curveOffset: { dx: -30, dy: 45 } },
  { id: "runtime-ddb", from: "runtime", to: "agent_ddb", label: "Hybrid RAG & Save" },
  { id: "runtime-traces", from: "runtime", to: "traces_ddb", label: "Write Trace" },
  { id: "ddb-s3", from: "agent_ddb", to: "s3", label: "Offload >380 KB" },
  { id: "runtime-decision", from: "runtime", to: "decision_model", label: "Gate / Route / Verify" },
  { id: "runtime-vlm", from: "runtime", to: "vlm", label: "VLM Inference" },
  { id: "ddb-embed", from: "agent_ddb", to: "embed_model", label: "2048-d Vectors" },
  { id: "runtime-rerank", from: "runtime", to: "reranker", label: "RRF Rerank", curveOffset: { dx: -52, dy: 96 } },
];

export const SIMULATION_SCENARIOS: SimulationScenario[] = [
  {
    id: "login",
    title: "User Login & Session Security",
    shortTitle: "User Login",
    tagline: "Amazon Cognito OAuth 2.0 Authorization Code + PKCE, RS256 JWKS validation, and automatic expiry protection.",
    userAction: 'User clicks "Sign in" in the React SPA top bar',
    badge: "Auth & Edge",
    accentTone: "teal",
    steps: [
      {
        id: "login-1",
        title: "Generate PKCE Challenge in Browser",
        summary: "React SPA creates a 256-bit cryptographic verifier and SHA-256 challenge using Web Crypto API.",
        detail:
          "Before leaving the browser, auth.ts generates 32 random bytes as code_verifier, stores it in sessionStorage, and derives a Base64URL-encoded SHA-256 code_challenge so no client secret is ever shipped to the frontend.",
        protocol: "Web Crypto (S256)",
        latencyMs: 6,
        activeNodes: ["spa"],
        processingNodes: ["spa"],
        packets: [],
        payloadTitle: "Browser PKCE State (sessionStorage)",
        payload: `{
  "paper_qa_pkce_verifier": "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk",
  "code_challenge": "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM",
  "code_challenge_method": "S256"
}`,
        uiStateLabel: "Preparing secure sign-in...",
        uiStateDetail: "Redirecting to Amazon Cognito Hosted UI with PKCE S256 challenge",
        tone: "teal",
      },
      {
        id: "login-2",
        title: "Redirect to Cognito Hosted UI",
        summary: "Browser navigates to Cognito /oauth2/authorize with client_id, scopes, and PKCE challenge.",
        detail:
          "Amazon Cognito presents the sign-in / self-signup screen (with optional TOTP MFA). Credentials are verified directly by Cognito and never touch the SPA or Edge BFF.",
        protocol: "HTTPS OAuth 2.0",
        latencyMs: 140,
        activeNodes: ["spa", "cognito"],
        processingNodes: ["cognito"],
        packets: [
          {
            from: "spa",
            to: "cognito",
            protocol: "OAuth2 PKCE",
            label: "GET /oauth2/authorize",
            tone: "teal",
          },
        ],
        payloadTitle: "GET /oauth2/authorize",
        payload: `response_type=code
client_id=5k9v3m8n2p1q4r7s0t6u
redirect_uri=https://papers.example.com/
scope=openid+email+profile
code_challenge=E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM
code_challenge_method=S256`,
        uiStateLabel: "Cognito Hosted UI",
        uiStateDetail: "User enters email & password (or completes TOTP MFA)",
        tone: "teal",
      },
      {
        id: "login-3",
        title: "Authorization Code Callback",
        summary: "Cognito redirects back to the SPA with a single-use authorization code.",
        detail:
          "Upon successful authentication, Cognito redirects to the SPA callback URL with ?code=.... The SPA strips the query string from history via replaceState so the code is never leaked.",
        protocol: "HTTPS Redirect",
        latencyMs: 85,
        activeNodes: ["cognito", "spa"],
        packets: [
          {
            from: "cognito",
            to: "spa",
            protocol: "302 Callback",
            label: "?code=9c4f...e81a",
            tone: "green",
          },
        ],
        payloadTitle: "Callback URL",
        payload: `https://papers.example.com/?code=9c4f21ab-8d3e-41f0-b6c2-7a09f8e81a`,
        uiStateLabel: "Completing sign-in...",
        uiStateDetail: "handleOAuthCallback() captured one-time code",
        tone: "green",
      },
      {
        id: "login-4",
        title: "Exchange Code + Verifier for RS256 JWT",
        summary: "SPA POSTs the authorization code and stored code_verifier to Cognito /oauth2/token.",
        detail:
          "Cognito hashes code_verifier, confirms it matches the original code_challenge, and mints a signed RS256 access_token JWT. The SPA decodes the exp claim and arms an automatic logout timer plus visibility/focus expiry guards.",
        protocol: "POST /oauth2/token",
        latencyMs: 112,
        activeNodes: ["spa", "cognito"],
        processingNodes: ["spa"],
        packets: [
          {
            from: "spa",
            to: "cognito",
            protocol: "PKCE Exchange",
            label: "code + verifier",
            tone: "teal",
          },
          {
            from: "cognito",
            to: "spa",
            protocol: "RS256 JWT",
            label: "access_token (exp 1h)",
            tone: "green",
            delay: 0.42,
          },
        ],
        payloadTitle: "Decoded JWT Claims & Auto-Logout Guard",
        payload: `{
  "sub": "a48b1c20-9f12-4e7a-b2d1-0091e2a3c4d5",
  "token_use": "access",
  "client_id": "5k9v3m8n2p1q4r7s0t6u",
  "exp": 1797100100,
  "auto_logout_skew_sec": 30
}`,
        uiStateLabel: "Authenticated",
        uiStateDetail: "JWT stored in sessionStorage · auto-logout timer armed",
        tone: "green",
      },
      {
        id: "login-5",
        title: "Authenticated Bootstrap Request via WAFv2 + ALB",
        summary: "SPA fetches the user's paper library and chat history with Bearer JWT.",
        detail:
          "The browser issues GET /api/papers with Authorization: Bearer <JWT>. AWS WAFv2 inspects the request against managed security rules and ALB forwards it to the ECS Fargate Edge BFF.",
        protocol: "HTTPS Bearer JWT",
        latencyMs: 28,
        activeNodes: ["spa", "waf_alb", "bff"],
        packets: [
          {
            from: "spa",
            to: "waf_alb",
            protocol: "HTTPS",
            label: "GET /api/papers",
            tone: "blue",
          },
          {
            from: "waf_alb",
            to: "bff",
            protocol: "WAF Passed",
            label: "Bearer JWT",
            tone: "blue",
            delay: 0.38,
          },
        ],
        payloadTitle: "HTTP Request Headers",
        payload: `GET /api/papers HTTP/2
Host: papers.example.com
Authorization: Bearer eyJraWQiOiJ...RS256...
X-Forwarded-Proto: https`,
        uiStateLabel: "Loading workspace...",
        uiStateDetail: "Request passed AWS WAFv2 & ALB to Edge BFF",
        tone: "blue",
      },
      {
        id: "login-6",
        title: "Cryptographic RS256 JWKS Verification",
        summary: "Edge BFF validates the JWT signature against Cognito's public JWKS endpoint.",
        detail:
          "Using cached JWKS keys from the Cognito User Pool, Edge BFF verifies the RS256 signature, issuer, token_use, and expiration. Any expired or tampered token immediately returns HTTP 401 and triggers SPA auto-logout.",
        protocol: "RS256 JWKS",
        latencyMs: 18,
        activeNodes: ["bff", "cognito"],
        processingNodes: ["bff"],
        packets: [
          {
            from: "bff",
            to: "cognito",
            protocol: "JWKS Check",
            label: "Verify kid + RS256",
            tone: "teal",
          },
        ],
        payloadTitle: "Edge BFF Auth Context",
        payload: `{
  "verified": true,
  "alg": "RS256",
  "jwks_cache": "HIT",
  "principal_sub": "a48b1c20-9f12-4e7a-b2d1-0091e2a3c4d5"
}`,
        uiStateLabel: "Identity verified",
        uiStateDetail: "BFF authorized request via Cognito RS256 JWKS",
        tone: "teal",
      },
      {
        id: "login-7",
        title: "Direct DynamoDB Library Read & Workspace Ready",
        summary: "Edge BFF reads paper metadata directly from AgentStorageTable and hydrates the SPA.",
        detail:
          "Because read-only catalog queries bypass AgentCore Runtime completely, the BFF queries AgentStorageTable in single-digit milliseconds and returns the library list directly to the React UI.",
        protocol: "DynamoDB Query",
        latencyMs: 34,
        activeNodes: ["bff", "agent_ddb", "spa"],
        packets: [
          {
            from: "bff",
            to: "agent_ddb",
            protocol: "Direct Read",
            label: "Query papers/catalog",
            tone: "green",
          },
          {
            from: "bff",
            to: "spa",
            protocol: "200 OK JSON",
            label: "12 papers + chats",
            tone: "green",
            delay: 0.42,
          },
        ],
        payloadTitle: "200 OK — Library Hydrated",
        payload: `{
  "papers": 12,
  "recent_chats": 4,
  "agentcore_invoked": false,
  "read_latency_ms": 11.4
}`,
        uiStateLabel: "Workspace ready",
        uiStateDetail: "12 papers loaded · Sign out button active in topbar",
        tone: "green",
      },
    ],
  },
  {
    id: "image_upload",
    title: "Image / Scientific Poster Upload",
    shortTitle: "Image Upload",
    tagline: "Direct presigned S3 upload bypassing ALB/WAF limits, multimodal VLM analysis, >380 KB S3 offload, and 2048-d visual indexing.",
    userAction: "User uploads a 2.4 MB research poster PNG (ablation_poster.png)",
    badge: "Multimodal Ingest",
    accentTone: "amber",
    steps: [
      {
        id: "img-1",
        title: "Request Presigned S3 Upload URL",
        summary: "SPA calls POST /api/papers/upload-url with filename and MIME type (image/png).",
        detail:
          "Instead of streaming multi-megabyte binary files through WAFv2 and ALB body limits, the SPA first requests a short-lived, single-object S3 presigned PUT URL from the Edge BFF.",
        protocol: "HTTPS JSON",
        latencyMs: 32,
        activeNodes: ["spa", "waf_alb", "bff"],
        packets: [
          {
            from: "spa",
            to: "waf_alb",
            protocol: "POST",
            label: "/api/papers/upload-url",
            tone: "blue",
          },
          {
            from: "waf_alb",
            to: "bff",
            protocol: "JWT Auth",
            label: "image/png (2.4 MB)",
            tone: "blue",
            delay: 0.35,
          },
        ],
        payloadTitle: "POST /api/papers/upload-url",
        payload: `{
  "filename": "ablation_poster.png",
  "content_type": "image/png",
  "size_bytes": 2481920
}`,
        uiStateLabel: "Preparing upload...",
        uiStateDetail: "Requesting presigned S3 upload URL from Edge BFF",
        tone: "blue",
      },
      {
        id: "img-2",
        title: "BFF Issues Scoped S3 Presigned PUT URL",
        summary: "Edge BFF signs a short-lived S3 URL targeting staging/<uuid>_ablation_poster.png.",
        detail:
          "Using its ECS task IAM role, BFF generates a SigV4 presigned PUT URL restricted to the exact S3 object key and Content-Type, and returns it to the SPA.",
        protocol: "S3 Presign",
        latencyMs: 18,
        activeNodes: ["bff", "s3", "spa"],
        packets: [
          {
            from: "bff",
            to: "s3",
            protocol: "IAM Sign",
            label: "staging/u9f2_poster.png",
            tone: "green",
          },
          {
            from: "bff",
            to: "spa",
            protocol: "200 OK",
            label: "presigned_url + s3_key",
            tone: "teal",
            delay: 0.4,
          },
        ],
        payloadTitle: "PresignedUploadResponse",
        payload: `{
  "s3_key": "staging/u9f2a8c1_ablation_poster.png",
  "upload_url": "https://papers-bucket.s3.amazonaws.com/staging/...?X-Amz-Signature=...",
  "expires_in": 300
}`,
        uiStateLabel: "Upload URL ready",
        uiStateDetail: "Uploading directly to Amazon S3 staging/ prefix",
        tone: "teal",
      },
      {
        id: "img-3",
        title: "Direct Browser PUT to Amazon S3",
        summary: "Browser streams the 2.4 MB PNG directly to S3 PapersBucket, bypassing WAF & ALB.",
        detail:
          "The React SPA uploads raw binary bytes directly to S3 over HTTPS. This avoids API Gateway / ALB payload caps and keeps ECS Fargate memory flat even under concurrent uploads.",
        protocol: "Direct S3 PUT",
        latencyMs: 260,
        activeNodes: ["spa", "s3"],
        processingNodes: ["s3"],
        packets: [
          {
            from: "spa",
            to: "s3",
            protocol: "Direct PUT",
            label: "2.4 MB image/png",
            tone: "amber",
          },
        ],
        payloadTitle: "PUT https://papers-bucket.s3.amazonaws.com/staging/...",
        payload: `Content-Type: image/png
Content-Length: 2481920
-> HTTP/1.1 200 OK
ETag: "8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c3d"`,
        uiStateLabel: "Uploaded to S3 (100%)",
        uiStateDetail: "Binary staged at s3://papers-bucket/staging/u9f2a8c1_ablation_poster.png",
        tone: "amber",
      },
      {
        id: "img-4",
        title: "Start Streaming Staged Ingestion (SSE + SigV4)",
        summary: "SPA opens POST /api/papers/ingest-staged/stream; BFF invokes AgentCore Runtime.",
        detail:
          "Edge BFF opens a Server-Sent Events stream back to the SPA and calls InvokeAgentRuntime over IAM SigV4 with action='ingest_staged' and the staged S3 key.",
        protocol: "SSE + IAM SigV4",
        latencyMs: 45,
        activeNodes: ["spa", "waf_alb", "bff", "runtime"],
        packets: [
          {
            from: "spa",
            to: "waf_alb",
            protocol: "SSE Stream",
            label: "ingest-staged/stream",
            tone: "blue",
          },
          {
            from: "waf_alb",
            to: "bff",
            protocol: "Forward",
            label: "s3_key",
            tone: "blue",
            delay: 0.22,
          },
          {
            from: "bff",
            to: "runtime",
            protocol: "IAM SigV4",
            label: "InvokeAgentRuntime",
            tone: "teal",
            delay: 0.44,
          },
        ],
        payloadTitle: "AgentCore Runtime Invocation",
        payload: `{
  "action": "ingest_staged",
  "s3_key": "staging/u9f2a8c1_ablation_poster.png",
  "filename": "ablation_poster.png",
  "content_type": "image/png"
}`,
        uiStateLabel: "AgentCore ingesting...",
        uiStateDetail: "SSE connected · Runtime pulling staged image from S3",
        tone: "teal",
      },
      {
        id: "img-5",
        title: "Fetch Staged Image & Run Ingestion Gatekeeper",
        summary: "Runtime reads the image from S3 and screens it with gemini-decision-2.",
        detail:
          "AgentCore Runtime loads the raw PNG bytes from S3 and calls gemini-decision-2 (Ingestion Gatekeeper) to verify that the image is a legitimate scientific poster, paper page, or research figure.",
        protocol: "S3 GET + Decision",
        latencyMs: 290,
        activeNodes: ["s3", "runtime", "decision_model"],
        processingNodes: ["decision_model"],
        packets: [
          {
            from: "s3",
            to: "runtime",
            protocol: "S3 GET",
            label: "2.4 MB PNG bytes",
            tone: "green",
          },
          {
            from: "runtime",
            to: "decision_model",
            protocol: "Gatekeeper",
            label: "Screen image relevance",
            tone: "amber",
            delay: 0.35,
          },
        ],
        payloadTitle: "gemini-decision-2 Gatekeeper Verdict",
        payload: `{
  "allow_ingestion": true,
  "document_kind": "scientific_poster_image",
  "confidence": 0.97,
  "reason": "Contains experimental methodology, ablation table, and citations."
}`,
        uiStateLabel: "Gatekeeper approved",
        uiStateDetail: "Verified as scientific poster (confidence 97%)",
        tone: "amber",
      },
      {
        id: "img-6",
        title: "Multimodal VLM Visual Inspection",
        summary: "Main Agent passes raw PNG pixels directly to the Multimodal VLM.",
        detail:
          "The VLM reads axes, error bars, equations, author affiliations, and sample sizes directly from the image pixels—no lossy OCR-only pipeline—and synthesizes structured metadata, findings, and rigor notes.",
        protocol: "Multimodal VLM",
        latencyMs: 1420,
        activeNodes: ["runtime", "vlm"],
        processingNodes: ["vlm"],
        packets: [
          {
            from: "runtime",
            to: "vlm",
            protocol: "Vision Block",
            label: "Raw PNG + paper-ingestion skill",
            tone: "amber",
          },
          {
            from: "vlm",
            to: "runtime",
            protocol: "Tool Call",
            label: "save_paper(title, findings...)",
            tone: "teal",
            delay: 0.45,
          },
        ],
        payloadTitle: "VLM Tool Call: save_paper(...)",
        payload: `{
  "title": "Sparse Attention Ablations on Long-Context Retrieval",
  "study_type": "Controlled Benchmark Experiment",
  "sample_size": "N = 12,400 queries across 6 corpora",
  "key_findings": [
    "Hybrid BM25+Vector improves Recall@10 by +18.4%",
    "Cross-encoder reranking cuts hallucination rate by 41%"
  ]
}`,
        uiStateLabel: "Extracting figures & findings...",
        uiStateDetail: "Multimodal VLM extracted structured metadata and quantitative results",
        tone: "amber",
      },
      {
        id: "img-7",
        title: "Persist via DynamoDBStorage + Auto S3 Offload",
        summary: "save_paper writes metadata & BM25 tokens to DynamoDB and auto-offloads >380 KB PNG to S3.",
        detail:
          "strands-dynamodb-storage persists paper metadata, extracted text chunks, and updates the BM25 lexical index (papers/catalog/lexical/). Because the 2.4 MB PNG exceeds DynamoDB's 380 KB threshold, it is transparently offloaded to S3 with a pointer.",
        protocol: "DynamoDB + S3 Offload",
        latencyMs: 165,
        activeNodes: ["runtime", "agent_ddb", "s3"],
        processingNodes: ["agent_ddb"],
        packets: [
          {
            from: "runtime",
            to: "agent_ddb",
            protocol: "PutItem",
            label: "Metadata + Chunks + BM25",
            tone: "green",
          },
          {
            from: "agent_ddb",
            to: "s3",
            protocol: "Auto Offload",
            label: ">380 KB raw PNG + figure",
            tone: "green",
            delay: 0.35,
          },
        ],
        payloadTitle: "AgentStorageTable Keys Written",
        payload: `pk="paper#p_8f21a" sk="meta"      -> 3.2 KB (inline DynamoDB)
pk="paper#p_8f21a" sk="raw_file"  -> S3 pointer (2.4 MB offloaded)
pk="papers/catalog/lexical/"      -> BM25 terms + version bump`,
        uiStateLabel: "Saving to library...",
        uiStateDetail: "Metadata & BM25 indexed · 2.4 MB raw image offloaded to S3",
        tone: "green",
      },
      {
        id: "img-8",
        title: "2048-d Multimodal Vector Indexing",
        summary: "DynamoDBMemoryStore embeds both text summary and visual figure via google/gemini-embedding-2.",
        detail:
          "Paper profile, text chunks, and the visual image are embedded into 2048-dimensional COSINE vectors via OpenRouter google/gemini-embedding-2 (with automatic text-only fallback on transient 503s) and indexed in AgentStorageTable.",
        protocol: "2048-d COSINE",
        latencyMs: 310,
        activeNodes: ["agent_ddb", "embed_model"],
        processingNodes: ["embed_model"],
        packets: [
          {
            from: "agent_ddb",
            to: "embed_model",
            protocol: "OpenRouter",
            label: "Text + PNG -> 2048-d",
            tone: "amber",
          },
          {
            from: "embed_model",
            to: "agent_ddb",
            protocol: "Vector Upsert",
            label: "COSINE Vector Index",
            tone: "green",
            delay: 0.45,
          },
        ],
        payloadTitle: "DynamoDBMemoryStore Vector Upsert",
        payload: `{
  "model": "google/gemini-embedding-2",
  "dimensions": 2048,
  "metric": "COSINE",
  "vectors_indexed": ["profile", "chunk_0", "visual_fig_1"]
}`,
        uiStateLabel: "Indexing 2048-d vectors...",
        uiStateDetail: "Multimodal embeddings stored in DynamoDBMemoryStore",
        tone: "green",
      },
      {
        id: "img-9",
        title: "Enqueue Async Fact Extraction & Stream Done",
        summary: "Runtime saves the trace, enqueues async SQS fact extraction, and streams paper_saved via SSE.",
        detail:
          "Instead of blocking upload completion for 2+ minutes, AgentCore enqueues an async extract_facts message to SQS (processed by the Lambda worker), persists the trace to SessionsTable, and streams paper_saved immediately to the SPA.",
        protocol: "SQS Async + SSE Done",
        latencyMs: 52,
        activeNodes: ["runtime", "traces_ddb", "bff", "spa"],
        packets: [
          {
            from: "runtime",
            to: "traces_ddb",
            protocol: "SQS + Trace",
            label: "extract_facts + Trace",
            tone: "slate",
          },
          {
            from: "runtime",
            to: "bff",
            protocol: "SSE Event",
            label: "paper_saved",
            tone: "teal",
            delay: 0.15,
          },
          {
            from: "bff",
            to: "spa",
            protocol: "SSE Stream",
            label: "Render Paper Card",
            tone: "green",
            delay: 0.42,
          },
        ],
        payloadTitle: "SSE Event: done",
        payload: `event: done
data: {
  "paper_id": "p_8f21a",
  "title": "Sparse Attention Ablations on Long-Context Retrieval",
  "visual_count": 1,
  "async_fact_extraction": "enqueued",
  "trace_id": "tr_9914c"
}`,
        uiStateLabel: "Poster ingested!",
        uiStateDetail: "Indexed in OpenSearch · verified facts extracting asynchronously",
        tone: "green",
      },
    ],
  },
  {
    id: "ask_question",
    title: "Ask a Question (OpenSearch Hybrid RAG & Cohere Rerank)",
    shortTitle: "Ask a Question",
    tagline: "Query routing, Amazon OpenSearch hybrid k-NN + BM25, Bedrock Cohere Rerank v3.5 (with Gemma/Gemini fallback), deep VLM reading, and claim verification.",
    userAction: 'User asks: "Are the retrieval gains causal or correlational, and what do the ablation plots show?"',
    badge: "Hybrid RAG Q&A",
    accentTone: "blue",
    steps: [
      {
        id: "ask-1",
        title: "Stream Question via WAFv2 & Edge BFF",
        summary: "SPA opens POST /api/invocations/stream with Bearer JWT, session_id, and optional attached images.",
        detail:
          "AWS WAFv2 + ALB forward the SSE stream (with 20s keepalives) to Edge BFF, which verifies the Cognito RS256 JWT and invokes Bedrock AgentCore Runtime over IAM SigV4.",
        protocol: "HTTPS SSE + SigV4",
        latencyMs: 42,
        activeNodes: ["spa", "waf_alb", "bff", "runtime"],
        packets: [
          {
            from: "spa",
            to: "waf_alb",
            protocol: "POST SSE",
            label: "/api/invocations/stream",
            tone: "blue",
          },
          {
            from: "waf_alb",
            to: "bff",
            protocol: "RS256 OK",
            label: "Question + scope",
            tone: "blue",
            delay: 0.22,
          },
          {
            from: "bff",
            to: "runtime",
            protocol: "IAM SigV4",
            label: "action: ask",
            tone: "teal",
            delay: 0.44,
          },
        ],
        payloadTitle: "POST /api/invocations/stream",
        payload: `{
  "session_id": "sess_72d1",
  "prompt": "Are the retrieval gains causal or correlational, and what do the ablation plots show?",
  "paper_ids": []
}`,
        uiStateLabel: "Thinking...",
        uiStateDetail: "SSE stream open · AgentCore Runtime invoked",
        tone: "blue",
      },
      {
        id: "ask-2",
        title: "Query Complexity Routing (gemini-decision-2)",
        summary: "gemini-decision-2 classifies the question and selects deep_multimodal_high_thinking.",
        detail:
          "Before running heavy VLM inference, gemini-decision-2 chooses one of four routes: metadata_only, single_paper_low_thinking, deep_multimodal_high_thinking, or web_research—saving cost on simple questions while unlocking full visual reasoning here.",
        protocol: "Decision Router",
        latencyMs: 118,
        activeNodes: ["runtime", "decision_model"],
        processingNodes: ["decision_model"],
        packets: [
          {
            from: "runtime",
            to: "decision_model",
            protocol: "route_query()",
            label: "Classify intent & budget",
            tone: "amber",
          },
        ],
        payloadTitle: "gemini-decision-2 Route Decision",
        payload: `{
  "route": "deep_multimodal_high_thinking",
  "thinking_budget": "high",
  "requires_visual_figures": true,
  "needs_web_search": false
}`,
        uiStateLabel: "Route: Deep Multimodal",
        uiStateDetail: "High thinking budget enabled for causal & visual analysis",
        tone: "amber",
      },
      {
        id: "ask-3",
        title: "Amazon OpenSearch Hybrid Search: BM25 + 2048-d k-NN",
        summary: "Runtime queries in-VPC Amazon OpenSearch 2.17 with SigV4-signed parallel BM25 + FAISS HNSW k-NN.",
        detail:
          "Instead of loading large BM25 snapshots into RAM, AgentCore signs an in-VPC HTTPS OpenSearch query combining BM25 lexical matching and 2048-d cosine k-NN with native paper_id pre-filtering and RRF fusion in under 60 ms.",
        protocol: "OpenSearch SigV4",
        latencyMs: 54,
        activeNodes: ["runtime", "agent_ddb", "embed_model"],
        processingNodes: ["agent_ddb", "embed_model"],
        packets: [
          {
            from: "runtime",
            to: "agent_ddb",
            protocol: "OpenSearch RRF",
            label: "Hybrid BM25 + k-NN",
            tone: "green",
          },
          {
            from: "agent_ddb",
            to: "embed_model",
            protocol: "Embed Query",
            label: "2048-d query vector",
            tone: "amber",
            delay: 0.1,
          },
          {
            from: "embed_model",
            to: "agent_ddb",
            protocol: "FAISS HNSW",
            label: "Top-24 hybrid hits",
            tone: "green",
            delay: 0.45,
          },
        ],
        payloadTitle: "Amazon OpenSearch Hybrid Search (RRF)",
        payload: `{
  "backend": "opensearch",
  "bm25_hits": 18,
  "knn_hits": 24,
  "deduplicated_union": 29,
  "opensearch_total_ms": 48.2
}`,
        uiStateLabel: "Searching OpenSearch (Hybrid RAG)...",
        uiStateDetail: "Sub-100ms in-VPC OpenSearch BM25 + 2048-d FAISS k-NN",
        tone: "green",
      },
      {
        id: "ask-4",
        title: "Cohere Rerank v3.5 (with Gemma/Gemini Fallback)",
        summary: "Pre-boost RRF candidates are re-scored by Amazon Bedrock Cohere Rerank v3.5, with automatic Gemma/Gemini embedding fallback.",
        detail:
          "ChainedReranker checks pre-boost RRF margin and invokes Bedrock cohere.rerank-v3-5:0 (auto-routed to eu-central-1 from eu-north-1). If Bedrock throttles or fails, it transparently falls back to Gemma/Gemini embedding cosine rescoring.",
        protocol: "Bedrock Rerank",
        latencyMs: 145,
        activeNodes: ["runtime", "reranker"],
        processingNodes: ["reranker"],
        packets: [
          {
            from: "runtime",
            to: "reranker",
            protocol: "Bedrock IAM",
            label: "Cohere v3.5 (29 docs)",
            tone: "amber",
          },
          {
            from: "reranker",
            to: "runtime",
            protocol: "Top-6 Ranked",
            label: "p_8f21a (0.96), p_3c10b (0.91)",
            tone: "teal",
            delay: 0.45,
          },
        ],
        payloadTitle: "ChainedReranker Top Passages",
        payload: `{
  "provider": "bedrock",
  "active_model": "cohere.rerank-v3-5:0",
  "fallback_model": "google/gemini-embedding-2",
  "fallback_used": false,
  "top_hits": [
    { "paper_id": "p_8f21a", "rrf": 0.032, "rerank_score": 0.964 },
    { "paper_id": "p_3c10b", "rrf": 0.029, "rerank_score": 0.912 }
  ]
}`,
        uiStateLabel: "Reranked top evidence",
        uiStateDetail: "Bedrock Cohere Rerank v3.5 selected 2 primary papers",
        tone: "amber",
      },
      {
        id: "ask-5",
        title: "Direct Multimodal Reading (read_paper)",
        summary: "VLM invokes read_paper(paper_id) to inspect full PDF pages and extracted ablation plots.",
        detail:
          "Rather than relying solely on text snippets, the Main Agent calls read_paper('p_8f21a'). AgentStorageTable resolves the >380 KB S3 pointer and feeds raw PDF/figure images straight into the VLM's vision window.",
        protocol: "Tool: read_paper",
        latencyMs: 210,
        activeNodes: ["vlm", "runtime", "agent_ddb", "s3"],
        processingNodes: ["runtime"],
        packets: [
          {
            from: "vlm",
            to: "runtime",
            protocol: "Tool Call",
            label: "read_paper('p_8f21a')",
            tone: "amber",
          },
          {
            from: "runtime",
            to: "agent_ddb",
            protocol: "Load Doc",
            label: "Resolve S3 pointer",
            tone: "green",
            delay: 0.2,
          },
          {
            from: "s3",
            to: "runtime",
            protocol: "S3 GET",
            label: "Raw PDF + Fig 3 PNG",
            tone: "green",
            delay: 0.42,
          },
        ],
        payloadTitle: "Tool Execution: read_paper",
        payload: `{
  "tool": "read_paper",
  "paper_id": "p_8f21a",
  "visuals_attached": ["fig_3_ablation_curve.png"],
  "pages_loaded": 11
}`,
        uiStateLabel: "Reading full paper & figures...",
        uiStateDetail: "Tool running: read_paper('p_8f21a') + visual ablation chart",
        tone: "green",
      },
      {
        id: "ask-6",
        title: "VLM Synthesis & present_answer Card",
        summary: "Multimodal VLM streams thinking tokens and builds a structured plain-English answer card.",
        detail:
          "The VLM evaluates study design (controlled ablation vs observational), cites exact figure metrics, and calls present_answer(...) to emit the structured explanation, causal rating, limitations, and figure attachments.",
        protocol: "VLM + Tool Call",
        latencyMs: 1280,
        activeNodes: ["runtime", "vlm"],
        processingNodes: ["vlm"],
        packets: [
          {
            from: "runtime",
            to: "vlm",
            protocol: "Multimodal",
            label: "PDF + Fig 3 + Passages",
            tone: "amber",
          },
          {
            from: "vlm",
            to: "runtime",
            protocol: "present_answer",
            label: "Structured Answer + Rigor",
            tone: "teal",
            delay: 0.45,
          },
        ],
        payloadTitle: "present_answer(...) Payload",
        payload: `{
  "short_answer": "The gains are causal within a controlled ablation benchmark...",
  "evidence_strength": "strong_experimental",
  "causal_rating": "Controlled ablation (internal validity high; domain shift caveat)",
  "visual_ids": ["fig_3_ablation_curve"]
}`,
        uiStateLabel: "Drafting structured answer...",
        uiStateDetail: "Assembling plain-English summary, causal rating, and figure evidence",
        tone: "teal",
      },
      {
        id: "ask-7",
        title: "Post-Answer Multimodal Claim Verification",
        summary: "gemini-decision-2 audits every factual claim against the retrieved passages and figures.",
        detail:
          "Before finalizing the turn, gemini-decision-2 cross-checks numerical claims and causal statements against the source evidence, attaching a verification badge and flagging any unsupported extrapolations.",
        protocol: "Claim Verifier",
        latencyMs: 240,
        activeNodes: ["runtime", "decision_model"],
        processingNodes: ["decision_model"],
        packets: [
          {
            from: "runtime",
            to: "decision_model",
            protocol: "verify_claims()",
            label: "Audit claims vs Fig 3",
            tone: "amber",
          },
          {
            from: "decision_model",
            to: "runtime",
            protocol: "Verified",
            label: "5/5 claims grounded",
            tone: "green",
            delay: 0.45,
          },
        ],
        payloadTitle: "Claim Verification Result",
        payload: `{
  "status": "verified",
  "supported_claims": 5,
  "unsupported_claims": 0,
  "visual_grounding_checked": true
}`,
        uiStateLabel: "Verifying claims...",
        uiStateDetail: "gemini-decision-2 confirmed 5/5 claims grounded in paper & Fig 3",
        tone: "green",
      },
      {
        id: "ask-8",
        title: "Persist Trace & Stream Structured Answer to SPA",
        summary: "Runtime records the execution trace in SessionsTable and streams final SSE events to UI.",
        detail:
          "SessionsTable stores the full timeline (routing decision, hybrid RAG latencies, tool calls, claim verification). The React SPA renders the Answer Card, extracted Figure 3 gallery, and Observability trace link.",
        protocol: "Trace + SSE Done",
        latencyMs: 48,
        activeNodes: ["runtime", "traces_ddb", "bff", "spa"],
        packets: [
          {
            from: "runtime",
            to: "traces_ddb",
            protocol: "PutItem",
            label: "Trace + RAG telemetry",
            tone: "slate",
          },
          {
            from: "runtime",
            to: "bff",
            protocol: "SSE done",
            label: "structured_answer + visuals",
            tone: "teal",
            delay: 0.15,
          },
          {
            from: "bff",
            to: "spa",
            protocol: "SSE Stream",
            label: "Render Answer Card",
            tone: "green",
            delay: 0.42,
          },
        ],
        payloadTitle: "SSE Event: done",
        payload: `event: done
data: {
  "model_id": "gemini-4-neon",
  "decisions": { "route": "deep_multimodal_high_thinking", "verified": true },
  "visuals": [{ "asset_id": "fig_3_ablation_curve", "caption": "Recall@10 vs k" }]
}`,
        uiStateLabel: "Answer delivered",
        uiStateDetail: "Plain-English card, causal rigor badge & Fig 3 rendered",
        tone: "green",
      },
    ],
  },
  {
    id: "search_download",
    title: "Agent Searches & Downloads a Paper",
    shortTitle: "Search & Download Paper",
    tagline: "External academic discovery via paper-search-mcp, in-memory PDF download & preview, gatekeeper check, and live library indexing.",
    userAction: 'User asks: "Find and add the latest arXiv paper on Reciprocal Rank Fusion in hybrid RAG"',
    badge: "MCP Discovery",
    accentTone: "green",
    steps: [
      {
        id: "dl-1",
        title: "User Request Routed to AgentCore Runtime",
        summary: "SPA streams the discovery request through WAFv2 + Edge BFF to the Main Agent.",
        detail:
          "Edge BFF authenticates the Cognito JWT and invokes Bedrock AgentCore Runtime via IAM SigV4 with SSE streaming enabled so every MCP search and download step appears live in the UI activity feed.",
        protocol: "SSE + IAM SigV4",
        latencyMs: 38,
        activeNodes: ["spa", "waf_alb", "bff", "runtime"],
        packets: [
          {
            from: "spa",
            to: "waf_alb",
            protocol: "POST SSE",
            label: "Find & add arXiv paper",
            tone: "blue",
          },
          {
            from: "waf_alb",
            to: "bff",
            protocol: "JWT OK",
            label: "Stream session",
            tone: "blue",
            delay: 0.22,
          },
          {
            from: "bff",
            to: "runtime",
            protocol: "IAM SigV4",
            label: "InvokeAgentRuntime",
            tone: "teal",
            delay: 0.44,
          },
        ],
        payloadTitle: "Invocation Payload",
        payload: `{
  "action": "ask",
  "question": "Find and add the latest arXiv paper on Reciprocal Rank Fusion in hybrid RAG"
}`,
        uiStateLabel: "Starting research agent...",
        uiStateDetail: "Connected to AgentCore Runtime via SSE",
        tone: "blue",
      },
      {
        id: "dl-2",
        title: "Route to External Research & Check Local Library",
        summary: "gemini-decision-2 selects web_research while MemoryManager confirms no local match.",
        detail:
          "The query router identifies an external paper discovery intent (web_research). A quick hybrid check against AgentStorageTable confirms the paper is not already in the user's library, preventing duplicates.",
        protocol: "Router + Local Check",
        latencyMs: 110,
        activeNodes: ["runtime", "decision_model", "agent_ddb"],
        processingNodes: ["decision_model"],
        packets: [
          {
            from: "runtime",
            to: "decision_model",
            protocol: "route_query()",
            label: "route: web_research",
            tone: "amber",
          },
          {
            from: "runtime",
            to: "agent_ddb",
            protocol: "Dedup Check",
            label: "Not in local catalog",
            tone: "slate",
            delay: 0.2,
          },
        ],
        payloadTitle: "Routing & Deduplication",
        payload: `{
  "route": "web_research",
  "local_library_hits": 0,
  "mcp_paper_search_enabled": true
}`,
        uiStateLabel: "Checking library & routing...",
        uiStateDetail: "Not in library yet · activating academic search MCP",
        tone: "amber",
      },
      {
        id: "dl-3",
        title: "Query Academic Databases via paper-search-mcp",
        summary: "VLM invokes paper_search_search_arxiv & paper_search_search_semantic through MCPClient.",
        detail:
          "Strands MCPClient routes the prefixed tool call to openags/paper-search-mcp. ToolFilters enforce a curated read-only allowlist (arXiv, PubMed, Semantic Scholar, OpenAlex, Crossref) and unconditionally block download_scihub.",
        protocol: "MCP stdio / HTTP",
        latencyMs: 420,
        activeNodes: ["vlm", "runtime", "mcp_search"],
        processingNodes: ["mcp_search"],
        packets: [
          {
            from: "vlm",
            to: "runtime",
            protocol: "Tool Call",
            label: "paper_search_search_arxiv",
            tone: "amber",
          },
          {
            from: "runtime",
            to: "mcp_search",
            protocol: "MCP JSON-RPC",
            label: 'query="reciprocal rank fusion RAG"',
            tone: "green",
            delay: 0.28,
          },
        ],
        payloadTitle: "MCP Tool Call (Filtered Allowlist)",
        payload: `{
  "tool": "paper_search_search_arxiv",
  "arguments": { "query": "reciprocal rank fusion hybrid RAG", "max_results": 5 },
  "blocked_tools": ["download_scihub"]
}`,
        uiStateLabel: "Searching arXiv & Semantic Scholar...",
        uiStateDetail: "MCP tool running: paper_search_search_arxiv",
        tone: "green",
      },
      {
        id: "dl-4",
        title: "Receive Candidate Papers & Open-Access PDF URLs",
        summary: "paper-search-mcp returns ranked candidate papers with DOIs, abstracts, and PDF links.",
        detail:
          "The MCP server returns structured metadata for 5 matching preprints. The VLM inspects titles, publication dates, and abstracts to select the highest-relevance open-access PDF.",
        protocol: "MCP Response",
        latencyMs: 95,
        activeNodes: ["mcp_search", "runtime", "vlm"],
        packets: [
          {
            from: "mcp_search",
            to: "runtime",
            protocol: "MCP Result",
            label: "5 arXiv candidates",
            tone: "green",
          },
          {
            from: "runtime",
            to: "vlm",
            protocol: "Tool Result",
            label: "Select arXiv:2603.11402",
            tone: "teal",
            delay: 0.4,
          },
        ],
        payloadTitle: "Selected Candidate",
        payload: `{
  "arxiv_id": "2603.11402",
  "title": "Calibrated Reciprocal Rank Fusion for Multimodal Hybrid RAG",
  "pdf_url": "https://arxiv.org/pdf/2603.11402.pdf",
  "year": 2026
}`,
        uiStateLabel: "Found matching paper",
        uiStateDetail: "Selected arXiv:2603.11402 · downloading PDF...",
        tone: "green",
      },
      {
        id: "dl-5",
        title: "Download & Parse PDF In-Memory (download_and_preview_paper)",
        summary: "Agent downloads raw PDF bytes into memory, extracts structure via PyMuPDF, and previews it.",
        detail:
          "Unlike disk-writing MCP tools, download_and_preview_paper fetches the PDF safely into memory, extracts embedded figures & page structure with PyMuPDF, and hands the raw PDF document block directly to the VLM.",
        protocol: "HTTP PDF + PyMuPDF",
        latencyMs: 540,
        activeNodes: ["runtime", "mcp_search", "vlm"],
        processingNodes: ["runtime"],
        packets: [
          {
            from: "mcp_search",
            to: "runtime",
            protocol: "HTTPS GET",
            label: "1.9 MB PDF (14 pages)",
            tone: "blue",
          },
          {
            from: "runtime",
            to: "vlm",
            protocol: "PDF Doc Block",
            label: "Raw PDF + 4 figures",
            tone: "amber",
            delay: 0.42,
          },
        ],
        payloadTitle: "download_and_preview_paper Result",
        payload: `{
  "downloaded": true,
  "method": "pdf",
  "bytes": 1942810,
  "estimated_pages": 14,
  "has_raw_pdf": true,
  "extracted_figures": 4
}`,
        uiStateLabel: "Downloading & reading PDF...",
        uiStateDetail: "1.9 MB PDF parsed (14 pages, 4 extracted figures)",
        tone: "blue",
      },
      {
        id: "dl-6",
        title: "Gatekeeper Screening & VLM Deep Analysis",
        summary: "gemini-decision-2 validates the downloaded paper while VLM extracts findings and study rigor.",
        detail:
          "The downloaded PDF passes the ingestion gatekeeper and is evaluated by the Multimodal VLM, which extracts authors, methodology, sample size, key findings, limitations, and figure descriptions.",
        protocol: "Gatekeeper + VLM",
        latencyMs: 980,
        activeNodes: ["runtime", "decision_model", "vlm"],
        processingNodes: ["vlm", "decision_model"],
        packets: [
          {
            from: "runtime",
            to: "decision_model",
            protocol: "Gatekeeper",
            label: "Validate downloaded PDF",
            tone: "amber",
          },
          {
            from: "vlm",
            to: "runtime",
            protocol: "Tool Call",
            label: "save_paper(title, summary...)",
            tone: "teal",
            delay: 0.35,
          },
        ],
        payloadTitle: "VLM Analysis Complete",
        payload: `{
  "gatekeeper": "approved",
  "title": "Calibrated Reciprocal Rank Fusion for Multimodal Hybrid RAG",
  "sections": ["Abstract", "Method", "Benchmarks", "Ablations", "Limitations"],
  "study_type": "Multi-Benchmark Empirical Evaluation"
}`,
        uiStateLabel: "Analyzing downloaded paper...",
        uiStateDetail: "Gatekeeper passed · VLM extracted findings & 4 figures",
        tone: "amber",
      },
      {
        id: "dl-7",
        title: "Persist PDF, Chunks, Figures & 2048-d Vectors",
        summary: "save_paper writes to AgentStorageTable, offloads >380 KB PDF to S3, and indexes 2048-d vectors.",
        detail:
          "DynamoDBStorage stores metadata, overlapping text chunks, and updates the BM25 lexical index, offloading the 1.9 MB PDF and 4 figure PNGs to S3. Simultaneously, google/gemini-embedding-2 indexes 2048-d multimodal vectors in DynamoDBMemoryStore.",
        protocol: "DDB + S3 + Embeddings",
        latencyMs: 390,
        activeNodes: ["runtime", "agent_ddb", "s3", "embed_model"],
        processingNodes: ["agent_ddb", "embed_model"],
        packets: [
          {
            from: "runtime",
            to: "agent_ddb",
            protocol: "save_paper",
            label: "Chunks + BM25 Index",
            tone: "green",
          },
          {
            from: "agent_ddb",
            to: "s3",
            protocol: "Offload >380 KB",
            label: "1.9 MB PDF + 4 PNGs",
            tone: "green",
            delay: 0.25,
          },
          {
            from: "agent_ddb",
            to: "embed_model",
            protocol: "2048-d Embed",
            label: "28 chunks + 4 figures",
            tone: "amber",
            delay: 0.32,
          },
        ],
        payloadTitle: "Library Persistence Summary",
        payload: `{
  "paper_id": "p_2603_11402",
  "s3_offloaded_objects": 5,
  "bm25_tokens_indexed": 6420,
  "vectors_indexed_2048d": 33
}`,
        uiStateLabel: "Saved to Paper Library",
        uiStateDetail: "PDF, 4 figures, BM25 & 33 multimodal vectors indexed",
        tone: "green",
      },
      {
        id: "dl-8",
        title: "Record Execution Trace & Stream Final Answer",
        summary: "Trace saved to SessionsTable; SPA displays the live summary and newly added library paper.",
        detail:
          "SessionsTable logs every MCP query, download latency, gatekeeper check, and storage write. The React SPA updates the paper count badge and renders the structured plain-English summary with clickable figure previews.",
        protocol: "Trace + SSE Done",
        latencyMs: 55,
        activeNodes: ["runtime", "traces_ddb", "bff", "spa"],
        packets: [
          {
            from: "runtime",
            to: "traces_ddb",
            protocol: "PutItem",
            label: "MCP + Ingest Trace",
            tone: "slate",
          },
          {
            from: "runtime",
            to: "bff",
            protocol: "SSE done",
            label: "Paper saved + Answer",
            tone: "teal",
            delay: 0.15,
          },
          {
            from: "bff",
            to: "spa",
            protocol: "SSE Stream",
            label: "Update Library + Chat",
            tone: "green",
            delay: 0.42,
          },
        ],
        payloadTitle: "SSE Event: done",
        payload: `{
  "paper_id": "p_2603_11402",
  "status": "saved_and_answered",
  "tools_used": ["paper_search_search_arxiv", "download_and_preview_paper", "save_paper", "present_answer"]
}`,
        uiStateLabel: "Paper added & summarized",
        uiStateDetail: "arXiv:2603.11402 is now searchable in Papers & rag_evals",
        tone: "green",
      },
    ],
  },
];
