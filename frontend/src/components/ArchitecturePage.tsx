import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ARCH_CANVAS_HEIGHT,
  ARCH_CANVAS_WIDTH,
  ARCH_EDGES,
  ARCH_NODES,
  ARCH_NODES_BY_ID,
  ARCH_ZONES,
  ArchEdge,
  ArchNode,
  NodeId,
  PacketTone,
  SIMULATION_SCENARIOS,
  ScenarioId,
  SimulationStep,
  StepPacket,
} from "../lib/architectureSimulations";

interface Point {
  x: number;
  y: number;
}

interface CurveGeometry {
  start: Point;
  control: Point;
  end: Point;
  pathD: string;
  midpoint: Point;
}

const TONE_HEX: Record<PacketTone, { stroke: string; fill: string; soft: string; text: string }> = {
  teal: { stroke: "#141413", fill: "#141413", soft: "#efede8", text: "#141413" },
  blue: { stroke: "#36495c", fill: "#36495c", soft: "#eff3f6", text: "#36495c" },
  amber: { stroke: "#8c562c", fill: "#8c562c", soft: "#f8f2eb", text: "#8c562c" },
  green: { stroke: "#2d5a43", fill: "#2d5a43", soft: "#eef4f0", text: "#2d5a43" },
  crimson: { stroke: "#8e2c32", fill: "#8e2c32", soft: "#faf0f1", text: "#8e2c32" },
  slate: { stroke: "#5c5952", fill: "#5c5952", soft: "#f1efe9", text: "#484641" },
};

const BASE_STEP_DURATION_MS = 3200;

function getNodeCenter(node: ArchNode): Point {
  return {
    x: node.x + node.width / 2,
    y: node.y + node.height / 2,
  };
}

function getBoundaryAnchor(from: ArchNode, toCenter: Point): Point {
  const cx = from.x + from.width / 2;
  const cy = from.y + from.height / 2;
  const dx = toCenter.x - cx;
  const dy = toCenter.y - cy;

  if (Math.abs(dx) < 1 && Math.abs(dy) < 1) {
    return { x: cx, y: cy };
  }

  const halfW = from.width / 2;
  const halfH = from.height / 2;
  const scaleX = dx !== 0 ? halfW / Math.abs(dx) : Number.POSITIVE_INFINITY;
  const scaleY = dy !== 0 ? halfH / Math.abs(dy) : Number.POSITIVE_INFINITY;
  const scale = Math.min(scaleX, scaleY);

  return {
    x: cx + dx * scale,
    y: cy + dy * scale,
  };
}

function buildCurveGeometry(
  fromId: NodeId,
  toId: NodeId,
  curveOffset?: { dx: number; dy: number }
): CurveGeometry {
  const fromNode = ARCH_NODES_BY_ID[fromId];
  const toNode = ARCH_NODES_BY_ID[toId];
  const fromCenter = getNodeCenter(fromNode);
  const toCenter = getNodeCenter(toNode);

  const start = getBoundaryAnchor(fromNode, toCenter);
  const end = getBoundaryAnchor(toNode, fromCenter);

  const midX = (start.x + end.x) / 2;
  const midY = (start.y + end.y) / 2;

  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const dist = Math.hypot(dx, dy) || 1;
  const nx = -dy / dist;
  const ny = dx / dist;

  // Subtle default curve so bidirectional or adjacent links stay legible
  const defaultBend = Math.min(18, dist * 0.06);
  const cx = midX + nx * defaultBend + (curveOffset?.dx ?? 0);
  const cy = midY + ny * defaultBend + (curveOffset?.dy ?? 0);

  const control = { x: cx, y: cy };
  const pathD = `M ${start.x.toFixed(1)} ${start.y.toFixed(1)} Q ${control.x.toFixed(1)} ${control.y.toFixed(1)} ${end.x.toFixed(1)} ${end.y.toFixed(1)}`;
  const midpoint = evalQuadBezier(start, control, end, 0.5);

  return { start, control, end, pathD, midpoint };
}

function evalQuadBezier(p0: Point, p1: Point, p2: Point, t: number): Point {
  const u = 1 - t;
  return {
    x: u * u * p0.x + 2 * u * t * p1.x + t * t * p2.x,
    y: u * u * p0.y + 2 * u * t * p1.y + t * t * p2.y,
  };
}

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function findMatchingEdge(from: NodeId, to: NodeId): ArchEdge | undefined {
  return ARCH_EDGES.find(
    (edge) =>
      (edge.from === from && edge.to === to) || (edge.from === to && edge.to === from)
  );
}

function getPacketCurve(packet: StepPacket): CurveGeometry {
  const edge = findMatchingEdge(packet.from, packet.to);
  if (edge) {
    // Preserve curve offset direction so reverse packets travel along the same corridor
    const offset = edge.curveOffset
      ? edge.from === packet.from
        ? edge.curveOffset
        : { dx: edge.curveOffset.dx, dy: edge.curveOffset.dy }
      : undefined;
    return buildCurveGeometry(packet.from, packet.to, offset);
  }
  return buildCurveGeometry(packet.from, packet.to, { dx: 0, dy: -28 });
}

function NodeIcon({ icon, color }: { icon: ArchNode["icon"]; color: string }) {
  const common = {
    width: 17,
    height: 17,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: color,
    strokeWidth: 1.9,
    strokeLinecap: "round" as const,
    strokeLinejoin: "round" as const,
  };

  switch (icon) {
    case "browser":
      return (
        <svg {...common}>
          <rect x="3" y="4" width="18" height="16" rx="2.5" />
          <path d="M3 9h18" />
          <circle cx="7" cy="6.5" r="0.6" fill={color} />
          <circle cx="10" cy="6.5" r="0.6" fill={color} />
        </svg>
      );
    case "shield_key":
      return (
        <svg {...common}>
          <path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6l7-3z" />
          <circle cx="12" cy="11" r="2" />
          <path d="M12 13v3" />
        </svg>
      );
    case "firewall":
      return (
        <svg {...common}>
          <rect x="3" y="5" width="18" height="14" rx="2" />
          <path d="M3 10h18M3 14h18M9 5v5M15 10v4M11 14v5" />
        </svg>
      );
    case "server":
      return (
        <svg {...common}>
          <rect x="3" y="4" width="18" height="6" rx="1.8" />
          <rect x="3" y="14" width="18" height="6" rx="1.8" />
          <circle cx="7" cy="7" r="0.8" fill={color} />
          <circle cx="7" cy="17" r="0.8" fill={color} />
        </svg>
      );
    case "cpu":
      return (
        <svg {...common}>
          <rect x="7" y="7" width="10" height="10" rx="2" />
          <path d="M9 3v4M15 3v4M9 17v4M15 17v4M3 9h4M3 15h4M17 9h4M17 15h4" />
        </svg>
      );
    case "globe":
      return (
        <svg {...common}>
          <circle cx="12" cy="12" r="9" />
          <path d="M3 12h18M12 3a13.5 13.5 0 0 1 0 18M12 3a13.5 13.5 0 0 0 0 18" />
        </svg>
      );
    case "bucket":
      return (
        <svg {...common}>
          <ellipse cx="12" cy="6" rx="7" ry="2.8" />
          <path d="M5 6l1.5 11.5C6.8 19 9.1 20 12 20s5.2-1 5.5-2.5L19 6" />
        </svg>
      );
    case "database":
      return (
        <svg {...common}>
          <ellipse cx="12" cy="5.5" rx="7.5" ry="2.6" />
          <path d="M4.5 5.5v13c0 1.4 3.4 2.6 7.5 2.6s7.5-1.2 7.5-2.6v-13" />
          <path d="M4.5 12c0 1.4 3.4 2.6 7.5 2.6s7.5-1.2 7.5-2.6" />
        </svg>
      );
    case "trace":
      return (
        <svg {...common}>
          <path d="M4 12h3l2.2-6 4.2 12 2.4-6H20" />
        </svg>
      );
    case "router":
      return (
        <svg {...common}>
          <circle cx="5" cy="12" r="2.2" />
          <circle cx="19" cy="6" r="2.2" />
          <circle cx="19" cy="18" r="2.2" />
          <path d="M7.2 11.2L16.8 6.8M7.2 12.8l9.6 4.4" />
        </svg>
      );
    case "spark":
      return (
        <svg {...common}>
          <path d="M12 3l2.4 6.6L21 12l-6.6 2.4L12 21l-2.4-6.6L3 12l6.6-2.4L12 3z" />
        </svg>
      );
    case "vector":
      return (
        <svg {...common}>
          <circle cx="6" cy="18" r="2" />
          <circle cx="18" cy="6" r="2" />
          <circle cx="17" cy="17" r="2" />
          <path d="M7.6 16.4L16.4 7.6M8 17.7l7-.5M17.7 8l-.5 7" />
        </svg>
      );
    case "rank":
      return (
        <svg {...common}>
          <path d="M4 7h10M4 12h14M4 17h7" />
          <path d="M18 14l2 2 2-2M20 10v6" />
        </svg>
      );
  }
}

function formatLatency(ms: number): string {
  if (ms >= 1000) {
    return `${(ms / 1000).toFixed(2)} s`;
  }
  return `${Math.round(ms)} ms`;
}

export function ArchitecturePage() {
  const [scenarioId, setScenarioId] = useState<ScenarioId>("ask_question");
  const [stepIndex, setStepIndex] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const [loopEnabled, setLoopEnabled] = useState<boolean>(true);
  const [speed, setSpeed] = useState<number>(1);
  const [stepProgress, setStepProgress] = useState<number>(0);
  const [selectedNodeId, setSelectedNodeId] = useState<NodeId | null>(null);
  const [inspectorTab, setInspectorTab] = useState<"trace" | "node">("trace");

  const scenario = useMemo(
    () => SIMULATION_SCENARIOS.find((s) => s.id === scenarioId) ?? SIMULATION_SCENARIOS[0],
    [scenarioId]
  );

  const currentStep: SimulationStep = scenario.steps[stepIndex] ?? scenario.steps[0];

  const totalScenarioLatencyMs = useMemo(
    () => scenario.steps.reduce((sum, st) => sum + st.latencyMs, 0),
    [scenario]
  );

  const cumulativeLatencyMs = useMemo(() => {
    let total = 0;
    for (let i = 0; i < stepIndex; i++) {
      total += scenario.steps[i].latencyMs;
    }
    return total + currentStep.latencyMs * Math.min(1, stepProgress);
  }, [scenario, stepIndex, currentStep, stepProgress]);

  const edgeGeometries = useMemo(
    () =>
      ARCH_EDGES.map((edge) => ({
        edge,
        geom: buildCurveGeometry(edge.from, edge.to, edge.curveOffset),
      })),
    []
  );

  // Track which nodes have already been visited up to the current step
  const visitedNodes = useMemo(() => {
    const visited = new Set<NodeId>();
    for (let i = 0; i < stepIndex; i++) {
      for (const n of scenario.steps[i].activeNodes) {
        visited.add(n);
      }
    }
    return visited;
  }, [scenario, stepIndex]);

  // Animation loop via requestAnimationFrame
  const lastFrameRef = useRef<number | null>(null);
  const progressRef = useRef<number>(0);

  useEffect(() => {
    progressRef.current = stepProgress;
  }, [stepProgress]);

  useEffect(() => {
    if (!isPlaying) {
      lastFrameRef.current = null;
      return;
    }

    let rafId = 0;
    const tick = (now: number) => {
      if (lastFrameRef.current === null) {
        lastFrameRef.current = now;
      }
      const deltaMs = Math.min(now - lastFrameRef.current, 100);
      lastFrameRef.current = now;

      const stepDuration = BASE_STEP_DURATION_MS / speed;
      const nextProgress = progressRef.current + deltaMs / stepDuration;

      if (nextProgress >= 1) {
        if (stepIndex < scenario.steps.length - 1) {
          progressRef.current = 0;
          setStepProgress(0);
          setStepIndex((prev) => Math.min(prev + 1, scenario.steps.length - 1));
        } else if (loopEnabled) {
          progressRef.current = 0;
          setStepProgress(0);
          setStepIndex(0);
        } else {
          progressRef.current = 1;
          setStepProgress(1);
          setIsPlaying(false);
          return;
        }
      } else {
        progressRef.current = nextProgress;
        setStepProgress(nextProgress);
      }

      rafId = window.requestAnimationFrame(tick);
    };

    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
      lastFrameRef.current = null;
    };
  }, [isPlaying, speed, stepIndex, scenario.steps.length, loopEnabled]);

  const handleSelectScenario = useCallback((id: ScenarioId) => {
    setScenarioId(id);
    setStepIndex(0);
    setStepProgress(0);
    progressRef.current = 0;
    setIsPlaying(true);
    setInspectorTab("trace");
  }, []);

  const handleJumpStep = useCallback((idx: number) => {
    setStepIndex(idx);
    setStepProgress(0.55);
    progressRef.current = 0.55;
    setInspectorTab("trace");
  }, []);

  const handleStepPrev = useCallback(() => {
    setIsPlaying(false);
    setStepIndex((prev) => Math.max(0, prev - 1));
    setStepProgress(0.55);
    progressRef.current = 0.55;
  }, []);

  const handleStepNext = useCallback(() => {
    setIsPlaying(false);
    setStepIndex((prev) => Math.min(scenario.steps.length - 1, prev + 1));
    setStepProgress(0.55);
    progressRef.current = 0.55;
  }, [scenario.steps.length]);

  const handleRestart = useCallback(() => {
    setStepIndex(0);
    setStepProgress(0);
    progressRef.current = 0;
    setIsPlaying(true);
  }, []);

  const inspectorRef = useRef<HTMLElement | null>(null);

  const handleSelectNode = useCallback((nodeId: NodeId) => {
    setSelectedNodeId(nodeId);
    setInspectorTab("node");
    if (typeof window !== "undefined" && window.innerWidth <= 1220) {
      window.setTimeout(() => {
        inspectorRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 40);
    }
  }, []);

  // Keyboard shortcuts: Space to play/pause, Left/Right arrows to step
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT")) {
        return;
      }
      if (e.code === "Space") {
        e.preventDefault();
        setIsPlaying((prev) => !prev);
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        handleStepNext();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        handleStepPrev();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleStepNext, handleStepPrev]);

  const activeNodeSet = useMemo(() => new Set(currentStep.activeNodes), [currentStep.activeNodes]);
  const processingNodeSet = useMemo(
    () => new Set(currentStep.processingNodes ?? []),
    [currentStep.processingNodes]
  );

  // Active packet geometries & live interpolated positions
  const animatedPackets = useMemo(() => {
    return currentStep.packets.map((pkt, idx) => {
      const geom = getPacketCurve(pkt);
      const delay = pkt.delay ?? 0;
      const span = Math.max(0.25, 0.88 - delay);
      const localRaw = (stepProgress - delay) / span;
      const localClamped = Math.max(0, Math.min(1, localRaw));
      const eased = easeInOutCubic(localClamped);
      const pos = evalQuadBezier(geom.start, geom.control, geom.end, eased);
      const trailPos1 = evalQuadBezier(geom.start, geom.control, geom.end, Math.max(0, eased - 0.06));
      const trailPos2 = evalQuadBezier(geom.start, geom.control, geom.end, Math.max(0, eased - 0.12));
      const visible = localRaw >= -0.02 && localRaw <= 1.15;
      const arrived = localRaw >= 0.88;
      return {
        key: `${currentStep.id}-pkt-${idx}`,
        packet: pkt,
        geom,
        pos,
        trailPos1,
        trailPos2,
        visible,
        arrived,
        localClamped,
        palette: TONE_HEX[pkt.tone],
      };
    });
  }, [currentStep, stepProgress]);

  const activeEdgeKeys = useMemo(() => {
    const map = new Map<string, PacketTone>();
    for (const pkt of currentStep.packets) {
      map.set(`${pkt.from}->${pkt.to}`, pkt.tone);
      map.set(`${pkt.to}->${pkt.from}`, pkt.tone);
    }
    return map;
  }, [currentStep.packets]);

  const selectedNode = selectedNodeId ? ARCH_NODES_BY_ID[selectedNodeId] : null;
  const scenariosUsingSelectedNode = useMemo(() => {
    if (!selectedNodeId) return [];
    return SIMULATION_SCENARIOS.filter((sc) =>
      sc.steps.some((st) => st.activeNodes.includes(selectedNodeId))
    );
  }, [selectedNodeId]);

  const activeTonePalette = TONE_HEX[currentStep.tone];

  return (
    <main className="arch-page" id="architecture-page">
      {/* Header & Scenario Picker */}
      <section className="arch-hero">
        <div className="arch-editorial-banner">
          <img
            src="/images/architecture-monolith.jpg"
            alt="Minimalist obsidian and travertine architectural monolith sculpture"
            className="arch-editorial-banner-img"
          />
          <div className="arch-editorial-banner-scrim" aria-hidden="true" />
          <div className="arch-editorial-banner-copy">
            <span className="editorial-kicker">
              Bedrock AgentCore · OpenSearch Hybrid RAG · Cohere Rerank v3.5
            </span>
            <h2 className="arch-page-title">System Architecture &amp; Live Flow Simulator</h2>
            <p className="arch-page-subtitle">
              Select a scenario below to animate live requests, Amazon OpenSearch hybrid k-NN +
              BM25 retrieval, Bedrock Cohere Rerank v3.5 with Gemma/Gemini fallback, S3 presigned
              uploads, and async SQS/Lambda fact extraction—or inspect any service node directly.
            </p>
          </div>
        </div>

        <div className="arch-scenario-grid" role="tablist" aria-label="Architecture simulation scenarios">
          {SIMULATION_SCENARIOS.map((sc) => {
            const isSelected = sc.id === scenarioId;
            const scTotalMs = sc.steps.reduce((acc, s) => acc + s.latencyMs, 0);
            const tone = TONE_HEX[sc.accentTone];
            return (
              <button
                key={sc.id}
                id={`scenario-btn-${sc.id}`}
                type="button"
                role="tab"
                aria-selected={isSelected}
                className={isSelected ? "arch-scenario-card active" : "arch-scenario-card"}
                onClick={() => handleSelectScenario(sc.id)}
              >
                <div className="arch-scenario-card-top">
                  <span
                    className="arch-scenario-badge"
                    style={{ background: tone.soft, color: tone.text }}
                  >
                    {sc.badge}
                  </span>
                  <span className="arch-scenario-meta">
                    {sc.steps.length} steps · {formatLatency(scTotalMs)}
                  </span>
                </div>
                <strong className="arch-scenario-title">{sc.shortTitle}</strong>
                <span className="arch-scenario-action">{sc.userAction}</span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Main Stage: Canvas + Synchronized Inspector */}
      <section className="arch-stage">
        {/* Left: Canvas + Transport Controls */}
        <div className="arch-canvas-column">
          {/* Live Client State Strip */}
          <div className="arch-live-strip">
            <div className="arch-live-left">
              <span
                className={isPlaying ? "arch-live-dot playing" : "arch-live-dot"}
                style={{ backgroundColor: activeTonePalette.fill }}
              />
              <div className="arch-live-text">
                <span className="arch-live-step-tag">
                  Step {stepIndex + 1} / {scenario.steps.length} · {currentStep.protocol}
                </span>
                <strong className="arch-live-title">{currentStep.title}</strong>
              </div>
            </div>
            <div className="arch-live-client-pill">
              <span className="arch-live-client-label">UI State</span>
              <span className="arch-live-client-value">{currentStep.uiStateLabel}</span>
              <span className="arch-live-clock" title="Cumulative simulated latency">
                {formatLatency(cumulativeLatencyMs)} / {formatLatency(totalScenarioLatencyMs)}
              </span>
            </div>
          </div>

          {/* Interactive SVG Architecture Canvas */}
          <div className="arch-svg-hint" aria-hidden="true">
            Swipe diagram horizontally · tap any service node to inspect
          </div>
          <div className="arch-svg-frame">
            <svg
              className="arch-svg"
              viewBox={`0 0 ${ARCH_CANVAS_WIDTH} ${ARCH_CANVAS_HEIGHT}`}
              role="img"
              aria-label={`Interactive system architecture diagram simulating ${scenario.title}`}
            >
              <defs>
                {(Object.keys(TONE_HEX) as PacketTone[]).map((tone) => (
                  <marker
                    key={tone}
                    id={`arrow-${tone}`}
                    viewBox="0 0 10 10"
                    refX="8"
                    refY="5"
                    markerWidth="6"
                    markerHeight="6"
                    orient="auto-start-reverse"
                  >
                    <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill={TONE_HEX[tone].stroke} />
                  </marker>
                ))}
                <marker
                  id="arrow-idle"
                  viewBox="0 0 10 10"
                  refX="8"
                  refY="5"
                  markerWidth="5"
                  markerHeight="5"
                  orient="auto-start-reverse"
                >
                  <path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="#b8b2a6" />
                </marker>
                <filter id="node-shadow" x="-10%" y="-10%" width="120%" height="125%">
                  <feDropShadow dx="0" dy="2" stdDeviation="3" floodColor="#181b20" floodOpacity="0.06" />
                </filter>
                <filter id="node-active-shadow" x="-15%" y="-15%" width="130%" height="135%">
                  <feDropShadow dx="0" dy="4" stdDeviation="6" floodColor="#141413" floodOpacity="0.16" />
                </filter>
              </defs>

              {/* Architectural Zones */}
              {ARCH_ZONES.map((zone) => (
                <g key={zone.id} className="arch-zone-group">
                  <rect
                    x={zone.x}
                    y={zone.y}
                    width={zone.width}
                    height={zone.height}
                    rx={14}
                    fill="#faf9f5"
                    stroke="#e6e2d8"
                    strokeWidth={1.2}
                  />
                  <rect
                    x={zone.x + 12}
                    y={zone.y + 12}
                    width={4}
                    height={28}
                    rx={2}
                    fill={zone.accent}
                    opacity={0.78}
                  />
                  <text
                    x={zone.x + 24}
                    y={zone.y + 25}
                    className="arch-zone-label"
                  >
                    {zone.label}
                  </text>
                  <text
                    x={zone.x + 24}
                    y={zone.y + 40}
                    className="arch-zone-sublabel"
                  >
                    {zone.sublabel}
                  </text>
                </g>
              ))}

              {/* Base Static Edges */}
              {edgeGeometries.map(({ edge, geom }) => {
                const activeTone = activeEdgeKeys.get(`${edge.from}->${edge.to}`);
                return (
                  <g key={edge.id}>
                    <path
                      d={geom.pathD}
                      fill="none"
                      stroke={activeTone ? TONE_HEX[activeTone].stroke : "#d4cfc3"}
                      strokeWidth={activeTone ? 2.1 : 1.35}
                      strokeOpacity={activeTone ? 0.36 : 0.72}
                      strokeDasharray={edge.dashed ? "5 4" : undefined}
                      markerEnd={activeTone ? undefined : "url(#arrow-idle)"}
                    />
                  </g>
                );
              })}

              {/* Active Step Animated Edge Paths */}
              {animatedPackets.map(({ key, geom, palette }) => (
                <path
                  key={`${key}-path`}
                  d={geom.pathD}
                  fill="none"
                  stroke={palette.stroke}
                  strokeWidth={2.6}
                  strokeDasharray="7 5"
                  className="arch-active-edge-flow"
                  markerEnd={`url(#arrow-${currentStep.tone})`}
                />
              ))}

              {/* Service Nodes */}
              {ARCH_NODES.map((node) => {
                const isActive = activeNodeSet.has(node.id);
                const isProcessing = processingNodeSet.has(node.id);
                const isVisited = visitedNodes.has(node.id) && !isActive;
                const isSelected = selectedNodeId === node.id;

                const strokeColor = isSelected
                  ? "#181b20"
                  : isActive
                    ? activeTonePalette.stroke
                    : isVisited
                      ? "#94b8b2"
                      : "#dcd7cc";

                const bgFill = isActive
                  ? "#ffffff"
                  : isVisited
                    ? "#fcfcfa"
                    : "#ffffff";

                const iconColor = isActive
                  ? activeTonePalette.stroke
                  : isSelected
                    ? "#181b20"
                    : "#4b5563";

                return (
                  <g
                    key={node.id}
                    id={`arch-node-${node.id}`}
                    className={`arch-node ${isActive ? "is-active" : ""} ${isSelected ? "is-selected" : ""}`}
                    onClick={() => handleSelectNode(node.id)}
                    role="button"
                    tabIndex={0}
                    aria-label={`${node.title}: ${node.subtitle}`}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        handleSelectNode(node.id);
                      }
                    }}
                  >
                    {/* Subtle pulsing halo when processing */}
                    {isProcessing && (
                      <rect
                        x={node.x - 5}
                        y={node.y - 5}
                        width={node.width + 10}
                        height={node.height + 10}
                        rx={14}
                        fill="none"
                        stroke={activeTonePalette.stroke}
                        strokeWidth={2}
                        className="arch-node-pulse-ring"
                      />
                    )}

                    <rect
                      x={node.x}
                      y={node.y}
                      width={node.width}
                      height={node.height}
                      rx={11}
                      fill={bgFill}
                      stroke={strokeColor}
                      strokeWidth={isActive || isSelected ? 2 : 1.2}
                      filter={isActive ? "url(#node-active-shadow)" : "url(#node-shadow)"}
                    />

                    {/* Top status accent strip */}
                    {isActive && (
                      <rect
                        x={node.x + 12}
                        y={node.y}
                        width={node.width - 24}
                        height={3}
                        rx={1.5}
                        fill={activeTonePalette.fill}
                      />
                    )}

                    {/* Icon container */}
                    <rect
                      x={node.x + 12}
                      y={node.y + 13}
                      width={30}
                      height={30}
                      rx={8}
                      fill={isActive ? activeTonePalette.soft : "#f4f2ec"}
                      stroke={isActive ? activeTonePalette.stroke : "#e6e2d8"}
                      strokeOpacity={isActive ? 0.35 : 1}
                    />
                    <g transform={`translate(${node.x + 18.5}, ${node.y + 19.5})`}>
                      <NodeIcon icon={node.icon} color={iconColor} />
                    </g>

                    {/* Badge */}
                    <rect
                      x={node.x + node.width - 78}
                      y={node.y + 13}
                      width={66}
                      height={18}
                      rx={9}
                      fill={isActive ? activeTonePalette.soft : "#f4f2ec"}
                    />
                    <text
                      x={node.x + node.width - 45}
                      y={node.y + 25}
                      textAnchor="middle"
                      className="arch-node-badge"
                      fill={isActive ? activeTonePalette.text : "#626a76"}
                    >
                      {node.badge}
                    </text>

                    {/* Title & Subtitle */}
                    <text x={node.x + 12} y={node.y + 62} className="arch-node-title">
                      {node.title}
                    </text>
                    <text x={node.x + 12} y={node.y + 78} className="arch-node-subtitle">
                      {node.subtitle}
                    </text>

                    {/* Status dot */}
                    {(isActive || isVisited) && (
                      <circle
                        cx={node.x + node.width - 14}
                        cy={node.y + node.height - 14}
                        r={4}
                        fill={isActive ? activeTonePalette.fill : "#15803d"}
                        opacity={isActive ? 1 : 0.65}
                      />
                    )}
                  </g>
                );
              })}

              {/* Animated Data Packets & Protocol Callouts */}
              {animatedPackets.map(({ key, packet, geom, pos, trailPos1, trailPos2, visible, arrived, localClamped, palette }, pktIdx) => {
                if (!visible) return null;
                const labelText = packet.label;
                const pillWidth = Math.max(82, Math.min(184, labelText.length * 6.4 + 18));
                // Stagger anchor position along the curve when multiple packets exist in the same step
                const totalPkts = animatedPackets.length;
                const anchorT = totalPkts === 1 ? 0.5 : 0.34 + (pktIdx / Math.max(1, totalPkts - 1)) * 0.32;
                const anchorPt = evalQuadBezier(geom.start, geom.control, geom.end, anchorT);
                const verticalNudge = totalPkts > 1 ? (pktIdx % 2 === 0 ? -19 : 19) : -18;
                const pillX = Math.max(10, Math.min(ARCH_CANVAS_WIDTH - pillWidth - 10, anchorPt.x - pillWidth / 2));
                const pillY = Math.max(12, Math.min(ARCH_CANVAS_HEIGHT - 28, anchorPt.y + verticalNudge - 11));
                const showPill = localClamped > 0.02;

                return (
                  <g key={key} className="arch-packet-group">
                    {/* Protocol pill along active route */}
                    {showPill && (
                      <g opacity={arrived ? 0.88 : 1}>
                        <rect
                          x={pillX}
                          y={pillY}
                          width={pillWidth}
                          height={21}
                          rx={10.5}
                          fill="#ffffff"
                          stroke={palette.stroke}
                          strokeWidth={1.25}
                          filter="url(#node-shadow)"
                        />
                        <text
                          x={pillX + pillWidth / 2}
                          y={pillY + 14}
                          textAnchor="middle"
                          className="arch-packet-pill-text"
                          fill={palette.text}
                        >
                          {labelText}
                        </text>
                      </g>
                    )}

                    {/* Trailing motion beads */}
                    <circle cx={trailPos2.x} cy={trailPos2.y} r={3.2} fill={palette.fill} opacity={0.22} />
                    <circle cx={trailPos1.x} cy={trailPos1.y} r={4.4} fill={palette.fill} opacity={0.45} />

                    {/* Main packet orb */}
                    <circle
                      cx={pos.x}
                      cy={pos.y}
                      r={7}
                      fill="#ffffff"
                      stroke={palette.stroke}
                      strokeWidth={2.5}
                    />
                    <circle cx={pos.x} cy={pos.y} r={3.2} fill={palette.fill} />

                    {/* Arrival ripple */}
                    {arrived && (
                      <circle
                        cx={geom.end.x}
                        cy={geom.end.y}
                        r={12}
                        fill="none"
                        stroke={palette.stroke}
                        strokeWidth={2}
                        opacity={0.45}
                      />
                    )}
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Playback & Timeline Scrubber */}
          <div className="arch-controls-bar">
            <div className="arch-transport-group">
              <button
                id="arch-btn-restart"
                type="button"
                className="btn secondary arch-ctrl-btn"
                onClick={handleRestart}
                title="Restart simulation"
              >
                ↺ Restart
              </button>
              <button
                id="arch-btn-prev"
                type="button"
                className="btn secondary arch-ctrl-btn"
                onClick={handleStepPrev}
                disabled={stepIndex === 0}
                title="Previous step (Left Arrow)"
              >
                ← Prev
              </button>
              <button
                id="arch-btn-play"
                type="button"
                className="btn primary arch-ctrl-btn"
                onClick={() => setIsPlaying((p) => !p)}
                title="Play or Pause (Space)"
              >
                {isPlaying ? "❚❚ Pause" : "▶ Play"}
              </button>
              <button
                id="arch-btn-next"
                type="button"
                className="btn secondary arch-ctrl-btn"
                onClick={handleStepNext}
                disabled={stepIndex === scenario.steps.length - 1}
                title="Next step (Right Arrow)"
              >
                Next →
              </button>
            </div>

            <div className="arch-speed-group">
              <span className="arch-speed-label">Speed</span>
              {[0.5, 1, 1.5, 2].map((s) => (
                <button
                  key={s}
                  type="button"
                  className={speed === s ? "arch-speed-btn active" : "arch-speed-btn"}
                  onClick={() => setSpeed(s)}
                >
                  {s}×
                </button>
              ))}
              <label className="arch-loop-toggle">
                <input
                  type="checkbox"
                  checked={loopEnabled}
                  onChange={(e) => setLoopEnabled(e.target.checked)}
                />
                Loop
              </label>
            </div>
          </div>

          {/* Step Scrubber Timeline */}
          <div className="arch-timeline-strip" role="list" aria-label="Simulation timeline steps">
            {scenario.steps.map((st, idx) => {
              const isCurrent = idx === stepIndex;
              const isDone = idx < stepIndex;
              return (
                <button
                  key={st.id}
                  id={`arch-step-chip-${idx + 1}`}
                  type="button"
                  className={`arch-step-chip ${isCurrent ? "current" : ""} ${isDone ? "done" : ""}`}
                  onClick={() => handleJumpStep(idx)}
                >
                  <div className="arch-step-chip-head">
                    <span className="arch-step-num">{idx + 1}</span>
                    <span className="arch-step-ms">{formatLatency(st.latencyMs)}</span>
                  </div>
                  <span className="arch-step-chip-title">{st.title}</span>
                  {isCurrent && (
                    <span className="arch-step-progress-track">
                      <span
                        className="arch-step-progress-fill"
                        style={{
                          width: `${Math.round(stepProgress * 100)}%`,
                          backgroundColor: activeTonePalette.fill,
                        }}
                      />
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Right: Synchronized Trace & Node Inspector */}
        <aside
          ref={inspectorRef}
          className="arch-inspector"
          aria-label="Simulation and architecture inspector"
        >
          <div className="arch-inspector-tabs">
            <button
              id="arch-inspector-tab-trace"
              type="button"
              className={inspectorTab === "trace" ? "arch-inspector-tab active" : "arch-inspector-tab"}
              onClick={() => setInspectorTab("trace")}
            >
              Live Trace
            </button>
            <button
              id="arch-inspector-tab-node"
              type="button"
              className={inspectorTab === "node" ? "arch-inspector-tab active" : "arch-inspector-tab"}
              onClick={() => setInspectorTab("node")}
            >
              Node Spec {selectedNode ? `· ${selectedNode.title}` : ""}
            </button>
          </div>

          {inspectorTab === "trace" ? (
            <div className="arch-inspector-body">
              <div className="arch-card">
                <div className="arch-card-eyebrow">
                  <span
                    className="arch-pill"
                    style={{ background: activeTonePalette.soft, color: activeTonePalette.text }}
                  >
                    {currentStep.protocol}
                  </span>
                  <span className="arch-latency-badge">+{formatLatency(currentStep.latencyMs)}</span>
                </div>
                <h3 className="arch-card-heading">{currentStep.title}</h3>
                <p className="arch-card-summary">{currentStep.summary}</p>
                <p className="arch-card-detail">{currentStep.detail}</p>

                <div className="arch-involved-nodes">
                  <span className="arch-mini-label">Active Services</span>
                  <div className="arch-node-chip-row">
                    {currentStep.activeNodes.map((nid) => {
                      const n = ARCH_NODES_BY_ID[nid];
                      return (
                        <button
                          key={nid}
                          type="button"
                          className="arch-node-ref-chip"
                          onClick={() => handleSelectNode(nid)}
                        >
                          {n.title}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Client State Preview */}
              <div className="arch-card arch-client-card">
                <span className="arch-mini-label">What the User Sees</span>
                <strong className="arch-client-status">{currentStep.uiStateLabel}</strong>
                <span className="arch-client-detail">{currentStep.uiStateDetail}</span>
              </div>

              {/* Wire / Payload Preview */}
              <div className="arch-card arch-payload-card">
                <div className="arch-payload-header">
                  <span className="arch-mini-label">Wire / SDK Payload</span>
                  <span className="arch-payload-title">{currentStep.payloadTitle}</span>
                </div>
                <pre className="arch-payload-pre">
                  <code>{currentStep.payload}</code>
                </pre>
              </div>

              {/* Chronological Step Log */}
              <div className="arch-card arch-log-card">
                <span className="arch-mini-label">Scenario Execution Log</span>
                <ol className="arch-log-list">
                  {scenario.steps.map((st, idx) => {
                    const state =
                      idx === stepIndex ? "current" : idx < stepIndex ? "done" : "upcoming";
                    return (
                      <li key={st.id} className={`arch-log-item ${state}`}>
                        <button
                          type="button"
                          className="arch-log-btn"
                          onClick={() => handleJumpStep(idx)}
                        >
                          <span className="arch-log-idx">{idx + 1}</span>
                          <span className="arch-log-title">{st.title}</span>
                          <span className="arch-log-ms">{formatLatency(st.latencyMs)}</span>
                        </button>
                      </li>
                    );
                  })}
                </ol>
              </div>
            </div>
          ) : (
            <div className="arch-inspector-body">
              {selectedNode ? (
                <>
                  <div className="arch-card">
                    <div className="arch-card-eyebrow">
                      <span className="arch-pill neutral">{selectedNode.badge}</span>
                      <span className="arch-latency-badge">{selectedNode.subtitle}</span>
                    </div>
                    <h3 className="arch-card-heading">{selectedNode.title}</h3>
                    <p className="arch-card-detail">{selectedNode.description}</p>
                  </div>

                  <div className="arch-card">
                    <span className="arch-mini-label">Stack & Capabilities</span>
                    <div className="arch-tag-wrap">
                      {selectedNode.techStack.map((item) => (
                        <span key={item} className="arch-tech-pill">
                          {item}
                        </span>
                      ))}
                    </div>
                  </div>

                  <div className="arch-card">
                    <span className="arch-mini-label">Endpoints / Tools / Operations</span>
                    <ul className="arch-ops-list">
                      {selectedNode.endpointsOrTools.map((op) => (
                        <li key={op}>
                          <code>{op}</code>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="arch-card arch-security-card">
                    <span className="arch-mini-label">Security & Scaling Posture</span>
                    <p className="arch-card-detail">{selectedNode.securityNote}</p>
                  </div>

                  <div className="arch-card">
                    <span className="arch-mini-label">Traversed In Scenarios</span>
                    <div className="arch-node-chip-row">
                      {scenariosUsingSelectedNode.map((sc) => (
                        <button
                          key={sc.id}
                          type="button"
                          className="arch-node-ref-chip"
                          onClick={() => handleSelectScenario(sc.id)}
                        >
                          ▶ {sc.shortTitle}
                        </button>
                      ))}
                    </div>
                  </div>
                </>
              ) : (
                <div className="arch-card arch-empty-node">
                  <h3 className="arch-card-heading">Select any node on the diagram</h3>
                  <p className="arch-card-detail">
                    Click any AWS service, Bedrock AgentCore component, Amazon OpenSearch +
                    DynamoDB store, or Cohere/Gemma model API on the canvas to inspect its role,
                    endpoints, tools, and security boundaries.
                  </p>
                </div>
              )}
            </div>
          )}
        </aside>
      </section>
    </main>
  );
}
