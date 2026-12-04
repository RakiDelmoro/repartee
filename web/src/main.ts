type TopicCluster = {
  id: number;
  count: number;
  label: string;
};

type NeuralNodeData = {
  id: string;
  label: string;
  segments: number;
  summary: string;
  cluster: number;
};

type GraphLink = {
  source: string;
  target: string;
  weight: number;
  kind: string;
};

type NeuralData = {
  nodes: NeuralNodeData[];
  links: GraphLink[];
  clusters: TopicCluster[];
};

type NeuralNode = {
  id: string;
  kind: "session" | "cluster";
  label: string;
  cluster: number;
  clusterLabel: string;
  segments: number;
  radius: number;
  summary: string;
  x: number;
  y: number;
  vx: number;
  vy: number;
};

type Hit = {
  id: string;
  kind: string;
  snippet: string;
  started_at: string | null;
  matched_by: string;
};

type AnswerPayload = {
  answer: string;
  sources: Hit[];
  sessions: string[];
  mode?: "llm" | "template";
};

type Turn =
  | { role: "user"; text: string }
  | { role: "assistant"; payload: AnswerPayload };

const CHAT_STORAGE_KEY = "repartee.chat.v1";
const MAX_TURNS = 40;

const CLUSTER_COLORS = [
  "#7aa8c4",
  "#a78bfa",
  "#f2c46d",
  "#ff8fab",
  "#9bb7ff",
  "#6ee7d8",
];

const $ = <T extends HTMLElement>(selector: string): T =>
  document.querySelector(selector) as T;

const canvas = $<HTMLCanvasElement>("#neural");
const ctx = canvas.getContext("2d")!;
const messages = $<HTMLDivElement>("#messages");
const form = $<HTMLFormElement>("#query-form");
const queryInput = $<HTMLInputElement>("#query");
const exactToggle = $<HTMLInputElement>("#exact");
const status = $<HTMLDivElement>("#status");
const statusText = $<HTMLSpanElement>("#status-text");
const graphCount = $<HTMLSpanElement>("#graph-count");
const startDateInput = $<HTMLInputElement>("#start-date");
const endDateInput = $<HTMLInputElement>("#end-date");
const applyRange = $<HTMLButtonElement>("#apply-range");
const clearRange = $<HTMLButtonElement>("#clear-range");
const clearFocus = $<HTMLButtonElement>("#clear-focus");
const clearChat = $<HTMLButtonElement>("#clear-chat");
const legend = $<HTMLDivElement>("#neural-legend");
const tip = $<HTMLDivElement>("#neural-tip");
const drawer = $<HTMLElement>("#drawer");
const drawerBody = $<HTMLDivElement>("#drawer-body");

let neuralData: NeuralData = { nodes: [], links: [], clusters: [] };
let neuralNodes: NeuralNode[] = [];
let neuralLinks: GraphLink[] = [];
let hitSessions = new Set<string>();
let manualHits: Set<string> | null = null;
let turns: Turn[] = [];
let activeRange: { start: string | null; end: string | null } = {
  start: null,
  end: null,
};
let hoveredNeural: NeuralNode | null = null;
let clickTimer: ReturnType<typeof setTimeout> | null = null;
let width = 0;
let height = 0;
let dpr = 1;

function clusterColor(clusterId: number): string {
  return CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length];
}

function fmtDate(value: string | null): string {
  if (!value) return "unknown";
  return value.slice(0, 16).replace("T", " ");
}

function resize() {
  const rect = canvas.getBoundingClientRect();
  dpr = Math.min(window.devicePixelRatio || 1, 2);
  width = Math.max(1, rect.width);
  height = Math.max(1, rect.height);
  canvas.width = Math.floor(width * dpr);
  canvas.height = Math.floor(height * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}

function buildNeural() {
  neuralNodes = neuralData.nodes.map((node, index) => {
    const angle = (index / Math.max(1, neuralData.nodes.length)) * Math.PI * 2;
    return {
      id: node.id,
      kind: "session",
      label: node.label,
      cluster: node.cluster,
      clusterLabel: neuralData.clusters.find((item) => item.id === node.cluster)?.label ?? "topic",
      segments: node.segments,
      radius: 10 + Math.sqrt(Math.max(1, node.segments)) * 1.7,
      summary: node.summary,
      x: 0.5 + Math.cos(angle) * 0.22,
      y: 0.5 + Math.sin(angle) * 0.22,
      vx: 0,
      vy: 0,
    };
  });
  for (const cluster of neuralData.clusters) {
    const angle = (cluster.id / Math.max(1, neuralData.clusters.length)) * Math.PI * 2;
    neuralNodes.push({
      id: `hub-${cluster.id}`,
      kind: "cluster",
      label: cluster.label,
      cluster: cluster.id,
      clusterLabel: cluster.label,
      segments: cluster.count,
      radius: 8 + Math.sqrt(cluster.count) * 1.2,
      summary: `${cluster.count} transcript segments across the archive`,

      x: 0.5 + Math.cos(angle) * 0.09,
      y: 0.5 + Math.sin(angle) * 0.09,
      vx: 0,
      vy: 0,
    });
  }
  neuralLinks = neuralData.links.map((link) => ({ ...link }));
  for (const node of neuralNodes) {
    if (node.kind === "session") {
      neuralLinks.push({
        source: node.id,
        target: `hub-${node.cluster}`,
        weight: 0.4,
        kind: "member",
      });
    }
  }
}

function stepNeural() {
  for (const node of neuralNodes) {
    node.vx += (0.5 - node.x) * 0.0032;
    node.vy += (0.5 - node.y) * 0.0032;
  }
  for (let i = 0; i < neuralNodes.length; i++) {
    for (let j = i + 1; j < neuralNodes.length; j++) {
      const a = neuralNodes[i];
      const b = neuralNodes[j];
      let dx = b.x - a.x;
      let dy = b.y - a.y;
      let distance = Math.hypot(dx, dy);
      if (distance < 0.001) {
        dx = Math.random() - 0.5;
        dy = Math.random() - 0.5;
        distance = Math.hypot(dx, dy);
      }
      const force = 0.000014 / (distance * distance + 0.0005);
      const ux = dx / distance;
      const uy = dy / distance;
      a.vx -= ux * force;
      a.vy -= uy * force;
      b.vx += ux * force;
      b.vy += uy * force;
    }
  }
  const byId = new Map(neuralNodes.map((node) => [node.id, node]));
  for (const link of neuralLinks) {
    const a = byId.get(link.source);
    const b = byId.get(link.target);
    if (!a || !b) continue;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const distance = Math.hypot(dx, dy) || 1;
    const target = a.kind === "cluster" || b.kind === "cluster" ? 0.12 : 0.17;
    const force =
      (distance - target) * 0.009 * (a.kind === "cluster" || b.kind === "cluster" ? 0.75 : 1);
    const ux = dx / distance;
    const uy = dy / distance;
    a.vx += ux * force;
    a.vy += uy * force;
    b.vx -= ux * force;
    b.vy -= uy * force;
  }
  for (const node of neuralNodes) {
    node.vx *= 0.88;
    node.vy *= 0.88;
    node.x += node.vx;
    node.y += node.vy;
    const margin = 0.04 + node.radius / Math.max(width, height);
    node.x = Math.max(0.16 + margin, Math.min(0.84 - margin, node.x));
    node.y = Math.max(0.16 + margin, Math.min(0.82 - margin, node.y));
  }
}

function neuralPoint(node: NeuralNode): { x: number; y: number } {
  return { x: node.x * width, y: node.y * height };
}

function renderLegend() {
  legend.innerHTML = "";
  for (const cluster of neuralData.clusters) {
    const chip = document.createElement("span");
    chip.className = "legend-chip";
    const dot = document.createElement("i");
    dot.style.background = clusterColor(cluster.id);
    chip.append(dot, `${cluster.label} · ${cluster.count}`);
    legend.appendChild(chip);
  }
}

function drawGrid() {
  ctx.strokeStyle = "rgba(60, 90, 120, 0.08)";
  ctx.lineWidth = 1;
  for (let x = 0; x < width; x += 48) {
    ctx.beginPath();
    ctx.moveTo(x, 0);
    ctx.lineTo(x, height);
    ctx.stroke();
  }
  for (let y = 0; y < height; y += 48) {
    ctx.beginPath();
    ctx.moveTo(0, y);
    ctx.lineTo(width, y);
    ctx.stroke();
  }
}

function draw() {
  if (width === 0 || height === 0) resize();
  stepNeural();
  ctx.clearRect(0, 0, width, height);
  drawGrid();
  const activeHits = manualHits ?? hitSessions;
  const active = activeHits.size > 0;
  const pulse = 0.5 + Math.sin(performance.now() / 500) * 0.25;
  const byId = new Map(neuralNodes.map((node) => [node.id, node]));
  const activeClusters = new Set(
    neuralData.nodes
      .filter((session) => activeHits.has(session.id))
      .map((session) => session.cluster),
  );
  const isNodeHit = (node: NeuralNode) =>
    node.kind === "session"
      ? activeHits.has(node.id)
      : activeClusters.has(node.cluster);

  for (const link of neuralLinks) {
    const a = byId.get(link.source);
    const b = byId.get(link.target);
    if (!a || !b) continue;
    const start = neuralPoint(a);
    const end = neuralPoint(b);
    const activeLink = isNodeHit(a) && isNodeHit(b);
    const midX = (start.x + end.x) / 2;
    const midY = (start.y + end.y) / 2;
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const length = Math.hypot(dx, dy) || 1;
    const bend = (link.kind === "member" ? 10 : 22) * (a.kind === "cluster" ? 1 : -1);
    const controlX = midX + (-dy / length) * bend;
    const controlY = midY + (dx / length) * bend;
    ctx.globalAlpha = !active ? 0.7 : activeLink ? 1 : 0.22;
    ctx.strokeStyle = activeLink
      ? "rgba(127, 214, 168, 0.9)"
      : "rgba(138, 184, 214, 0.58)";
    ctx.lineWidth = activeLink ? 2.2 : 1.25;
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    ctx.quadraticCurveTo(controlX, controlY, end.x, end.y);
    ctx.stroke();
  }

  for (const node of neuralNodes) {
    const pos = neuralPoint(node);
    const isHit = isNodeHit(node);
    const color = isHit ? "#7fd6a8" : clusterColor(node.cluster);
    const radius = node.radius;
    if (isHit) {
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, radius + 8 + pulse * 4, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(127, 214, 168, ${0.03 + pulse * 0.03})`;
      ctx.fill();
    }
    ctx.globalAlpha = !active ? 0.9 : isHit ? 1 : 0.2;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = node.kind === "cluster" ? "rgba(8, 13, 22, 0.94)" : color;
    ctx.strokeStyle = color;
    ctx.lineWidth = node.kind === "cluster" ? 1.6 : 0;
    ctx.shadowColor = isHit ? "rgba(127, 214, 168, 0.45)" : "transparent";
    ctx.shadowBlur = isHit ? 12 : 0;
    ctx.fill();
    if (node.kind === "cluster") ctx.stroke();
    ctx.shadowBlur = 0;
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, Math.max(2, radius * 0.26), 0, Math.PI * 2);
    ctx.fillStyle = node.kind === "cluster" ? color : "rgba(5, 7, 12, 0.7)";
    ctx.fill();

    if (hoveredNeural?.id === node.id) {
      ctx.strokeStyle = "rgba(223, 247, 232, 0.9)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.arc(pos.x, pos.y, radius + 4, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  ctx.globalAlpha = 1;
  requestAnimationFrame(draw);
}

function nearestNeural(event: MouseEvent): NeuralNode | null {
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  let best: NeuralNode | null = null;
  let bestDistance = Infinity;
  for (const node of neuralNodes) {
    const pos = neuralPoint(node);
    const distance = Math.hypot(pos.x - x, pos.y - y);
    if (distance < node.radius + 9 && distance < bestDistance) {
      best = node;
      bestDistance = distance;
    }
  }
  return best;
}

canvas.addEventListener("mousemove", (event) => {
  const node = nearestNeural(event);
  hoveredNeural = node;
  if (!node) {
    tip.classList.remove("show");
    return;
  }
  const rect = canvas.getBoundingClientRect();
  tip.innerHTML = "";
  const title = document.createElement("div");
  title.className = "neural-tip-title";
  title.style.color = node.kind === "cluster" ? clusterColor(node.cluster) : "#7fd6a8";
  title.textContent = `${node.label}${node.kind === "cluster" ? " · topic hub" : ""}`;
  const meta = document.createElement("div");
  meta.className = "neural-tip-meta";
  meta.textContent = `${node.segments} segments · ${node.clusterLabel}`;
  const body = document.createElement("div");
  body.className = "neural-tip-body";
  body.textContent = node.summary || "No summary available.";
  tip.append(title, meta, body);
  tip.style.left = `${Math.min(event.clientX - rect.left + 16, width - 380)}px`;
  tip.style.top = `${Math.min(event.clientY - rect.top + 16, height - 190)}px`;
  tip.classList.add("show");
});

canvas.addEventListener("mouseleave", () => {
  hoveredNeural = null;
  tip.classList.remove("show");
});

function sameSet(left: Set<string> | null, right: Set<string>): boolean {
  if (!left || left.size !== right.size) return false;
  for (const value of left) if (!right.has(value)) return false;
  return true;
}

function syncFocusUi() {
  const active = manualHits !== null || hitSessions.size > 0;
  clearFocus.classList.toggle("hidden", !active);
  clearFocus.textContent = manualHits ? "× clear focus" : "× clear matches";
}

function setManualHits(next: Set<string> | null) {
  manualHits = next;
  syncFocusUi();
}

/** Drops the query-match highlight and any manual node focus. */
function clearHighlights() {
  manualHits = null;
  hitSessions = new Set();
  syncFocusUi();
}

function toggleNodeFocus(node: NeuralNode) {
  if (node.kind === "session") {
    const next = new Set([node.id]);
    setManualHits(sameSet(manualHits, next) ? null : next);
    return;
  }
  const members = new Set(
    neuralData.nodes
      .filter((session) => session.cluster === node.cluster)
      .map((session) => session.id),
  );
  setManualHits(sameSet(manualHits, members) ? null : members);
}

canvas.addEventListener("click", (event) => {
  const node = nearestNeural(event);
  if (!node) {
    if (clickTimer) {
      clearTimeout(clickTimer);
      clickTimer = null;
    }
    clearHighlights();
    return;
  }
  if (clickTimer) {
    clearTimeout(clickTimer);
    clickTimer = null;
    return;
  }
  clickTimer = setTimeout(() => {
    clickTimer = null;
    toggleNodeFocus(node);
  }, 180);
});

canvas.addEventListener("dblclick", (event) => {
  if (clickTimer) {
    clearTimeout(clickTimer);
    clickTimer = null;
  }
  const node = nearestNeural(event);
  if (node?.kind === "session") openConversation(node.id);
});

clearFocus.addEventListener("click", clearHighlights);

function updateGraphCount() {
  const range = activeRange.start
    ? `${activeRange.start} → ${activeRange.end}`
    : "all days";
  graphCount.textContent = `${neuralData.nodes.length} neurons / ${neuralData.clusters.length} hubs · ${range}`;
}

async function loadData() {
  try {
    const params = new URLSearchParams();
    if (activeRange.start) params.set("start", activeRange.start);
    if (activeRange.end) params.set("end", activeRange.end);
    const suffix = params.toString() ? `?${params}` : "";
    const response = await fetch(`/api/neural${suffix}`);
    if (!response.ok) throw new Error(`neural ${response.status}`);
    neuralData = await response.json();
    const days: string[] = neuralData.days ?? [];
    if (days.length) {
      startDateInput.min = days[0];
      startDateInput.max = days[days.length - 1];
      endDateInput.min = days[0];
      endDateInput.max = days[days.length - 1];
    }
    startDateInput.value = activeRange.start ?? "";
    endDateInput.value = activeRange.end ?? "";
    buildNeural();
    resize();
    renderLegend();
    updateGraphCount();
    draw();
  } catch (error) {
    graphCount.textContent = `neural view unavailable: ${String(error)}`;
  }
}

function applyDateRange() {
  let start = startDateInput.value || null;
  let end = endDateInput.value || null;
  if (start && !end) end = start;
  if (end && !start) start = end;
  if (start && end && start > end) [start, end] = [end, start];
  activeRange = { start, end };
  startDateInput.value = start ?? "";
  endDateInput.value = end ?? "";
  setManualHits(null);
  void loadData();
}

function clearDateRange() {
  startDateInput.value = "";
  endDateInput.value = "";
  activeRange = { start: null, end: null };
  setManualHits(null);
  void loadData();
}

applyRange.addEventListener("click", applyDateRange);
clearRange.addEventListener("click", clearDateRange);

async function checkHealth() {
  try {
    const response = await fetch("/health");
    const data = await response.json();
    status.classList.remove("bad");
    status.classList.add("ok");
    statusText.textContent = data.semantic
      ? "semantic + lexical online"
      : "lexical only";
  } catch {
    status.classList.remove("ok");
    status.classList.add("bad");
    statusText.textContent = "search API offline";
  }
}

function addMessage(role: "user" | "assistant", text?: string): HTMLDivElement {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;
  if (text) {
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;
    wrapper.appendChild(bubble);
  }
  messages.appendChild(wrapper);
  messages.scrollTop = messages.scrollHeight;
  return wrapper;
}

function renderSources(container: HTMLElement, results: Hit[]) {
  const list = document.createElement("div");
  list.className = "sources";
  for (const [index, hit] of results.slice(0, 8).entries()) {
    const source = document.createElement("button");
    source.className = "source";
    source.type = "button";
    source.innerHTML = `
      <div class="source-top">
        <span>[${index + 1}] ${fmtDate(hit.started_at)} · ${hit.kind}</span>
        <span>${hit.matched_by}</span>
      </div>
      <div class="source-text"></div>
    `;
    (source.querySelector(".source-text") as HTMLElement).textContent = hit.snippet;
    source.addEventListener("click", () => openConversation(hit.id));
    list.appendChild(source);
  }
  container.appendChild(list);
}

function renderAnswer(wrapper: HTMLDivElement, payload: AnswerPayload) {
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = payload.answer;
  wrapper.appendChild(bubble);
  // Outside the collapsed <details>: a quote-only answer looks like a real one,
  // so the reason has to be visible without expanding anything.
  if (payload.mode === "template") {
    const note = document.createElement("div");
    note.className = "answer-note";
    note.textContent =
      "Quote-only answer: the language model was unavailable. " +
      "Start it with `bun run dev:web` for written answers.";
    wrapper.appendChild(note);
  }
  if (!payload.sources.length) return;
  const details = document.createElement("details");
  details.className = "source-details";
  const summary = document.createElement("summary");
  const count = payload.sources.length;
  summary.textContent = `${count} source${count === 1 ? "" : "s"}`;
  details.appendChild(summary);
  renderSources(details, payload.sources);
  wrapper.appendChild(details);
}

function isTurn(value: unknown): value is Turn {
  if (typeof value !== "object" || value === null) return false;
  const turn = value as { role?: unknown; text?: unknown; payload?: unknown };
  if (turn.role === "user") return typeof turn.text === "string";
  if (turn.role === "assistant") {
    const payload = turn.payload as AnswerPayload | undefined;
    return (
      typeof payload === "object" &&
      payload !== null &&
      typeof payload.answer === "string" &&
      Array.isArray(payload.sources) &&
      Array.isArray(payload.sessions)
    );
  }
  return false;
}

function loadTurns(): Turn[] {
  try {
    const raw = localStorage.getItem(CHAT_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(isTurn).slice(-MAX_TURNS);
  } catch {
    return [];
  }
}

/** Drops the fields the UI never reads, so 40 turns stay well inside storage. */
function slimTurn(turn: Turn): Turn {
  if (turn.role === "user") return turn;
  return {
    role: "assistant",
    payload: {
      ...turn.payload,
      sources: turn.payload.sources.map(
        ({ id, kind, snippet, started_at, matched_by }) => ({
          id,
          kind,
          snippet,
          started_at,
          matched_by,
        }),
      ),
    },
  };
}

function saveTurns() {
  try {
    localStorage.setItem(
      CHAT_STORAGE_KEY,
      JSON.stringify(turns.slice(-MAX_TURNS).map(slimTurn)),
    );
  } catch {
    // Storage blocked or full: the chat still works, it just will not survive a reload.
  }
}

function appendTurn(turn: Turn) {
  if (turn.role === "user") {
    addMessage("user", turn.text);
    return;
  }
  renderAnswer(addMessage("assistant"), turn.payload);
}

function resetMessages() {
  for (const node of [...messages.querySelectorAll(".message")]) node.remove();
}

function syncChatChrome() {
  messages.classList.toggle("has-turns", turns.length > 0);
  clearChat.classList.toggle("hidden", turns.length === 0);
}

function syncChatUi() {
  syncChatChrome();
  let last: Extract<Turn, { role: "assistant" }> | undefined;
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    const turn = turns[i]!;
    if (turn.role === "assistant") {
      last = turn;
      break;
    }
  }
  hitSessions = new Set(last?.payload.sessions ?? []);
  manualHits = null;
  syncFocusUi();
}

function clearChatHistory() {
  turns = [];
  saveTurns();
  resetMessages();
  syncChatUi();
  queryInput.focus();
}

async function submitQuery(event: Event) {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;
  queryInput.value = "";
  const userTurn: Turn = { role: "user", text: query };
  turns.push(userTurn);
  appendTurn(userTurn);
  saveTurns();
  syncChatChrome();
  clearHighlights();
  const responseBox = addMessage("assistant");
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = "searching…";
  responseBox.appendChild(bubble);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        query,
        limit: 8,
        exact: exactToggle.checked,
        start: activeRange.start,
        end: activeRange.end,
      }),
    });
    if (!response.ok) throw new Error(`ask ${response.status}`);
    const payload: AnswerPayload = await response.json();
    const assistantTurn: Turn = { role: "assistant", payload };
    turns.push(assistantTurn);
    saveTurns();
    responseBox.innerHTML = "";
    renderAnswer(responseBox, payload);
    syncChatUi();
    messages.scrollTop = messages.scrollHeight;
  } catch (error) {
    responseBox.innerHTML = "";
    const failed = document.createElement("div");
    failed.className = "bubble";
    failed.textContent = `Search failed: ${String(error)}`;
    responseBox.appendChild(failed);
  }
}

form.addEventListener("submit", submitQuery);
clearChat.addEventListener("click", clearChatHistory);

function closeDrawer() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
}

$("#drawer-close").addEventListener("click", closeDrawer);
window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (drawer.classList.contains("open")) {
    closeDrawer();
    return;
  }
  clearHighlights();
});

async function openConversation(sessionId: string) {
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  drawerBody.innerHTML = `<p class="empty">loading conversation…</p>`;
  try {
    const response = await fetch(
      `/api/conversation/${encodeURIComponent(sessionId)}`,
    );
    if (!response.ok) throw new Error(`conversation ${response.status}`);
    const entry = await response.json();
    drawerBody.innerHTML = `
      <h2>${entry.started_at?.slice(0, 16).replace("T", " ") ?? entry.id}</h2>
      <div class="drawer-meta">
        ${entry.duration_s ? `${Math.round(entry.duration_s)}s` : ""}
        · ${entry.device ?? ""}
        · ${entry.id}
      </div>
      <div class="drawer-section">
        <h3>SUMMARY</h3>
        <p></p>
      </div>
      <div class="drawer-section">
        <h3>TRANSCRIPT</h3>
        <p></p>
      </div>
    `;
    const paragraphs = drawerBody.querySelectorAll(".drawer-section p");
    (paragraphs[0] as HTMLElement).textContent = entry.summary || "—";
    (paragraphs[1] as HTMLElement).textContent = entry.transcript || "—";
  } catch (error) {
    drawerBody.innerHTML = `<p class="empty">Could not load conversation: ${String(error)}</p>`;
  }
}

window.addEventListener("resize", () => {
  resize();
});

turns = loadTurns();
for (const turn of turns) appendTurn(turn);
syncChatUi();
messages.scrollTop = messages.scrollHeight;

checkHealth();
loadData();
setInterval(checkHealth, 15000);
