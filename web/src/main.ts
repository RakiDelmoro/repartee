type GraphNode = {
  id: string;
  label: string;
  started_at: string | null;
  duration_s: number | null;
  segments: number;
  summary: string;
};

type GraphLink = {
  source: string;
  target: string;
  weight: number;
  kind: string;
};

type Hit = {
  id: string;
  kind: string;
  snippet: string;
  text: string;
  started_at: string | null;
  score: number;
  matched_by: string;
  start_s: number | null;
  end_s: number | null;
};

type LayoutNode = GraphNode & {
  x: number;
  y: number;
  vx: number;
  vy: number;
};

const $ = <T extends HTMLElement>(selector: string): T =>
  document.querySelector(selector) as T;

const canvas = $<HTMLCanvasElement>("#graph");
const ctx = canvas.getContext("2d")!;
const messages = $<HTMLDivElement>("#messages");
const form = $<HTMLFormElement>("#query-form");
const queryInput = $<HTMLInputElement>("#query");
const exactToggle = $<HTMLInputElement>("#exact");
const status = $<HTMLDivElement>("#status");
const statusText = $<HTMLSpanElement>("#status-text");
const graphCount = $<HTMLSpanElement>("#graph-count");
const drawer = $<HTMLElement>("#drawer");
const drawerBody = $<HTMLDivElement>("#drawer-body");

let nodes: LayoutNode[] = [];
let links: GraphLink[] = [];
let hits = new Set<string>();
let selected: string | null = null;
let width = 0;
let height = 0;
let dpr = 1;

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

function layoutGraph(nextNodes: GraphNode[], nextLinks: GraphLink[]) {
  resize();
  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.32;
  nodes = nextNodes.map((node, index) => {
    const angle = (index / Math.max(1, nextNodes.length)) * Math.PI * 2;
    return {
      ...node,
      x: cx + Math.cos(angle) * radius,
      y: cy + Math.sin(angle) * radius,
      vx: 0,
      vy: 0,
    };
  });
  links = nextLinks;
  graphCount.textContent = `${nextNodes.length} nodes / ${nextLinks.length} links`;
}

function step() {
  const cx = width / 2;
  const cy = height / 2;
  const byId = new Map(nodes.map((node) => [node.id, node]));

  for (let i = 0; i < nodes.length; i++) {
    for (let j = i + 1; j < nodes.length; j++) {
      const a = nodes[i];
      const b = nodes[j];
      let dx = a.x - b.x;
      let dy = a.y - b.y;
      let dist2 = dx * dx + dy * dy;
      if (dist2 < 1) {
        dx = Math.random() - 0.5;
        dy = Math.random() - 0.5;
        dist2 = 1;
      }
      const force = 9000 / dist2;
      const dist = Math.sqrt(dist2);
      a.vx += (dx / dist) * force;
      a.vy += (dy / dist) * force;
      b.vx -= (dx / dist) * force;
      b.vy -= (dy / dist) * force;
    }
  }

  for (const link of links) {
    const a = byId.get(link.source);
    const b = byId.get(link.target);
    if (!a || !b) continue;
    const dx = b.x - a.x;
    const dy = b.y - a.y;
    const dist = Math.sqrt(dx * dx + dy * dy) || 1;
    const target = 170;
    const force = (dist - target) * 0.008;
    const fx = (dx / dist) * force;
    const fy = (dy / dist) * force;
    a.vx += fx;
    a.vy += fy;
    b.vx -= fx;
    b.vy -= fy;
  }

  for (const node of nodes) {
    node.vx += (cx - node.x) * 0.0015;
    node.vy += (cy - node.y) * 0.0015;
    node.vx *= 0.86;
    node.vy *= 0.86;
    node.x += node.vx;
    node.y += node.vy;
    node.x = Math.max(40, Math.min(width - 40, node.x));
    node.y = Math.max(40, Math.min(height - 40, node.y));
  }
}

function radiusFor(node: LayoutNode): number {
  const base = 9 + Math.sqrt(Math.max(1, node.segments)) * 1.5;
  const boost = hits.has(node.id) || selected === node.id ? 4 : 0;
  return base + boost;
}

function draw(now: number) {
  step();

  ctx.clearRect(0, 0, width, height);

  // subtle perspective grid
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

  const byId = new Map(nodes.map((node) => [node.id, node]));
  for (const link of links) {
    const a = byId.get(link.source);
    const b = byId.get(link.target);
    if (!a || !b) continue;
    const active = hits.has(a.id) && hits.has(b.id);
    ctx.strokeStyle = active
      ? `rgba(127, 214, 168, ${0.16 + link.weight * 0.32})`
      : `rgba(90, 120, 150, ${0.08 + link.weight * 0.22})`;
    ctx.lineWidth = active ? 1.2 : 0.8;
    ctx.beginPath();
    ctx.moveTo(a.x, a.y);
    ctx.lineTo(b.x, b.y);
    ctx.stroke();
  }

  for (const node of nodes) {
    const isHit = hits.has(node.id);
    const isSelected = selected === node.id;
    const radius = radiusFor(node);
    const color = isSelected
      ? "#dff7e8"
      : isHit
        ? "#7fd6a8"
        : "#7aa8c4";

    if (isHit || isSelected) {
      const pulse = 0.5 + Math.sin(now / 380) * 0.25;
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius + 7 + pulse * 4, 0, Math.PI * 2);
      ctx.fillStyle = `rgba(127, 214, 168, ${0.025 + pulse * 0.03})`;
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.shadowColor = isHit
      ? "rgba(127, 214, 168, 0.45)"
      : isSelected
        ? "rgba(223, 247, 232, 0.4)"
        : "rgba(122, 168, 196, 0.28)";
    ctx.shadowBlur = isHit || isSelected ? 12 : 6;
    ctx.fill();
    ctx.shadowBlur = 0;

    ctx.beginPath();
    ctx.arc(node.x, node.y, Math.max(2.5, radius * 0.32), 0, Math.PI * 2);
    ctx.fillStyle = "rgba(5, 7, 12, 0.72)";
    ctx.fill();

    ctx.fillStyle = isHit ? "#c9f0dc" : "rgba(196, 214, 231, 0.72)";
    ctx.font = "10px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText(node.label, node.x, node.y + radius + 15);
  }

  requestAnimationFrame(draw);
}

canvas.addEventListener("click", (event) => {
  const rect = canvas.getBoundingClientRect();
  const pos = { x: event.clientX - rect.left, y: event.clientY - rect.top };
  let best: LayoutNode | null = null;
  let bestDistance = Infinity;
  for (const node of nodes) {
    const dx = node.x - pos.x;
    const dy = node.y - pos.y;
    const distance = Math.sqrt(dx * dx + dy * dy);
    if (distance < radiusFor(node) + 8 && distance < bestDistance) {
      best = node;
      bestDistance = distance;
    }
  }
  if (best) openConversation(best.id);
});

async function loadGraph() {
  try {
    const response = await fetch("/api/graph");
    if (!response.ok) throw new Error(`graph ${response.status}`);
    const graph = await response.json();
    layoutGraph(graph.nodes ?? [], graph.links ?? []);
    requestAnimationFrame(draw);
  } catch (error) {
    graphCount.textContent = `graph unavailable: ${String(error)}`;
  }
}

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
  for (const hit of results.slice(0, 8)) {
    const source = document.createElement("button");
    source.className = "source";
    source.type = "button";
    source.innerHTML = `
      <div class="source-top">
        <span>${fmtDate(hit.started_at)} · ${hit.kind}</span>
        <span>${hit.matched_by}</span>
      </div>
      <div class="source-text"></div>
    `;
    (source.querySelector(".source-text") as HTMLElement).textContent =
      hit.snippet;
    source.addEventListener("click", () => openConversation(hit.id));
    list.appendChild(source);
  }
  container.appendChild(list);
}

type AnswerPayload = {
  answer: string;
  sources: Hit[];
  sessions: string[];
};

function renderAnswer(wrapper: HTMLDivElement, payload: AnswerPayload) {
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = payload.answer;
  wrapper.appendChild(bubble);

  if (!payload.sources.length) return;
  const details = document.createElement("details");
  details.className = "source-details";
  const summary = document.createElement("summary");
  summary.textContent = `${payload.sources.length} source${payload.sources.length === 1 ? "" : "s"}`;
  details.appendChild(summary);
  renderSources(details, payload.sources);
  wrapper.appendChild(details);
}

async function submitQuery(event: Event) {
  event.preventDefault();
  const query = queryInput.value.trim();
  if (!query) return;
  queryInput.value = "";
  addMessage("user", query);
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
      }),
    });
    if (!response.ok) throw new Error(`ask ${response.status}`);
    const payload: AnswerPayload = await response.json();
    responseBox.innerHTML = "";
    hits = new Set(payload.sessions);
    renderAnswer(responseBox, payload);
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

function closeDrawer() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
  selected = null;
}

$("#drawer-close").addEventListener("click", closeDrawer);
window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeDrawer();
});

async function openConversation(sessionId: string) {
  selected = sessionId;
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
  const oldWidth = width || 1;
  const oldHeight = height || 1;
  resize();
  const sx = width / oldWidth;
  const sy = height / oldHeight;
  for (const node of nodes) {
    node.x *= sx;
    node.y *= sy;
  }
});

checkHealth();
loadGraph();
setInterval(checkHealth, 15000);
