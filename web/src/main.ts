/**
 * Knowledge-graph view.
 *
 * Two properties matter more than anything else here, because the archive
 * grows without bound:
 *
 *   - Layout is computed once on the server, not simulated per frame. An O(n^2)
 *     force simulation is fine at 12 nodes and unusable at 5000.
 *   - Only nodes inside the viewport are drawn, and only labels for the nodes
 *     that are large enough on screen to read. Frame cost tracks what is
 *     visible, not what exists.
 */

type NeuralNodeData = {
  id: string;
  label: string;
  started_at: string | null;
  duration_s: number | null;
  segments: number;
  summary: string;
  cluster: number;
  /** Normalised 0..1 position, assigned server-side. */
  x: number;
  y: number;
};

type NeuralLink = { source: string; target: string; weight: number; kind: string };
type TopicCluster = { id: number; count: number; label: string };
type NeuralData = {
  nodes: NeuralNodeData[];
  links: NeuralLink[];
  clusters: TopicCluster[];
  days: string[];
};

type Conversation = {
  id: string;
  device: string | null;
  started_at: string | null;
  ended_at: string | null;
  duration_s: number | null;
  language: string | null;
  model: string | null;
  audio: string | null;
  status: string;
  summary: string;
  transcript?: string;
  keys?: string[];
};

type GraphNode = NeuralNodeData & {
  /** World-space position, in graph units. */
  wx: number;
  wy: number;
  radius: number;
  clusterLabel: string;
  /** Screen-space, recomputed each frame. */
  sx: number;
  sy: number;
  sr: number;
  visible: boolean;
};

const CLUSTER_COLORS = [
  "#55e7ff",
  "#a78bfa",
  "#6ef2b5",
  "#ff6b9d",
  "#ffd166",
  "#9bb7ff",
  "#6ee7d8",
  "#f2c46d",
];

const WORLD = 2000;
const MIN_SCALE = 0.12;
const MAX_SCALE = 6;
/** Past this many visible labels, only the largest are drawn. */
const LABEL_BUDGET = 60;
/** Node radius in world units; grows with the square root of key count. */
const RADIUS_BASE = 16;
const RADIUS_PER_KEY = 5;
/** Labels are drawn for any node at least this large on screen. */
const LABEL_MIN_RADIUS = 5;

const $ = <T extends HTMLElement>(selector: string): T =>
  document.querySelector(selector) as T;

const canvas = $<HTMLCanvasElement>("#neural");
const ctx = canvas.getContext("2d")!;
const status = $<HTMLDivElement>("#status");
const statusText = $<HTMLSpanElement>("#status-text");
const graphCount = $<HTMLSpanElement>("#graph-count");
const legend = $<HTMLDivElement>("#neural-legend");
const tip = $<HTMLDivElement>("#neural-tip");
const drawer = $<HTMLElement>("#drawer");
const drawerBody = $<HTMLDivElement>("#drawer-body");
const clearFocus = $<HTMLButtonElement>("#clear-focus");

let data: NeuralData = { nodes: [], links: [], clusters: [], days: [] };
let nodes: GraphNode[] = [];
let nodeById = new Map<string, GraphNode>();
let links: NeuralLink[] = [];
let focused: string | null = null;
let hovered: GraphNode | null = null;

let width = 0;
let height = 0;
let dpr = 1;
/** View transform: screen = world * scale + offset. */
let scale = 1;
let offsetX = 0;
let offsetY = 0;

let dragging = false;
let dragMoved = false;
let dragStartX = 0;
let dragStartY = 0;
let dragOriginX = 0;
let dragOriginY = 0;
/** A pending single-click, so a double click can cancel it. */
type ClickTimer = ReturnType<typeof setTimeout>;
let clickTimer: ClickTimer | undefined;

function clusterColor(clusterId: number): string {
  return CLUSTER_COLORS[clusterId % CLUSTER_COLORS.length]!;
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

function build() {
  const labelByCluster = new Map(data.clusters.map((c) => [c.id, c.label]));
  nodes = data.nodes.map((node) => ({
    ...node,
    wx: node.x * WORLD,
    wy: node.y * WORLD,
    radius: RADIUS_BASE + Math.sqrt(Math.max(1, node.segments)) * RADIUS_PER_KEY,
    clusterLabel: labelByCluster.get(node.cluster) ?? "topic",
    sx: 0,
    sy: 0,
    sr: 0,
    visible: false,
  }));
  nodeById = new Map(nodes.map((node) => [node.id, node]));
  // A link whose endpoint is missing would throw mid-frame; drop it instead.
  links = data.links.filter(
    (link) => nodeById.has(link.source) && nodeById.has(link.target),
  );
}

/** Centre the whole graph in view with a small margin. */
function fit() {
  if (!nodes.length) return;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const node of nodes) {
    minX = Math.min(minX, node.wx - node.radius);
    maxX = Math.max(maxX, node.wx + node.radius);
    minY = Math.min(minY, node.wy - node.radius);
    maxY = Math.max(maxY, node.wy + node.radius);
  }
  const spanX = Math.max(1, maxX - minX);
  const spanY = Math.max(1, maxY - minY);
  const margin = 64;
  scale = Math.max(
    MIN_SCALE,
    Math.min((width - margin * 2) / spanX, (height - margin * 2) / spanY),
  );
  offsetX = width / 2 - ((minX + maxX) / 2) * scale;
  offsetY = height / 2 - ((minY + maxY) / 2) * scale;
}

function zoomAt(px: number, py: number, factor: number) {
  const next = Math.max(MIN_SCALE, Math.min(MAX_SCALE, scale * factor));
  const ratio = next / scale;
  offsetX = px - (px - offsetX) * ratio;
  offsetY = py - (py - offsetY) * ratio;
  scale = next;
}

/** A node never shrinks below this on screen, however far you zoom out. */
const MIN_SCREEN_RADIUS = 5;

function project() {
  for (const node of nodes) {
    node.sx = node.wx * scale + offsetX;
    node.sy = node.wy * scale + offsetY;
    // Radius follows the zoom but never collapses: at fit scale a world-space
    // radius of 16 is only a few pixels, which reads as a dot rather than a
    // node, and makes labels impossible to place.
    node.sr = Math.max(MIN_SCREEN_RADIUS, node.radius * scale);
    node.visible =
      node.sx + node.sr > 0 &&
      node.sx - node.sr < width &&
      node.sy + node.sr > 0 &&
      node.sy - node.sr < height;
  }
}

function neighbourIds(id: string): Set<string> {
  const out = new Set<string>([id]);
  for (const link of links) {
    if (link.source === id) out.add(link.target);
    else if (link.target === id) out.add(link.source);
  }
  return out;
}

function draw() {
  ctx.clearRect(0, 0, width, height);
  project();

  const highlight = focused ? neighbourIds(focused) : null;
  const dimOthers = highlight !== null;

  // Links first, so nodes sit on top. Only those with a visible endpoint.
  ctx.lineWidth = 1;
  for (const link of links) {
    const a = nodeById.get(link.source)!;
    const b = nodeById.get(link.target)!;
    if (!a.visible && !b.visible) continue;
    const active = !dimOthers || (highlight.has(a.id) && highlight.has(b.id));
    ctx.globalAlpha = active ? 0.18 + link.weight * 0.5 : 0.05;
    ctx.strokeStyle = clusterColor(a.cluster);
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.lineTo(b.sx, b.sy);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  for (const node of nodes) {
    if (!node.visible) continue;
    const active = !dimOthers || highlight.has(node.id);
    const color = clusterColor(node.cluster);
    ctx.globalAlpha = active ? 1 : 0.16;

    // A glow sized to the node, so a dense cluster still reads as points.
    const glow = ctx.createRadialGradient(
      node.sx,
      node.sy,
      0,
      node.sx,
      node.sy,
      node.sr * 3.2,
    );
    glow.addColorStop(0, `${color}44`);
    glow.addColorStop(1, "transparent");
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(node.sx, node.sy, node.sr * 3.2, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = "#0a0f18";
    ctx.strokeStyle = color;
    ctx.lineWidth = node.id === focused ? 2.5 : 1.4;
    ctx.beginPath();
    ctx.arc(node.sx, node.sy, Math.max(1.5, node.sr), 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.globalAlpha = 1;

  // Labels last, and only where they can be read. Without the budget a large
  // archive turns the canvas into overlapping text.
  const labelled = nodes
    .filter((node) => node.visible && node.sr >= LABEL_MIN_RADIUS)
    .filter((node) => !dimOthers || highlight.has(node.id))
    .sort((left, right) => right.sr - left.sr)
    .slice(0, LABEL_BUDGET);
  ctx.font = '11px ui-monospace, "SFMono-Regular", monospace';
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const node of labelled) {
    ctx.fillStyle = "rgba(232, 244, 255, 0.86)";
    ctx.fillText(node.clusterLabel, node.sx, node.sy + node.sr + 5);
  }

  if (hovered && hovered.visible) {
    ctx.strokeStyle = "#e8f4ff";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(hovered.sx, hovered.sy, hovered.sr + 4, 0, Math.PI * 2);
    ctx.stroke();
  }
}

function frame() {
  draw();
  requestAnimationFrame(frame);
}

function renderLegend() {
  legend.innerHTML = "";
  const ordered = [...data.clusters].sort((a, b) => b.count - a.count);
  for (const cluster of ordered) {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "legend-chip";
    const swatch = document.createElement("i");
    swatch.style.background = clusterColor(cluster.id);
    const text = document.createElement("span");
    text.textContent = `${cluster.label} · ${cluster.count}`;
    chip.append(swatch, text);
    chip.addEventListener("click", () => focusCluster(cluster.id));
    legend.appendChild(chip);
  }
}

function focusCluster(clusterId: number) {
  const members = nodes.filter((node) => node.cluster === clusterId);
  if (!members.length) return;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const node of members) {
    minX = Math.min(minX, node.wx);
    maxX = Math.max(maxX, node.wx);
    minY = Math.min(minY, node.wy);
    maxY = Math.max(maxY, node.wy);
  }
  const spanX = Math.max(80, maxX - minX);
  const spanY = Math.max(80, maxY - minY);
  const margin = 90;
  scale = Math.max(
    MIN_SCALE,
    Math.min((width - margin * 2) / spanX, (height - margin * 2) / spanY, MAX_SCALE),
  );
  offsetX = width / 2 - ((minX + maxX) / 2) * scale;
  offsetY = height / 2 - ((minY + maxY) / 2) * scale;
}

/** Nearest node under the cursor, so small nodes stay clickable. */
function nodeAt(px: number, py: number): GraphNode | null {
  let best: GraphNode | null = null;
  let bestDistance = Infinity;
  for (const node of nodes) {
    if (!node.visible) continue;
    const distance = Math.hypot(node.sx - px, node.sy - py);
    // A 12px minimum target keeps a tiny node reachable on a trackpad.
    if (distance <= Math.max(node.sr + 4, 12) && distance < bestDistance) {
      best = node;
      bestDistance = distance;
    }
  }
  return best;
}

/** How much of a summary the tooltip shows before it offers the rest. */
const TIP_SUMMARY_CHARS = 420;

/**
 * The start of a summary, cut on a boundary.
 *
 * A raw character slice ends mid-word ("DCDCs (Direct"), and a CSS line clamp
 * hides the rest with no way to reach it. This cuts at the last sentence end,
 * or failing that the last space, and says how much was left out.
 */
function summaryExcerpt(text: string): string {
  const flat = text.replace(/\s+/g, " ").trim();
  if (flat.length <= TIP_SUMMARY_CHARS) return flat;
  const head = flat.slice(0, TIP_SUMMARY_CHARS);
  const sentence = Math.max(
    head.lastIndexOf(". "),
    head.lastIndexOf("? "),
    head.lastIndexOf("! "),
  );
  const cut = sentence > TIP_SUMMARY_CHARS / 2 ? sentence + 1 : head.lastIndexOf(" ");
  const kept = cut > 0 ? head.slice(0, cut) : head;
  return `${kept} … (+${flat.length - kept.length} chars, double-click to read)`;
}

function showTip(node: GraphNode, x: number, y: number) {
  tip.innerHTML = "";
  const title = document.createElement("div");
  title.className = "neural-tip-title";
  title.textContent = fmtDate(node.started_at);
  const meta = document.createElement("div");
  meta.className = "neural-tip-meta";
  const parts = [node.clusterLabel];
  if (node.duration_s) parts.push(`${Math.round(node.duration_s)} s`);
  parts.push(`${node.segments} keys`);
  meta.textContent = parts.join(" · ");
  tip.append(title, meta);
  if (node.summary) {
    const body = document.createElement("div");
    body.className = "neural-tip-body";
    body.textContent = summaryExcerpt(node.summary);
    tip.appendChild(body);
  }
  tip.classList.add("show");
  // Keep the tip inside the canvas so it never clips at the right edge.
  const rect = tip.getBoundingClientRect();
  const left = Math.min(x + 16, width - rect.width - 12);
  const top = Math.min(y + 16, height - rect.height - 12);
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(8, top)}px`;
}

function hideTip() {
  tip.classList.remove("show");
}

function setFocus(id: string | null) {
  focused = id;
  clearFocus.classList.toggle("hidden", id === null);
}

async function openConversation(sessionId: string) {
  drawer.classList.add("open");
  drawer.setAttribute("aria-hidden", "false");
  drawerBody.innerHTML = "";
  const loading = document.createElement("div");
  loading.className = "drawer-loading";
  loading.textContent = "loading…";
  drawerBody.appendChild(loading);
  try {
    const response = await fetch(`/api/conversation/${encodeURIComponent(sessionId)}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const row = (await response.json()) as Conversation;
    renderConversation(row);
  } catch (error) {
    drawerBody.innerHTML = "";
    const failed = document.createElement("div");
    failed.className = "drawer-error";
    failed.textContent = `Could not load that conversation: ${String(error)}`;
    drawerBody.appendChild(failed);
  }
}

function renderConversation(row: Conversation) {
  drawerBody.innerHTML = "";

  const head = document.createElement("div");
  head.className = "drawer-head";
  const eyebrow = document.createElement("div");
  eyebrow.className = "eyebrow";
  eyebrow.textContent = fmtDate(row.started_at);
  const title = document.createElement("h2");
  title.textContent = row.id;
  head.append(eyebrow, title);

  const facts = document.createElement("dl");
  facts.className = "drawer-facts";
  const add = (label: string, value: string | null | undefined) => {
    if (!value) return;
    const dt = document.createElement("dt");
    dt.textContent = label;
    const dd = document.createElement("dd");
    dd.textContent = value;
    facts.append(dt, dd);
  };
  add("duration", row.duration_s ? `${Math.round(row.duration_s)} s` : null);
  add("device", row.device);
  add("model", row.model);
  add("language", row.language);
  add("audio", row.audio);

  drawerBody.append(head, facts);

  if (row.keys?.length) {
    const keys = document.createElement("div");
    keys.className = "drawer-keys";
    for (const key of row.keys) {
      const chip = document.createElement("span");
      chip.className = "key-chip";
      chip.textContent = key;
      keys.appendChild(chip);
    }
    drawerBody.appendChild(keys);
  }

  const section = (heading: string, body: string) => {
    const wrap = document.createElement("section");
    wrap.className = "drawer-section";
    const h = document.createElement("h3");
    h.textContent = heading;
    const p = document.createElement("p");
    p.textContent = body;
    wrap.append(h, p);
    return wrap;
  };
  if (row.summary) drawerBody.appendChild(section("Summary", row.summary));
  if (row.transcript) {
    drawerBody.appendChild(section("Transcript", row.transcript));
  }
}

function closeDrawer() {
  drawer.classList.remove("open");
  drawer.setAttribute("aria-hidden", "true");
}

async function checkHealth() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error(`health ${response.status}`);
    await response.json();
    status.classList.remove("bad");
    status.classList.add("ok");
    statusText.textContent = "online";
  } catch {
    status.classList.remove("ok");
    status.classList.add("bad");
    statusText.textContent = "offline";
  }
}

async function load() {
  try {
    const response = await fetch("/api/neural");
    if (!response.ok) throw new Error(`neural ${response.status}`);
    data = (await response.json()) as NeuralData;
  } catch (error) {
    graphCount.textContent = "graph unavailable";
    status.classList.remove("ok");
    status.classList.add("bad");
    statusText.textContent = "offline";
    console.error(error);
    return;
  }
  build();
  renderLegend();
  fit();
  graphCount.textContent = `${data.nodes.length} conversations · ${data.links.length} links · ${data.clusters.length} topics`;
}

canvas.addEventListener("mousedown", (event) => {
  dragging = true;
  dragMoved = false;
  dragStartX = event.offsetX;
  dragStartY = event.offsetY;
  dragOriginX = offsetX;
  dragOriginY = offsetY;
});

window.addEventListener("mousemove", (event) => {
  if (dragging) {
    const dx = event.clientX - canvas.getBoundingClientRect().left - dragStartX;
    const dy = event.clientY - canvas.getBoundingClientRect().top - dragStartY;
    if (Math.hypot(dx, dy) > 4) dragMoved = true;
    offsetX = dragOriginX + dx;
    offsetY = dragOriginY + dy;
    hideTip();
    return;
  }
  if (event.target !== canvas) return;
  const node = nodeAt(event.offsetX, event.offsetY);
  if (node !== hovered) {
    hovered = node;
    canvas.style.cursor = node ? "pointer" : "grab";
  }
  if (node) showTip(node, event.offsetX, event.offsetY);
  else hideTip();
});

window.addEventListener("mouseup", (event) => {
  if (!dragging) return;
  dragging = false;
  if (dragMoved || event.target !== canvas) return;
  const node = nodeAt(event.offsetX, event.offsetY);
  if (!node) {
    setFocus(null);
    return;
  }
  // A short delay separates a single click from a double click.
  clearTimeout(clickTimer);
  clickTimer = setTimeout(() => {
    clickTimer = undefined;
    setFocus(node.id);
  }, 220);
});

canvas.addEventListener("dblclick", (event) => {
  clearTimeout(clickTimer);
  clickTimer = undefined;
  const node = nodeAt(event.offsetX, event.offsetY);
  if (node) openConversation(node.id);
});

canvas.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    zoomAt(event.offsetX, event.offsetY, event.deltaY < 0 ? 1.15 : 1 / 1.15);
  },
  { passive: false },
);

$("#zoom-in").addEventListener("click", () => zoomAt(width / 2, height / 2, 1.3));
$("#zoom-out").addEventListener("click", () => zoomAt(width / 2, height / 2, 1 / 1.3));
$("#zoom-reset").addEventListener("click", fit);
clearFocus.addEventListener("click", () => setFocus(null));
$("#drawer-close").addEventListener("click", closeDrawer);

window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    if (drawer.classList.contains("open")) closeDrawer();
    else setFocus(null);
  }
});

window.addEventListener("resize", resize);

resize();
load();
checkHealth();
setInterval(checkHealth, 15000);
requestAnimationFrame(frame);
