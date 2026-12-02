import { startServer } from "./server.ts";
import { existsSync, readdirSync, statSync } from "node:fs";
import { basename, join } from "node:path";

const ROOT = import.meta.dir;
const Python = `${ROOT}/.venv/bin/repartee`;
const API_URL = process.env.REPARTEE_API_URL ?? "http://127.0.0.1:8787";
const CAPTURE = process.env.REPARTEE_DEV_CAPTURE !== "0";
const SERIAL = process.env.REPARTEE_SERIAL ?? "/dev/ttyACM0";
const SERIAL_READY = SERIAL.startsWith("/dev/")
  ? existsSync(`/sys/class/tty/${basename(SERIAL)}`)
  : existsSync(SERIAL);
const KNOWLEDGE_BASE = process.env.REPARTEE_KNOWLEDGE_BASE ?? `${ROOT}/knowledge-base`;

const children: Bun.Subprocess[] = [];
let startedCapture = false;
let indexing = false;
let indexPending = false;
let indexPoll: ReturnType<typeof setInterval> | null = null;
let lastSignature = "";

async function healthy(): Promise<boolean> {
  try {
    const response = await fetch(`${API_URL}/health`, {
      signal: AbortSignal.timeout(800),
    });
    return response.ok;
  } catch {
    return false;
  }
}

function spawn(cmd: string[], extra: Record<string, string> = {}) {
  const child = Bun.spawn({
    cmd,
    cwd: ROOT,
    env: { ...process.env, ...extra },
    stdout: "inherit",
    stderr: "inherit",
  });
  children.push(child);
  return child;
}

async function stopCapture() {
  if (!startedCapture) return;
  const child = Bun.spawn({
    cmd: ["bash", `${ROOT}/scripts/stop.sh`],
    cwd: ROOT,
    stdout: "inherit",
    stderr: "inherit",
  });
  await child.exited;
}

function knowledgeSignature(): string {
  const files: string[] = [];
  const walk = (dir: string) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const path = join(dir, entry.name);
      if (entry.isDirectory()) {
        walk(path);
      } else if (entry.name.endsWith(".md")) {
        files.push(`${path}:${statSync(path).mtimeMs}`);
      }
    }
  };
  try {
    walk(KNOWLEDGE_BASE);
  } catch {
    return "";
  }
  return files.sort().join("|");
}

async function runIndex() {
  if (indexing) {
    indexPending = true;
    return;
  }
  indexing = true;
  console.log("indexing new knowledge-base entries…");
  const child = spawn([Python, "index"]);
  await child.exited;
  indexing = false;
  if (indexPending) {
    indexPending = false;
    void runIndex();
  }
}

function watchKnowledgeBase() {
  lastSignature = knowledgeSignature();
  indexPoll = setInterval(() => {
    const signature = knowledgeSignature();
    if (signature === lastSignature) return;
    lastSignature = signature;
    void runIndex();
  }, 3000);
}

async function cleanup() {
  if (indexPoll) clearInterval(indexPoll);
  for (const child of children) {
    if (child.exitCode === null) child.kill("SIGTERM");
  }
  await stopCapture();
}

process.on("SIGINT", async () => {
  await cleanup();
  process.exit(130);
});
process.on("SIGTERM", async () => {
  await cleanup();
  process.exit(143);
});

if (!(await healthy())) {
  console.log("starting Python search API…");
  const api = spawn([Python, "serve", "--host", "127.0.0.1", "--port", "8787"]);
  for (let i = 0; i < 120; i++) {
    if (await healthy()) break;
    if (api.exitCode !== null) break;
    await Bun.sleep(1000);
  }
  if (!(await healthy())) {
    console.error("Python search API did not become ready");
    await cleanup();
    process.exit(1);
  }
} else {
  console.log("using existing Python search API");
}

if (CAPTURE) {
  if (!SERIAL_READY) {
    console.log(`skipping capture: serial device ${SERIAL} not present`);
  } else {
    const running = Bun.spawnSync(["pgrep", "-f", "scripts/supervise.sh"]);
    if (running.exitCode !== 0) {
      console.log("starting receiver + worker…");
      const child = spawn(["bash", `${ROOT}/scripts/start.sh`]);
      await child.exited;
      startedCapture = child.exitCode === 0;
    } else {
      console.log("receiver + worker already running");
    }
  }
}

watchKnowledgeBase();
startServer();
