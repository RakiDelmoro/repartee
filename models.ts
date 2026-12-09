/**
 * Load or unload the inference models without touching the app services.
 *
 *   bun run load-models     start llama-server for the LLM, wait for /health
 *   bun run unload-models   stop whatever this script started
 *
 * This exists so capture and browsing can run on their own: `bun run receiver`
 * and `bun run web` need no model at all, and the models only have to be
 * resident when the worker is transcribing or a question is being answered.
 * Loading costs ~50 s, so keeping them up between bursts is worth it.
 */

import { existsSync, mkdirSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";

import { inferenceServices, type ServiceSpec } from "./src/services.ts";

const PID_DIR = "/tmp/repartee-models";
const PID_FILE = `${PID_DIR}/pids`;

function readPids(): number[] {
  if (!existsSync(PID_FILE)) return [];
  try {
    return readFileSync(PID_FILE, "utf8")
      .split("\n")
      .map((line) => Number(line.trim()))
      .filter((pid) => Number.isInteger(pid) && pid > 0);
  } catch {
    return [];
  }
}

async function isAlive(pid: number): Promise<boolean> {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function unload(): Promise<void> {
  const pids = readPids();
  if (!pids.length) {
    console.log("no models loaded by this script");
    return;
  }
  let stopped = 0;
  for (const pid of pids) {
    if (!(await isAlive(pid))) continue;
    try {
      process.kill(pid, "SIGTERM");
      stopped += 1;
    } catch {
      // Already gone.
    }
  }
  // Give them a moment to release VRAM before reporting.
  await Bun.sleep(1_500);
  for (const pid of pids) {
    if (await isAlive(pid)) {
      try {
        process.kill(pid, "SIGKILL");
      } catch {
        // Exited between the check and the signal.
      }
    }
  }
  if (existsSync(PID_FILE)) unlinkSync(PID_FILE);
  console.log(`unloaded ${stopped} model process${stopped === 1 ? "" : "es"}`);
}

async function waitHealthy(spec: ServiceSpec, timeoutMs = 180_000): Promise<boolean> {
  if (!spec.health) return true;
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    try {
      const response = await fetch(spec.health, {
        signal: AbortSignal.timeout(1_000),
      });
      if (response.ok) return true;
    } catch {
      // Keep waiting until the server binds.
    }
    await Bun.sleep(500);
  }
  return false;
}

async function load(): Promise<void> {
  const existing = readPids();
  const alive = [];
  for (const pid of existing) if (await isAlive(pid)) alive.push(pid);
  if (alive.length) {
    console.log(`models already loaded (pid ${alive.join(", ")}); run unload-models first`);
    return;
  }

  const specs = inferenceServices();
  mkdirSync(PID_DIR, { recursive: true });
  const pids: number[] = [];
  for (const spec of specs) {
    // setsid puts the server in its own session, so it survives this script
    // exiting. Without that, Bun kills the child when the parent goes away and
    // the model disappears the moment `load-models` returns.
    const child = Bun.spawn(["setsid", ...spec.cmd], {
      cwd: process.cwd(),
      env: { ...process.env, ...spec.env },
      stdout: "ignore",
      stderr: "ignore",
      stdin: "ignore",
    });
    // setsid forks, so the pid we get is not the server's; find it by port.
    await Bun.sleep(400);
    const pid = await findPid(spec);
    if (pid) pids.push(pid);
    console.log(`[${spec.name}] started${pid ? ` (pid ${pid})` : ""}`);
  }
  writeFileSync(PID_FILE, `${pids.join("\n")}\n`);

  for (const spec of specs) {
    const healthy = await waitHealthy(spec);
    if (!healthy) {
      console.error(`[${spec.name}] never became healthy; unloading`);
      await unload();
      process.exit(1);
    }
    console.log(`[${spec.name}] ready`);
  }
  console.log("models loaded — run `bun run unload-models` to stop them");
  // The servers are detached, so this script must not keep the terminal open.
  process.exit(0);
}

/** The pid listening on a spec's port, which setsid's fork hides from us. */
async function findPid(spec: ServiceSpec): Promise<number | null> {
  const port = spec.health ? new URL(spec.health).port : null;
  if (!port) return null;
  const text = await Bun.$`ss -ltnp`.quiet().nothrow().text();
  for (const line of text.split("\n")) {
    if (!line.includes(`:${port}`)) continue;
    const match = line.match(/pid=(\d+)/);
    if (match) return Number(match[1]);
  }
  return null;
}

const command = process.argv[2] ?? "load";
if (command === "unload") await unload();
else await load();
