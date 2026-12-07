import { ensureDirs } from "./src/config.ts";
import { appServices, inferenceServices, type ServiceSpec } from "./src/services.ts";

const RESTART_MS = 2_000;

interface Child {
  spec: ServiceSpec;
  process: Bun.Subprocess;
  stopping: boolean;
}

const children = new Set<Child>();
let stopping = false;

function prefixLines(
  stream: ReadableStream<Uint8Array>,
  name: string,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  return (async () => {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline = buffer.indexOf("\n");
      while (newline >= 0) {
        const line = buffer.slice(0, newline);
        buffer = buffer.slice(newline + 1);
        if (line) console.log(`[${name}] ${line}`);
        newline = buffer.indexOf("\n");
      }
    }
    if (buffer) console.log(`[${name}] ${buffer}`);
  })();
}

function start(spec: ServiceSpec): void {
  const child: Child = {
    spec,
    stopping: false,
    process: Bun.spawn({
      cmd: spec.cmd,
      cwd: process.cwd(),
      env: { ...process.env, ...spec.env },
      stdout: "pipe",
      stderr: "pipe",
    }),
  };
  children.add(child);
  if (child.process.stdout instanceof ReadableStream) {
    void prefixLines(child.process.stdout, spec.name);
  }
  if (child.process.stderr instanceof ReadableStream) {
    void prefixLines(child.process.stderr, spec.name);
  }

  void child.process.exited.then((code) => {
    children.delete(child);
    if (stopping || child.stopping) return;
    console.error(
      `[dev] ${spec.name} exited (${code}); restarting in ${RESTART_MS / 1000}s`,
    );
    setTimeout(() => {
      if (!stopping && !child.stopping) start(spec);
    }, RESTART_MS);
  });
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

async function shutdown(code = 0): Promise<void> {
  if (stopping) return;
  stopping = true;
  console.log("[dev] stopping services");
  for (const child of children) {
    child.stopping = true;
    child.process.kill("SIGTERM");
  }
  await Promise.all(
    [...children].map(async (child) => {
      await Promise.race([
        child.process.exited,
        Bun.sleep(3_000).then(() => child.process.kill("SIGKILL")),
      ]);
    }),
  );
  process.exit(code);
}

process.once("SIGINT", () => void shutdown());
process.once("SIGTERM", () => void shutdown());

ensureDirs();

const inference = inferenceServices();
for (const spec of inference) start(spec);
if (inference.length) {
  const states = await Promise.all(
    inference.map(async (spec) => [spec.name, await waitHealthy(spec)] as const),
  );
  const unhealthy = states.filter(([, healthy]) => !healthy).map(([name]) => name);
  if (unhealthy.length) {
    // Every model is required: starting the UI without them only produces a
    // service that fails on each request.
    console.error(`[dev] ${unhealthy.join(", ")} never became healthy; stopping`);
    await shutdown(1);
  }
}

for (const spec of appServices()) start(spec);

console.log("[dev] ready — Ctrl-C stops everything");
await new Promise<void>(() => {});
