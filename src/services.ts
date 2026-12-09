import { existsSync } from "node:fs";
import { basename, join } from "node:path";

import { config } from "./config.ts";

export interface ServiceSpec {
  name: string;
  kind: "inference" | "app";
  cmd: string[];
  env?: Record<string, string>;
  health?: string;
}

function env(name: string, fallback: string): string {
  const value = process.env[name];
  return value === undefined || value === "" ? fallback : value;
}

function firstExisting(paths: string[]): string | null {
  return paths.find((path) => existsSync(path)) ?? null;
}

export function inferenceServices(): ServiceSpec[] {
  const localLlama = join(
    config.home,
    "vendor",
    "llama.cpp",
    "bin",
    "llama-server",
  );
  const configured = process.env.REPARTEE_LLAMA_SERVER;
  const llama = configured
    ? (Bun.which(configured) ?? (existsSync(configured) ? configured : null))
    : (Bun.which("llama-server") ??
      (existsSync(localLlama) ? localLlama : null));
  if (!llama) {
    throw new Error(
      "llama-server not found; rebuild the devcontainer or set REPARTEE_LLAMA_SERVER.",
    );
  }

  const llm = firstExisting([
    env("REPARTEE_LLM_GGUF", ""),
    join(
      config.home,
      "models",
      "Qwen3-4B-Instruct-2507-GGUF",
      "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    ),
  ]);

  const specs: ServiceSpec[] = [];
  const ngl = env("REPARTEE_NGL", "99");
  if (llm) {
    specs.push({
      name: "llm",
      kind: "inference",
      cmd: [
        llama,
        "-m",
        llm,
        "-c",
        "8192",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "-ngl",
        ngl,
      ],
      health: "http://127.0.0.1:8080/health",
    });
  } else {
    // Summaries, key extraction and answers all require the model; there is no
    // path that works without it.
    throw new Error(
      "Qwen3-4B-Instruct-2507 GGUF not found; summaries and answers cannot run. " +
        "Set REPARTEE_LLM_GGUF.",
    );
  }
  return specs;
}

function serialPresent(path: string): boolean {
  if (path.startsWith("/dev/")) {
    return existsSync(`/sys/class/tty/${basename(path)}`);
  }
  return existsSync(path);
}

/** The ASR host binary and the ASR GGUF are both required before the worker runs. */
export function asrPresent(): boolean {
  const missing = [config.asrBinary, config.asrModel].filter(
    (path) => !existsSync(path),
  );
  if (missing.length) {
    console.warn(
      `[dev] ASR not ready; the worker will stay idle. Missing: ${missing.join(", ")}`,
    );
    return false;
  }
  return true;
}

export function appServices(): ServiceSpec[] {
  const specs: ServiceSpec[] = [];
  const capture = process.env.REPARTEE_DEV_CAPTURE !== "0";
  if (capture) {
    if (serialPresent(config.serialDevice)) {
      specs.push({
        name: "receiver",
        kind: "app",
        cmd: [process.execPath, "run", "src/cli.ts", "receiver"],
      });
    } else {
      console.warn(
        `[dev] serial device ${config.serialDevice} not present; skipping receiver.`,
      );
    }
  }
  if (asrPresent()) {
    specs.push({
      name: "worker",
      kind: "app",
      cmd: [process.execPath, "run", "src/cli.ts", "worker"],
    });
  }
  specs.push({
    name: "web",
    kind: "app",
    cmd: [process.execPath, "run", "src/cli.ts", "serve"],
  });
  return specs;
}
