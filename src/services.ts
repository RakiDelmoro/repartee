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
    console.warn(
      "[dev] llama-server not found; rebuild the devcontainer or set REPARTEE_LLAMA_SERVER.",
    );
    return [];
  }

  const omni = firstExisting([
    env("REPARTEE_OMNI_GGUF", ""),
    join(config.home, "models", "LFM3-Omni-2B-GGUF", "LFM3-Omni-2B-Q4_K_M.gguf"),
  ]);
  const mmproj = firstExisting([
    env("REPARTEE_MMPROJ_GGUF", ""),
    join(
      config.home,
      "models",
      "LFM3-Omni-2B-GGUF",
      "mmproj-LFM3-Omni-2B-Q8_0.gguf",
    ),
  ]);
  const granite = firstExisting([
    env("REPARTEE_EMBEDDING_GGUF", ""),
    join(
      config.home,
      "models",
      "granite-embedding-english-r2-GGUF",
      "granite-embedding-english-r2-Q8_0.gguf",
    ),
  ]);

  const specs: ServiceSpec[] = [];
  const ngl = env("REPARTEE_NGL", "99");
  if (omni && mmproj) {
    specs.push({
      name: "omni",
      kind: "inference",
      cmd: [
        llama,
        "-m",
        omni,
        "--mmproj",
        mmproj,
        "-c",
        "8192",
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--reasoning",
        "off",
        "-ngl",
        ngl,
      ],
      health: "http://127.0.0.1:8080/health",
    });
  } else {
    console.warn(
      "[dev] LFM3-Omni GGUF not found; skipping ASR/summary. " +
        "Set REPARTEE_OMNI_GGUF and REPARTEE_MMPROJ_GGUF.",
    );
  }

  if (granite) {
    specs.push({
      name: "granite",
      kind: "inference",
      cmd: [
        llama,
        "-m",
        granite,
        "--embeddings",
        "--pooling",
        "cls",
        "-c",
        "8192",
        "--host",
        "127.0.0.1",
        "--port",
        "8081",
      ],
      health: "http://127.0.0.1:8081/health",
    });
  } else {
    console.warn(
      "[dev] Granite GGUF not found; search will be lexical only. " +
        "Set REPARTEE_EMBEDDING_GGUF.",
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
