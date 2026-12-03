import {
  closeSync,
  existsSync,
  fsyncSync,
  mkdirSync,
  openSync,
  readFileSync,
  readdirSync,
  renameSync,
  statSync,
  unlinkSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import { basename, dirname, join } from "node:path";
import { parse as parseYaml, stringify as stringifyYaml } from "yaml";

import { logger } from "./log.ts";
import type { Entry, EntryRow } from "./types.ts";

const log = logger("knowledge-base");
const SCHEMA_VERSION = 1;
const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

export function dateFor(entry: Entry): string {
  const date = entry.startedAt?.slice(0, 10);
  return date && DATE_RE.test(date) ? date : "unknown";
}

export function pathFor(root: string, entry: Entry): string {
  return join(root, dateFor(entry), `${entry.id}.md`);
}

function entryFiles(root: string): string[] {
  if (!existsSync(root)) return [];
  const files: string[] = [];
  for (const day of readdirSync(root, { withFileTypes: true })) {
    if (!day.isDirectory()) continue;
    for (const file of readdirSync(join(root, day.name), {
      withFileTypes: true,
    })) {
      if (file.isFile() && file.name.endsWith(".md")) {
        files.push(join(root, day.name, file.name));
      }
    }
  }
  return files.sort();
}

export function find(root: string, sessionId: string): string | null {
  const matches = entryFiles(root).filter(
    (path) => basename(path) === `${sessionId}.md`,
  );
  if (matches.length > 1) {
    throw new Error(`duplicate conversation id: ${sessionId}`);
  }
  return matches[0] ?? null;
}

export function exists(root: string, sessionId: string): boolean {
  return find(root, sessionId) !== null;
}

function render(entry: Entry): string {
  const meta = {
    schema: SCHEMA_VERSION,
    id: entry.id,
    device: entry.device,
    started_at: entry.startedAt,
    ended_at: entry.endedAt,
    duration_s: entry.durationS,
    language: entry.language,
    model: entry.model,
    audio: entry.audio,
    audio_bytes: entry.audioBytes,
    status: entry.status,
    created_at: entry.createdAt,
  };
  const frontmatter = stringifyYaml(meta, { lineWidth: 0 });
  const body =
    `# Summary\n\n${entry.summary.trim()}\n\n` +
    `# Transcript\n\n${entry.transcript.trim()}\n`;
  return `---\n${frontmatter}---\n\n${body}`;
}

/** Write one conversation atomically. Existing files are kept unless forced. */
export function write(
  root: string,
  entry: Entry,
  force = false,
): string {
  const path = pathFor(root, entry);
  if (existsSync(path) && !force) return path;

  mkdirSync(join(root, dateFor(entry)), { recursive: true });
  const tmp = join(
    join(root, dateFor(entry)),
    `.${entry.id}.${process.pid}.${Date.now()}.tmp`,
  );
  try {
    const fd = openSync(tmp, "w");
    try {
      writeSync(fd, render(entry));
      fsyncSync(fd);
    } finally {
      closeSync(fd);
    }
    renameSync(tmp, path);
  } catch (error) {
    try {
      unlinkSync(tmp);
    } catch {
      // Best effort cleanup.
    }
    throw error;
  }
  return path;
}

function parseSections(body: string): [string, string] {
  const text = body.replace(/^\n+/, "");
  const summaryMarker = "# Summary\n";
  const transcriptMarker = "# Transcript\n";
  if (!text.startsWith(summaryMarker)) {
    throw new Error("missing # Summary section");
  }
  const rest = text.slice(summaryMarker.length);
  const split = rest.indexOf(transcriptMarker);
  if (split < 0) throw new Error("missing # Transcript section");
  return [
    rest.slice(0, split).trim(),
    rest.slice(split + transcriptMarker.length).trim(),
  ];
}

function stringOrNull(value: unknown): string | null {
  if (value === null || value === undefined) return null;
  if (value instanceof Date) return value.toISOString();
  return String(value);
}

function numberOrNull(value: unknown): number | null {
  if (value === null || value === undefined || value === "") return null;
  const number = Number(value);
  return Number.isFinite(number) ? number : null;
}

export function read(path: string): Entry {
  const text = readFileSync(path, "utf8");
  if (!text.startsWith("---\n")) {
    throw new Error(`${path}: missing frontmatter`);
  }
  const end = text.indexOf("\n---\n", 4);
  if (end < 0) throw new Error(`${path}: unclosed frontmatter`);
  const frontmatter = text.slice(4, end);
  const body = text.slice(end + 5);
  const parsed = parseYaml(frontmatter);
  if (
    typeof parsed !== "object" ||
    parsed === null ||
    Array.isArray(parsed)
  ) {
    throw new Error(`${path}: frontmatter is not a mapping`);
  }
  const meta = Object.fromEntries(Object.entries(parsed));
  const [summary, transcript] = parseSections(body);
  return {
    id: String(meta.id),
    device: String(meta.device ?? "unknown"),
    startedAt: stringOrNull(meta.started_at),
    endedAt: stringOrNull(meta.ended_at),
    durationS: numberOrNull(meta.duration_s),
    language: stringOrNull(meta.language),
    model: stringOrNull(meta.model),
    audio: stringOrNull(meta.audio),
    audioBytes: numberOrNull(meta.audio_bytes),
    status: String(meta.status ?? "transcribed"),
    createdAt: String(meta.created_at ?? ""),
    summary,
    transcript,
  };
}

export function walk(root: string): Array<{ path: string; entry: Entry }> {
  const rows: Array<{ path: string; entry: Entry }> = [];
  for (const path of entryFiles(root)) {
    try {
      rows.push({ path, entry: read(path) });
    } catch (error) {
      log.error(`ignoring malformed knowledge-base file ${path}`, error);
    }
  }
  return rows;
}

export function entryRow(
  entry: Entry,
  path: string,
  includeText = false,
): EntryRow {
  const row: EntryRow = {
    id: entry.id,
    device: entry.device,
    started_at: entry.startedAt,
    ended_at: entry.endedAt,
    duration_s: entry.durationS,
    language: entry.language,
    model: entry.model,
    audio: entry.audio,
    audio_bytes: entry.audioBytes,
    status: entry.status,
    created_at: entry.createdAt,
    path,
    summary: entry.summary,
  };
  if (includeText) row.transcript = entry.transcript;
  return row;
}

export function recent(root: string, limit = 20): EntryRow[] {
  return walk(root)
    .filter(({ entry }) => entry.startedAt !== null)
    .map(({ path, entry }) => entryRow(entry, path))
    .sort((a, b) => {
      const left = `${a.started_at ?? ""}\0${a.id}`;
      const right = `${b.started_at ?? ""}\0${b.id}`;
      return left < right ? 1 : left > right ? -1 : 0;
    })
    .slice(0, limit);
}

function snippet(text: string, query: string, width = 60): string {
  const index = text.toLowerCase().indexOf(query.toLowerCase());
  if (index < 0) return "";
  const start = Math.max(0, index - width);
  const end = Math.min(text.length, index + query.length + width);
  const prefix = start ? "…" : "";
  const suffix = end < text.length ? "…" : "";
  return `${prefix}${text.slice(start, end).replace(/\s+/g, " ").trim()}${suffix}`;
}

/** Simple substring search used when the hybrid index is absent. */
export function search(root: string, query: string, limit = 20): EntryRow[] {
  const needle = query.trim();
  if (!needle) return [];
  const rows: EntryRow[] = [];
  for (const { path, entry } of walk(root)) {
    const hit = snippet(entry.summary, needle) || snippet(entry.transcript, needle);
    if (!hit) continue;
    const row = entryRow(entry, path);
    row.snippet = hit;
    rows.push(row);
    if (rows.length >= limit) break;
  }
  return rows;
}

export function get(root: string, sessionId: string): EntryRow | null {
  const path = find(root, sessionId);
  if (!path) return null;
  return entryRow(read(path), path, true);
}

export function count(root: string): number {
  return walk(root).length;
}

export function audioBytes(path: string): number | null {
  try {
    return statSync(path).size;
  } catch {
    return null;
  }
}

export function writeRaw(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, text, "utf8");
}
