import { parseArgs } from "node:util";
import { basename, resolve } from "node:path";

import { config, ensureDirs } from "./config.ts";
import { CohereTranscriber } from "./asr.ts";
import { InferenceClient } from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import { runSerial } from "./receiver.ts";
import { askTree } from "./tree.ts";
import { LlmNavigator } from "./tree-llm.ts";
import { extractKeys } from "./keys.ts";
import { startServer, SearchService } from "./api.ts";
import {
  buildEntry,
  runWorker,
  transcribeRecording,
  type Summarizer,
  type Transcriber,
} from "./worker.ts";
import type { EntryRow } from "./types.ts";

const log = logger("cli");

function text(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

function numberValue(value: unknown, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function flag(value: unknown): boolean {
  return value === true || value === "true";
}

function valuesOf(args: string[], options: Record<string, { type: "string" | "boolean" }>) {
  return parseArgs({ args, options, allowPositionals: true, strict: true });
}

function print(value: unknown): void {
  console.log(JSON.stringify(value, null, 2));
}

async function receiver(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    serial: { type: "string" },
    out: { type: "string" },
  });
  ensureDirs();
  await runSerial(
    text(parsed.values.serial, config.serialDevice),
    resolve(text(parsed.values.out, config.recordingsDir)),
  );
}

async function worker(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    recordings: { type: "string" },
    poll: { type: "string" },
    once: { type: "boolean" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  const recordings = resolve(text(parsed.values.recordings, config.recordingsDir));
  const inference = new InferenceClient();
  const asr = new CohereTranscriber();
  const transcriber: Transcriber & Summarizer = {
    transcribe: (path) => asr.transcribe(path),
    summarize: (text) => inference.summarize(text),
  };
  // Keys are extracted here, from the transcript, so the tree has its lexical
  // anchors the moment the conversation is stored. There is no index to ingest.
  const onStored = async (entry: EntryRow): Promise<void> => {
    const stored = knowledgeBase.read(entry.path);
    const keys = await extractKeys(stored.transcript, inference);
    if (!keys.length) {
      throw new Error(`${entry.id}: no search keys could be extracted`);
    }
    knowledgeBase.write(root, { ...stored, keys }, true);
    log.info(`${entry.id}: ${keys.length} keys`);
  };
  await runWorker({
    root,
    recordings,
    pollSeconds: numberValue(parsed.values.poll, config.workerPollSeconds),
    transcriber,
    once: flag(parsed.values.once),
    ready: async () => {
      if (!asr.available()) {
        log.warn(
          `ASR not ready: need ${asr.binary} and ${asr.model}`,
        );
        return false;
      }
      // The language model summarizes and extracts keys, so a conversation is
      // only stored once it is answering.
      const llm = await inference.health();
      if (!llm) log.warn(`language model unavailable at ${inference.url}`);
      return llm;
    },
    onStored,
  });
  // The resident host holds ~2.4 GB; never leave it behind in a one-shot run.
  await asr.close();
}

async function serve(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    "no-ask": { type: "boolean" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  // The graph needs no model, so `web` starts whether or not one is running.
  // Question answering is attached only when the LLM answers, and `/health`
  // reports which of the two you have.
  let navigator: LlmNavigator | null = null;
  if (!flag(parsed.values["no-ask"])) {
    const client = new InferenceClient();
    if (await client.health()) {
      navigator = new LlmNavigator(client);
    } else {
      log.warn(
        `no language model at ${client.url}; serving the graph only. ` +
          "Run `bun run dev` for question answering.",
      );
    }
  }
  const service = new SearchService({ knowledgeBaseDir: root, navigator });
  await service.initialize();
  startServer(service);
}

async function keysCommand(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    force: { type: "boolean" },
  });
  const root = resolve(
    text(parsed.values["knowledge-base"], config.knowledgeBaseDir),
  );
  const force = flag(parsed.values.force);
  const client = new InferenceClient();
  const rows = knowledgeBase.walk(root);
  let updated = 0;
  for (const { path, entry } of rows) {
    if (entry.keys.length && !force) continue;
    const keys = await extractKeys(entry.transcript, client);
    if (!keys.length) {
      log.warn(`${entry.id}: no keys extracted`);
      continue;
    }
    knowledgeBase.write(root, { ...entry, keys }, true);
    updated += 1;
    log.info(`${entry.id}: ${keys.length} keys`);
  }
  print({ conversations: rows.length, updated });
}

async function treeCommand(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    beam: { type: "string" },
    leaves: { type: "string" },
    json: { type: "boolean" },
  });
  const query = parsed.positionals.join(" ").trim();
  if (!query) throw new Error("tree needs a query");
  const root = resolve(
    text(parsed.values["knowledge-base"], config.knowledgeBaseDir),
  );
  const result = await askTree(query, {
    root,
    navigator: new LlmNavigator(),
    navigate: {
      beam: numberValue(parsed.values.beam, 3),
      maxLeaves: numberValue(parsed.values.leaves, 3),
    },
  });
  if (flag(parsed.values.json)) {
    print(result);
    return;
  }
  console.log(result.answer);
  console.log("");
  console.log(`considered ${result.considered.length} nodes, ${result.backtracks} backtracks`);
  for (const hit of result.hits) {
    console.log(`  ✓ ${hit.id} via ${hit.route.path.join(" › ")}`);
  }
  for (const miss of result.rejected) {
    console.log(`  ✗ ${miss.id}: ${miss.reason}`);
  }
}

async function main(): Promise<void> {
  const [command, ...rest] = process.argv.slice(2);
  if (!command || command === "help" || command === "--help" || command === "-h") {
    console.log(
      [
        "usage: bun run <command> [options]",
        "",
        "  receiver       read CREC records from the USB CDC device",
        "  worker         transcribe and summarize finished recordings",
        "  serve          serve the API and web UI",
        "  keys           extract search keys into conversation frontmatter",
        "  tree <q>       query by walking the knowledge-base tree",
        "  to-knowledge-base <wav>  turn one recording into an entry; skips if stored",
        "  conversations  list recent conversations",
        "  show <id>      print one conversation",
        "  process <wav>  alias for to-knowledge-base",
        "  transcribe <wav>  print one transcript",
        "",
        "models: bun run load-models | bun run unload-models",
        "development: bun run dev",
      ].join("\n"),
    );
    return;
  }

  if (command === "receiver") return receiver(rest);
  if (command === "worker") return worker(rest);
  if (command === "serve") return serve(rest);
  if (command === "keys") return keysCommand(rest);
  if (command === "tree") return treeCommand(rest);
  if (command === "conversations") {
    const parsed = valuesOf(rest, {
      limit: { type: "string" },
      "knowledge-base": { type: "string" },
    });
    print(
      knowledgeBase.recent(
        resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir)),
        numberValue(parsed.values.limit, 20),
      ),
    );
    return;
  }
  if (command === "show") {
    const parsed = valuesOf(rest, {
      "knowledge-base": { type: "string" },
    });
    const id = parsed.positionals[0];
    if (!id) throw new Error("show needs a session id");
    const row = knowledgeBase.get(
      resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir)),
      id,
    );
    print(row ?? { error: "not found", id });
    return;
  }
  if (command === "process" || command === "to-knowledge-base") {
    const parsed = valuesOf(rest, {
      "knowledge-base": { type: "string" },
      force: { type: "boolean" },
      "retranscribe": { type: "boolean" },
    });
    const audio = parsed.positionals[0];
    if (!audio) throw new Error(`${command} needs a WAV path`);
    const root = resolve(
      text(parsed.values["knowledge-base"], config.knowledgeBaseDir),
    );
    const force = flag(parsed.values.force);
    ensureDirs();

    // The id is the filename, so the same recording always maps to the same
    // entry. Skip before touching a model: re-reading a stored conversation
    // must not cost a transcription or a summary.
    const sessionId = basename(resolve(audio)).replace(/\.[^.]+$/, "");
    if (!force && knowledgeBase.exists(root, sessionId)) {
      const stored = knowledgeBase.get(root, sessionId);
      log.info(`${sessionId} is already in the knowledge base; skipping`);
      print({ skipped: "already stored", id: sessionId, ...stored });
      return;
    }

    // --force redoes this stage only; --retranscribe also redoes speech-to-text.
    // Without the distinction, changing a summary prompt would cost a full
    // transcription.
    const asr = new CohereTranscriber();
    const inference = new InferenceClient();
    try {
      const stored = await transcribeRecording(resolve(audio), asr, {
        force: force && flag(parsed.values.retranscribe),
      });
      const row = await buildEntry(
        stored,
        { summarize: (text) => inference.summarize(text) },
        root,
        { force },
      );
      // Keys are what the tree navigates by, so a conversation without them is
      // unreachable; treat a failure here as a failed job, not a stored entry.
      const entry = knowledgeBase.read(row.path);
      const keys = await extractKeys(entry.transcript, inference);
      if (!keys.length) throw new Error(`${row.id}: no search keys extracted`);
      knowledgeBase.write(root, { ...entry, keys }, true);
      print({ ...row, keys });
    } finally {
      await asr.close();
    }
    return;
  }
  if (command === "transcribe") {
    const parsed = valuesOf(rest, {
      json: { type: "boolean" },
      force: { type: "boolean" },
      language: { type: "string" },
    });
    const audio = parsed.positionals[0];
    if (!audio) throw new Error("transcribe needs a WAV path");
    const client = new CohereTranscriber({
      language: text(parsed.values.language, config.asrLanguage),
    });
    try {
      // Stage 1 only: speech to text, persisted under data/transcripts/. The
      // knowledge-base entry is a separate command, so re-summarising never
      // pays for speech-to-text again.
      const stored = await transcribeRecording(resolve(audio), client, {
        force: flag(parsed.values.force),
      });
      const payload = flag(parsed.values.json)
        ? JSON.stringify(stored, null, 2)
        : stored.transcript.text;
      console.log(payload);
    } finally {
      await client.close();
    }
    return;
  }

  throw new Error(`unknown command: ${command}`);
}

main().catch((error) => {
  log.error("command failed", error);
  process.exitCode = 1;
});
