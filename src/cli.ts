import { parseArgs } from "node:util";
import { resolve } from "node:path";

import { config, ensureDirs } from "./config.ts";
import { CohereTranscriber } from "./asr.ts";
import { EmbeddingClient, InferenceClient } from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import { runSerial } from "./receiver.ts";
import { Index } from "./search.ts";
import { askTree } from "./tree.ts";
import { LlmNavigator } from "./tree-llm.ts";
import { extractKeys } from "./keys.ts";
import { startServer, SearchService } from "./api.ts";
import {
  processRecording,
  runWorker,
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
  const transcriber: Transcriber = {
    transcribe: (path) => asr.transcribe(path),
    summarize: (text) => inference.summarize(text),
  };
  const index = new Index(config.indexPath);
  const embedder = new EmbeddingClient();
  // Indexing one new conversation must not depend on the archive's size, so
  // ingest that entry alone. `bun run index` stays the full repair path.
  const onStored = async (entry: EntryRow): Promise<void> => {
    await index.ingest(entry.path, { embedder });
  };
  if (!index.exists()) {
    throw new Error(`no search index at ${index.path}; run \`bun run index\` once`);
  }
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
      // Both GPU servers gate the pipeline: the worker summarizes with omni
      // and embeds with granite, so a conversation is only stored once both
      // are answering.
      const [llm, embeddings] = await Promise.all([
        inference.health(),
        embedder.health(),
      ]);
      if (!llm) log.warn(`language model unavailable at ${inference.url}`);
      if (!embeddings) log.warn(`embeddings unavailable at ${embedder.url}`);
      return llm && embeddings;
    },
    onStored,
  });
  // The resident host holds ~2.4 GB; never leave it behind in a one-shot run.
  await asr.close();
}

async function serve(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    index: { type: "string" },
    "knowledge-base": { type: "string" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  const indexPath = resolve(text(parsed.values.index, config.indexPath));
  const embedder = new EmbeddingClient();
  const answerer = new InferenceClient();
  // Fail at startup rather than per request: a UI that answers "model
  // unavailable" on every query is harder to diagnose than a refusal to start.
  const [llm, embeddings] = await Promise.all([
    answerer.health(),
    embedder.health(),
  ]);
  if (!llm) {
    throw new Error(
      `no language model at ${answerer.url}; start it with \`bun run dev:web\``,
    );
  }
  if (!embeddings) {
    throw new Error(
      `no embeddings server at ${embedder.url}; start it with \`bun run dev:web\``,
    );
  }
  const service = new SearchService({
    indexPath,
    knowledgeBaseDir: root,
    embedder,
    answerer,
  });
  await service.initialize();
  startServer(service);
}

async function indexCommand(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    index: { type: "string" },
    rebuild: { type: "boolean" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  const indexPath = resolve(text(parsed.values.index, config.indexPath));
  const embedder = new EmbeddingClient();
  if (!(await embedder.health())) {
    throw new Error(
      `no embeddings server at ${embedder.url}; an index without vectors is not searchable`,
    );
  }
  const index = new Index(indexPath);
  try {
    print(
      await index.build(root, {
        embedder,
        rebuild: flag(parsed.values.rebuild),
      }),
    );
  } catch (error) {
    log.error("index build failed", error);
    process.exitCode = 1;
  }
}

async function searchCommand(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    limit: { type: "string" },
    exact: { type: "boolean" },
    start: { type: "string" },
    end: { type: "string" },
    index: { type: "string" },
  });
  const query = parsed.positionals.join(" ").trim();
  if (!query) throw new Error("search needs a query");
  const indexPath = resolve(text(parsed.values.index, config.indexPath));
  const index = new Index(indexPath);
  print(
    await index.search(query, {
      limit: numberValue(parsed.values.limit, 10),
      embedder: new EmbeddingClient(),
      exact: flag(parsed.values.exact),
      startDate: text(parsed.values.start, "") || null,
      endDate: text(parsed.values.end, "") || null,
    }),
  );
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
        "  index          build or update the hybrid search index",
        "  search <q>     query the index",
        "  keys           extract search keys into conversation frontmatter",
        "  tree <q>       query by walking the knowledge-base tree",
        "  conversations  list recent conversations",
        "  show <id>      print one conversation",
        "  process <wav>  process one recording",
        "  transcribe <wav>  print one transcript",
        "",
        "development: bun run dev",
      ].join("\n"),
    );
    return;
  }

  if (command === "receiver") return receiver(rest);
  if (command === "worker") return worker(rest);
  if (command === "serve") return serve(rest);
  if (command === "index") return indexCommand(rest);
  if (command === "keys") return keysCommand(rest);
  if (command === "tree") return treeCommand(rest);
  if (command === "search") {
    return searchCommand(rest);
  }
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
  if (command === "process") {
    const parsed = valuesOf(rest, {
      "knowledge-base": { type: "string" },
      force: { type: "boolean" },
    });
    const audio = parsed.positionals[0];
    if (!audio) throw new Error("process needs a WAV path");
    ensureDirs();
    const asr = new CohereTranscriber();
    const inference = new InferenceClient();
    try {
      const row = await processRecording(
        resolve(audio),
        {
          transcribe: (path) => asr.transcribe(path),
          summarize: (text) => inference.summarize(text),
        },
        resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir)),
        { force: flag(parsed.values.force) },
      );
      print(row);
    } finally {
      await asr.close();
    }
    return;
  }
  if (command === "transcribe") {
    const parsed = valuesOf(rest, {
      json: { type: "boolean" },
      out: { type: "string" },
      language: { type: "string" },
    });
    const audio = parsed.positionals[0];
    if (!audio) throw new Error("transcribe needs a WAV path");
    const client = new CohereTranscriber({
      language: text(parsed.values.language, config.asrLanguage),
    });
    try {
      const transcript = await client.transcribe(resolve(audio));
      const payload = flag(parsed.values.json)
        ? JSON.stringify(transcript, null, 2)
        : transcript.text;
      const out = text(parsed.values.out, "");
      if (out) await Bun.write(resolve(out), `${payload}\n`);
      else console.log(payload);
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
