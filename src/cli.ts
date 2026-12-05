import { parseArgs } from "node:util";
import { resolve } from "node:path";

import { config, ensureDirs } from "./config.ts";
import { CohereTranscriber } from "./asr.ts";
import { EmbeddingClient, InferenceClient } from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import { runSerial } from "./receiver.ts";
import { Index } from "./search.ts";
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
    try {
      await index.ingest(entry.path, { embedder });
    } catch (error) {
      log.warn(`index update failed for ${entry.id}`, error);
    }
  };
  if (!index.exists()) {
    log.warn(`no search index at ${index.path}; run \`bun run index\` once`);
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
      return inference.health();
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
    "lexical-only": { type: "boolean" },
    "template-only": { type: "boolean" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  const indexPath = resolve(text(parsed.values.index, config.indexPath));
  const embedder = flag(parsed.values["lexical-only"]) ? null : new EmbeddingClient();
  const answerer = flag(parsed.values["template-only"]) ? null : new InferenceClient();
  if (answerer && !(await answerer.health())) {
    log.warn(
      `no language model at ${answerer.url}; answers will be quote-only. ` +
        "Run `bun run dev:web` to start inference, worker, and UI together.",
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
    "lexical-only": { type: "boolean" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  const indexPath = resolve(text(parsed.values.index, config.indexPath));
  const embedder = flag(parsed.values["lexical-only"]) ? null : new EmbeddingClient();
  const available = embedder ? await embedder.health() : false;
  if (embedder && !available) {
    log.warn(
      `embeddings server unavailable at ${embedder.url}; building lexical index only`,
    );
  }
  const index = new Index(indexPath);
  try {
    print(
      await index.build(root, {
        embedder: available ? embedder : null,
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
    "lexical-only": { type: "boolean" },
    start: { type: "string" },
    end: { type: "string" },
    index: { type: "string" },
    "knowledge-base": { type: "string" },
  });
  const query = parsed.positionals.join(" ").trim();
  if (!query) throw new Error("search needs a query");
  const indexPath = resolve(text(parsed.values.index, config.indexPath));
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  const index = new Index(indexPath);
  if (!index.exists()) {
    log.warn(`search index missing at ${indexPath}; using Markdown search`);
    print(knowledgeBase.search(root, query, numberValue(parsed.values.limit, 10)));
    return;
  }
  const embedder = flag(parsed.values["lexical-only"]) ? null : new EmbeddingClient();
  print(
    await index.search(query, {
      limit: numberValue(parsed.values.limit, 10),
      embedder,
      lexicalOnly: flag(parsed.values["lexical-only"]),
      exact: flag(parsed.values.exact),
      startDate: text(parsed.values.start, "") || null,
      endDate: text(parsed.values.end, "") || null,
    }),
  );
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
