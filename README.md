# Repartee

Offline conversation recorder and searchable knowledge base.

```mermaid
flowchart LR
  R["XIAO ESP32-S3 Plus<br/>XVF3800 I2S"] --> W["receiver"]
  W -->|"WAV + .done"| Q["data/recordings/YYYY-MM-DD/"]
  Q --> K["worker"]
  K --> T["asr-host<br/>Cohere Transcribe (CPU)"]
  K --> L["llama-server<br/>Qwen3-4B"]
  K --> M["knowledge-base/YYYY-MM-DD/"]
  M --> U["web UI<br/>tree walk"]
```

All application code is Bun + TypeScript. Two local models do the work:
**Cohere Transcribe 2** for speech-to-text (a resident CPU process) and
**Qwen3-4B-Instruct-2507** for summaries, search keys, and answers (one
`llama-server` on the GPU).

There is no embedding model, no vector index and no database. The archive
itself is the index: retrieval walks
`knowledge-base/<month>/<day>/<id>.md`, reading each node's keys and summary
and choosing which children to open, then reads the real transcript before
answering.

The recorder firmware is
[`RakiDelmoro/conversation-recorder`](https://github.com/RakiDelmoro/conversation-recorder).
Its wire format is byte-compatible with `src/receiver.ts`.

## Hardware

- **XIAO ESP32-S3 Plus** on the **Seeed reSpeaker XVF3800 4-mic carrier**.
- XVF3800 must run **I2S firmware**, not USB-audio firmware:
  `respeaker_xvf3800_i2s_master_v1.0.9_48k.bin` for the default 48 kHz mode.
- Pins: BCLK GPIO8, WS GPIO7, DIN GPIO43, I2C SDA/SCL GPIO5/6, status LED
  GPIO21, USB D−/D+ GPIO19/20.

Build/flash instructions, the `srmodels.bin` model partition, and the custom
partition table live in the firmware README. Flash order: binary, model at
`0x400000`, partition table at `0x8000` last.

## Development: everything runs in the VS Code devcontainer

**This is the development phase. There is no production deployment** — no
`Dockerfile`, no `compose.yaml`, no images. Everything runs from this one
devcontainer; do not look for a deployment path, there isn't one yet.

In development, every service runs inside the single VS Code devcontainer on
Windows + Docker Desktop: the two `llama-server` processes, the receiver, the
worker, and the web UI. Nothing runs in a separate WSL distro, and `docker
compose` is not used.

### One-time setup

1. **Windows:** install [usbipd-win](https://github.com/dorssel/usbipd-win) and
   WSL 2 with a Linux distro (for example `Ubuntu-24.04`). Docker Desktop must
   use the WSL 2 backend.
2. **Windows, PowerShell as Administrator:** share the board once per USB port.
   Find it in `usbipd list` → **Connected**: the XIAO native USB device
   (`303a:1001`, `USB JTAG/serial debug unit`). Do not pick the FTDI
   `0403:6014` converter or the XVF3800 USB-audio port.

   ```powershell
   $BUSID = "5-1"               # replace with the current BUSID
   usbipd bind --busid $BUSID   # once per port/device
   ```

3. **VS Code:** `Dev Containers: Rebuild Container`. The image already carries
   `llama-server` and the ASR host binary; `postCreateCommand` runs
   `bun install` and downloads about 4.1 GB of model weights into `models/`.

`--device-cgroup-rule=c 166:* rwm` in `.devcontainer/devcontainer.json`
(`166` is the ttyACM major) lets the container open the serial device, and
`.devcontainer/setup-serial.sh` creates `/dev/ttyACM0` on every start.

### Daily flow

1. **Attach the board to WSL.** Windows PowerShell **as Administrator**, in its
   own window that stays open:

   ```powershell
   usbipd list
   usbipd attach --wsl --busid <BUSID> --auto-attach
   ```

   - usbipd 5.x takes the distribution as an argument to `--wsl`
     (`--wsl Ubuntu-24.04 --busid <BUSID>`); with no value it uses the default
     distro. The old `--wsl --distribution Ubuntu` form is rejected.
   - `--auto-attach` keeps re-attaching, so replugging the cable or moving the
     board to another port needs no new command. `usbipd bind` is per port.
   - The BUSID changes when you use another USB port; read it from
     `usbipd list`.
   - Close any Windows program holding the port (serial monitor, Arduino or
     ESP-IDF monitor) first; usbipd cannot attach a device in use.

2. **Open the devcontainer.** `VS Code → Dev Containers: Reopen in Container`.
   `postStartCommand` runs `bun install`, verifies the models, and runs
   `.devcontainer/setup-serial.sh`, which prints
   `[serial] /dev/ttyACM0 ready (c 166:0)`.

3. **Check the device is visible in the container** (VS Code terminal):

   ```bash
   ls -l /dev/ttyACM0
   ```

4. **Start all services** in the VS Code terminal:

   ```bash
   bun run dev
   ```

   `dev.ts` starts, in order: `llm` (`llama-server`, Qwen3-4B on
   `127.0.0.1:8080`), waits for its `/health`, then `receiver`, `worker`, and
   `web`. It prefixes every
   line with the service name, restarts a crashed service after 2 s, and
   `Ctrl-C` stops everything. A normal start looks like:

   ```text
   [llm] ... listening on 127.0.0.1:8080
   [receiver] serial: reading /dev/ttyACM0, writing to /workspaces/repartee/data/recordings
   [receiver] serial: /dev/ttyACM0 open
   [worker] watching /workspaces/repartee/data/recordings, writing /workspaces/repartee/knowledge-base
   [web] listening on http://127.0.0.1:3000
   [dev] ready — Ctrl-C stops everything
   ```

   `receiver` appears only when `/dev/ttyACM0` exists; if it is missing, `dev`
   prints `serial device /dev/ttyACM0 not present; skipping receiver` and the
   other services still run.

5. **Open the UI** at <http://127.0.0.1:3000>. New recordings appear in
   `data/recordings/YYYY-MM-DD/`; the worker picks up each `.done` file and
   writes `knowledge-base/YYYY-MM-DD/<id>.md`.

### Plugging in the board after the container is open

The daily flow above attaches the board *before* the container starts, so
`postStartCommand` creates `/dev/ttyACM0` for you. `/dev` inside the container
is a fresh tmpfs, so a board plugged in later has no node until you create it.
Without this step `bun run receiver` only logs
`open /dev/ttyACM0: No such file or directory` once a second.

1. **Windows, PowerShell as Administrator** — only if no auto-attach loop is
   already running:

   ```powershell
   usbipd list
   usbipd attach --wsl --busid <BUSID> --auto-attach
   ```

   A running `--auto-attach` loop re-attaches by itself when you replug into the
   **same USB port**. A **different port** has a new BUSID: `usbipd bind --busid
   <BUSID>` once, then attach.

2. **Container terminal** — required every time, because `postStartCommand`
   already ran:

   ```bash
   bash .devcontainer/setup-serial.sh   # -> /dev/ttyACM0 ready (c 166:0)
   ```

3. **Capture:**

   ```bash
   bun run receiver
   ```

Two things to watch:

- **Only one process may open the device.** If `bun run dev` started while
  `/dev/ttyACM0` existed, its receiver already owns the port and a second
  `bun run receiver` fails to open it. Stop one of them.
- **`bun run dev` decides at startup.** `serialPresent()` is checked once, when
  `dev` builds its service list. Attach the board after `dev` is running and it
  will not spawn a receiver; run `bun run receiver` in a second terminal.

After unplugging, `setup-serial.sh` leaves the old `/dev/ttyACM0` node in place,
so the receiver retries a dead node until you re-attach. Noisy, not harmful —
re-attaching restores the same major:minor.

### Running services individually

`bun run dev` is the supported path. Splitting it is useful when debugging one
service, but the receiver owns the serial device and only one process may open
it.

| Command | Starts |
|---|---|
| `bun run dev` | llm, receiver, worker, web |
| `bun run dev:web` | llm, worker, web — no receiver |
| `bun run receiver` | receiver only (foreground; `Ctrl-C` finalizes) |
| `bun run worker` | worker only |
| `bun run web` | API + UI only |

**The ASR host is not in that list.** `dev` does not supervise it: the worker
spawns `repartee-asr-host` as a child process on the first recording it
transcribes, keeps it for its lifetime, and respawns it if it crashes. So
`bun run dev`, `bun run dev:web`, and `bun run worker` all gain an ASR host as
soon as a recording is transcribed; `bun run transcribe` and `bun run process`
spawn one and close it on exit. It has no `/health` endpoint and no `[asr]` log
prefix — its output arrives as `worker: host: …`.

`bun run receiver` alone is enough for capture: it writes WAV files and `.done`
markers, and needs neither GPU nor models. `bun run dev:web` plus a separate
`bun run receiver` is the same split in two terminals. `bun run worker` alone
idles until ASR and the language model are both reachable.

### Device access in the devcontainer

usbipd attaches to the WSL 2 kernel shared by every distro, `docker-desktop`
included, so the board's ttyACM node appears in the container's sysfs even
though Docker Desktop cannot hot-plug USB. Only `/dev` and the device cgroup
are missing, and the devcontainer covers both:

```bash
cat /sys/class/tty/ttyACM0/dev   # 166:0 — the node the script recreates
bash .devcontainer/setup-serial.sh
```

| `setup-serial.sh` output | Meaning | Fix |
|---|---|---|
| `/dev/ttyACM0 ready (c 166:0)` | ready | — |
| `… ttyACM0 absent; run 'usbipd attach …'` | not attached | run step 1 of the daily flow, then rerun the script |
| `… cannot be opened` | container predates the `runArgs` rule | `Dev Containers: Rebuild Container` |

If the major is not `166`, read it from `cat /sys/class/tty/ttyACM0/dev` and
update the `runArgs` rule.

### Known issue: slow catch-up after a backlog

The firmware buffers up to 4 MB (about 128 s) of unacknowledged audio in PSRAM
and rewinds to the last ACK whenever it sees no progress for 2 s. The receiver
ACKs every 100 ms AUDIO record, which overflows the firmware's 512-byte RX
buffer while a backlog drains, so most ACKs are discarded and the device
retransmits about 2.4 s per 6 s cycle. A 128 s backlog then takes minutes, and
the segment can end with `END … reason=1` (queue overflow).

Start `bun run dev` (or `bun run receiver`) before speaking, and leave it
running: with nothing reading the port, the board fills its ring and drops
audio. A host-side ACK throttle in `src/receiver.ts` would fix the catch-up
rate; it is not implemented yet.

## USB device

The receiver owns one serial device. Only one process may open it.

Windows: see step 1 of [One-time setup](#one-time-setup) for `usbipd list`,
`bind`, and `attach`.

Native ESP32-S3 USB CDC is `/dev/ttyACM0`; a bridge chip (CP210x `10c4:ea60`,
CH340 `1a86:7523`, FTDI `0403:6014`) is normally `/dev/ttyUSB0` — pass it with
`REPARTEE_SERIAL=/dev/ttyUSB0` or `bun run receiver --serial /dev/ttyUSB0`. On
native Linux (no WSL), add the user to `dialout` if permission is denied.

## Models

Two models, both local, both downloaded into the workspace `models/` folder:

| Role | Model | File | Size | Runs on |
|---|---|---|---|---|
| Speech-to-text (ASR) | [Cohere Transcribe 2](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf), Q8_0 GGUF | `models/cohere-transcribe-2.0/…` | 2.35 GB | CPU, worker child |
| Summaries, search keys, answers | [Qwen3-4B-Instruct-2507](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF), Q4_K_M | `models/Qwen3-4B-Instruct-2507-GGUF/…` | 2.33 GB | GPU, `:8080` |

The devcontainer image contains the runtimes — the pinned CUDA 12.8
`llama-server` and the ASR host binary built from transcribe.cpp. Model weights
are data: they are not baked into the image.

`.devcontainer/setup-models.sh` runs from `postCreateCommand` and
`postStartCommand`. It checks each file by size and downloads only what is
missing into:

```text
models/Qwen3-4B-Instruct-2507-GGUF/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
models/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf
```

The first run downloads roughly 4.7 GB. Later starts skip existing files. Model
updates are file replacements; they do not rebuild the image.

### Speech-to-text: Cohere Transcribe 2

The ASR model is **Cohere Transcribe 2** (`cohere-transcribe-2.0`), Cohere's open
2.1B-parameter speech recognition model: a FastConformer encoder with a
GQA Transformer decoder, Apache-2.0, trained on 14 languages. We run the
[handy-computer GGUF conversion](https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf)
(Q8_0, 2.35 GB) through
[transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)'s C API. The
upstream `CohereLabs` repository is gated; the `handy-computer` GGUF is not.

It replaced `cohere-transcribe-03-2026`. Against that model it cuts English WER
from 6.72% to 4.97%, far-field WER from 15.03% to 8.13%, and long-form WER from
14.07% to 7.77%. The largest single gain is on non-speech: the share of silent
clips that produced any output at all drops from 48.71% to 0.00%, which is what
turned near-silent recordings into repeated hallucinated phrases.

- **It is the only speech model.** The LLM used to transcribe; it now only
  does summaries and `/api/ask`. Nothing else in the pipeline touches audio.
- **It runs on the CPU, resident.** `native/asr-host` is a small C program that
  loads the model once and serves jobs from the worker over stdin. The GPU
  belongs to the language model, so transcribing a recording never competes with
  an in-flight query. Measured: ~10 s model load once per process, then ~2×
  realtime per recording. Set `REPARTEE_ASR_BACKEND=cuda` to run it on the GPU
  instead, which measured 9.9x faster on encode+decode.
- **It is a child of the worker, not a `dev.ts` service.** `AsrHost.ensureStarted()`
  in `src/asr.ts` spawns it lazily on the **first** `transcribe()` call, so it
  does not appear in `dev`'s startup list and has no `/health` endpoint. Host
  stderr arrives as `worker: host: …`; a crash logs
  `ASR host exited (code); the next job will restart it` and the next recording
  respawns it. `bun run transcribe` and `bun run process` spawn their own host
  and close it on exit.
- **Word timestamps are real.** The host asks for `TRANSCRIBE_TIMESTAMPS_WORD`
  and `src/asr.ts` offsets each word by its chunk's `startS`, so
  `Transcript.words` carries absolute times. Chunk `start_s`/`end_s` are still
  measured by the model.
- **Language and style are configurable.** `REPARTEE_ASR_LANGUAGE` takes an ISO
  code or `auto` for detection; `REPARTEE_ASR_STYLE` takes `verbatim` (default,
  keeps fillers and repetitions) or `clean`.
- **Input is 16 kHz mono WAV.** The receiver already writes that format, so the
  worker passes recordings straight through.
- **Chunking is ours, not the model's.** `src/audio.ts` cuts a recording into
  pause-aligned chunks of at most `REPARTEE_ASR_CHUNK_SECONDS` (35 s) and
  `src/asr.ts` sends them all to the host as one batch, so the model is loaded
  once per process rather than once per recording.
- **Chunk length matters.** Upstream validates ~35 s clips. At 35 s the model
  tracks the previous ASR's word counts; at 60 s it drops ~18% of words and at
  360 s it loops. Keep `REPARTEE_ASR_CHUNK_SECONDS` at 35.
- **Truncated decodes fail the job.** Transcribe 2 has no repetition stop, so a
  decode that starts looping runs to the 512-token cap and reports
  `output truncated`; the worker treats the recording as failed, so an
  incomplete transcript is never stored. Retry with
  `bun run process <wav> --force`.
- **No translation.** The model covers 14 languages and can detect which one is
  spoken (`REPARTEE_ASR_LANGUAGE=auto`), but it never translates: output is the
  transcript in the spoken language. Auto mode does not report which language it
  detected.

Try it on one file without the worker:

```bash
bun run transcribe data/recordings/<date>/<id>.wav --json
```

To rebuild the host after changing `native/asr-host/main.c`:

```bash
bash native/asr-host/build.sh /opt/transcribe.cpp/build-cpu
```

## Development

Everything runs inside the VS Code devcontainer — see
[Development: everything runs in the VS Code devcontainer](#development-everything-runs-in-the-vs-code-devcontainer)
for the step-by-step flow. On native Linux the same single command applies:

```bash
bun run dev
```

It starts llama-server (Qwen3), receiver, worker, and UI, and needs
`/dev/ttyACM0` present.

The worker never loads an LLM; it calls llama-server over HTTP for summaries and
search keys, and feeds recordings to the resident ASR host. If either is
unavailable, `.done` files stay queued. If the worker dies, the models stay
warm. The receiver is independent of both.

### Both models are required

There is no degraded mode. Every service refuses to start or fails the request
rather than answering without a model:

| Model | Required by | Without it |
|---|---|---|
| Cohere Transcribe 2 | worker | recording stays queued |
| Qwen3-4B-Instruct-2507 | worker, `serve` | no summary or keys → `.error`; `serve` refuses to start |

`/api/ask` answers with the model or returns `503 model unavailable`.

### Retrieval is a tree walk

There is no index to build, query or repair. `src/tree.ts` reads
`knowledge-base/<month>/<day>/<id>.md`, and `src/tree-llm.ts` has the model
choose which children to open at each level:

1. Keys are extracted from each transcript when it is stored and union-merged
   upward, so a term can be lost once at extraction rather than once per
   summary level. Frequency pruning keeps the root small as the archive grows.
2. Navigation keeps a beam of candidates per level, so a wrong pick high up is
   still recoverable below.
3. Every leaf is verified against the question before it is believed, and a
   rejection backs navigation up a level.
4. The transcript is ground truth. Summaries and keys are signposts only.

The cost is LLM calls: three to five per query instead of one, a few seconds
instead of milliseconds. On the current archive, retrieval reads 58 tokens at
the root level and 394 at the day level.

## Commands

| Command | Purpose |
|---|---|
| `bun run dev` | all services: inference, receiver, worker, UI |
| `bun run dev:web` | inference, worker, UI; no receiver |
| `bun run receiver` | read CREC records |
| `bun run worker` | watch `.done` files |
| `bun run web` | API + UI |
| `bun run tree "..."` | query by walking the knowledge-base tree |
| `bun run keys` | extract search keys into conversation frontmatter |
| `bun run conversations` | recent conversations |
| `bun run show <id>` | one conversation with transcript |
| `bun run process <wav>` | process one file; `--force` replaces |
| `bun run transcribe <wav>` | transcript only; `--json`, `--language` |

`serve` and `tree` need the language model running.

## Paths

| Path | Meaning |
|---|---|
| `data/recordings/YYYY-MM-DD/<id>.wav` | finished utterance |
| `data/recordings/YYYY-MM-DD/<id>.wav.done` | complete; worker claims these |
| `data/recordings/YYYY-MM-DD/<id>.wav.error` | failed job; retry with `process --force` |
| `knowledge-base/YYYY-MM-DD/<id>.md` | source of truth: summary + keys + transcript |

The worker also reads legacy flat `data/recordings/*.wav` files. Audio stays in
`data/recordings`; Markdown entries reference it.

## Web UI

`bun run web` serves a knowledge graph of every conversation on
<http://127.0.0.1:3000>. Nodes are coloured by topic cluster, which is derived
from shared search keys rather than vectors, and lines join conversations that
mention enough of the same terms. Click a node to focus its neighbours,
double-click to read the conversation, drag to pan, scroll to zoom.

Layout is computed once on the server (`src/neural.ts`), not simulated per
frame, and the canvas draws only what is inside the viewport, so frame cost
tracks what is visible rather than how large the archive is.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `REPARTEE_SERIAL` | `/dev/ttyACM0` | USB CDC device |
| `REPARTEE_DATA` | `<cwd>/data` | data parent |
| `REPARTEE_RECORDINGS` | `<data>/recordings` | recordings folder |
| `REPARTEE_KNOWLEDGE_BASE` | `<cwd>/knowledge-base` | Markdown folder |
| `REPARTEE_INFERENCE_URL` | `http://127.0.0.1:8080/v1` | LLM server |
| `REPARTEE_INFERENCE_MODEL` | `Qwen3-4B-Instruct-2507` | request model label |
| `REPARTEE_STT_LANGUAGE` | `English` | transcript language label |
| `REPARTEE_ASR_BINARY` | `/opt/asr-host/repartee-asr-host` | ASR host binary; the devcontainer image builds it from `native/asr-host` |
| `REPARTEE_ASR_GGUF` | `<home>/models/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf` | ASR GGUF path |
| `REPARTEE_ASR_CHUNK_SECONDS` | `35` | pause-aligned ASR chunk length |
| `REPARTEE_ASR_LANGUAGE` | `en` | ISO code passed to the ASR host, or `auto` to detect |
| `REPARTEE_ASR_STYLE` | `verbatim` | `clean` drops fillers and repetitions |
| `REPARTEE_ASR_THREADS` | `0` | CPU threads for the ASR host; `0` lets the library pick |
| `REPARTEE_SUMMARY` | `1` | `0` stores transcripts without summaries |
| `REPARTEE_WORKER_POLL` | `2` | worker poll seconds |
| `REPARTEE_WEB_HOST` | `127.0.0.1` | web bind address |
| `REPARTEE_WEB_PORT` | `3000` | web port |
| `REPARTEE_LLAMA_SERVER` | `llama-server` | dev binary path |
| `REPARTEE_NGL` | `99` | dev LLM GPU layers; `0` for CPU |
| `REPARTEE_LLM_GGUF` | — | LLM GGUF path |
| `REPARTEE_ASR_BACKEND` | `cpu` | `cuda` or `auto`; CUDA needs the GPU-built host |

## Protocol

Header: `<IBBHI` — magic `0x43455243`, version `1`, type, flags, payload length.

| Record | Struct | Size |
|---|---|---|
| START `1` | `<IIIHHQQ16s` | 48 B |
| AUDIO `2` | raw s16le PCM, 16 kHz mono | ≤ 6400 B |
| END `3` | `<IIB3xI` | 16 B |
| ACK `0x81` | `<II` | 8 B |

Every AUDIO record is ACKed; flag bit 0 marks the final ACK. The receiver
resyncs past ESP-IDF log text by scanning for `CREC`; the firmware rewinds to
the last ACK after a link drop.

## Tests

```bash
bun test
bun run typecheck
```

Tests cover the framer, WAV writer, receiver ingest/resume, knowledge base,
ASR batch contract, and worker pipeline. They
need no model or serial device. A hardware test is still required for the board
and XVF3800 I2S firmware.

## Troubleshooting

| Symptom | Check |
|---|---|
| no KB entries | receiver and worker running; `.done` exists |
| jobs stay queued | `REPARTEE_INFERENCE_URL`; `llama-server /health`; `REPARTEE_ASR_BINARY` and `REPARTEE_ASR_GGUF` exist |
| `.error` file | `bun run process <wav> --force` |
| `.error` mentions repetition guard | chunk looped; retry, or lower `REPARTEE_ASR_CHUNK_SECONDS` |
| `.error` after a summary failure | the LLM was down; restart it and run `bun run process <wav> --force` |
| `serve` refuses to start | a model is missing or down; `bun run dev:web` starts both |
| `503 model unavailable` | the language model died mid-run; check the `[llm]` log lines |
| `ASR host not found at …` | rebuild the image, or `bash native/asr-host/build.sh /opt/transcribe.cpp/build-cpu` |
| `ASR host exited (1)` on start | the GGUF path is wrong or unreadable; check `REPARTEE_ASR_GGUF` |
| short or missing transcript | chunk too long; keep `REPARTEE_ASR_CHUNK_SECONDS` at 35 |
| serial permission denied | add user to `dialout` |
| `/dev/ttyACM0` missing | `usbipd attach --wsl --busid <BUSID>`; then `bash .devcontainer/setup-serial.sh` in the container |
| `setup-serial.sh` says cannot be opened | `Dev Containers: Rebuild Container` (the `--device-cgroup-rule` is missing) |
| repeated `START … first=N`, no `END` | ACK backlog; see [Known issue](#known-issue-slow-catch-up-after-a-backlog) |
| XVF3800 not on I2S | flash I2S image; USB firmware exposes ALSA |
| empty transcripts | XVF3800 routing / `I2S_CHANNEL` in firmware |
