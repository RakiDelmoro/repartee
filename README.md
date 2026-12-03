# Repartee

Offline conversation recorder and searchable knowledge base.

```mermaid
flowchart LR
  R["XIAO ESP32-S3 Plus<br/>XVF3800 I2S"] --> W["receiver"]
  W -->|"WAV + .done"| Q["data/recordings/YYYY-MM-DD/"]
  Q --> K["worker"]
  K --> L["llama-server<br/>LFM3-Omni"]
  K --> M["knowledge-base/YYYY-MM-DD/"]
  M --> I["SQLite FTS5 + Granite"]
  I --> U["web UI"]
```

All application code is Bun + TypeScript. Model inference is a separate
`llama-server` process.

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

## Quick start: Windows + Docker Desktop

Docker Desktop cannot pass a WSL USB device into its VM. The receiver therefore
runs in Ubuntu WSL; worker, llama-server, and UI run in the devcontainer. They
share the workspace folder.

```powershell
# PowerShell, as Administrator
usbipd list
usbipd attach --wsl --distribution Ubuntu --busid <BUSID>
```

```text
VS Code → Dev Containers: Reopen in Container
```

```bash
# container terminal
bun run dev:web
```

```bash
# Ubuntu WSL terminal
cd /path/to/repartee       # e.g. /mnt/c/Users/<you>/repartee on Windows
bun install
bun run receiver
```

Open <http://127.0.0.1:3000>. New recordings appear in
`data/recordings/YYYY-MM-DD/`; the container worker processes their `.done`
files.

Daily flow:

1. `usbipd attach --wsl --distribution Ubuntu --busid <BUSID>`
2. Reopen the devcontainer
3. Container: `bun run dev:web`
4. WSL: `bun run receiver`
5. Open the UI

The BUSID changes when you use another USB port. Use the current value from
`usbipd list`.

## USB device

The receiver owns one serial device. Only one process may open it.

Windows: look in `usbipd list` → **Connected** for the XIAO native USB device
(`303a:1001`, `USB JTAG/serial debug unit`). Do not use the FTDI `0403:6014`
converter or the XVF3800 USB-audio port. Bridge chips such as CP210x
(`10c4:ea60`), CH340 (`1a86:7523`), or FTDI (`0403:6014`) only apply if that is
what your board actually uses.

```powershell
$BUSID = "6-2"                 # replace with the current BUSID
usbipd bind --busid $BUSID     # once per port/device
usbipd attach --wsl --distribution Ubuntu --busid $BUSID
```

Verify in Ubuntu and attach again after every replug:

```bash
ls -l /dev/ttyACM0 /dev/ttyUSB*
```

Native ESP32-S3 USB CDC is `/dev/ttyACM0`; a bridge is normally
`/dev/ttyUSB0`. On native Linux, add the user to `dialout` if permission is
denied.

## Models

The devcontainer image contains the pinned CUDA 12.8 `llama-server`. Model
weights are data and live in the workspace `models/` folder; they are not baked
into the image.

`.devcontainer/setup-models.sh` runs from `postCreateCommand` and
`postStartCommand`. It checks each file by size and downloads only what is
missing into:

```text
models/LFM3-Omni-2B-GGUF/LFM3-Omni-2B-Q4_K_M.gguf
models/LFM3-Omni-2B-GGUF/mmproj-LFM3-Omni-2B-Q8_0.gguf
models/granite-embedding-english-r2-GGUF/granite-embedding-english-r2-Q8_0.gguf
```

The first run downloads roughly 1.7 GB. Later starts skip existing files. Model
updates are file replacements; they do not rebuild the image.

Outside the devcontainer, install `llama-server` and set
`REPARTEE_LLAMA_SERVER`, `REPARTEE_OMNI_GGUF`, `REPARTEE_MMPROJ_GGUF`, and
`REPARTEE_EMBEDDING_GGUF`.

## Development

- **Windows + Docker Desktop:** use the split described in Quick start.
- **Native Linux or Docker Engine inside WSL:** use the single-command flow:

  ```bash
  bun run dev
  ```

  It starts llama-server, receiver, worker, and UI.

`bun run dev:web` starts worker, inference, and UI but skips the receiver. Use it
when capture runs on another host.

The worker never loads a model; it calls llama-server over HTTP. If inference is
down, `.done` files stay queued. If the worker dies, the model stays warm.
The receiver is independent of both.

## Production

Two images, several containers:

| Image | Contains | Containers |
|---|---|---|
| `repartee-app` | Bun, app code, web bundle | `receiver`, `worker`, `web` |
| `repartee-inference` | llama-server + CUDA runtime | `omni`, `granite` |

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f worker
```

Models are mounted read-only from `./models`. Copy `.env.example` to `.env` and
adjust the model paths. The receiver needs `/dev/ttyACM0` and `dialout`; on
Docker Desktop, run the receiver on the WSL host instead. Stop with
`docker compose down`.

## Commands

| Command | Purpose |
|---|---|
| `bun run dev` | all services: inference, receiver, worker, UI |
| `bun run dev:web` | inference, worker, UI; no receiver |
| `bun run receiver` | read CREC records |
| `bun run worker` | watch `.done` files |
| `bun run web` | API + UI |
| `bun run index` | rebuild/update the hybrid index |
| `bun run search "..."` | query the index; `--exact`, `--lexical-only` |
| `bun run conversations` | recent conversations |
| `bun run show <id>` | one conversation with transcript |
| `bun run process <wav>` | process one file; `--force` replaces |
| `bun run transcribe <wav>` | transcript only; `--json` |

`index` uses the embedding server when available and falls back to lexical
search. `search` falls back to Markdown search when the index is missing.

## Paths

| Path | Meaning |
|---|---|
| `data/recordings/YYYY-MM-DD/<id>.wav` | finished utterance |
| `data/recordings/YYYY-MM-DD/<id>.wav.done` | complete; worker claims these |
| `data/recordings/YYYY-MM-DD/<id>.wav.error` | failed job; retry with `process --force` |
| `knowledge-base/YYYY-MM-DD/<id>.md` | source of truth: summary + transcript |
| `data/kb.sqlite` | disposable hybrid index |

The worker also reads legacy flat `data/recordings/*.wav` files. Audio stays in
`data/recordings`; Markdown entries reference it.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `REPARTEE_SERIAL` | `/dev/ttyACM0` | USB CDC device |
| `REPARTEE_DATA` | `<cwd>/data` | data parent |
| `REPARTEE_RECORDINGS` | `<data>/recordings` | recordings folder |
| `REPARTEE_KNOWLEDGE_BASE` | `<cwd>/knowledge-base` | Markdown folder |
| `REPARTEE_INDEX` | `<data>/kb.sqlite` | hybrid index |
| `REPARTEE_INFERENCE_URL` | `http://127.0.0.1:8080/v1` | Omni server |
| `REPARTEE_INFERENCE_MODEL` | `LFM3-Omni-2B` | request model label |
| `REPARTEE_EMBEDDINGS_URL` | `http://127.0.0.1:8081/v1` | embeddings server |
| `REPARTEE_EMBEDDINGS_MODEL` | `granite-embedding-english-r2` | request model label |
| `REPARTEE_STT_LANGUAGE` | `English` | ASR language |
| `REPARTEE_SUMMARY` | `1` | `0` stores transcripts without summaries |
| `REPARTEE_WORKER_POLL` | `2` | worker poll seconds |
| `REPARTEE_WEB_HOST` | `127.0.0.1` | web bind address |
| `REPARTEE_WEB_PORT` | `3000` | web port |
| `REPARTEE_LLAMA_SERVER` | `llama-server` | dev binary path |
| `REPARTEE_NGL` | `99` | dev Omni GPU layers; `0` for CPU |
| `REPARTEE_OMNI_GGUF` | — | Omni GGUF path |
| `REPARTEE_MMPROJ_GGUF` | — | Omni projector path |
| `REPARTEE_EMBEDDING_GGUF` | — | Granite GGUF path |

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
hybrid search, neural clustering, and worker pipeline. They need no model or
serial device. A hardware test is still required for the board and XVF3800 I2S
firmware.

## Troubleshooting

| Symptom | Check |
|---|---|
| no KB entries | receiver and worker running; `.done` exists |
| jobs stay queued | `REPARTEE_INFERENCE_URL`; `llama-server /health` |
| `.error` file | `bun run process <wav> --force` |
| lexical-only UI | embeddings server or Granite GGUF missing |
| serial permission denied | add user to `dialout` |
| `/dev/ttyACM0` missing | `usbipd attach --wsl --distribution Ubuntu` |
| XVF3800 not on I2S | flash I2S image; USB firmware exposes ALSA |
| empty transcripts | XVF3800 routing / `I2S_CHANNEL` in firmware |
