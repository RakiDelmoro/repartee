# Repartee

Offline conversation recorder and searchable knowledge base.

```text
XIAO ESP32-S3 Plus + XVF3800
  → I2S 48 kHz stereo
  → on-device VADNeT segmentation
  → USB CDC CREC records
  → receiver (Bun)
  → data/recordings/YYYY-MM-DD/*.wav
  → worker (Bun)
  → llama-server (LFM3-Omni GGUF)
  → knowledge-base/YYYY-MM-DD/*.md
  → SQLite FTS5 + Granite embeddings
  → web UI
```

All application code is Bun + TypeScript. Model inference is a separate
`llama-server` process; it is not TypeScript and does not live in the Bun
process.

The recorder firmware is
[`RakiDelmoro/conversation-recorder`](https://github.com/RakiDelmoro/conversation-recorder).
Its wire format is byte-compatible with `src/receiver.ts`.

## Hardware

- **XIAO ESP32-S3 Plus** mounted on the **Seeed reSpeaker XVF3800 4-mic array**
  carrier.
- XVF3800 running an **I2S firmware**, not the USB-audio firmware:
  - `respeaker_xvf3800_i2s_master_v1.0.9_48k.bin` for the default 48 kHz mode.
  - The firmware defaults to 48 kHz master, 32-bit I2S slots, XIAO as slave.
- Firmware pinout: BCLK GPIO8, WS GPIO7, DIN GPIO43, I2C SDA/SCL GPIO5/6,
  status LED GPIO21, USB D−/D+ GPIO19/20.

See the firmware README for the build and flash sequence, including the
`srmodels.bin` VAD model partition and the custom partition table. The order
matters: binary, model at `0x400000`, partition table at `0x8000` last.

### Attach the USB device

The receiver opens one serial device. Only one process may own the port.
`bun run dev` skips the receiver when the device is absent; the UI and worker
still start, but no new recordings appear.

#### Native Linux

Plug the board in and check:

```bash
ls -l /dev/ttyACM0 /dev/ttyUSB* 2>/dev/null
```

If opening the port fails with permission denied:

```bash
sudo usermod -aG dialout "$USER"
```

Log out and back in (or reboot) for the group change to apply.

#### Windows + WSL

Run PowerShell **as Administrator**.

1. Find the board’s BUSID:

   ```powershell
   winget install usbipd
   usbipd list
   ```

   Look in the **Connected** section for the XIAO ESP32-S3 native USB device:

   ```text
   303a:1001  USB JTAG/serial debug unit
   ```

   Note the BUSID in the left column, for example `6-2`. The BUSID is **not
   fixed**: it can change when you use another USB port or another device.

   If your board uses a USB-to-serial bridge instead, match the chip:
   CP210x `10c4:ea60`, CH340 `1a86:7523`, or FTDI `0403:6014`.

2. Bind once per port/device, then attach it to WSL:

   ```powershell
   $BUSID = "6-2"                       # replace with the BUSID from usbipd list

   usbipd bind --busid $BUSID
   usbipd attach --wsl --busid $BUSID
   usbipd list
   ```

   After `bind` the state should be `Shared`; after `attach`, `Attached`.
   Close `espflash monitor`, Arduino IDE, or anything holding the COM port if
   the device is busy.

3. Check WSL:

   ```powershell
   wsl -d Ubuntu-24.04 -- bash -lc 'ls -l /dev/ttyACM0 /dev/ttyUSB* 2>/dev/null'
   ```

   Native ESP32-S3 USB CDC normally appears as `/dev/ttyACM0`. A bridge chip
   normally appears as `/dev/ttyUSB0`. Use whichever exists.

4. Check the container:

   ```bash
   ls -l /dev/ttyACM0
   ```

   The devcontainer maps `/dev/ttyACM0` in `.devcontainer/devcontainer.json`.
   If your board uses `/dev/ttyUSB0`, update that mapping and set
   `REPARTEE_SERIAL=/dev/ttyUSB0`.

   `usbipd attach` changes WSL only. The container’s `/dev` was fixed when the
   container was created, so a newly attached device does not appear by itself.
   Rebuild the container:

   ```text
   VS Code: Ctrl+Shift+P → Dev Containers: Rebuild Container
   ```

   A simple container **restart is not enough**; `--device` is applied only at
   creation. Rebuild only when `/dev/ttyACM0` is missing inside the container,
   not after every replug.

   | State inside the container | Action |
   |---|---|
   | `/dev/ttyACM0` exists and the receiver logs `serial: /dev/ttyACM0 open` | nothing; keep working |
   | `/dev/ttyACM0` is missing | rebuild/recreate the container once |
   | `/dev/ttyACM0` exists but opening it fails | rebuild/recreate; the node is stale |
   | USB was attached before the container was created | no rebuild |

   If you already reopened (restarted) the container and then attached the USB,
   check inside it first:

   ```bash
   ls -l /dev/ttyACM0
   bun run dev
   ```

   If the receiver logs `serial: /dev/ttyACM0 open`, you are done. Only rebuild
   when the node is missing or cannot be opened.

5. Re-attach after every board replug:

   ```powershell
   usbipd attach --wsl --busid $BUSID
   ```

   You do not need to run `bind` again.

#### Windows without WSL

If you run Bun directly on Windows, use the COM port instead:

```powershell
$env:REPARTEE_SERIAL = "COM3"
bun run dev
```

Use the port shown in Device Manager. Close any serial monitor that already
owns it.

#### Docker Desktop

Docker Desktop’s VM cannot see a device attached to WSL. Use Docker Engine
inside WSL, or run the receiver on the WSL host. Do not expect the Linux
container to gain `/dev/ttyACM0` from `usbipd attach` alone.

#### Confirm it works

```bash
lsusb
ls -l /dev/ttyACM0
```

With `bun run dev`, the receiver log should include:

```text
[receiver] ... serial: /dev/ttyACM0 open
```

If it says the device is not present, fix the attach step before debugging
audio, firmware, or the worker.

## Models

`llama-server` v0.8.0 (b11960) or newer is required for LFM3-Omni. This repo's
inference image pins `b12359`.

The **devcontainer image** contains the pinned CUDA 12.8 `llama-server`.
The **GGUF model weights** are data and live in the workspace `models/`
folder. `.devcontainer/setup-models.sh` runs from `postCreateCommand` and
`postStartCommand`, checks each file by size, and downloads only what is
missing.

The first rebuild on a machine downloads the llama.cpp runtime and roughly
1.7 GB of GGUF files. Later starts skip existing files. Model updates are just
file replacements; they do not rebuild the image.

```text
/usr/local/bin/llama-server          (image)
models/LFM3-Omni-2B-GGUF/...         (workspace)
models/granite-embedding-english-r2-GGUF/...  (workspace)
```

The application code has no model-download script. Provisioning is confined to
`.devcontainer/`.

For runs outside the devcontainer, install `llama-server` and set
`REPARTEE_LLAMA_SERVER`, `REPARTEE_OMNI_GGUF`, `REPARTEE_MMPROJ_GGUF`, and
`REPARTEE_EMBEDDING_GGUF` manually.

## Development

On a new machine, the first step is **Dev Containers: Rebuild Container**. The
image installs the llama.cpp runtime; the devcontainer hook downloads the GGUF
files into `models/`. Later starts only verify them. Then:

```bash
bun run dev
```

`bun run dev` is the only development entry point. It starts:

1. `llama-server` for Omni, waits for `/health`.
2. `llama-server --embeddings` for Granite.
3. The receiver, worker, and web/API process.

It streams prefixed logs, restarts crashed children, and stops the whole group
on Ctrl-C. There are no shell supervisor scripts.

- `bun run dev:web` skips the receiver and runs the worker + UI.
- `REPARTEE_DEV_CAPTURE=0` does the same explicitly.
- Open <http://127.0.0.1:3000>.

Without a GPU, omit the Omni service or point `REPARTEE_INFERENCE_URL` at
another llama-server. The worker leaves `.done` files queued when inference is
unreachable; it does not mark them as failed.

## Production

Two images, several containers:

| Image | Contains | Containers |
|---|---|---|
| `repartee-app` | Bun + application code + built web bundle | `receiver`, `worker`, `web` |
| `repartee-inference` | `llama-server` + CUDA runtime | `omni`, `granite` |

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f worker
```

The inference image is built from a pinned llama.cpp ref. Set
`CUDA_ARCHITECTURES` at build time for your GPU (default `89`).

The model files are mounted read-only from `./models`; they are not baked into
the image. Copy `.env.example` to `.env` and adjust the paths to your files.
Override `REPARTEE_OMNI_GGUF`, `REPARTEE_MMPROJ_GGUF`, and
`REPARTEE_EMBEDDING_GGUF` there.

The receiver needs `/dev/ttyACM0` and `dialout` access. Docker Desktop on
Windows does not expose a native COM port to a Linux container; run the
receiver on the WSL host or attach the device with `usbipd`.

Stop:

```bash
docker compose down
```

## Commands

```bash
bun run receiver        # read CREC records
bun run worker          # watch .done files
bun run web             # API + web UI
bun run index           # rebuild/update the hybrid index
bun run search "where did we discuss anchoring prefab steel?"
bun run search '"PHP 6,000"' --exact
bun run conversations
bun run show 20261128-101500-rep01
bun run process data/recordings/2026-11-28/20261128-101500-rep01.wav
bun run transcribe data/recordings/2026-11-28/20261128-101500-rep01.wav --json
```

`bun run index` uses the embedding server when available and falls back to a
lexical index. `bun run search` falls back to Markdown search when the index is
missing.

## Development and production parity

Both paths run the same commands:

| Service | Command |
|---|---|
| receiver | `bun run src/cli.ts receiver` |
| worker | `bun run src/cli.ts worker` |
| web | `bun run src/cli.ts serve` |
| omni | `llama-server ...` |
| granite | `llama-server --embeddings ...` |

The worker never loads a model. It calls the inference service over HTTP. This
keeps capture independent of model restarts: if inference dies, audio continues
to land in `data/recordings/`; if the worker dies, the model stays warm.

## Paths

| path | meaning |
|---|---|
| `data/recordings/YYYY-MM-DD/<id>.wav` | one finished utterance |
| `data/recordings/YYYY-MM-DD/<id>.wav.done` | complete; the worker claims only these |
| `data/recordings/YYYY-MM-DD/<id>.wav.error` | failed job; retry with `process --force` |
| `knowledge-base/YYYY-MM-DD/<id>.md` | summary + transcript + metadata |
| `data/kb.sqlite` | disposable hybrid search index |
| `src/receiver.ts` | CREC protocol, WAV writer, serial transport |
| `src/worker.ts` | transcription/summary pipeline |
| `src/search.ts` | SQLite FTS5 + semantic index |
| `src/api.ts` | API + web server |
| `src/inference.ts` | llama-server client |
| `src/services.ts` / `dev.ts` | development supervisor |
| `Dockerfile` / `Dockerfile.inference` | production images |

Audio stays in `data/recordings/YYYY-MM-DD/`; the Markdown entry references it.
The worker also reads legacy flat `data/recordings/*.wav` files. The SQLite
index and `knowledge-base/` are disposable/derived except for the Markdown,
which is the source of truth.

## Settings

| variable | default | meaning |
|---|---|---|
| `REPARTEE_SERIAL` | `/dev/ttyACM0` | USB CDC device |
| `REPARTEE_DATA` | `<cwd>/data` | parent of recordings |
| `REPARTEE_RECORDINGS` | `<data>/recordings` | recordings folder |
| `REPARTEE_KNOWLEDGE_BASE` | `<cwd>/knowledge-base` | Markdown folder |
| `REPARTEE_INDEX` | `<data>/kb.sqlite` | hybrid search index |
| `REPARTEE_INFERENCE_URL` | `http://127.0.0.1:8080/v1` | llama-server Omni |
| `REPARTEE_INFERENCE_MODEL` | `LFM3-Omni-2B` | request model label |
| `REPARTEE_EMBEDDINGS_URL` | `http://127.0.0.1:8081/v1` | embeddings server |
| `REPARTEE_EMBEDDINGS_MODEL` | `granite-embedding-english-r2` | request model label |
| `REPARTEE_STT_LANGUAGE` | `English` | ASR language |
| `REPARTEE_SUMMARY` | `1` | `0` stores transcripts without summaries |
| `REPARTEE_WORKER_POLL` | `2` | seconds between polls |
| `REPARTEE_WEB_HOST` | `127.0.0.1` | web/API bind address |
| `REPARTEE_WEB_PORT` | `3000` | web/API port |
| `REPARTEE_LLAMA_SERVER` | `llama-server` | dev binary path |
| `REPARTEE_NGL` | `99` | GPU layers for the dev Omni server; use `0` on CPU |
| `REPARTEE_OMNI_GGUF` | — | Omni GGUF path |
| `REPARTEE_MMPROJ_GGUF` | — | Omni projector path |
| `REPARTEE_EMBEDDING_GGUF` | — | Granite GGUF path |

## Protocol

| record | struct | size |
|---|---|---|
| START `1` | `<IIIHHQQ16s` | 48 B |
| AUDIO `2` | raw s16le PCM, 16 kHz mono | ≤ 6400 B |
| END `3` | `<IIB3xI` | 16 B |
| ACK `0x81` | `<II` | 8 B |

Header: `<IBBHI` (magic `0x43455243`, version `1`, type, flags, payload length).
Every AUDIO record is ACKed; flag bit 0 marks the final ACK. The receiver
resyncs past ESP-IDF log text by scanning for `CREC`, and the firmware rewinds
to the last ACK after a link drop.

## Tests

```bash
bun test
bun run typecheck
```

Tests cover the protocol framer, WAV writer, receiver ingest/resume, knowledge
base round trips, hybrid search, neural clustering, and the worker pipeline.
They do not need a model or a serial device. A hardware test still is required
for the real board and XVF3800 I2S firmware.

## Troubleshooting

| symptom | check |
|---|---|
| no KB entries | receiver and worker running; `.done` marker exists |
| worker leaves jobs queued | `REPARTEE_INFERENCE_URL`; `llama-server /health` |
| `.error` file | `bun run process <wav> --force` |
| web says lexical only | embeddings server or Granite GGUF missing |
| serial permission denied | add the user to `dialout` |
| `/dev/ttyACM0` missing | `usbipd attach`; rebuild the container after attaching |
| XVF3800 not on I2S | flash the I2S image; USB firmware exposes ALSA instead |
| empty transcripts | XVF3800 routing / `I2S_CHANNEL` in the firmware config |
