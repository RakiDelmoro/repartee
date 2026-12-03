# Repartee

ESP32 recorder → USB → receiver → `data/recordings/` → LFM3-Omni worker →
`knowledge-base/`.

The receiver and worker are **separate processes**. The receiver writes a
`.done` marker when a WAV is complete; the worker polls that marker, runs STT and
summary, then writes one Markdown file.

The model is 2.17 B parameters. It runs on the bigger device, not on the ESP32.

## 0. Attach the board

Windows PowerShell as Administrator.

### 0.1 Find the board's BUSID

```powershell
winget install usbipd
usbipd list
```

Look in the **Connected** section. The XIAO ESP32-S3 native USB device is:

```text
303a:1001  USB JTAG/serial debug unit
```

Note the BUSID in the left column, for example `6-2`. The BUSID is **not
fixed**: it can change when you use another USB port or another device.

If your board uses a USB-to-serial bridge instead, pick the matching row:
CP210x `10c4:ea60`, CH340 `1a86:7523`, or FTDI `0403:6014`. Do not pick a
device just because it is a serial converter; match the chip your board
actually uses.

Persisted entries below the Connected section are remembered but not currently
attached.

### 0.2 Bind and attach

```powershell
$BUSID = "6-2"                       # replace with the BUSID from usbipd list

usbipd bind --busid $BUSID           # once per port/device
usbipd attach --wsl --busid $BUSID
usbipd list
```

After `bind`, the state should be `Shared`; after `attach`, `Attached`. If the
device is busy, close `espflash monitor`, Arduino IDE, or anything holding the
COM port first.

### 0.3 Check WSL

```powershell
wsl -d Ubuntu-24.04 -- bash -lc 'ls -l /dev/ttyACM0 /dev/ttyUSB* 2>/dev/null'
```

Native ESP32-S3 USB CDC normally appears as `/dev/ttyACM0`. A bridge chip
normally appears as `/dev/ttyUSB0`. Use whichever path exists.

### 0.4 Check the container

```bash
ls -l /dev/ttyACM0
```

If the container uses `/dev/ttyUSB0`, update the `--device` mapping in
`.devcontainer/devcontainer.json` and set `REPARTEE_SERIAL` in
`.devcontainer` or at run time.

### 0.5 If the device is missing, rebuild the container

`usbipd attach` changes WSL only. The container's `/dev` was fixed when the
container was created, so a new host device does not appear by itself. In VS
Code:

```text
Ctrl+Shift+P → Dev Containers: Rebuild Container
```

`Rebuild Container` recreates it with the `--device=/dev/ttyACM0` mapping.
A simple container **restart is not enough**; `--device` is applied only at
creation. You only need this when `/dev/ttyACM0` is missing inside the
container, not after every replug.

If it is still missing after the rebuild, the engine is Docker Desktop, whose
VM cannot see a device attached to WSL. Use Docker Engine inside WSL, or run
the receiver on the WSL host.

Re-attach after every board replug.

## Quick start — this dev container

```bash
cd /workspaces/repartee

# One time: venv, Python packages, model in models/LFM3-Omni-2B.
./scripts/setup.sh

# Every time you want the recorder + worker running.
./scripts/start.sh
```

Check:

```bash
./scripts/status.sh
```

Stop:

```bash
./scripts/stop.sh
```

`setup.sh` copies the checkpoint from `/root/.cache/repartee/LFM3-Omni-2B`
when present, otherwise downloads it. It ends up in the workspace at
`models/LFM3-Omni-2B`, which is gitignored but visible in the file explorer.

The active model is this workspace copy. If `setup.sh` copied from
`/root/.cache`, that root copy is only a source and can be removed.

`start.sh` runs the supervisor in the background. It survives closing the
terminal, but not the container stopping. The supervisor restarts either child
after 5 s.

The worker loads the model at startup and keeps it in VRAM while it watches for
recordings. `stop.sh` terminates the worker, which releases the GPU memory.

Host systemd or Docker needs its own host-visible model copy; see below.
If you are not in this container, use the systemd or Docker steps.

## Run on Ubuntu/WSL with systemd

Use the WSL/Ubuntu host, not this container. This container has no systemd.

### Install once

```bash
# 1. Service account and directories.
sudo useradd --system --user-group --home /var/lib/repartee --shell /usr/sbin/nologin repartee
sudo usermod -aG dialout,video,render repartee
sudo mkdir -p /var/lib/repartee /etc/repartee

# 2. Get the code into /opt/repartee.
sudo git clone https://github.com/RakiDelmoro/repartee.git /opt/repartee
cd /opt/repartee

# 3. Build prerequisites and the app. Triton compiles its CUDA driver shim at
#    generation time, so it needs a C compiler and Python.h in the runtime env.
sudo apt-get install -y build-essential python3-dev libsndfile1
python3 -m venv .venv
.venv/bin/pip install -e '.[bigger]'

# 4. Put a host-visible copy of the model in place.
sudo mkdir -p /opt/repartee/models
sudo cp -a /path/to/LFM3-Omni-2B /opt/repartee/models/
sudo chown -R repartee:repartee /opt/repartee /var/lib/repartee

# 5. Configuration and units.
sudo cp deploy/systemd/repartee.env.example /etc/repartee/repartee.env
sudoedit /etc/repartee/repartee.env
sudo cp deploy/systemd/*.service deploy/systemd/*.target /etc/systemd/system/
sudo systemctl daemon-reload
```

`/etc/repartee/repartee.env` must contain:

```bash
REPARTEE_DATA=/var/lib/repartee/data
REPARTEE_KNOWLEDGE_BASE=/var/lib/repartee/knowledge-base
REPARTEE_STT_MODEL=/opt/repartee/models/LFM3-Omni-2B
REPARTEE_STT_DEVICE=cuda
```

### Start

```bash
sudo systemctl enable --now repartee.target
systemctl status repartee.target
sudo journalctl -u repartee-receiver -u repartee-worker -f
```

### Stop

```bash
sudo systemctl stop repartee.target
```

`repartee.target` starts both units. Each has `Restart=always`. This survives a
reboot.

Requirements: systemd enabled in WSL, the board attached to the WSL host, and
the `dialout`/GPU groups available. The model path must be readable by
`repartee`.

## Run with Docker on the host

Use the host, not this container. This container has no `docker` command.

### Install once

```bash
cd /path/to/repartee
mkdir -p data knowledge-base models

# Host-visible copy of the checkpoint.
cp -a /path/to/LFM3-Omni-2B models/

# $PWD is the repo directory from the cd above; Compose needs an absolute path.
export REPARTEE_MODEL_DIR="$PWD/models/LFM3-Omni-2B"
```

### Start

```bash
docker compose up -d --build
docker compose ps
docker compose logs -f worker
```

### Stop

```bash
docker compose down
```

Two services: `receiver` owns `/dev/ttyACM0`; `worker` owns the GPU and writes
`knowledge-base/`. Both use `restart: unless-stopped`.

Requirements: Docker Compose v2, NVIDIA Container Toolkit, and the USB device
visible to the host. If your Compose rejects the GPU reservation, replace the
`deploy:` block in `compose.yaml` with `gpus: all`.

## Use it without a supervisor

Process one file:

```bash
REPARTEE_STT_MODEL="$PWD/models/LFM3-Omni-2B" \
  .venv/bin/repartee process data/recordings/20261128-101500-rep01.wav
```

Transcribe only:

```bash
REPARTEE_STT_MODEL="$PWD/models/LFM3-Omni-2B" \
  .venv/bin/repartee transcribe data/recordings/20261128-101500-rep01.wav --json
```

Query the folder:

```bash
# Build the disposable search index once, then after new conversations.
.venv/bin/repartee index

# Hybrid: keyword + semantic, with citations.
.venv/bin/repartee search "where did we discuss anchoring prefab steel?"

# Exact words/numbers only.
.venv/bin/repartee search '"PHP 6,000"' --exact

.venv/bin/repartee conversations
.venv/bin/repartee show 20261128-101500-rep01
```

The index lives in `data/kb.sqlite` (gitignored). It is built from the Markdown
files and can always be deleted and rebuilt. `index` uses
`models/granite-embedding-english-r2` on CPU by default; pass `--lexical-only`
to skip embeddings, or `--rebuild` to force a full rebuild. `search` falls back
to lexical-only when the embedding model is unavailable. Use
`--lexical-only` or `--exact` to skip the model at query time.

`show` takes the id without `.wav`. Use `--knowledge-base PATH` for another
folder. The model path above is the workspace copy made by `setup.sh`.

## Web UI

The web app is Bun + TypeScript. It talks to the Python search service over
local HTTP; Python keeps the index and embedding model. Requires Bun 1.4+:

```bash
curl -fsSL https://bun.sh/install | bash
```

```bash
# Starts the Python search API, receiver/worker, and the UI.
bun run dev

# UI + search API only (no receiver/worker; Granite still loads).
bun run dev:web
```

Open <http://127.0.0.1:3000>. The left panel is a neural map:

- 9 conversation neurons, sized by transcript segment count
- 6 topic-hub neurons
- curved semantic connections between related conversations and hubs
- query hits glow soft green
- hover for a larger summary card
- click a neuron or hub to highlight it; `× clear focus` restores the query highlights
- double-click a conversation neuron to open its transcript

The date controls above the neural map choose an inclusive start/end day. The map
and chat both filter to conversations whose `started_at` falls in that range.
`All` removes the filter. Knowledge-base entries are already stored one folder
per day (`knowledge-base/YYYY-MM-DD/`); the UI filters by metadata rather than
renaming folders.

The chat panel returns one grounded answer, not a wall of cards. It uses the
retrieved excerpt that best matches the question, cites the conversation time,
and keeps the full source list behind a collapsed “sources” control. Exact mode
restricts the answer to the requested words/numbers.

API surface:

```text
POST /api/ask    {query, limit, exact, start?, end?}
GET  /api/neural?start=YYYY-MM-DD&end=YYYY-MM-DD
GET  /api/conversation/<id>
GET  /health
```

`bun run dev` starts the existing receiver/worker supervisor only if it is not
already running, and stops it on exit. It reuses a search API already listening
on port `8787`. It watches `knowledge-base/**/*.md` and runs an incremental
`repartee index` after edits. If the serial device is absent, capture is skipped
with a warning and the UI/search stay available. `bun run build` emits the
browser bundle.

## Paths

| path | meaning |
|---|---|
| `data/recordings/<id>.wav` | one finished utterance |
| `data/recordings/<id>.wav.done` | complete; the worker claims only these |
| `data/recordings/<id>.wav.error` | failed job; retry with `process --force` |
| `knowledge-base/YYYY-MM-DD/<id>.md` | summary + transcript + metadata |
| `data/kb.sqlite` | disposable hybrid search index |
| `models/LFM3-Omni-2B` | local checkpoint used by the dev scripts |
| `models/granite-embedding-english-r2` | embedding model for semantic search |
| `web/` | Bun/TypeScript chat UI |
| `server.ts` | Bun static server and Python API proxy |
| `dev.ts` | `bun run dev` orchestrator |
| `scripts/setup.sh` | install deps + copy/download the model |
| `scripts/start.sh` / `stop.sh` / `status.sh` | dev quick start |
| `scripts/supervise.sh` | dev supervisor for receiver + worker |
| `deploy/systemd/` | systemd units and env example |
| `compose.yaml` / `Dockerfile` | two-service Docker stack |

Audio stays in `data/recordings`; the Markdown entry references it.
`knowledge-base/` is gitignored.

## Troubleshooting

| symptom | check |
|---|---|
| no KB entries | `pgrep -af repartee`; both must run |
| worker down | `.done` files wait; restarting the worker drains them |
| `.error` file | `repartee process <wav> --force` |
| worker: `Python.h: No such file` | install `build-essential python3-dev`, restart the worker |
| no `.done` file | receiver not finalizing; check its log |
| `systemctl` says not booted | you are in this container; use the quick start |
| `docker: command not found` | run Docker on the host |
| worker cannot find model | set `REPARTEE_STT_MODEL` to a readable path |
| serial permission denied | add the user to `dialout` |
| GPU not found | pass `--gpus all` / check NVIDIA toolkit |

Only one process may own `/dev/ttyACM0`. Do not run two receivers. Do not run
two workers against the same GPU.

## Tests

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[receiver,test]'
.venv/bin/python -m pytest
```

The `test` extra includes pytest, numpy, soundfile, and librosa. The model is
not loaded by the tests.

## Settings

| variable | default | meaning |
|---|---|---|
| `REPARTEE_SERIAL` | `/dev/ttyACM0` | USB CDC device |
| `REPARTEE_DATA` | `<cwd>/data` | parent of recordings |
| `REPARTEE_RECORDINGS` | `<data>/recordings` | recordings folder |
| `REPARTEE_KNOWLEDGE_BASE` | `<cwd>/knowledge-base` | Markdown folder |
| `REPARTEE_STT_MODEL` | `LiquidAI/LFM3-Omni-2B` | HF id or local checkpoint |
| `REPARTEE_STT_DEVICE` | `auto` | `cuda`, `cpu`, or `auto` |
| `REPARTEE_STT_LANGUAGE` | `English` | ASR language |
| `REPARTEE_SUMMARY` | `1` | `0` stores transcripts without summaries |
| `REPARTEE_WORKER_POLL` | `2` | seconds between polls |
| `REPARTEE_INDEX` | `<data>/kb.sqlite` | hybrid search index file |
| `REPARTEE_EMBEDDING_MODEL` | `<cwd>/models/granite-embedding-english-r2` | semantic encoder |
| `REPARTEE_EMBEDDING_DEVICE` | `cpu` | encoder device |
| `REPARTEE_API_HOST` | `127.0.0.1` | Python search API bind address |
| `REPARTEE_API_PORT` | `8787` | Python search API port |
| `REPARTEE_WEB_PORT` | `3000` | Bun web server port |

Commands: `receiver`, `transcribe`, `process`, `worker`, `index`, `search`,
`conversations`, `show`, `serve`.

## Protocol (receiver)

| record | struct | size |
|---|---|---|
| START `1` | `<IIIHHQQ16s` | 48 B |
| AUDIO `2` | raw PCM | ≤ 6400 B |
| END `3` | `<IIB3xI` | 16 B |
| ACK `0x81` | `<II` | 8 B |

Every AUDIO record is ACKed. The framer scans for `CREC` and skips ESP-IDF log
text. See `app/receiver.py` for the fields.
