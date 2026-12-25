# Nano-Engine — Bare-Metal Qwen4-35B-A3B Engine for Jetson Orin Nano 8GB

A zero-dependency C11 + CUDA (`sm_87`) inference engine built from scratch (no `llama.cpp`, no `ollama`, no Python runtime) to run **Qwen4-35B-A3B (`UD-Q3_K_XL`)** at up to **64K context** inside an **8 GB unified-memory NVIDIA Jetson Orin Nano** while leaving ~1+ GiB of system RAM free.

> [!WARNING]
> **Thermal & SSD Recommendation:** Because Nano-Engine continuously streams MoE experts and PLE tables directly from NVMe (`O_DIRECT`), sustained inference places heavy read load on the storage controller. It is **strongly recommended** to use a high-quality NVMe SSD with a **passive heatsink** and keep the Jetson in a **well-cooled, ventilated area** to avoid thermal throttling.

---

## Key Features

- **Zero-copy NVMe Expert Streaming (`O_DIRECT`)**: 6-CPU-worker ring buffer using 128 KiB stripes + router lookahead (`--exp-min-ratio` adaptive pruning + 10-layer SLRU+LFU RAM cache + startup pre-warm).
- **In-Place Shard-2 PLE Table**: Indexes the 10.73 GiB per-layer embedding/auxiliary shard directly from NVMe without duplicating weights into RAM.
- **INT8 (`q8`) & FP16 (`fp16`) KV Cache**: Supports up to **65,536 tokens** (`--ctx 65536 --kv q8`) with **GQA Split-K FlashDecoding QUAD** custom CUDA kernels.
- **Native MTP Speculative Decoding (`--mtp 1`)**: Uses the `blk.40` speculative head (`B=2` fused verification) reaching **>90% acceptance** on code and **~1.9 tok/step**.
- **Sub-Block CUDA Graphs**: Captures graph replay chunks across Decode layers (`--no-graphs` to disable).
- **OpenAI-Compatible HTTP/SSE Server (`--serve`)**: Supports multi-turn `AsstSpan` KV + Gated DeltaNet prefix cache reuse and JSON-schema typed `tool_calls` for local coding agents such as **Pi Coding Agent**.
- **Built-in Model Downloader & Packer (`--pull`)**: Fetches the unmodified Unsloth `UD-Q3_K_XL` GGUF shards from Hugging Face with resume support (`curl -C -`) and runs `qwen4_packer` automatically.

---

## Requirements

- **Hardware**: NVIDIA Jetson Orin Nano 8GB (`sm_87`), fast NVMe SSD (tested on Samsung PM9A1 512 GB) with **~60 GiB free space** (~28.8 GiB for the two GGUF shards + ~18.0 GiB for the packed `qwen4_fixed.bin` / `qwen4_experts.bin` files; GGUF Shard 1 can be removed after packing, while Shard 2 is kept in-place for PLE).
- **OS / Toolchain**: **JetPack 7.2.2** (Ubuntu Linux with `gcc` (C11), `nvcc` (CUDA Toolkit), `make`, and `curl` for `--pull`).
- **Recommended System State**:
  - `nvpmodel` in `MAXN_SUPER` (25W) and `jetson_clocks` active.
  - Headless boot (`multi-user.target`) to keep desktop memory overhead minimal and stay safely under ~6.1 GiB total system RAM.

---

## Jetson Orin Nano 8GB Setup (Headless & Max Performance)

On a stock JetPack / Ubuntu desktop install, GNOME (`gdm3`), ZRAM, and background daemons consume ~1.2–1.8 GiB of unified RAM, which leaves too little headroom for 64K context runs (`~6.0 GiB` total system RAM). Before running **Nano-Engine**, switch to headless mode and lock clocks to `MAXN_SUPER`:

### 1. Power Mode & Clocks

```bash
sudo nvpmodel -m 2     # MAXN_SUPER (maximum power/performance profile)
sudo jetson_clocks     # Lock CPU/GPU/EMC clocks to max (eliminates DVFS stalls)
```

### 2. Free RAM (Disable Desktop GUI & Heavy Daemons)

Stop the desktop session temporarily (until next reboot):

```bash
sudo systemctl stop gdm3
# Optional: stop other memory-heavy services if installed
sudo systemctl stop ollama docker snapd 2>/dev/null || true
```

Or boot directly into headless console mode permanently (recommended for dedicated inference/SSH):

```bash
sudo systemctl set-default multi-user.target
sudo reboot
# To restore the desktop environment later:
# sudo systemctl set-default graphical.target
```

### 3. Disable ZRAM (Recommended on 8 GB Unified Memory)

JetPack enables ZRAM by default, which compresses pages inside RAM and competes with CUDA/expert cache allocations. Prefer a small NVMe swapfile over ZRAM and verify available memory before launching:

```bash
sudo swapoff -a
# (Optional) Create/enable a 2 GiB NVMe swapfile if needed, then verify RAM:
free -h   # Recommended: >= 6.5 GiB available before launching Nano-Engine
```

---

## Model Download (Unmodified GGUF Weights)

No weight conversion, pruning, or fine-tuning is required—the engine uses the original unmodified **Unsloth `Qwen4-35B-A3B-GGUF` (`UD-Q3_K_XL`)** shards:

- **Shard 1 of 2 (`19,360,743,520` bytes / `18.03 GiB`)**:
  <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf>
- **Shard 2 of 2 (`11,520,258,240` bytes / `10.73 GiB`)**:
  <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf>

What `qwen4_packer` does:
1. Extracts fixed non-expert tensors from Shard 1 into `qwen4_fixed.bin` (~2.6 GiB) and 4 KiB-aligns the MoE expert blocks into `qwen4_experts.bin` (~15.45 GiB) for `O_DIRECT` NVMe reads.
2. Keeps Shard 2 untouched and indexes it in-place for NVMe PLE streaming.

---

## Build

```bash
git clone https://github.com/germanconnor6/Nano-Engine.git
cd Nano-Engine
make all
```

This builds `qwen4_packer`, `test_loader`, `test_phase2`, and `qwen4_cli` (`-std=c11 -O3 -Wall -Wextra -march=armv8.2-a+fp16+dotprod`, `nvcc -arch=sm_87 -O3`).

---

## Quick Start

### Option A: Automatic `--pull` (Recommended)

Downloads both GGUF shards into `$HOME/Downloads` (or `--gguf-dir <dir>`), verifies byte sizes, resumes partial downloads, and packs them into `$HOME/models/qwen4` (or `--model-dir <dir>`):

```bash
./qwen4_cli --pull
```

Custom directories:

```bash
./qwen4_cli --pull --gguf-dir /path/to/gguf --model-dir /path/to/models/qwen4
```

### Option B: Manual Download & Pack

```bash
mkdir -p ~/Downloads ~/models/qwen4
curl -L --fail --retry 3 -C - -o ~/Downloads/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf
curl -L --fail --retry 3 -C - -o ~/Downloads/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf

./qwen4_packer \
  ~/Downloads/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf \
  ~/Downloads/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf \
  ~/models/qwen4
```

---

## Usage

### 1. Single-Prompt or Interactive CLI

Single prompt (64K context, INT8 KV cache, MTP enabled, CUDA Graphs ON):

```bash
./qwen4_cli --ctx 65536 --kv q8 --batch 1024 --mtp 1 --exp-min-ratio 0.25 \
  --max-tokens 512 --temp 0 --prompt "Write a ring buffer in C11."
```

Interactive chat session:

```bash
./qwen4_cli --ctx 32768 --kv q8 --batch 512 --mtp 1 --exp-min-ratio 0.25
```

Interactive slash commands: `/think` (toggle reasoning visibility), `/max <N>` (set max tokens), `/reset` (clear conversation state), `/quit` / `/exit`.

### 2. OpenAI-Compatible HTTP Server (`--serve`)

```bash
./qwen4_cli --serve --port 8080 --ctx 65536 --kv q8 --batch 1024 --mtp 1 --exp-min-ratio 0.25
```

Endpoints:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE & non-streaming, OpenAI `tools` / `tool_choice`, `reasoning_content`, `usage`)

### 3. CLI Flags Summary

| Flag | Default | Description |
| --- | --- | --- |
| `--pull` | off | Download `UD-Q3_K_XL` shards from Hugging Face and run `qwen4_packer` |
| `--gguf-dir <dir>` | `$HOME/Downloads` | Target directory for downloaded `.gguf` shards |
| `--variant <V>` | `q3` | Packed variant: `q3` (`UD-Q3_K_XL`) or `ternary` |
| `--model-dir <dir>` | `$HOME/models/qwen4` | Packed model directory (`qwen4_fixed.bin`, `qwen4_experts.bin`) |
| `--ctx <N>` | `4096` | Context length (`max: 65536`) |
| `--kv <q8\|fp16>` | `q8` | KV cache format (`q8` INT8 272B/vec, or `fp16` 512B/vec) |
| `--batch <N>` | `512` | Chunk size for Batched Prefill (`1..1024`) |
| `--mtp <0\|1>` | `0` | Enable native `blk.40` MTP speculative decoding (`B=2`) |
| `--exp-min-ratio <f>` | `0.0` | Adaptive router threshold relative to top-1 logit (e.g. `0.20`–`0.25`) |
| `--no-graphs` | off | Disable sub-block CUDA Graph replay |
| `--serve` | off | Start OpenAI-compatible HTTP server |
| `--host <ip>` | `0.0.0.0` | HTTP bind IPv4 address |
| `--port <N>` | `8080` | HTTP port |

---

## Using with Pi Coding Agent

Point `~/.pi/agent/models.json` at the Jetson HTTP endpoint (replace `<JETSON_IP>` with your Jetson's LAN IP):

```json
{
  "providers": {
    "jetson-qwen4": {
      "baseUrl": "http://<JETSON_IP>:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "compat": {
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false,
        "maxTokensField": "max_tokens"
      },
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 35B-A3B Q3_K_XL (Jetson Orin Nano)",
          "reasoning": true,
          "input": ["text"],
          "contextWindow": 65536,
          "maxTokens": 4096
        }
      ]
    }
  }
}
```

Then run `pi`, choose `jetson-qwen4 / qwen4-35b-a3b` via `/model`, and set thinking level (`minimal` / `low` recommended for fast turnaround).

---

## Measured Benchmarks (Jetson Orin Nano 8GB, Headless `MAXN_SUPER`)

All runs below use `--kv q8 --mtp 1 --temp 0` with `UD-Q3_K_XL` and sub-block CUDA Graphs active unless noted:

| Workload | Context | Router Config | Prefill Speed | Decode Speed | MTP Acceptance | Total System RAM |
| --- | --- | --- | --- | --- | --- | --- |
| Code Generation | `32K` | `exp=8` (stock) | — | `14.01 tok/s` | `92.4%` | — |
| Code Generation | `32K` | `--exp-min-ratio 0.25` | — | **`14.97 tok/s`** | `93.2%` (`1.93 tok/step`) | `6.05 / 7.31 GiB` |
| Prose Generation | `32K` | `exp=8` (stock) | — | `13.46 tok/s` | `74.3%` | — |
| 64K Needle Recall (6,232 tok prompt) | `64K` | `exp=8` (stock) | **`94.50 tok/s`** | `9.46 tok/s` | `83.3%` | `6.00 / 7.31 GiB` |
| Code Generation | `64K` | `--exp-min-ratio 0.25` | — | **`14.70 tok/s`** | `91.9%` (`1.92 tok/step`) | `6.03 / 7.31 GiB` (`1.10 GiB` free) |
| Multi-turn Pi Agent Session | `64K` | `--exp-min-ratio 0.25` | `100.5–103.6 tok/s` (cold) | ~10–14 tok/s | 100% prefix reuse on turns | `~6.0 GiB` |

*(GQA Split-K FlashDecoding QUAD across 10 layers at `seq_len = 65536`: `26.68 ms` FP16 / `32.21 ms` INT8 for `B=1`, and `41.37 ms` FP16 / `48.25 ms` INT8 for `B=2`.)*

---

## Other Jetson Boards (Untested — e.g. Orin NX 16GB)

**Nano-Engine** was developed and verified exclusively on **Jetson Orin Nano 8GB (`sm_87`, PCIe Gen3 x4)**. I do not own an **Orin NX 16GB**, so behavior on it is **untested**, though it uses the same `sm_87` Ampere GPU architecture and could theoretically run significantly faster due to:

- **16 GB unified memory**: allows caching a much larger fraction of the `15.45 GiB` `qwen4_experts.bin` in LPDDR5 instead of streaming from SSD (note: the default `--cache-mb 0` auto-tuner targets `<6.2 GiB` for 8 GB boards, so on a 16 GB board you can raise `--cache-mb` manually, e.g. `--cache-mb 10240`).
- **PCIe Gen4 x4**: higher NVMe sequential/random throughput for expert cache misses and Shard-2 PLE lookups compared to PCIe Gen3 x4 on Orin Nano.

---

## License

Released under the [MIT License](LICENSE).
