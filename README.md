<div align="center">

<a href="https://github.com/Sean-McRae/Arcane">
  <img src="docs/brand/arcane-banner-animated.gif" alt="Arcane — Arcane-native inference for AMD Strix Halo" width="100%">
</a>

# ARCANE

### Arcane-native inference for AMD Strix Halo

**EXL3 &amp; FP8 · Lossless speculative decoding · 1M-token context · Tiered state cache · One-command setup**

[![License](https://img.shields.io/badge/license-Apache--2.0-8b6bff?style=for-the-badge&logo=apache&logoColor=white)](LICENSE)
[![Release](https://img.shields.io/badge/release-v0.42.11-5fe4ff?style=for-the-badge)](https://github.com/Sean-McRae/Arcane/releases)
[![Platform](https://img.shields.io/badge/GPU-gfx1151_·_Radeon_8060S-e06bff?style=for-the-badge)](docs/CALIBRATION.md)
[![ROCm](https://img.shields.io/badge/ROCm-10.1_%7C_7.2.4-38bdf8?style=for-the-badge)](docs/QUICKSTART.md)
[![API](https://img.shields.io/badge/API-OpenAI_%2B_Anthropic-a78bfa?style=for-the-badge)](server/README.md)
[![Python](https://img.shields.io/badge/Python-3.12%2B-5fe4ff?style=for-the-badge&logo=python&logoColor=white)](docs/BUILD.md)

[Website](https://sean-mcrae.github.io/Arcane/) · [Quick start](docs/QUICKSTART.md) · [Documentation](docs/README.md) · [Benchmarks](docs/BENCHMARKS.md) · [Production tuning](docs/PRODUCTION.md) · [Brand](docs/BRAND.md)

</div>

<p align="center">
  <a href="docs/index.html"><img src="docs/screenshots/website-hero.png" alt="Arcane website hero" width="92%"></a>
  <br>
  <sub>Arcane's product site — <a href="docs/index.html">docs/index.html</a> · also live at <a href="https://sean-mcrae.github.io/Arcane/">sean-mcrae.github.io/Arcane</a></sub>
</p>

Arcane is a dedicated C++20 and HIP inference engine for AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`).
It serves **Qwen4-35B-A3B** (EXL3 and native FP8) and **Qwen3.8-Flash-Next** (EXL3) with **lossless speculative decoding**, **up to 1M tokens of context**, a **memory + SSD conversation cache**, **vision**, **schema-guided structured output**, and an **OpenAI + Anthropic compatible local API** — with a one-command setup path built for humans.

---

## Why Arcane

- **Built for the silicon.** Custom HIP kernels decode EXL3 trellis weights inside GEMV and GEMM, with native FP8 E4M3 and BF16 paths for Qwen4. Measured ceilings and every arithmetic order are documented; the engine is tuned to one GPU rather than averaged across many.
- **Speed without drift.** The target model verifies every MTP draft token. Greedy output is byte-identical across speculation depth and batch size (Qwen4: 32/32 requests at 1, 4 and 8 sessions; Flash-Next bit-exact by construction).
- **Long context that fits.** Native RoPE on Qwen4 reaches 1,048,576 tokens. A segmented sparse-attention union mask keeps long prefill fast and memory bounded.
- **State that survives.** Conversation states live in RAM and spill to an SSD tier with a daily write budget. Warm turns resume in about **0.13 s** on a 43K-token session; states survive restarts.
- **A complete local API.** Chat Completions, Responses, and Anthropic Messages on one port — streaming, tool calls, reasoning effort, vision, JSON-schema and strict-tool guided decoding.
- **Product-grade tooling.** `./arcane setup`, `doctor`, `start`, `stop`, `status`, `service`, `update` and `uninstall` handle the whole lifecycle with checks, rollback and plain-English fixes.

### The Arcane production stack

The fork carries measured improvements over the original engine, documented in **[docs/PRODUCTION.md](docs/PRODUCTION.md)**:

| Improvement | Result (measured on this box) |
|---|---|
| BF16 MTP draft head + `MtpSpans` fix | Draft acceptance 27% → 69%; aggregate decode **69.6 → 123.8 tok/s @1**, **105.9 → 181.8 @2**, **152.8 → 223.4 @4** |
| Qwen "1207" MTP draft head | 64K: 1 stream **118 → 138 tok/s**; 2-stream aggregate **147 → 165 tok/s** |
| Resume-state fix for re-rendered tool calls | 43K-token session TTFT **2.3–2.7 s → 0.13 s** |
| State-cache sizing (32 GiB RAM / 192 GiB disk / 1200 GiB-day) | Removed 26,724 s/day of cold-prefill TTFT caused by budget refusal |
| Bitwise-safe kernel pass (MoE depth-2, one-pass QSA, packed QSA) | **+1.9% to +8.1%** per turn at 157K context (2 streams, median ≈ +6%); greedy output identical |
| Think-loop guard + small-turn-first scheduling | 3.5% of turns looped to the 27,200-token cap (22% of decode time); worst short-turn wait 15 s → 4.9 s |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/arcane-production-speedup-light.svg">
    <img src="docs/img/arcane-production-speedup-dark.svg" width="620" alt="Arcane production tuning lifts aggregate decode from 69.6 to 123.8 tok/s at 1 stream, 105.9 to 181.8 at 2, and 152.8 to 223.4 at 4.">
  </picture>
</p>

---

## Benchmarks

All figures below are measured on a **Radeon 8060S (gfx1151)**, Ryzen AI Max+ 395, 128 GB unified memory, ROCm 7.2.4. Full methodology: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/RESULTS.md](docs/RESULTS.md).

### Qwen4-35B-A3B — 4K to 1M context, greedy

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/qwen4-decode-by-context-light.svg">
    <img src="docs/img/qwen4-decode-by-context-dark.svg" width="430" alt="Qwen4-35B-A3B decode speed by context depth, 4K to 1M tokens.">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/qwen4-prefill-by-context-light.svg">
    <img src="docs/img/qwen4-prefill-by-context-dark.svg" width="430" alt="Qwen4-35B-A3B prefill speed by context length, 4K to 1M tokens.">
  </picture>
</p>

| Qwen4-35B-A3B · EXL3 5.05 bpw · `--spec 7 --lookup 7` | 4K | 32K | 128K | 256K | 512K | 1M |
|---|---:|---:|---:|---:|---:|---:|
| Prefill, whole-prompt avg (tok/s) | 3,358 | **3,712** | 3,487 | 2,986 | 2,353 | **1,908** |
| Decode · copy (tok/s) | 178.3 | **179.9** | 160.2 | 178.4 | 156.5 | **140.5** |
| Decode · code (tok/s) | 107.7 | 90.0 | 89.6 | 99.2 | 92.2 | **73.7** |
| Decode · prose (tok/s) | 69.4 | 73.2 | 65.8 | 58.8 | 63.2 | **55.6** |

### Quality against BF16 (Qwen4-35B-A3B, 5,132 scored rows)

| Checkpoint | Mean KL from BF16 ↓ | Top-1 agreement ↑ |
|---|---:|---:|
| Arcane EXL3 5.05 bpw | **0.0431** | **93.36%** |
| Arcane EXL3 4.08 bpw | 0.0707 | 91.08% |
| Arcane FP8 | 0.0446 | 93.47% |
| Native FP8 dequantized (quantization only) | 0.0402 | 93.06% |

### Qwen3.8-Flash-Next — long context

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/decode-by-context-light.svg">
    <img src="docs/img/decode-by-context-dark.svg" width="430" alt="Flash-Next decode speed by context length.">
  </picture>
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/img/prefill-by-context-light.svg">
    <img src="docs/img/prefill-by-context-dark.svg" width="430" alt="Flash-Next prefill speed by context length.">
  </picture>
</p>

See [docs/HISTORY.md](docs/HISTORY.md) for every release measurement and [docs/RIVALS.md](docs/RIVALS.md) for head-to-head comparisons.

---

## Quick start

**One command.** Downloads the verified release engine, clones the source at the pinned tag, and starts `./arcane setup`:

```sh
curl -fsSL https://raw.githubusercontent.com/Sean-McRae/Arcane/main/install.sh | bash
```

**Build from source.** About 16 minutes with the ROCm 7.2.4 compiler ([build guide](docs/QUICKSTART.md#step-4-build-the-engine)):

```sh
git clone https://github.com/Sean-McRae/Arcane.git
cd Arcane
./arcane setup
```

`./arcane setup` checks the machine, downloads the model (about 107 GB for the 4.05 pack), verifies it, starts the server and sends a live test request. Then ask your own:

```sh
curl -sS http://127.0.0.1:8790/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"arcane","messages":[{"role":"user","content":"Say hello."}]}'
```

<p align="center">
  <img src="docs/screenshots/cli-doctor.png" width="49%" alt="Arcane doctor output">
  <img src="docs/screenshots/cli-setup.png" width="49%" alt="Arcane setup options">
</p>

More: [setup guide](docs/QUICKSTART.md) · [run as a service](deploy/user-systemd/README.md) · [Docker](docs/DOCKER.md) · [OpenAI clients](docs/OPENAI_CLIENTS.md) · [Updates](docs/UPDATES.md) · [Remote access](docs/REMOTE_ACCESS.md)

---

## What you need

- **Machine:** Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`), 128 GB memory (96 GB for the 3.05 pack or Qwen4).
- **System:** Linux, Python 3.12+, tested on Arch Linux and Debian-family Strix Halo images.
- **ROCm:** built with ROCm 7.2.4; runs on ROCm 10.1 (recommended) and 7.2.4. No ROCm? Setup offers a pinned, isolated private runtime.
- **GPU memory:** two kernel parameters expose unified memory to the GPU (`amdgpu.gttsize`, `ttm.pages_limit`). Setup asks `yes` first and shows the exact commands.
- **Disk:** SSD with 31–125 GB per model pack and up to 200 GiB for the conversation cache.

[Setup steps 1 and 2 →](docs/QUICKSTART.md#step-1-rocm-the-hip-compiler-and-gpu-access)

---

## Features

- **Custom C++20 / HIP kernels** for EXL3 and FP8 on `gfx1151`, with 642 device kernels compiled as a verified single translation unit (or a fast CMake/Ninja modular build for Qwen4).
- **Exact speculative decoding** with the model's MTP draft head and prompt lookup; keyed sampling makes seeded requests reproducible across speculation depth and batching.
- **Qwen4-35B-A3B** supports EXL3 (2.17, 3.17, 4.08, 5.05 bpw), official FP8, vision, reasoning effort, XML tool calls, BF16 or quantized draft heads, and native 1M context.
- **Qwen3.8-Flash-Next** supports EXL3 packs from 2.18 to 4.18 bpw with YaRN long-context layouts.
- **Tiered conversation cache:** in-memory snapshots plus optional SSD tier (`--state-dir`), with size caps and a daily write budget.
- **Runtime addons:** per-request abliteration with a SHA-256-verified sidecar, looped recurrent-depth adapters, and isolated prefix-cache tenants.
- **Server:** OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), Anthropic Messages (`/v1/messages`), completions, token counting, streaming, tools, reasoning effort, vision, strict JSON schema / strict tool guided decoding.
- **Operations:** `./arcane` handles setup, doctor, start, stop, status, systemd service, rollback updates, and uninstall. Only the Python standard library is needed by the CLI.

---

## Configurations

`./arcane setup` installs the pack `4.05bpw_h6_ng6`. Options:

Setup installs the pack `4.05bpw_h6_ng6` from [`turboderp/Qwen3.8-Flash-Next-exl3`](https://huggingface.co/turboderp/Qwen3.8-Flash-Next-exl3).

| Pack | Revision | Size | Profile |
|---|---|---|---|
| `--pack 3.05` | `3.05bpw_h5_ng5` | ~85 GB | Faster, lower quality; runs on 96 GB machines |
| `--pack 4.05` (default) | `4.05bpw_h6_ng6` | ~107 GB | Balanced higher-quality daily driver |
| `--pack 4.18` | `4.18bpw_h6_ng8` | ~122 GB | 4.05 quality, slower; 128 GB only |

Session layouts (`--layout NAME`):

- `default`: 4 sessions × 262,144 tokens
- `long`: 1 × 524,288 + 2 × 262,144 tokens
- `two-long`: 2 × 524,288 tokens

Each layout needs about 28 GB of GPU memory for sessions. For Qwen4-35B-A3B, see the [Qwen4 guide](docs/QWEN4.md) for EXL3/FP8 checkpoints, draft heads, and the 2 × 524,288 production layout.

---

## Architecture at a glance

```text
client ──HTTP──▶ server/ (Python: API, template, tokenization, tools, structured output, scheduler)
                      │ JSON lines
                      ▼
              build/engine/arcane-qwen4   (Qwen4-35B-A3B: EXL3 / FP8, MTP, QSA attention, HC)
              build/engine/arcane         (Qwen3.8-Flash-Next: EXL3, MTP)
                      │ HIP kernels (gfx1151)
                      ▼
                   Radeon 8060S
```

Read [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for modules, exactness rules, caches and the serving stack, and [docs/EXL3_FORMAT.md](docs/EXL3_FORMAT.md) / [docs/FLASHNEXT_FORWARD.md](docs/FLASHNEXT_FORWARD.md) for the math.

---

## Documentation

| | |
|---|---|
| [Quick start](docs/QUICKSTART.md) | New machine → running server, with a check after each step |
| [Qwen4 guide](docs/QWEN4.md) | Qwen4-35B-A3B EXL3/FP8, vision, MTP, 1M context, batch exactness |
| [Production tuning](docs/PRODUCTION.md) | The Arcane daily-driver stack and every measured improvement |
| [Why Arcane](docs/WHY_ARCANE.md) | Five design choices: EXL3, KL gates, private ROCm runtime, unified memory, addons |
| [Architecture](docs/ARCHITECTURE.md) | Modules, data flow, exactness rules, serving, caches |
| [Benchmarks](docs/BENCHMARKS.md) · [Results](docs/RESULTS.md) · [History](docs/HISTORY.md) | Method, ceilings, reproducible suites, per-release history |
| [Brand guide](docs/BRAND.md) | Palette, logo, typography, visual system |
| [Docker](docs/DOCKER.md) · [Build](docs/BUILD.md) · [Updates](docs/UPDATES.md) | Container, source build, rollback updates |
| [Server guide](server/README.md) · [Clients](docs/OPENAI_CLIENTS.md) | API details and client configuration |
| [Security](SECURITY.md) · [Remote access](docs/REMOTE_ACCESS.md) | Threat model, API keys, TLS reverse proxy |
| [All documents](docs/README.md) | Full index |

The server listens on `127.0.0.1` with no key and no TLS. A key is required for a public address, except in the Docker image (`docs/DOCKER.md`).

---

## License and attribution

Arcane is **Apache-2.0** licensed ([LICENSE](LICENSE), [NOTICE](NOTICE)). Original copyright and third-party notices are preserved in [NOTICE](NOTICE). Model weights have their own terms — the Qwen Community License 1.0 for Qwen models. Read [docs/THIRD_PARTY.md](docs/THIRD_PARTY.md#model-weights) before downloading a pack. This repository does not include weights.

<div align="center">
  <sub>Forged for AMD Strix Halo · Apache-2.0 · <a href="https://github.com/Sean-McRae/Arcane">github.com/Sean-McRae/Arcane</a></sub>
</div>
