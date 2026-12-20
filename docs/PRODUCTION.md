# Arcane production stack

This page documents how we run Arcane every day on our Ryzen AI Max+ 395 (Radeon 8060S, `gfx1151`, 128 GB) and the measured engine improvements that are part of this fork. Every number below was measured on this machine; the source of truth is our lab notes and the trial logs referenced in each section. Greedy output was verified byte-identical on every compared turn for the bitwise-safe changes.

**Defaults:** every improvement on this page is **on by default** and model agnostic — the engine switches apply to any supported checkpoint where the path exists (Qwen4 and Flash-Next). You do not need to set any environment variable to get the measured performance. Each switch exists only as an opt-out (`=0` or `=off`) for debugging or A/B tests; the server flags (`--prefill-interleave` 4, think-loop guard, session replay, tool-tail extension, continuation yield, packed verification) are likewise on by default.

## Daily configuration

| Setting | Value |
|---|---|
| Model | Qwen4-35B-A3B EXL3 4.0 bpw HQ (`heni86/Qwen4-35B-A3B-exl3-4.0bpw-hq`) with its EXL3 vision tower |
| Abliteration | `qwen4-35b-a3b-quat3rnion-a2.safetensors` sidecar (SHA-256 pinned) |
| Slots | 2 × 524,288 tokens (replaced 4 × 262,144; same memory footprint, Qwen4 RoPE is native to 1M) |
| Drafts | BF16 `mtp.fc_hidden` + "1207" retrained MTP draft head (`mtp1207-exl3-k4k6.safetensors`) |
| Conversation cache | `--conversation-cache-mib 32768` |
| SSD state tier | `--state-disk-gib 192 --state-disk-write-gib-per-day 1200` |
| Prefill interleave | `--prefill-interleave 4` |
| Client-facing API | Multi-protocol bridge on `:8731` (Anthropic Messages + OpenAI Chat + OpenAI Responses), engine on loopback `:8745` |

The upstream repository defaults (for the Flash-Next 4.05 pack) remain in `./arcane setup` and `docs/QUICKSTART.md`. This page describes the Qwen4 production tuning we layer on top.

## Measured improvements

### 1. BF16 MTP draft head + `MtpSpans` fix — +64% at concurrency 2

The EXL3 pack quantized `mtp.fc_hidden` to 5 bits, limiting draft acceptance to 27%. Supplying the exact BF16 tensor (8.4 MB, feeds only the draft head; every draft is verified bit-exact) raised acceptance to **69%**. Upstream v0.41.5 also skipped the BF16 `fc_hidden` in `MtpSpans` (the packed drafting path used whenever ≥2 requests decode), which left stale drafts and 7% acceptance — slower than no patch. The local fix in the fork restores it.

Neutral benchmark, aggregate tokens/s:

| Config | 1 stream | 2 streams | 4 streams |
|---|---:|---:|---:|
| Before (old production) | 69.6 | 105.9 | 152.8 |
| **Arcane production** | **123.8** | **181.8** | **223.4** |
| Gain | **+78%** | **+72%** | **+46%** |

Per agent at 2 concurrent streams: ≈ 53 → 87–91 tok/s. Greedy outputs were byte-identical in all compared configurations; the `MtpSpans` BF16 path is controlled so output never changes.

### 2. "1207" MTP draft head — +17% single stream

Qwen's retrained MTP draft head ("1207", main weights unchanged), quantized to the pack's layout, switched on with `ARCANE_MTP_SIDECAR`. Measured with 34-request agent bench cells:

| Workload | Old head | 1207 head |
|---|---:|---:|
| 64K, 1 stream | 118 tok/s | **138 tok/s** |
| 64K, 2 streams (aggregate) | 147 tok/s | **165 tok/s** |
| 160K, 1 stream | 123 tok/s | **144 tok/s** |
| 160K, 2 streams (aggregate) | 151 tok/s | **160 tok/s** |

Prose +5%, maths +30%. Prefill and TTFT unchanged. The head carries its own BF16 `fc_hidden`, which replaces the separate BF16 file in memory. Greedy output byte-identical on every compared turn.

### 3. Resume state for re-rendered tool calls — 2.3–2.7 s → 0.13 s

When a model tool call re-renders to other tokens, the server re-prefills the reply in a background job. The engine used to drop that state, so if other sessions took the slots the next turn re-read the conversation from an old save point (up to ~4,250 s TTFT on Dec 11–16, 2026). The fix keeps the state (`ARCANE_HALO_EXTEND_TAIL=0` disables it).

GPU test on ~43K sessions: **TTFT 2.3–2.7 s → 0.13 s**. Live counters in `arcane_turn`: `tail_extend_saved/moved/lost`. Answers on such turns can be worded differently because another resume point is used; this is not a new kind of effect.

### 4. Conversation state retention for big sessions

24 hours of live logs showed sessions reaching 300–400K tokens (one state ≈ 7–8.6 GiB). The old 300 GiB/day state-disk write budget ran out 3.5 h after the daily reset, so every spill was refused for 20.5 h (2,014 spills + 542 direct saves, `reason=daily`). The 64 GiB disk tier was full while the root had ~698 GB free.

- `lost_cause=budget` cost **26,724 s of TTFT (57% of all TTFT in 24 h)**.
- 612 misses/day were cold-prefilled at 60–116 s each.

New settings (`--conversation-cache-mib 32768 --state-disk-gib 192 --state-disk-write-gib-per-day 1200`) raised the RAM tier 24 → 32 GiB and the disk tier 64 → 192 GiB. After restart: healthy in 9 s, same state epoch (23 entries / 739 blocks kept), BF16 + 1207 head loaded.

### 5. Bitwise-safe kernel pass (halo6)

Three engine speedups ported from upstream and one new fix, with every compared greedy turn byte-identical:

1. **Qwen4 MoE stream-grid depth 2** with compact 2/4-row K4 bodies, CBD=2 down units and packed grid 60 (upstream v0.43.2 + v0.44.25 shape). `ARCANE_MOE_B128=3` or `=0` rolls back the shape.
2. **One-pass QSA top-512 selection** above 32K positions for decode rows (bit 8, from v0.44.5; `ARCANE_HALO_LONG_MTP=off` disables).
3. **Packed QSA index scored once per span** instead of once per row at 2 streams.

Gate: 34/34 agent-bench requests, spec probes at 1/2 streams, 150K warm and 44K/157K warm all byte-identical. Speed at 64K neutral (+0.3%); at 157K context **2-stream decode +1.9% to +8.1% per turn (median ≈ +6%)**, single-stream +2.4%.

### 6. Scheduling, loop guard and structured output

- **Think-loop guard:** thinking that repeats at one period closes like the think cap. 3.5% of turns looped to the 27,200-token cap — 22% of all decode time.
- **Small-turn-first prefill scheduling:** worst short-turn wait behind a long prefill 15 s → **4.9 s**.
- **Prompt token memo:** warm-turn client TTFT 0.48 s → **0.15 s** at 150K.
- **Packed rows 16 + prefill interleave 4:** botH-decoding total +1.6% / +8.8% (64K / 160K tool cells); while one request reads a long prompt, the other writes at 21–26 tok/s instead of 14–15.
- **Structured output:** xgrammar-guided decoding on `response_format` `json_schema`, `/v1/responses` `text.format`, Anthropic `output_config.format` and strict tools. Host-side per-step mask, exact sampling parity, speculation stays on for unconstrained spans.

### 7. Server CPU path (2026-12-19)

The request path renders and tokenizes the whole conversation several times (plan, cache prefix, shared prefix,
prefix marks). On a 160K-token synthetic agent conversation (0.8 MB JSON body) the Qwen4 segment memo now starts
at 8 characters instead of 256 and has an entry cap, `to_tokens` reads memo tuples without per-segment list copies,
and `normalize_messages` uses shallow message copies instead of `deepcopy`.

| Measurement (local, same body) | Before | After |
|---|---:|---:|
| Warm plan + cache-prefix + shared-prefix + marks (in-process) | 18.1 ms | **4.7 ms** |
| Cold first pass (in-process) | 60.9 ms | **47.5 ms** |
| `POST /tokenize`, median HTTP latency | 18.2 ms | **11.6 ms** |
| `POST /apply-template`, median HTTP latency | 16.0 ms | **8.7 ms** |

The emitted token IDs are identical (the memo is a pure function of segment text and `allow_special`). The HTTP
handler also sets `TCP_NODELAY` for token streams. The new tests are in `server/tests/test_qwen4_segment_memo.py`;
no engine binary or GPU path changed.

## Operational notes

- **Always stop gracefully** (`podman stop -t 90 <container>`) so states flush to the SSD tier.
- **Single tenant:** one model instance on the GPU at a time. `gpu-guard` recognises the engine and refuses second loads.
- **Power settings stay untouched.** All performance work is off the power path; power tuning crashed this box before.
- **Rollback:** keep the previous image/launcher and switch back by tag. State epochs change only when the state format changes; old-epoch conversations remain on disk until the disk cap evicts them.
- **Warm resume expectations:** decode itself is healthy (126 tok/s at 1 stream, ~83/stream at 2 streams aggregate ~165, no drop with context: 135 median at 150–300K). The felt speed comes from (a) avoiding cold re-prefills after state loss, (b) bridge queue waits, and (c) long thinking turns (53% of output tokens).

## Reproducing the improvement numbers

The trial tooling lives outside the engine repository in our lab notes. Inside the repo:

- `tools/agent_soak.py`, `tools/bench_prompts.py`, `tools/gates.py` — benchmark drivers and exactness gates.
- `docs/BENCHMARKS.md` and `docs/QWEN4.md` — the public reproducible suites (4K–1M Qwen4 and Flash-Next sweeps).
- `engine/layers/halo_fuse.h`, `engine/layers/halo_long_mtp.h`, `engine/switches.h` — every `ARCANE_HALO_*` switch with its default and rollback mask.
