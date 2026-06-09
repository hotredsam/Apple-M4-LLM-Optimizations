# m4-inference-lab

An autonomous optimization project for **local LLM decode on a base M4 Mac mini**.

The goal is to discover a collection of **small, individually-modest (1–10%), stackable, and broadly shareable** optimizations that add up to a meaningful aggregate decode speedup (target **1.3–1.8×**) on the weakest current Apple Silicon — so the wins multiply across the huge installed base of M1–M4 users.

This repo is built to be **pointed at an autonomous agent (Claude Code)** that runs for **2+ days**, surviving the rolling 5-hour usage windows via auto-resume. All durable state lives on disk, so a cold agent can read the repo and know exactly where it is.

## Results so far (2026-06-06) — full writeup in `state/SHAREABLE_FINDINGS.md`
**The one reachable, flag/Python-level win is PLD (Prompt-Lookup Decoding).** It is
**argmax-faithful** (quality-neutral: it only ever emits the model's own greedy argmax — lossless
in distribution, though not bit-identical to sequential greedy because the batched verify forward
has different floating-point rounding), needs no draft model, and accelerates *input-grounded*
tasks (code-editing,
doc-editing, RAG-with-quoting, summarize-extract) where the output copies spans of the input:

Canonical config: adaptive=1, ngram_min=2, max_draft=24, ngram_max=3; effective tok/s, paired
rounds, ledger-backed. (ngram_min=2 is a 2026-06-09 loop refinement — strictly-better-or-equal vs
the old default of 1: it helps sparse-copy/RAG by dropping spurious 1-token drafts and is neutral on
dense verbatim-copy; the table below was measured at ngram_min=1 and holds.)

| model | code edit | doc edit | RAG-quote (realistic) | open-ended (chat/essay) |
|-------|-----------|----------|-----------------------|--------------------------|
| Qwen3-4B-4bit | **1.38×** | **1.94×** | **1.12×** | ~0.84–0.99× |
| Meta-Llama-3.1-8B-4bit | **1.45×** | **2.02×** | **1.27×** | ~0.91–0.93× |
| Qwen3-8B-4bit | **1.90×** | **2.94×** | **1.09×** | ~0.92–0.97× |
| Llama-3.2-3B-4bit | ~2.3–2.9× (smoke) | — | — | ~neutral |

Both 8B mission targets meet/exceed the 1.3–1.8× goal on the copy-heavy edit/doc workloads; the
realistic RAG-quote case is 1.09–1.27×. PLD is ~neutral on open-ended — which is covered by the
**second keeper**:

**Generate-from-scratch tasks (chat/essay/code) → draft-model speculative decoding.** A tiny
draft (Llama-3.2-1B → 8B, or Qwen3-0.6B → 8B), num_draft 1–2, gives a **broad ~1.15–1.29×**
lossless win on essay (1.29×), code (1.28×), and chat (1.19×) — exactly the tasks PLD can't help
(verified on both model families). So the two keepers give near-comprehensive coverage:
- **copy-heavy / verbatim** (code/doc-edit, RAG-quote) → **PLD** (1.45–2.94×)
- **generative** (chat/essay/code) → **draft-SD** (~1.15–1.29×)

Use them:
```bash
# copy-heavy:
python runner/pld_decode.py --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --prompt-file your_prompt.txt --compare-plain
# open-ended:
python harness/sd_bench.py --target mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --draft mlx-community/Llama-3.2-1B-Instruct-4bit --workload essay --num-draft 2
```
**Prefill reuse + composition (2026-06-08 update).** A third keeper attacks **prefill**, not decode:
**prompt-cache reuse** — prefill a long shared prefix (system prompt / cached document) ONCE and reuse
its KV across requests. It is now **BIT-EXACT** to a full prefill (prefill the shared prefix as its own
forwards with a matched chunk step; an earlier "must divide the length" variant fell back to step=1 on
prime lengths and crippled the baseline — fixed). On a long-system + short-turn workload it is
~1.5–2.5× per request. **Composition on the 16 GB M4 (measured, not assumed):** cache-reuse (prefill)
stacks cleanly with the **memory-free** decode lever, **PLD**, but **not** with **draft-SD**:
- **reuse × PLD** (copy-heavy / RAG: cached doc + quote/extract) — Llama-3.1-8B **1.78× prefill ×
  2.35× PLD = 4.19× composed**, peak 5.02 GB, no thrash (PLD has no draft model / no 2nd cache).
- **reuse × draft-SD** — *fails* on 8B (C/B 0.82×): the draft model + a second KV cache push past the
  16 GB budget into swap thrash. So: stack cache-reuse with PLD for copy-heavy traffic; keep draft-SD
  for from-scratch generation without a big cached prefix. (`harness/reuse_pld_bench.py`,
  `harness/compose_bench.py`, `harness/cache_reuse_bench.py`.)

**Honest negatives (don't repeat these):** KV-cache quant (`--kv-bits 8`) is net **−14%**
effective on this machine (non-fused quant tax; raises peak memory); `prefill_step_size` tuning
is a no-op (default already optimal); forced wired memory hurts. Catalog items e03 (kill
per-layer sync) and e14 (keep weights resident) are **already done by mlx-lm**.

**Why so few flag-level wins:** the base M4 at 4-bit is **dequant/compute-bound** (not
bandwidth-bound; ~45–55% of the bandwidth ceiling), and long-context effective tok/s is
**prefill-dominated**. So byte-cutting tricks underperform and the real decode lever (in-loop
dequant minimization) needs a **from-source MLX Metal-kernel build** — documented as the next
opportunity in `state/SHAREABLE_FINDINGS.md` (Future work).

## Target machine (do not assume — verify)
Base **M4 Mac mini** (`Mac16,10`), 16 GB unified memory, 10-core GPU (Apple family 9), 4P+6E CPU, 120 GB/s spec (~100 GB/s achievable), Metal 4 (no M5 matmul accelerators), macOS 26.x, 16 KB page, 128 B cache line, 16 MB shared L2, 32-wide SIMD. Run `python harness/sysinfo.py` first; it will refuse to proceed if the machine is a Pro/Max or otherwise mismatched.

## Target models (fixed)
`Qwen3-4B`, `Qwen3-8B`, `Llama-3.2-3B`, `Llama-3.1-8B` — 4-bit MLX builds by default. MLX is the primary runtime; llama.cpp/Metal is the comparison baseline.

## Quick start (human)
```bash
make setup          # venv + mlx + mlx-lm + tooling, then verify the machine
make models         # download the 4 target models (4-bit MLX)
make baseline       # establish honest baselines (effective AND decode-only tok/s)
make run            # launch the autonomous agent with auto-resume (2-day run)
make status         # see the ledger + current best stack at any time
make report         # print the shareable findings so far
```

## Quick start (agent)
Read, in order: `CLAUDE.md` → `docs/00_MISSION.md` → `state/RESUME_STATE.md` → `state/NEXT_ACTIONS.md`. Then do the next experiment per `docs/05_EXPERIMENT_PROTOCOL.md`. **Update the state files at the end of every work session** — that is what makes resume work.

## What's where
- `CLAUDE.md` — auto-loaded agent operating manual (prime directives).
- `START_HERE.md` — the kickoff prompt to paste into Claude Code (one time).
- `GOAL.md` — the one-line goal.
- `docs/` — mission, hardware ground-truth, microarchitecture context, the optimization catalog, methodology, the keep/revert protocol, guardrails, auto-resume, runtime notes.
- `state/` — the living state the agent rewrites every session (resume point, next actions, decisions, and the shareable findings doc that is the project's actual output).
- `harness/` — the benchmark + quality (KL) + power + GPU-profiling tools. The measurement is the product; trust only these numbers, never published tok/s.
- `runner/` — the ledger (the "optimization genome" SQLite DB) and the experiment catalog/templates.
- `autoresume/` — the wrapper loop + launchd job that keeps the agent running across usage windows.
- `scripts/` — setup, model download, env verification.
- `results/` — baselines, traces, and the ledger DB (created at runtime).

## The one rule that matters most
**Measure, keep, revert.** Never keep a change that doesn't beat the current best stack at equal quality on *this* machine's harness, and never report decode-only numbers as if they were end-to-end. Everything else follows from that.
