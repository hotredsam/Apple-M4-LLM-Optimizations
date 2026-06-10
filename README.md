<p align="center">
  <img src="docs/banner.svg" alt="Apple M4 · LLM Decode Optimizations" width="100%">
</p>

<p align="center">
  <img alt="platform" src="https://img.shields.io/badge/hardware-base%20M4%20Mac%20mini%20·%2016%20GB-0b1020?style=flat-square&logo=apple&logoColor=white">
  <img alt="runtime" src="https://img.shields.io/badge/runtime-MLX%200.31%20%2F%20mlx--lm%200.31-15233f?style=flat-square">
  <img alt="python" src="https://img.shields.io/badge/python-3.13-3776AB?style=flat-square&logo=python&logoColor=white">
  <img alt="quality" src="https://img.shields.io/badge/quality-argmax--faithful%20%2F%20bit--exact-5eead4?style=flat-square">
  <img alt="license" src="https://img.shields.io/badge/license-MIT-a78bfa?style=flat-square">
</p>

<p align="center"><b>Quality-preserving decode speedups for local LLMs on the <i>weakest</i> current Apple Silicon — discovered by an autonomous agent, verified on one machine, reported honestly.</b></p>

> [!NOTE]
> **Every number here was measured on a single base M4 Mac mini (16 GB), batch=1, temperature 0**, using paired interleaved A/B benchmarks (they cancel the noise of a loaded machine). No published tok/s is trusted; only this repo's harness. Wins are kept only if they beat the current best stack at **equal quality** (`harness/quality.py`) — otherwise reverted and recorded as a negative.

---

## ✨ TL;DR — what actually works

The base M4 at 4-bit is **dequant/compute-bound**, not bandwidth-bound. So byte-cutting tricks lose, and the family that wins is **pass-reduction (speculation) + prefill reuse**. Three keepers, each for a different part of a request:

| Keeper | Attacks | Best case | Quality | Use it for |
|---|---|---|---|---|
| 🔁 **Prompt-cache reuse** (`e23`) | prefill | ~**1.5–2.5×** / request | **bit-exact** ✦ | a long shared prefix (system prompt / cached doc) reused across requests |
| 📋 **PLD** (prompt-lookup decoding) | decode | **1.45–2.94×** | argmax-faithful | output **copies the input** verbatim (code/doc-edit, RAG-quote) |
| 🎲 **Draft-model speculative decoding** | decode | ~**1.15–1.29×** | argmax-faithful | **generate-from-scratch** (chat / essay / code) — where PLD can't help |

> [!TIP]
> **The headline composition:** on a cached-document RAG workload, **prompt-cache reuse × PLD compose to `4.19×` on Llama-3.1-8B** (1.78× prefill × 2.35× decode) — at **zero extra memory**, because PLD needs no draft model. This is the right stack for the 16 GB M4. (See [Composition](#-the-composition-story-what-stacks-on-16-gb).)

✦ *bit-exact vs a full prefill that uses the same prefix-aligned chunk tiling; the reuse decode is in all cases a valid greedy decode.*

---

## 📊 How much faster than the base model?

Same model, same hardware, same quality — just a smarter decode/prefill path. On the cached-document RAG workload, stacking **prompt-cache reuse** then **PLD** takes Llama-3.1-8B from **5.7 → 24.0 effective tok/s (4.19×)**:

<p align="center"><img src="docs/chart_throughput.svg" alt="Decode throughput vs the base model" width="92%"></p>

And the speedup over plain decode holds across a range of real workloads (all quality-preserving — argmax-faithful or bit-exact):

<p align="center"><img src="docs/chart_speedup.svg" alt="Speedup over plain decode by scenario" width="92%"></p>

> [!NOTE]
> These are **effective** tok/s (prefill included), batch=1, temperature 0 — not cherry-picked decode-only numbers. The base bar is the *same model* run with a plain decode loop; the optimizations change only *how* tokens are produced, never *which* tokens (greedy output is preserved). Charts regenerate from the result files via `python scripts/make_charts.py`.

---

## 🧭 Which optimization for which workload?

```mermaid
flowchart TD
    A[Incoming request] --> P{Long shared prefix<br/>system prompt / cached doc?}
    P -- yes --> R[🔁 Reuse the prefix KV cache<br/>e23 · bit-exact · ~1.5–2.5×]
    P -- no --> D
    R --> D{Does the answer COPY<br/>the input verbatim?}
    D -- "yes (quote / edit / extract)" --> PLD[📋 PLD<br/>1.45–2.94× · zero extra memory]
    D -- "no (generate from scratch)" --> M{Memory headroom<br/>for a draft model?}
    M -- yes --> SD[🎲 draft-model SD<br/>~1.15–1.29×]
    M -- "no (16 GB, big cached prefix)" --> PLAIN[plain decode<br/>draft-SD competes for RAM → skip]
    PLD -.stacks with.-> R
    SD -.competes for RAM with.-> R
    classDef win fill:#0e2a22,stroke:#5eead4,color:#e6fffa;
    classDef cool fill:#161a33,stroke:#a78bfa,color:#ece9ff;
    class R,PLD,SD win; class A,P,D,M,PLAIN cool;
```

---

## 🏆 Headline results

### 1) Prompt-cache reuse × PLD — the RAG composition (the session's strongest result)

> [!IMPORTANT]
> Cache a long document once, then answer short quote/extract queries against it. **Cache-reuse cuts the prefill; PLD copies from the cached doc during decode — with no draft model and no second cache, so it adds zero memory.**

| Model | B/A (reuse, prefill) | C/B (PLD, decode) | **C/A composed** | peak | quality |
|---|---|---|---|---|---|
| **Llama-3.1-8B-4bit** | 1.78× | **2.35×** (t=3.7) | **4.19×** | 5.02 GB · no thrash | bit-exact reuse · argmax-faithful PLD |
| Qwen3-4B-4bit | 1.53× | 1.14× (copy-gated) | 1.75× | 3.07 GB | — |

*Llama-8B copies the doc verbatim (accept 33%, ~6 tokens/forward); Qwen-4B paraphrases, so PLD's decode add is small there. The win tracks the model's literal copy-rate.*

### 2) PLD — copy-heavy decode (the first keeper)

<details>
<summary><b>Per-model / per-workload table</b> (canonical config: adaptive, ngram_min=2, max_draft=24, ngram_max=3 · effective tok/s · paired · ledger-backed)</summary>

| model | code edit | doc edit | RAG-quote (realistic) | open-ended (chat/essay) |
|-------|-----------|----------|-----------------------|--------------------------|
| Qwen3-4B-4bit | **1.38×** | **1.94×** | **1.12×** | ~0.84–0.99× |
| Meta-Llama-3.1-8B-4bit | **1.45×** | **2.02×** | **1.27×** | ~0.91–0.93× |
| Qwen3-8B-4bit | **1.90×** | **2.94×** | **1.09×** | ~0.92–0.97× |
| Llama-3.2-3B-4bit | ~2.3–2.9× (smoke) | — | — | ~neutral |

The table was measured at `ngram_min=1`; an hourly research loop later found **`ngram_min=2` is the better default** — it drops spurious single-token drafts, **helping the sparse-copy / RAG regime** (Llama-3.2-3B same-window: accept **11→39%**, C/B 1.13→1.72×) and **neutral on dense copy** (tok/fwd identical). *Scope: helps sparse copy, neutral on dense copy; the true-low-copy regime and the 8B headline model were never isolated — recommend `ngram_min=2` with that caveat.*
</details>

```bash
# copy-heavy (PLD):
python runner/pld_decode.py --model mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --prompt-file your_prompt.txt --compare-plain
# open-ended (draft-SD):
python harness/sd_bench.py --target mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
    --draft mlx-community/Llama-3.2-1B-Instruct-4bit --workload essay --num-draft 2
# cached-doc RAG (reuse × PLD):
python harness/reuse_pld_bench.py --model <8B> --doc-tokens 1500 --gen 128 --rounds 2 --ngram-min 2
```

---

## 🧱 The composition story — what stacks on 16 GB

The keepers attack different parts of a request, so *in compute* they're orthogonal. But on a **16 GB** box, the decode lever you add must not **compete for memory** with the reuse cache:

```mermaid
flowchart LR
    subgraph win["✅ reuse × PLD — composes"]
      direction TB
      RW[cache the doc once] --> PW[PLD copies from it<br/>n-gram lookup = 0 extra RAM]
      PW --> R1["≈ 4.19× · peak 5.02 GB · no thrash"]
    end
    subgraph lose["⚠️ reuse × draft-SD — doesn't"]
      direction TB
      RL[cache the system prompt] --> DL[draft model + 2nd KV cache<br/>+0.65 GB]
      DL --> R2["neutral · peak 5.67 GB<br/>no headroom on 16 GB"]
    end
```

> [!WARNING]
> **`reuse × draft-SD` does *not* add on the 8B.** Measured C/B≈0.82× — but read that as *at-best neutral, not a clean slowdown* (single round, t≈0). The real, file-backed basis is **memory**: 8B + 1B draft + two system KV caches peaks at **5.67 GB** vs reuse×PLD's **5.02 GB**. That +0.65 GB leaves no headroom. **So pair cache-reuse with PLD, not draft-SD, when a big prefix is already cached.**

---

## ⚙️ Quick start

```bash
make setup      # py3.13 venv + mlx + mlx-lm + tooling, then verify the machine
make models     # download the 4 target 4-bit MLX models
make baseline   # honest baselines (effective AND decode-only tok/s)
make status     # ledger + current best stack at any time
make report     # print the shareable findings
```

> [!CAUTION]
> `harness/sysinfo.py` **refuses to run** if the machine isn't a base M4 (Mac16,10). Many published "M4" numbers are actually M4 Pro/Max — this project deliberately optimizes the *weakest* SKU so the wins multiply across the M1–M4 installed base. Re-measure everything here.

**Target machine:** base **M4 Mac mini** (`Mac16,10`), 16 GB unified, 10-core GPU (Apple family 9), Metal 4 (no M5 matmul units), macOS 26.x, ~100 GB/s achievable.
**Target models:** `Qwen3-4B`, `Qwen3-8B`, `Llama-3.2-3B`, `Llama-3.1-8B` — 4-bit MLX.

---

<details>
<summary>🔬 <b>Methodology & honesty</b> — why these numbers are trustworthy</summary>

- **Effective tok/s** = output tokens ÷ total wall-clock **including prefill**, batch=1, temp 0. Decode-only numbers are a known way to lie to yourself — both are recorded, the effective one is headlined.
- **Paired interleaved A/B** cancels common-mode drift on a loaded machine; keep-rule = speedup ≥ 1.05 **and** paired t > 2.5.
- **"argmax-faithful"** = emits the model's own greedy argmax (distribution-lossless); not bit-identical to sequential greedy because the batched verify forward rounds differently. **"bit-exact"** is the stronger claim that holds for prompt-cache reuse with prefix-aligned chunking.
- **Skeptic discipline:** when a "win" appears, suspect a measurement artifact first. This project caught **5+ artifacts** by reading the *mechanism* (tokens/forward, accept-rate, decode-only) instead of the effective ratio — including a prime-prefix-length bug that crippled a baseline into a fake 12×, and several baseline-drift "wins." A closing **adversarial multi-agent audit** re-checked every banked claim against the raw result files and corrected three over-claims. Full record: `state/HYPOTHESES_LOG.md` + `state/SHAREABLE_FINDINGS.md` + the SQLite ledger.
- **Bound:** dequant/compute-bound at Q4 (~45–55 % of the bandwidth ceiling); long-context effective tok/s is prefill-dominated. That's *why* byte-cutting flag tricks don't help and pass-reduction does.

</details>

<details>
<summary>⛔ <b>Honest negatives</b> — measured, don't repeat these</summary>

- **KV-cache quant** (`--kv-bits 8`): net **−14 %** effective here (non-fused quant tax; *raises* peak memory). Would only help with a fused quantized-KV SDPA kernel (absent in mainline MLX) and a decode-dominated regime.
- **`prefill_step_size` tuning:** no-op (default 2048 already optimal).
- **Forced wired memory:** hurts stability on a swap-saturated box.
- **CPU/E-core draft** for speculation: 11× slower than GPU — loses on the critical path.
- **Kernel frontier** (custom Metal qmv): the apparent small-M qmv cliff was a *measurement artifact*; MLX's qmv is already dequant-optimal. Tapped out for decode speed.
- Catalog items `e03` (kill per-layer sync) and `e14` (resident weights) are **already done by mlx-lm**.

</details>

<details>
<summary>📁 <b>Repository layout</b></summary>

- `CLAUDE.md` — the autonomous agent's operating manual (prime directives).
- `docs/` — mission, hardware ground-truth, microarchitecture, optimization catalog, methodology, keep/revert protocol, guardrails.
- `state/` — living state the agent rewrites each session: `RESUME_STATE.md`, `NEXT_ACTIONS.md`, `DECISIONS_LOG.md`, `HYPOTHESES_LOG.md`, and **`SHAREABLE_FINDINGS.md`** (the project's actual deliverable).
- `harness/` — the benchmark + quality (KL) + composition tools. *The measurement is the product.* Key: `reuse_pld_bench.py`, `compose_bench.py`, `cache_reuse_bench.py`, `pld_bench.py`, `sd_bench.py`, `ab_bench.py`.
- `runner/` — the ledger ("optimization genome" SQLite DB) + experiment catalog/templates.
- `graphify-out/` — a knowledge-graph view of the codebase (331 nodes / 31 communities): open `graph.html`.
- `autoresume/` — wrapper loop that keeps the agent running across 5-hour usage windows.

</details>

---

## 📜 License

MIT — see [`LICENSE`](LICENSE). Built to be **shared and adopted à la carte** across the M1–M4 installed base.

<p align="center"><sub>Autonomous performance-engineering run on a base M4 Mac mini · measured, kept, reverted, and reported with receipts.</sub></p>
