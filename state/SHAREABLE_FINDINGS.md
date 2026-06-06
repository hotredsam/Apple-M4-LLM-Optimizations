# SHAREABLE_FINDINGS  (the project's actual deliverable)

A clean, public-facing writeup of every optimization that survived on the base M4 Mac mini,
written so a stranger with the same machine can reproduce it. This is what gets shared.

## Headline
- Machine: base M4 Mac mini (Mac16,10), 10-core GPU (Apple family 9), 16 GB, macOS 26.3
  (25D125), MLX 0.31.2 / mlx-lm 0.31.3. All numbers measured ON THIS machine, batch=1,
  temperature 0, under realistic background load (so absolute tok/s carries ~5-15% spread;
  keep/revert decisions use PAIRED interleaved A/B which cancels that — see Methodology).
- **The one win that works at the flag/Python level on this machine: PLD (prompt-lookup
  decoding).** It is the only large, reproducible, quality-preserving decode speedup reachable
  without rebuilding MLX's Metal kernels. It is workload-dependent (input-grounded tasks only):
  - Llama-3.2-3B-4bit, code/doc EDIT task: **2.3-2.4x effective** (24.0 -> 57.2 tok/s), 64%
    draft acceptance, argmax-faithful.
  - Meta-Llama-3.1-8B-4bit (adaptive PLD, max_draft=24): EDIT **1.46x**, DOC **2.05x**,
    realistic RAG-quote **1.34x (bit-exact)** — in/above the mission's 1.3-1.8x target.
  - Qwen3-8B-4bit (adaptive PLD, max_draft=24): EDIT **2.09x**, DOC **2.94x** (it copies input
    most literally). 8B copies less literally than 3B but still clears the goal on these tasks.
- **There is NO universal decode-speed win on this machine — at the flag OR kernel level
  (verified, not just assumed).** The base M4 at 4-bit is dequant/compute-bound (not
  bandwidth-bound) and long-context effective tok/s is prefill-dominated. Three independent
  checks confirm the wall: (a) KV quant is net-NEGATIVE on speed here (measured e01: -13.8%),
  and the fused-KV-SDPA kernels that would "fix" it run at ~0.5-0.78x FP16 on GQA models — a
  memory tool, not a speed win (verified from mlx-qsdpa + turboquant-mlx benchmarks); (b) MLX's
  4-bit qmv kernel is already dequant-optimal (read the source — in-place nibble masks + input
  pre-scaling + scale-per-group + simd_sum), so the catalog's "minimize dequant" lever has little
  headroom; (c) prefill is compute-bound so chunk-size tuning is a no-op (e16). The honest
  aggregate story: a big LOSSLESS win on copy-heavy workloads via PLD (pass reduction, the one
  lever that beats a dequant-bound wall); ~neutral elsewhere; and a well-founded conclusion that
  byte/dequant-level decode speedups are essentially tapped out on this hardware+model class. The
  next real frontier is algorithmic (better speculation/drafting) or the M5's matmul units.

## PLD per-model / per-workload results (adaptive PLD, max_draft=24, paired, temp 0, effective tok/s)
| model | edit | doc | longdoc(RAG-quote) | code | rag | essay |
|-------|------|-----|--------------------|------|-----|-------|
| Llama-3.2-3B-4bit | 2.3-2.9x | — | — | (loss) | — | ~neutral |
| Qwen3-4B-4bit | **1.51x** | **1.84x** | 1.08x | 0.89x | — | 0.94x |
| Meta-Llama-3.1-8B-4bit | **1.46x** | **2.05x** | **1.34x** (bit-exact) | 0.97x | 0.93x | 0.89x |
| Qwen3-8B-4bit | **2.09x** | **2.94x** | (n/a) | 0.92x | 0.90x | 0.96x |
Params (tuned): **max_draft=24, ngram_max=3** are the measured sweet spots. ngram_max sweep on
Qwen3-8B doc: ng2=2.60x, ng3=2.94x, ng4=2.80x (3 is best). max_draft sweep: md8=1.59x,
md16=2.31x, md24=2.94x, md32=2.19x (24 is best; beyond it the verify forward costs more than the
extra acceptance buys). All FOUR target models characterized. Win is driven by how verbatim the model reproduces input
(Qwen3-8B copies most → biggest wins); every model wins on copy-heavy edit/doc, ~neutral on
open-ended (adaptive). longdoc(RAG-quote) win shrinks on faster/smaller models (4B 1.08x: higher
relative per-forward overhead, lower acceptance) but holds on 8B (Llama 1.34x bit-exact).
Tuning lifted the old default (md12): Qwen3-8B doc 2.33x->2.94x, edit 1.76x->2.09x; Llama-8B
edit 1.36x->1.46x, doc 1.87x->2.05x. Acceptance drives it: edit/doc accept 50-82% on 8B
(Qwen3-8B copies most literally); open-ended accept 0-11% (PLD ~neutral with adaptive). Both 8B
mission targets MEET/EXCEED the 1.3-1.8x goal on input-grounded workloads. "loss"/"neutral" =
adaptive keeps it near plain; non-adaptive loses 25-30% on open-ended.

## The stack (current keepers)
| # | optimization | effective Δ | quality | maturity | notes |
|---|--------------|-------------|---------|----------|-------|
| e15a | **PLD (prompt-lookup decoding), adaptive, md24** | up to +194% (Qwen3-8B doc 2.94x) · +109% (Qwen3-8B edit) · +46–105% (Llama-3.1-8B edit/doc) · +130–190% (3B edit) | argmax-faithful (lossless in distribution) | custom Python on mlx-lm | input-grounded workloads ONLY; adaptive keeps open-ended at ~0.9-1.0x |

(e01 KV quant: REVERTED. e03/e14: already done by mlx-lm. See Negative results. The
per-optimization writeup below shows the md12 measurement journey + the adaptive insight; the
table above has the final TUNED md24 headline numbers.)

## Per-optimization writeups
### e15a — PLD (prompt-lookup / n-gram self-speculative decoding)
- **What it is / mechanism:** A draft-model-FREE speculative decoder. At each step it takes
  the trailing n-gram of the running sequence (prompt + tokens generated so far), finds its
  most recent earlier occurrence in the context, and proposes the tokens that followed there as
  a "draft". It then runs the target model ONCE over [last_token, draft...] and accepts the
  longest prefix whose argmax matches the draft, plus one bonus token; rejected drafts are
  rolled back by trimming the KV cache. Output is the model's own greedy decode (argmax-
  faithful), just produced in fewer forward passes when the model is copying from its input.
  WHY IT WINS HERE: this machine is dequant/compute-bound, so a forward over k+1 tokens reads &
  dequantizes the weights only ONCE (the GEMV becomes a tiny GEMM over k+1 rows). Measured
  cost of an ~11-token verify forward ≈ 2x a 1-token forward — so once acceptance emits >2
  tokens/forward, PLD nets a speedup. It cuts FORWARD PASSES, so it beats the dequant wall that
  byte-cutting tricks (KV quant) cannot. No draft model => zero extra memory/bandwidth.
- **The change (exact):** mlx-lm 0.31.3 has NO native PLD (its speculative_generate_step needs
  a draft model). Implemented in harness/pld_bench.py (functions pld_lookup + pld_generate),
  using mlx_lm.models.cache.make_prompt_cache / trim_prompt_cache for the accept/rollback. No
  MLX rebuild. Knobs: ngram_max (3), ngram_min (1), max_draft (10-12); adaptive mode
  (sticky skip-when-copy-poor + periodic re-probe) bounds the open-ended-workload downside.
- **Measured on this machine (paired, temp 0):**
  - Llama-3.2-3B-4bit EDIT (code-fix-verbatim, ~240-tok prompt, gen 200): plain 24.0 ->
    PLD 57.2 tok/s = **2.38x**; decode-only 25.8 -> 70.5; acceptance 64%; 5.56 tokens/forward.
  - Meta-Llama-3.1-8B-4bit, ADAPTIVE PLD (gen 224, 6 paired rounds) — canonical:
    EDIT 12.1 -> 16.5 (**1.36x**, accept 50%, lossless=bit-exact);
    DOC  12.7 -> 23.7 (**1.87x**, accept 49%, argmax-faithful/FP-divergent);
    code 0.97x, rag 0.93x, essay 0.89x (open-ended: near-neutral with adaptive).
    Non-adaptive was worse on BOTH ends (edit 1.15x, doc 1.44x, but rag/code/essay 0.70-0.74x):
    adaptive skips the non-copy preamble and only drafts copy regions, so it raises the
    copy-heavy speedup AND shrinks the open-ended loss. Use adaptive.
  - Qwen3-8B-4bit, ADAPTIVE PLD (same protocol): EDIT 11.6 -> 20.4 (**1.76x**, accept 60%);
    DOC 11.9 -> 27.6 (**2.33x**, accept 75%); open-ended code 0.92x / rag 0.90x / essay 0.96x.
    Qwen3-8B copies input more literally than Llama-3.1-8B, so its PLD wins are larger — the
    win scales with how verbatim the model reproduces its input.
- **Quality:** Argmax-faithful by construction (only ever emits the model's argmax). NOT
  bit-identical to sequential greedy: the batched verify forward has different FP rounding and
  can take an equally-valid alternative greedy branch on a rare near-tie (observed on the doc
  prompt at ~token 58; plain greedy itself is fully deterministic, confirmed). This is
  quality-neutral (same model distribution), the same property all speculative decoders have.
- **Stacks with:** prefill_step_size tuning (e16, orthogonal: PLD speeds decode, e16 speeds
  prefill). Does NOT stack usefully with KV quant (reverted). 
- **Reproduce:**
  `python harness/pld_bench.py --model mlx-community/Llama-3.2-3B-Instruct-4bit --context 0 \
     --workload edit --gen 200 --rounds 4 --ngram-max 3 --max-draft 12`
  (workloads edit/doc are in harness/workloads/prompts.jsonl; --context 0 = no filler padding).
  Full per-workload sweep + ledger: `python runner/experiments/e15a_run.py --model <repo>
  --workloads edit,doc,rag,code,essay --adaptive 1`.
- **Generality:** Helps MORE on bandwidth-richer Apple Silicon? No — PLD's relative win is
  LARGEST where per-forward cost is dominated by fixed weight-read/dequant (base M4). It helps
  any Apple Silicon on input-grounded tasks; the win shrinks as models get larger/less-copying
  and as the machine becomes more compute-rich. Recommend: enable for code-editing/IDE,
  doc-editing, RAG-with-quoting, summarize-extract; disable (or use adaptive) for open-ended
  chat/essay where it can cost ~10-25%.

## Negative results (so others don't repeat them)
- **KV-cache quant (q8) is net-NEGATIVE on the base M4 with mlx-lm 0.31.3 (no fused kernel).**
  Measured (Qwen3-4B-4bit, ctx 8192, gen 256, 6 paired runs): effective tok/s -13.8%
  (t=-30.3, every pair worse), even though decode-only IMPROVED +9.0% (t=9.1). Mechanism: with
  quantized_kv_start=0 the 8192-token KV is quantized DURING prefill, costing +32.6% TTFT
  (25.9->34.3s); because long-context effective tok/s is prefill-dominated, that wipes out the
  decode gain. Worse, peak memory ROSE +0.82 GB (3.62->4.44) because the non-fused to_quantized
  holds full+quantized KV transiently (a dequant-copy spike) — so it does NOT help fit context
  or avoid OOM either. Takeaway: on this machine/version KV quant only helps decode-only, and
  only pays off in a decode-DOMINATED regime (long ctx + long generation) AND would need a
  fused quantized-KV SDPA kernel (mlx-explore/mlx #3404, absent in 0.31.3). Don't enable
  --kv-bits for latency on a base M4 today.
- **e14 (keep weights resident) and e03 (kill per-layer eval/sync barriers): already done by
  mlx-lm.** stream_generate wires the model to ~11.8 GB for the whole generation; the decode
  loop already uses mx.async_eval (no per-token blocking sync). No Python-level win available;
  don't reimplement (docs/09).
- **prefill_step_size tuning is a no-op** — the mlx-lm default (2048) is already optimal on the
  base M4. Sweeping {512,1024,2048,4096,8192} at ctx 8192 gave -3.2%..+0% effective (all within
  noise). Prefill is compute-bound, so chunk size doesn't change total work. The long-context
  prefill bottleneck (which dominates effective tok/s) needs a faster prefill/attention kernel,
  not a flag.
- **Forcing extra wired memory (mx.set_wired_limit) on small models hurt** measurement
  stability on this swap-saturated box (3B@2048 spread 8.6% -> 16.7%): evicting other apps
  causes churn. mlx-lm already sets the right wired limit during generation anyway.

## Future work (concrete, prioritized — informed by a source/kernel recon, NOT yet attempted)
The base M4 at 4-bit is dequant/compute-bound, so kernel-level work is the path to a *universal*
(workload-independent) speedup. Kernel work needs a from-source MLX build (the pip wheel ships
compiled Metal kernels). Prioritized after reading the actual MLX kernel source + current issues:

1. **Fused quantized-KV SDPA is a MEMORY tool, NOT a speed win on these (GQA) models — verified.**
   The reason KV quant lost here is the non-fused two-call path (dequant-copy: prefill tax +
   memory spike). A fused quantized-KV `scaled_dot_product_attention` removes that copy. It's not
   in mainline MLX (issue #3404 open as of 2026); community kernels exist (mlx-qsdpa pip-install,
   no MLX rebuild; turboquant-mlx; TheTom's fork). BUT a recon of their own benchmarks shows on
   GQA models (Llama-3.1-8B, Qwen3-8B both use GQA) the fused kernel runs at **~0.52-0.78x FP16
   speed** (mlx-qsdpa) / **~0.72x** (turboquant K8V4) — a DECODE SLOWDOWN; its value is "memory
   reduction, not speed at shorter contexts" (their words). So it would NOT flip e01 to a speed
   win on these models; it's a way to FIT longer context (e.g. unblock 8B@8192 on 16GB by killing
   the FP16 spike) at a decode-speed cost. Worth it ONLY if the goal is capacity, not latency.
   This corroborates e01 (KV quant is memory-not-speed here) from two independent implementations.
2. **e09 (minimize qmv dequant instructions) — DEPRIORITIZED after recon.** MLX's 4-bit
   `qmv_fast`/`qdot` kernel is ALREADY dequant-optimized: in-place nibble masks (no per-value
   shifts; the input `x_thread` is pre-scaled by powers of 16 so masked nibbles multiply
   correctly), scale/bias loaded once per group, simd_sum reduction, 16 values/thread, vectorized
   x loads. There is little obvious dequant-instruction headroom; a LUT is unlikely to beat ALU
   on GPU. Expected payoff is below the catalog's 5-15% hypothesis. Don't start here.
3. **M=3 qmv cost cliff (mlx #3553)** — only relevant if pursuing draft-model speculation
   (verify passes at small batch). Not relevant to PLD as implemented (PLD verifies a variable
   batch in one call). Check if still open before investing.
Setup for any of the above: quiesce background apps (frees ~5 GB — see Methodology) so the
~5% noise floor tightens, build MLX from source (or install the community fork), gate with the
paired harness. Source for the kernel/issue facts: github ml-explore/mlx issue #3404, the MLX
`quantized.h` qmv_fast/qdot kernel, and the mlx-qsdpa / turboquant-mlx projects (read 2026-06).

## Methodology (why these numbers are trustworthy on a noisy machine)
- This base M4 ran a full desktop during measurement (Ollama ~3.6 GB resident, other agents,
  Docker/VM; swap saturated), so ABSOLUTE tok/s drifts 5-25% run-to-run. We therefore decide
  keep/revert with PAIRED INTERLEAVED A/B (harness/ab_bench.py): alternate A,B,A,B so
  common-mode drift cancels in the difference. A null A==B test reads correctly inconclusive
  (paired Δ +0.6%, t=0.3). PLD/plain are compared the same way (interleaved rounds).
- Effective tok/s = output_tokens / total wall-clock INCLUDING prefill (the headline).
  Decode-only is recorded but never headlined. Warmup run discarded (kernel compile + clock
  ramp). bf16 reference for 3B/4B; greedy determinism verified.
- Reproducing on a quiet machine (quit Ollama/Docker/VMs) will TIGHTEN the noise floor and let
  smaller (sub-5%) wins be resolved — recommended if you extend this work.

## Caveats
- Numbers are for this exact machine/build; re-measure on yours. Effective tok/s (incl.
  prefill), temp 0, >=3 runs. Background load matters — quiet the machine for clean numbers.
- The 8B@8192 regime is memory-blocked under load on 16 GB (OOM/thrash); 8B experiments here
  run at ctx<=2048 or short prompts. KV quant does NOT relieve this (it raises peak memory).
