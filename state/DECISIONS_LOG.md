# DECISIONS_LOG  (append-only; one entry per experiment, kept or reverted)

> Mirrors the ledger but in prose, for fast human/agent skim. Newest at top.
> Format:
> ## [YYYY-MM-DD HH:MM] eNN <title> — KEPT|REVERTED (+X.X% effective, KL=…)
> Hypothesis: …
> What changed: …
> Result: effective tok/s baseline→new (median of R runs, spread …); decode-only …; peak mem …
> Limiter before→after: …
> Decision & why: …
> Repro: <commands / patch ref>

## [2026-06-07 ~23:30] e26 KERNEL FRONTIER (custom Metal qmv) — TAPPED OUT (Phase 5, Sam-authorized)
Sam authorized the kernel frontier + clearing DONE. Scoped via workflow wggjh1frj (4 agents): key
enabler mx.fast.metal_kernel = JIT custom Metal kernels, NO from-source rebuild (proven it can do a
4-bit qmv: quantized weights are 3 ordinary arrays). Plan: a custom "qmv_smallM" kernel to fix the
#3553 small-M cliff (the agents + my first check measured M=3 ~1.6-3.4x of M1 = the speculative-verify
shape). BUT skeptic discipline killed the premise: RIGOROUS re-measure (best-of-5, 200 iters, 20
warmup, paired) shows the M=3 "cliff" is a MEASUREMENT ARTIFACT — M=1..4 are FLAT (1.0-1.27x M1) on
both 5120x13824 and 4096x4096, and per-row cost DROPS with M (M8 1.09us/row vs M1 4.56) => MLX's
small-M qmv ALREADY amortizes the dequant; there is NO 're-dequant M times' waste to recover. (My
first single-shot M3=21.8us/3.4x was noise; the scoping agents under-measured too.) Only an off-path
M=5 spike remains (pad-to-6 avoids it; marginal, not on the draft-SD M=2-3 default path).
Combined with the established facts (M=1 qmv is dequant-optimal per source; a from-scratch JIT qmv is
1.56x SLOWER and only ties native by pasting MLX's qmv_fast verbatim; MLX already fuses qmv/norm/rope
+ async_eval so the fusion angle is low-payoff; from-source build NO-GO on a 16GB swap-saturated box):
DECISION: the KERNEL FRONTIER IS TAPPED OUT. Did NOT build the custom kernel — it would "fix" a cliff
that rigorous measurement shows doesn't exist, and "can't beat native qmv" is already established.
This is the skeptic discipline paying off: the experiment's entire premise was an artifact; verifying
it cost ~10 min and saved ~1 day of building a kernel for a non-problem. The proven frontier on this
machine remains PASS-REDUCTION (PLD/draft-SD/prompt-cache-reuse), not kernels.
Repro: rigorous mx.quantized_matmul M=1..8 microbench (best-of-5/200it); mx.fast.metal_kernel POC in /tmp.

## [2026-06-07 ~01:35] e24 batched multi-candidate speculation — ASSESSED, NOT pursued (Phase 4b cross-product)
Premise: e21's batched forward is "~free", so verify K draft candidates for ~the cost of 1, accept
best → higher acceptance. REASSESSED against e21's ACTUAL numbers: batch is ~half-price-per-candidate,
NOT free (B=4→1.9x total = ~0.47x/candidate; B=2→1.43x). So K candidates cost ~K×0.5 verifies. For
multi-candidate to win, best-of-K acceptance must beat single-candidate by MORE than that ~K×0.5
verify penalty — a high bar, since the top-1 draft / most-recent n-gram site is usually already the
best and extra candidates rarely extend the accepted prefix. Combined with HIGH implementation risk
(batched KV-cache with per-candidate accept + collapse-to-batch-1 + continue — the same fiddly cache
surgery that produced the e23 off-by-one), expected payoff does not justify the risk for an autonomous
build ("cheap+certain before risky"). DECISION: log as assessed/deferred (future work if a cheaper
batched-cache primitive exists or if a quick best-of-K-acceptance simulation shows large headroom).
## [2026-06-07 ~01:35] e25 quant-activations / KV-offload, tree/Medusa heads — OUT OF REACHABLE SCOPE
quant-activations + tree-attention (Medusa/EAGLE) need MLX Metal-kernel work or a trained head (not
flag/Python-level); fused-KV is fenced (kernel, capacity-only). These are the remaining frontier but
are kernel/training-level, outside the cheap+certain reachable scope of this run.

## [2026-06-07 ~01:20] e23 prompt-cache REUSE (shared-prefix prefill caching) — KEPT (Phase 4b own-hyp; strongest)
Hypothesis: the common long-SYSTEM-prompt + short-turn workload re-prefills the long shared prefix
every request; cache it ONCE and reuse → eliminate per-request shared-prefix prefill → big
EFFECTIVE tok/s win. Built harness/cache_reuse_bench.py: prefill [system] once into a KV cache;
per request prefill only [user] + decode, then trim_prompt_cache back to len(system). A=full
prefill [system+user] per request; B=reuse. paired.
Result (8B, sys 1500 tok, gen 64): Llama-3.1-8B per-request effective A 3.80 -> B 9.66 = 2.54x
(t=15.7), BIT-EXACT (match 1.000). Qwen3-8B 3.97 -> 9.90 = 2.50x (t=14.1), argmax-faithful (4/6
queries bit-exact, 2/6 diverge from chunk-tiling FP near-ties — quality-neutral). One-time system
prefill ~7-8s, amortized over many requests. DECISION: KEEP — strong, lossless, on a very common
workload. Attacks PREFILL (the half of effective tok/s that PLD/draft-SD don't touch) so it STACKS
with them. CORRECTNESS: caught + fixed an off-by-one in my cache-trim (must trim len(user)+gen-1,
NOT +gen — the last generated token is never fed into the cache; over-trim corrupts the shared
prefix). Isolated tests then confirmed reuse==full-prefill bit-exact and trim restores offset
exactly. (This is the "suspect measurement artifacts / cache bugs before believing a win" discipline
paying off — the 2.5x survived the fix.) Repro: harness/cache_reuse_bench.py --sys-tokens 1500 --gen 64.

## [2026-06-07 ~00:25] e19 heterogeneous draft-on-CPU — REVERTED/CLOSED (Phase 4, dir#3)
Hypothesis: run the draft model on CPU/E-cores so it stops contending with the GPU target.
Microbench (1B single-token forward): GPU 17.06 ms/tok (58.6 tok/s) vs CPU (mx.stream(mx.cpu))
192.19 ms/tok (5.2 tok/s) = CPU is 11.3x SLOWER. In sequential SD the draft is ON THE CRITICAL
PATH, so a 192 ms CPU draft per token dwarfs the ~83 ms 8B GPU verify → naive heterogeneous-SD
loses badly. Even a pipelined version (overlap CPU draft of step k+1 with GPU verify of step k)
fails: the CPU draft (192 ms) >> GPU verify (~83 ms) so the CPU becomes the pipeline bottleneck.
The M4's CPU is simply too slow to be a useful draft source. ANE: same critical-path issue +
per-dispatch overhead (docs deprioritized it). DECISION: CLOSE dir#3. Cheap decisive negative.

## [2026-06-07 ~00:20] e22 cross-products — ASSESSED, not pursued (Phase 4, dir#6)
(b) batched speculative decoding (e21 batch × draft-SD): each stream accepts a VARIABLE number of
tokens per verify step → ragged/desynchronized batch, hard to keep in lockstep; high implementation
effort + real bug risk for an uncertain compound gain. Deferred as scoped future work. (a)
dynamic-draft (e20) × PLD n-gram = the gated hybrid + dynamic draft; but e17 showed the hybrid is
dominated by routing (Python overhead + switch churn), and dynamic draft helps only the model path,
not the copy-heavy weakness → expected to remain < routing. Not pursued. Routing (PLD copy-heavy,
dynamic-draft-SD generative) + batch capability is the recommended composition.

## [2026-06-07 ~00:10] e20 dynamic confidence-gated draft length — KEPT (Phase 4, dir#4; improves draft-SD)
Hypothesis: the fixed-num_draft optimum was LOW (1-2) because verify cost grows with proposed
length; gating draft length by the DRAFT MODEL's confidence (propose more only while top-prob is
high, stop early when uncertain) should beat fixed — more accepted tokens per verify when the
draft is sure, no wasted verify when it isn't. Implemented as conf_thresh in hybrid_bench's draft
path (stop when draft top-prob < τ, cap at max num_draft); tested draft-only (n-gram disabled) so
fixed-vs-dynamic is apples-to-apples in the SAME custom loop (isolates the policy from the loop's
Python overhead). 8B, paired vs plain.
Result: essay fixed(nd2)=1.16x → dynamic(max8,τ0.7)=1.33x (t=2.6); code fixed=1.11x → dynamic=1.19x
(t=3.5). τ0.85 too strict (essay back to 1.18x). The dynamic τ0.7 essay (1.33x) even BEATS the
NATIVE mlx-lm fixed-nd2 draft-SD (1.29x) DESPITE the custom loop's Python overhead → the policy's
gain is real and a native impl would gain more. Argmax-faithful throughout. DECISION: KEEP — a
better speculation policy than fixed num_draft; improves the draft-SD keeper (~+7-15% relative).
USE: dynamic draft length, τ≈0.7, max≈8 (needs the custom decode loop — mlx-lm's native
speculative_generate_step is fixed-nd; this is a Python-level win / feature-request candidate).
Repro: harness/hybrid_bench.py --ngram-min 99 --num-draft 8 --conf-thresh 0.7.

## [2026-06-06 ~23:50] e21 batch>1 throughput headroom — KEPT as a CAPABILITY finding (Phase 4, dir#5)
Hypothesis: decode is dequant/compute-bound, so a batched forward reads+dequantizes the shared
weights ONCE across B streams → total throughput rises far above B=1 until compute saturates
(batching "nearly free" for THROUGHPUT). Built harness/batch_bench.py (minimal batched lockstep
greedy decoder; mlx-lm's stream_generate is single-stream). Measured total tok/s vs B on both 8B.
Result (ctx256, gen128, 3 runs, TOTAL tok/s): Llama-3.1-8B B1=12.1 → B2=17.3(1.43x) → B4=23.2(1.91x)
→ B8=23.0(1.90x, saturated); Qwen3-8B 12.0 → 18.6(1.55x) → 22.1(1.85x) → 22.0(1.83x). 3B: B2 1.48x,
B4 1.67x. Peak stable ~5 GB (ctx256). Per-stream tok/s drops (12→2.9 at B8). SATURATES at B≈4 —
confirms compute-bound (at B=4 the matmuls saturate the GPU; B=8 adds only latency). 
DECISION: KEEP as a CAPABILITY finding — NOT a batch=1 latency keeper (per-stream latency only
drops). Value: (1) multi-stream serving ~1.9x throughput within ~5 GB; (2) BEST-OF-N sampling —
best-of-4 costs ~2x a single stream, not 4x → a QUALITY lever within 16 GB (ties the mission's
"better within 16 GB" goal). Mechanism is the dequant/compute-bound nature itself. Orthogonal to
PLD/draft-SD (could combine: batched speculative). Repro: harness/batch_bench.py --batches 1,2,4,8.

## [2026-06-06 ~23:30] e18 quant-FORMAT sweep (mxfp4/nvfp4 vs affine int4) — REVERTED (Phase 4, dir#2)
Hypothesis: a float-block 4-bit format (MXFP4/NVFP4) dequantizes cheaper than affine int4
(scale·q+bias) → higher effective tok/s on the compute/dequant-bound M4. Converted Llama-3.2-3B
from the SAME bf16 source to affine(g64), mxfp4(g32), nvfp4(g16) via mlx_lm.convert --q-mode;
benchmarked decode (ctx256/gen256, warmup2, 6 runs) + quality vs bf16 (quality.py).
Result: affine int4 is FASTEST (decode-only affine 29.1 > nvfp4 27.2 > mxfp4 26.6 tok/s; effective
27.2/25.1/24.9) AND best/tied quality (KL vs bf16: affine 7.9%, nvfp4 8.1%, mxfp4 13.8% worst;
top-1 agreement ~86/86/82%). Float formats are SLOWER to dequant here and mxfp4 is also worse
quality. (mxfp4/nvfp4 effective spreads were high from separate loads, but decode-only — cleaner —
consistently favors affine, whose own spread was 6.5%.) DECISION: REVERT — no format beats affine.
Mechanism: MLX's affine int4 is the most-optimized path (tuned quad_sum qmv); mxfp4/nvfp4 are newer
and less optimized, so "fewer bits" (mxfp4 4.25bpw) does NOT mean cheaper dequant in practice. This
+ the earlier "qmv already dequant-optimal" finding CLOSES the dequant-format/kernel lever on this
stack. Converted models deleted (disk). NOTE: absolute KL ~8-14% is high for 4-bit — my from-scratch
converts may be more lossy than mlx-community's (possible mixed-precision) builds; not central to the
format question (apples-to-apples). 8B not convertible in 16GB (loading bf16 OOMs).
Repro: mlx_lm.convert --hf-path <3B-bf16> --q-bits 4 --q-mode {affine,mxfp4,nvfp4}; results/tmp/e18.log.

## [2026-06-06 ~23:00] e17 confidence-gated single-pass HYBRID speculator — REVERTED (Phase 4, dir#1)
Hypothesis: a single decode that uses n-gram drafts (PLD) when a CONFIDENT/long match exists else
a draft-model proposal would beat per-request routing on BOTH regimes. Built harness/hybrid_bench.py
(dual-KV-cache, lazy draft-cache catch-up; ARGMAX-FAITHFUL — losslessness check passes). Gate =
require n-gram match length >= G (raise ngram_min); higher G drops spurious short matches on
generative text (→ fewer n-gram/model switches → less catch-up churn).
3B sweep confirmed the GATE WORKS: essay 0.73→0.90→0.96x as G=1→2→3 (all lossless); edit ~4.5-4.9x
(n-gram dominates). But 3B is a bad draft-SD target (small fast target) so generative can't beat
draft-SD there. 8B sweep (the decision case): essay g3 1.31x (t=6.5 — only TIES draft-SD 1.29x);
edit g2 median 1.25x BUT paired t=-0.1 (WORSE than routing-to-PLD 1.45x — the Python per-step
overhead + draft-cache catch-up on n-gram misses eats PLD's edge); code noisy (g2 1.13x t=1.6,
g3 contradictory). High run-to-run variance (median vs paired-delta disagree) from variable
n-gram/model switching. DECISION: REVERT — dominated by per-request routing (worse on copy-heavy,
only ties on essay, noisy on code). Keep-rule (≥1.05 & t>2.5 on BOTH regimes) not met. Mechanism:
unifying in one Python pass costs more (overhead + switching) than the routing decision saves; a
native C++ hybrid might differ but that's a kernel/library effort. Routing (copy-heavy→PLD,
generative→draft-SD) remains the recommendation. Lossless construction validated; not a keeper.
Repro: harness/hybrid_bench.py --ngram-min G ... (results/tmp/e17_8b_*.json).

## [2026-06-06 ~12:30] e15-draft draft-model speculative decoding — KEPT (open-ended complement to PLD)
Hypothesis: a small draft model could speed up OPEN-ENDED generation (chat/essay) where PLD is
neutral (nothing to copy). Catalog predicted ~1.0x (bandwidth-bound assumption). Tested on this
(dequant-bound) machine with mlx-lm native speculative decoding: Llama-3.2-1B-4bit (0.66GB)
drafting Meta-Llama-3.1-8B-4bit (shared tokenizer), paired vs plain, harness/sd_bench.py.
Result (effective tok/s): ESSAY 1.29x (nd=2, +30.5%, t=22, accept_frac 60%); CHAT 1.19x (nd=1,
+14.9%, t=3.7). num_draft sweep showed the optimum is LOW: essay nd1/2/4/6/8 =
1.16/1.29/1.10/0.95/0.81x; chat nd1/2/4 = 1.19/1.05/0.78x — higher nd raises accept FRACTION but
costs more (draft forwards + larger verify) than it buys on a dequant-bound GPU. Lossless
(argmax-faithful, same accept rule as PLD). Peak 5.0GB (8B+1B fits at short/med ctx; +0.66GB
worsens the long-ctx ceiling). DECISION: KEEP as the open-ended complement to PLD. This
FALSIFIES the catalog's ~1.0x draft-SD prediction for THIS machine (it assumed bandwidth-bound;
dequant-bound flips it — amortizing the expensive 8B verify over a cheap 1B draft's accepts pays).
=> PLD (copy-heavy 1.45-2.94x) + draft-SD (open-ended 1.05-1.29x) cover BOTH regimes losslessly.
Limits: modest + workload-sensitive (tracks draft<->target agreement). Repro:
sd_bench.py --target <8B> --draft mlx-community/Llama-3.2-1B-Instruct-4bit --workload essay --num-draft 2.

## [2026-06-06 ~10:00] AUDIT + CANONICAL RECONCILIATION — METHODOLOGY (deliverable cleanup)
A multi-agent adversarial audit of the deliverable (consistency / PLD-claim verify / missed-
opportunity / code-review) found the PLD CORE correct and the conclusion sound, but flagged real
issues: (1) statistics bug — pstdev (population) used for SEM, inflating paired t-stats ~5-10%
=> FIXED to statistics.stdev (sample) in ab_bench/pld_bench/e15a_run; (2) a consistency defect —
the "tuned max_draft=24" headline numbers came from pld_bench (whose --adaptive defaults to 0),
so they were NON-adaptive yet labeled "adaptive PLD", while the ledger/best_stack/writeup still
held the older adaptive-md12 numbers (two mismatched sets); (3) overclaim — README said flatly
"lossless" (only argmax-faithful holds); (4) kv_quality could silently fall back to non-greedy
sampling => FIXED fail-loud; (5) self-contradictory ledger note "bit-exact match_prefix 0.07" =>
reworded. The opportunity-hunter confirmed the reachable surface is genuinely ~exhausted (its
"worth-trying" items — async-verify/incremental-ngram, M=3 draft-width snap — are marginal: the
verify sync is inherent to the accept step; the n-gram scan is cheap vs the forward).
RESOLUTION: re-ran ONE canonical config (adaptive=1, max_draft=24, ngram_max=3 — the tool
defaults) across Qwen3-4B / Llama-3.1-8B / Qwen3-8B, 6 paired rounds, cleared+relogged the ledger,
and reconciled SHAREABLE_FINDINGS + README + best_stack.json + RESUME_STATE to that single source
of truth. Canonical results: Llama-3.1-8B edit 1.45x/doc 2.02x/longdoc 1.27x; Qwen3-8B edit
1.90x/doc 2.94x/longdoc 1.09x; Qwen3-4B edit 1.38x/doc 1.94x/longdoc 1.12x; open-ended 0.84-0.99x.
Conclusion unchanged (PLD is the one real win; both 8B meet 1.3-1.8x on copy-heavy) but now
internally consistent and correctly labeled. Also verified (zero-risk recon) the kernel frontier:
fused-KV-SDPA community kernels (mlx-qsdpa/turboquant) are MEMORY tools, ~0.5-0.78x FP16 on GQA =>
no universal speed win there either; MLX qmv is already dequant-optimal. Net: no universal decode
speed win at flag OR kernel level — triply confirmed.

## [2026-06-06 ~03:50] e15a PLD on Qwen3-8B-4bit (adaptive) — KEPT (confirms 2nd 8B target)
Adaptive PLD, 6 paired rounds, gen 224. Results: edit 1.76x (accept 60%), doc 2.33x (accept
75%) — both EXCEED the mission target; rag 0.90x, code 0.92x, essay 0.96x (open-ended,
near-neutral). Qwen3-8B copies input MORE literally than Llama-3.1-8B (doc accept 75% vs 49%),
so PLD wins are larger. Confirms PLD generalizes across both mission 8B targets. lossless flag
varies by input (FP batched-verify path divergence) but all argmax-faithful (quality-neutral).
KEEP for input-grounded workloads. Repro: e15a_run.py --model mlx-community/Qwen3-8B-4bit
  --workloads edit,doc,rag,code,essay --adaptive 1.

## [2026-06-06 ~03:50] e15a PLD on Llama-3.1-8B-4bit (adaptive) — KEPT
edit 1.36x (bit-exact lossless), doc 1.87x (argmax-faithful); open-ended 0.89-0.97x. See
SHAREABLE_FINDINGS for the full mechanism + per-model table.

## [2026-06-06 ~03:30] e16 prefill_step_size sweep (Qwen3-4B ctx8192) — REVERTED (no win)
Hypothesis: prefill dominates long-ctx effective (Finding 2); tuning the prompt chunk size
might speed prefill. Predicted +5%.
What changed: swept prefill_step_size {512,1024,2048,4096,8192} (interleaved 4 rounds, lossless
by construction). Result: default 2048 is already optimal — 512=-3.2%, 1024=-1.6%, 4096=-0.2%,
8192=-2.0% effective (all within the ~3% noise). TTFT essentially flat (25.6-27.5s).
Decision: REVERT. Prefill is compute-bound (large matmuls); chunk size changes neither the
total FLOPs nor (much) the dispatch/memory profile here, so there's no lever. The long-ctx
prefill bottleneck needs a faster attention/prefill KERNEL (from-source MLX), not a flag.
Repro: python runner/experiments/e16_prefill_sweep.py --model mlx-community/Qwen3-4B-4bit
  --context 8192. Output results/e16_*.json.

## [2026-06-06 ~02:00] e01 Symmetric KV quant (q8) @ Qwen3-4B ctx8192 — REVERTED (effective -13.8%)
Hypothesis: q8 KV cuts KV bytes/token => +5-15% at long ctx (catalog). Predicted +10%.
What changed: stream_generate kv_bits=8, kv_group_size=64, quantized_kv_start=0 (paired vs
full-precision KV). 6 interleaved pairs, ctx 8192, rag, gen 256. (8B@8192 intended but it
THRASHED/OOM'd under load — ran on the memory-safe 4B instead.)
Result (paired, t-stats are decisive on this loaded machine):
  - EFFECTIVE: 5.86 -> 5.05 tok/s = -13.8% (t=-30.3, win 0/6) — rock-solid NEGATIVE.
  - DECODE-only: 14.59 -> 15.79 = +9.0% (t=9.1) — the genuine KV-bandwidth benefit IS there.
  - TTFT/prefill: 25.87 -> 34.31s = +32.6% — quantizing the 8192-tok KV during prefill is the
    penalty; since effective@long-ctx/short-gen is prefill-dominated (Finding 2), it wins.
  - PEAK MEM: 3.62 -> 4.44 GB = +0.82 GB HIGHER (not lower!). The non-fused to_quantized holds
    full + quantized KV transiently — the docs/04 "dequant-copy memory spike" pitfall. So q8 KV
    does NOT help fit context / avoid OOM here; it makes the peak WORSE.
  - Quality gate (kv_quality greedy) "failed" (match_prefix 0.66) but that's greedy-divergence
    amplification, not proven quality loss; moot — decision reverts on effective regardless.
Limiter before->after: dequant-bound (unchanged); KV quant is a bandwidth lever on a
non-bandwidth-bound machine => low ceiling, and the non-fused conversion tax makes it net-neg.
Decision & why: REVERT. Net effective-negative AND memory-negative on mlx-lm 0.31.3. KV quant
would only be a win with a FUSED quantized-KV SDPA kernel (mlx #3404, absent) AND in a
decode-dominated regime (long ctx + LONG generation). Recorded as a shareable negative.
Repro: python runner/experiments/e01_run.py --model mlx-community/Qwen3-4B-4bit --context 8192
  --workload rag --pairs 6 --warmup 1 --bits 8
Next: this makes PREFILL the priority for long-ctx effective (e16 prefill_step_size) and
decode-pass-reduction (PLD e15a) the priority for decode — both bound-agnostic.

## [2026-06-06 ~01:00] M00 Harness hardening + noise calibration — METHODOLOGY (not an optimization)
Hypothesis: the stock bench.py would give >2% spread on this loaded shared machine, defeating
small-win detection; paired interleaved A/B can cancel common-mode drift.
What changed: (a) added `--warmup` (discard cold run: Metal kernel compile + GPU clock ramp)
and `--wired-limit-gb` to harness/bench.py; (b) built harness/ab_bench.py — paired interleaved
A,B,A,B measurement reporting median A/B, paired Δ%, win-rate, and a t-like stat; (c) built
harness/kv_quality.py — end-to-end greedy-agreement gate for KV-quant (the stock quality.py
only compares WEIGHTS via one forward pass and never exercises the KV path).
Result (3B@2048, essay): stock bench 5-run spread 34% (cold run 1) → 10% with warmup.
Wiring 5GB on the 3B made spread WORSE (16.7%) — forcing wired memory on a swap-saturated
machine evicts other apps and adds churn; do NOT wire small models. NULL A==B paired test
(8 pairs): median A=17.52 vs B=17.48 tok/s, mean paired Δ +0.65%, t=0.3, win-rate 50% →
correctly INCONCLUSIVE (harness is unbiased). Paired-delta sd ≈ 6% (sem 2.15% over 8 pairs).
Limiter before→after: n/a (measurement infra).
Decision & why: KEEP the harness changes. Operational consequence: noise floor ≈ 5% with 8
pairs; effective-tok/s noise is dominated by prefill/TTFT variance + fast (~10s) contention
transients (Ollama 3.6GB resident, Hermes pythons, Docker/VM, swap maxed at 17.4/18.4GB).
Decode-only pairs are much tighter than effective. => To bank sub-5% wins, use more pairs
(sem ∝ 1/√n) and/or the user quiets background apps; otherwise focus on big levers (KV quant
at long ctx, speculative decoding) that clear the floor. We will NOT kill Ollama (hosts the
user's Honcho memory layer) — documented as a recommended manual step instead.
Repro: `python harness/ab_bench.py --model <3B path> --context 2048 --gen 256 --pairs 8 --warmup 2`
with A==B (all kv flags None). Output: results/tmp/null_3b.json.

## [2026-06-08] e27 — MEASURE the composition (cache-reuse × speculation), end-to-end
Hypothesis: Phase 4 asserted the keepers "STACK" but never measured it; e23 (prefill) and
draft-SD+e20 (decode) attack orthogonal phases, so on a long-system + generative-answer agent
workload they should compound (~2.5× × ~1.3× ≈ 3×).
What changed: built harness/compose_bench.py — 3 PAIRED conditions per request (A=full-prefill+plain,
B=reuse+plain=e23, C=reuse+dynamic-draft-spec=e23×e20), 16-20 DIVERSE prompts across registers, t
over PROMPT-MEANS (anti-pseudo-replication), A/B/C order permuted per request. Adversarially reviewed
by a 4-lens workflow BEFORE any GPU time — caught a BLOCKER: the draft cache was advanced by the
PRE-cap proposal length but reconciled with the POST-cap len(dtoks) (the e23-class off-by-N, on the
draft cache); fixed by capping draft length BEFORE feeding (cap-before-feed) + trim-by-actual-offset
guard. Empirically validated (offset asserts pass every request; B bit-exact, C argmax-faithful).
Result (Qwen3-4B + 0.6B, sys=1500, CLEAN run): B/A=1.50× @gen160, 1.26× @gen320 (prefill win, t>15);
C/B≈0.91–1.00 (speculation NEUTRAL — the 0.6B draft isn't repaid on a fast 4B target, accept ~60%).
Llama-3.1-8B + 1B (draft-SD is a 1.29× STANDALONE keeper here): B/A=1.50× and match_prefix worst=1.000
(BIT-EXACT), but C/B=**0.82×** — speculation LOSES on top of reuse even though the algorithm works
(accept 67%, tok/fwd 2.34, i.e. it IS cutting forwards). Cause: condition C holds 8B+1B draft+TWO
system caches (peak 5.67 GB) on a 16 GB box near-full → compressor/swap thrash eats the decode win.
Limiter: cache-reuse (prefill) and speculation (decode) are phase-orthogonal in COMPUTE but COMPETE for
the same scarce 16 GB (two system KV caches + draft model) → they don't compose freely on this box.
Decision & why: this CORRECTS Phase 4's theoretical "they STACK". Measured: cache-reuse is the robust,
universal, BIT-EXACT win (1.50× prefill); speculation-on-top does NOT reliably add on a long-cached-
prefix workload — model-dependent (neutral on fast small targets) AND memory-limited on 8B. The two
keepers serve DIFFERENT workloads (cache-reuse for long-shared-prefix/agent; draft-SD for from-scratch
generation without a big cached prefix) more than they stack. e27 is a MEASUREMENT/decomposition; the
underlying keepers e23/e20/draft-SD are unchanged. Quote B/A and C/A as a CURVE over gen, not a point.
Repro: python harness/compose_bench.py --target <8B> --draft <1B> --sys-tokens 1500 --gen 160 --prompts-limit 16 --rounds 2

## [2026-06-08] e23 UPGRADE — argmax-faithful → BIT-EXACT via prefix-aligned prefill (quality win)
Hypothesis: while checking e27's quality I found e23 reuse was NOT generally bit-exact (match_prefix
vs naive full-prefill = 0.46 @gen160, 0.26 @gen320 on Qwen3-4B). Suspected the prefill chunk SHAPE.
Diagnostic (harness/_diag_align.py): naive full-prefill chunks [system+user] in 512s, so its last
system chunk spills into user tokens (shape 485/512) vs the cache's system-only chunk (476) — MLX's
quantized matmul is shape-sensitive at the ULP level → system KV differs by ULPs → flips greedy
near-ties mid-gen (compounds → worse on long gen). PROOF: step=512 → match 0.27; step=500 (divides
sys_len 1500) → 1.000 on every prompt.
What changed: added `aligned_step(n)` (largest divisor ≤512) to cache_reuse_bench.py + compose_bench.py;
prefill the shared prefix with it (boundary lands exactly at prefix length) in BOTH the cache build and
the baseline A → system region chunked identically → identical KV.
Result: re-ran e23 Qwen3-4B aligned = 2.13× reuse speedup AND match_prefix worst=1.000 (BIT-EXACT),
previously labeled argmax-faithful for Qwen3. Strict quality upgrade to a shipped keeper, zero speed cost.
Decision & why: KEEP. e23 is now bit-exact (vs a prefix-aligned full-prefill); the reuse decode was
always a valid greedy decode, this makes it provably identical. Caveat documented in findings.
Repro: python harness/_diag_align.py <Qwen3-4B path>   (compare step=512 vs step=500)

## [2026-06-08] e28 multi-turn growing-cache reuse — ASSESSED, DROPPED (not novel)
Reusing a GROWING KV cache across turns is standard stateful-chat practice (mlx-lm save/load_prompt_cache),
i.e. e23 applied to multi-turn — not a new technique. Also inherently argmax-faithful with LARGE
divergence (stateful incremental-decode KV vs stateless chunked-reprefill KV; turn0 mfp 0.44, worse
later) though production only runs the stateful path (so it's the canonical output, not a quality loss).
Decision: document, do not claim as a keeper. harness/multiturn_bench.py kept for reference.

## [2026-06-08] e29 — compose cache-reuse x PLD (zero extra memory) — KEPT (the positive half of e27)
Hypothesis: e27 showed reuse x draft-SD doesn't stack on 16GB (draft model + 2nd KV cache thrash). PLD
needs neither (n-gram lookup over the cached prefix is free), so reuse x PLD should stack with no memory
penalty on copy-heavy RAG (long doc cached once + short query that quotes the doc).
What changed: harness/reuse_pld_bench.py — 3 paired conditions (A full-prefill+plain, B reuse+plain,
C reuse+PLD), single target cache (no draft), aligned-prefill so B is bit-exact, n-gram lookup over the
full doc+query+gen token list so the answer copies verbatim from the cached doc. Trim back to doc len.
Result: Meta-Llama-3.1-8B (doc 1451, gen 128): B/A=1.78x (bit-exact) x C/B=2.35x (PLD, t=3.7, accept 33%,
tok/fwd 6.35) = C/A=4.19x composed, peak 5.02GB NO thrash. SAME 8B contrast: e27 reuse x draft-SD = 5.67GB
thrash, C/B=0.82. Qwen3-4B weaker: C/B=1.14x (t=1.5, accept 14% — Qwen paraphrases, copy-gated).
Limiter: PLD is memory-free (no draft), so on the 16GB box it composes with cache-reuse where draft-SD
can't. PLD's decode win tracks the model's literal copy-rate (8B copies the doc, Qwen paraphrases).
Decision & why: KEEP. For copy-heavy / RAG (cached doc + quote/extract), reuse x PLD is the right 16GB
composition — up to ~4x composed at zero extra memory. Completes the e27 story: stack the MEMORY-FREE
decode lever (PLD) with cache-reuse, not the memory-competing one (draft-SD).
Skeptic catch: first e29 run reported a bogus 12x — `aligned_step` fell back to step=1 for a PRIME prefix
length (1499), prefilling the doc one token at a time and crippling baseline A. Fixed aligned_step to a
capped step (boundary comes from the separate prefix-prefill call + matched step, not divisibility).
Ledger: e29 (kept, +319.6%). Repro: python harness/reuse_pld_bench.py --model <8B> --doc-tokens 1500 --gen 128 --rounds 2
