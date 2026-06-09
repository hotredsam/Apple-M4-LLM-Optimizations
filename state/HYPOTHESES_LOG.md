# HYPOTHESES_LOG — hourly research loop (started 2026-06-08, runs 7 days → end 2026-06-15)

Per /loop: each hour → review the previous benchmark → generate 5-10 NEW hypotheses → log them →
choose the best → run it (ONE GPU job at a time; light Qwen3-4B+0.6B by default for clean numbers,
8B only in a free/low-memory window) → check back next hour. Discipline: effective tok/s, paired
A/B, keep ≥1.05 & t>2.5, argmax-faithful quality gate, ≤~11GB, py3.13 venv, log to ledger. Honor
fences (KV-quant-for-speed, prefill_step_size, sync-kill, resident-weights, qmv-dequant-min,
fused-KV-for-speed, from-source build unless authorized). Never kill Ollama/Hermes/Honcho.

State of play (keepers): PLD (copy-heavy 1.45-2.94x), draft-SD (generative 1.15-1.29x), e20 dynamic
draft length, e21 batch capability, e23 prompt-cache reuse (BIT-EXACT via aligned prefill, 1.5-2.5x),
e27 (reuse×spec doesn't stack on 16GB — memory-limited), e29 (reuse×PLD stacks zero-memory, copy-gated).

---

## Iteration 1 — 2026-06-08 23:32 AKDT
**Reviewed:** e29 reuse×PLD (Qwen3-4B, fixed aligned_step). B/A=1.53× (prefill, bit-exact, t=15.2),
C/B=1.14× (PLD decode on reused cache, t=1.5 — below the 2.5 keep-bar), C/A=1.75×, peak 3.07GB,
accept_rate median 14%. Takeaway: the PLD decode component is REAL but weak because accept-rate is
low — the model paraphrases the cached doc instead of copying it verbatim, AND ngram_min=1 admits
spurious 1-gram matches that get rejected (wasted verify forwards). The prefill component (reuse) is
the robust win. So the lever to improve is PLD's accept-EFFICIENCY on the reused-cache RAG workload.
**[UPDATE — e29 8B landed after this round was logged]:** Meta-Llama-3.1-8B is MUCH stronger:
B/A=1.78× × C/B=**2.35×** (PLD, t=3.7, accept 33%, tok/fwd 6.35) = **C/A=4.19× composed, peak 5.02GB,
NO thrash** — e29 is a clean KEEPER on 8B (Llama copies the doc verbatim; Qwen paraphrases → its C/B is
the weak case). So H1 (improve Qwen PLD copy-efficiency) is still worth trying but e29 already wins big
on 8B. The honest gap H1 targets: closing the Qwen↔Llama copy-rate gap via ngram tuning.

**Hypotheses (8):**
- H1. ngram_min=2 (vs 1) for PLD on the reused-doc workload → fewer spurious short matches → fewer
  rejected drafts → higher C/B. Expect C/B 1.14→~1.25. Cost: cheap (Qwen, 1 run). **[CHOSEN]**
- H2. max_draft sweep {16,24,48}: longer copy runs per verify on genuinely-copy spans → higher
  tok/fwd. Expect modest. Cheap.
- H3. Adaptive PLD (pld_generate EMA skip) on the reused cache → bounds the downside when copy is
  low (avoids C/B<1 on paraphrase-heavy queries). Expect C/B floor ≥1.0 always. Cheap.
- H4. Lower num_draft=1 for draft-SD on Qwen (vs e20 dynamic nd=8) → less wasted draft on a fast 4B
  target → flips e27's neutral C/B slightly positive? Cheap.
- H5. More-quantized/smaller draft for 8B draft-SD → cuts draft memory+cost → may let reuse×spec
  stack on 8B (where e27 was memory-limited). Medium (needs a 2-bit or 0.5B draft; check availability).
- H6. Batched PLD (e21×PLD, B=2-4): amortize the verify forward across requests on the compute-bound
  GPU → throughput win for RAG serving. Medium.
- H7. Quantize ONLY the reused-prefix KV (read-only during decode), not the generated KV → cut memory
  for long cached docs without the decode-path quant tax that sank e01. Novel angle. Medium/risky.
- H8. n-gram→draft fallback hybrid ON the reused RAG cache (e17 revisited): copy is abundant here so
  n-gram dominates (free) and draft rarely fires → low routing churn → may finally beat routing.
  Medium.

**Choice & why:** H1 (ngram_min=2). Cheapest, most directly targets the measured weakness (low
accept-efficiency from spurious 1-gram matches), light enough for a clean Qwen run, and improves the
just-built e29 keeper. If it lifts C/B above the 1.05/t>2.5 bar it's a keeper; if not, H3 (adaptive)
is the fallback to at least guarantee no downside.

**Run status:** DEFERRED — GPU currently busy with the e29 Llama-8B run. H1 launches at the next
hourly fire once the GPU is free (one job at a time). Command:
`python harness/reuse_pld_bench.py --model <Qwen3-4B> --doc-tokens 1500 --gen 128 --rounds 2 --ngram-min 2`
(paired vs ngram-min 1 baseline = the e29_reuse_pld_qwen4b.json already on disk).

**RESULT H1 (ran 00:34, Qwen3-4B reused-doc, gen=128, rounds=2):** ngram_min=2 vs e29's ngram_min=1:
C/B **1.14×→1.42×** (t=1.5→**3.0**, clears the 2.5 bar), accept-rate **14%→24%**, C/A 1.75×→**2.19×**,
B/A=1.54× (bit-exact). WORKED — requiring a 2-token match drops spurious single-token matches that
wasted verify forwards. => KEEPER candidate: ngram_min=2 is the better PLD default for reused-cache
RAG on paraphrase-prone models (Qwen). Formalize (ledger + findings) at next fire. results/h1_pld_ngram2.json.

---

## Iteration 2 — 2026-06-09 01:36 AKDT
**Reviewed H1 (KEPT, ledger h1_ngram2):** ngram_min=2 lifts reused-cache PLD on paraphrase-prone Qwen
from C/B=1.14×(t=1.5) → 1.42×(t=3.0), accept 14%→24%. Confirmed: filtering spurious 1-gram drafts helps
the LOW-accept regime. Open question: does it generalize to the HIGH-accept standalone PLD workloads
(doc/code-edit, already 1.45-2.94×), or does requiring a 2-token match HURT there by missing valid
1-token continuations? That decides whether ngram_min=2 is a global PLD default or regime-specific.

**Hypotheses (7):**
- H9. ngram_min=2 on STANDALONE PLD doc-edit (high-accept, Qwen3-4B, canonical 1.94× at ngram_min=1):
  generalizes (→global default) or hurts (→regime-specific)? Run ngram1 vs ngram2 SAME-WINDOW for a
  clean comparison. Expect: could go either way — high decision value. Cheap. **[CHOSEN]**
- H10. ngram_min=3 on reused-doc Qwen → extend the curve, confirm 2 is the optimum. Cheap.
- H11. max_draft 48 vs 24 (ngram_min=2) on reused-doc → longer copy runs per verify. Cheap.
- H12. ngram_max 4/5 (ngram_min=2) → longer match context, more confident drafts. Cheap.
- H13. adaptive PLD (--adaptive 1) on reused-doc → guarantee no downside when copy is low. Cheap.
- H14. ngram_min=2 on 8B reused-doc → does it lift 8B's 2.35× further or is 8B saturated? MEMORY-GATED
  (defer to a free window; ~64MB free now).
- H15. ngram_min=2 on standalone code-edit (1.45× case) → second high-accept generalization point.

**Choice & why:** H9 — highest value × cheap. If ngram_min=2 also helps high-accept doc-edit, it becomes
the global PLD default and lifts the headline numbers; if it hurts, we learn it's a low-copy-regime knob
and refine the recipe (ngram_min=2 for paraphrase-prone/RAG, =1 for verbatim-copy edit). Running ngram1
AND ngram2 in one job (same load window) sidesteps H1's cross-run caveat.

**Run:** pld_bench Qwen3-4B doc, gen=200 rounds=3, ngram_min ∈ {1,2} same-window (light; mem tight).
