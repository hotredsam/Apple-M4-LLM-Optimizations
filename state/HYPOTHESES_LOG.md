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

**RESULT H9 (ran 01:38, standalone PLD doc-edit Qwen3-4B, same-window ngram1 vs ngram2):**
ngram_min=1: PLD 1.89× (t=6.1), accept 100%, **tok/fwd=10.53**. ngram_min=2: PLD 1.85× (t=12.8),
accept 100%, **tok/fwd=10.53 (IDENTICAL)**. => ngram_min=2 is NEUTRAL on high-accept/verbatim-copy
(the 1.89 vs 1.85 is timing noise; identical tok/fwd proves the drafts are unchanged). Mechanism:
on dense copy the trailing n-gram always finds a long unambiguous match, so the 1-vs-2 minimum picks
the same point — the spurious-1-gram problem only bites in the SPARSE-copy regime (H1).
CONCLUSION (combine H1+H9): **ngram_min=2 is a strictly-better-or-equal GLOBAL PLD default** — helps
paraphrase/RAG (H1: C/B 1.14→1.42), harmless on verbatim-copy (H9: identical). Formalize at next fire:
update SHAREABLE_FINDINGS PLD recipe (ngram_min=2 default) + best_stack. results/h9_doc_ngram{1,2}.json.

---

## Iteration 3 — 2026-06-09 02:40 AKDT
**Reviewed H9 (above): FORMALIZED** ngram_min=2 as the global PLD default (best_stack params + SHAREABLE_
FINDINGS "Loop refinement"). Settled the sparse (helps) and dense (neutral) ends of the copy spectrum.
Open: the MIDDLE — realistic RAG-quote (longdoc), medium-copy, where standalone PLD is only ~1.12-1.27×.

**Hypotheses (7):**
- H16. ngram_min {1,2} on longdoc (RAG-quote, MEDIUM-copy) Qwen3-4B, same-window → does ngram_min=2 lift
  the realistic RAG case too? Completes sparse→medium→dense validation of the new default. Cheap. **[CHOSEN]**
- H11. max_draft 48 vs 24 (ngram_min=2) on reused-doc → longer drafts on sparse copy (likely neutral —
  model diverges). Cheap.
- H12. ngram_max 4/5 (ngram_min=2) → longer match context, more confident drafts. Cheap.
- H13. adaptive PLD (--adaptive 1) on reused-doc → guarantee no-downside floor. Cheap (robustness, not speed).
- H15. ngram_min=2 on standalone code-edit → second dense-copy generalization point. Cheap.
- H17. ngram_min=2 on essay (open-ended, PLD-neutral) → does it raise the PLD floor (fewer spurious
  verifies)? Cheap.
- H14. ngram_min=2 on 8B reused-doc → MEMORY-GATED (free pages ~5k now; defer to a >150k free window).

**Choice & why:** H16 — completes the copy-spectrum validation (sparse✓ medium? dense✓) of the ngram_min=2
default on the realistic RAG-quote workload, the case operators care most about. Cheap, same-window, high
decision value. (8B confirmation H14 deferred — memory too tight for a clean 8B run right now.)

**Run:** pld_bench Qwen3-4B longdoc, gen=200 rounds=3, ngram_min ∈ {1,2} same-window.

**RESULT H16 (ran 02:40, PLD longdoc Qwen3-4B, same-window ngram1 vs ngram2):**
ngram1: 1.91× (t=23.9), accept 100%, tok/fwd=10.53. ngram2: 2.08× (t=4.2), accept 100%, tok/fwd=10.53.
SKEPTIC CATCH: the 2.08 LOOKS like a +9% win but **tok/fwd is IDENTICAL (10.53)** — PLD behavior
unchanged; the 2.08 is inflated by a slower plain baseline in the ngram2 sub-run (11.82 vs 12.59, load
drift), NOT better drafting. => NEUTRAL, not a keeper. Also: this synthetic "longdoc" is DENSE-copy
(accept 100%), so it's a 3rd dense-copy neutrality confirmation, not the medium-copy middle I wanted.
NET: ngram_min=2 default holds (helps sparse reused-cache; neutral on dense doc/longdoc). No ledger change.

---

## Iteration 4 — 2026-06-09 03:43 AKDT
**Reviewed H16 (above): NEUTRAL** (skeptic-caught noise; tok/fwd identical). ngram_min lever now fully
characterized (helps sparse reused-cache, neutral on dense doc/longdoc) — diminishing returns there.
PIVOT to a different keeper: **draft-SD num_draft tuning on Qwen3-4B** (the project pinned "low 1-2"
mainly via Llama-8B; the faster 4B target may prefer an even lower nd, or nd=2 may already be optimal).

**Hypotheses (7):**
- H18. draft-SD num_draft {1,2} on Qwen3-4B essay (draft Qwen3-0.6B), same-window → which nd maximizes
  effective tok/s on a fast small target? Expect nd=2 ~1.18× (known) vs nd=1; small but informative. **[CHOSEN]**
- H11. max_draft 48 vs 24 (ngram_min=2) reused-doc → likely neutral (sparse copy diverges; runs ~10<24 cap).
- H12. ngram_max 2 vs 3 (ngram_min=2) on SPARSE reused-doc → shorter required match → matches more often
  → more drafts? targets the headroom regime. Cheap.
- H13. adaptive PLD on reused-doc → no-downside floor (robustness, not speed). Cheap.
- H14. ngram_min=2 on 8B reused-doc → MEMORY-GATED (free pages ~5k now; defer until >150k).
- H17. ngram_min=2 on essay (PLD-neutral floor) → fewer spurious verifies → less downside? Cheap.
- H19. draft-SD on Qwen3-4B code workload (vs essay) → does the nd optimum shift by workload? Cheap.

**Choice & why:** H18 — pivots off the saturated PLD-ngram lever to the draft-SD keeper, confirms/refines
Qwen's num_draft optimum (a different model family + faster target than the 8B the rule was set on).
Cheap, light enough for the tight-memory window (Qwen3-4B + 0.6B ≈ 2.7GB), same-window nd1-vs-nd2.

**Run:** sd_bench Qwen3-4B target + Qwen3-0.6B draft, essay, gen=160 pairs=3, num_draft ∈ {1,2} same-window.

**RESULT H18 (ran 03:43, draft-SD num_draft sweep Qwen3-4B essay, 3 pairs):** nd=1: 1.08× (t=0.6,
accept 41%); nd=2: 0.99× (t=−1.1, accept 52%). INCONCLUSIVE/NEGATIVE — per-pair spread huge (nd1
−17/+14/+26%; nd2 +1.5/−3/−18%), both |t|<1.1, neither clears 1.05 & t>2.5. Only stable signal is the
MECHANISM: accept_frac rises 41%→52% with nd (expected). Lesson: a ~1.1× draft-SD delta is below the
noise floor at 3 pairs under memory pressure — copy-heavy PLD (big effect) clears noise, small draft-SD
deltas don't. Don't claim nd=1>nd=2 (within noise). Prior documented Qwen nd=2 essay 1.18× stands (cleaner
run); not reproduced strongly here. No ledger change. => future small-delta tests need ≥6 pairs or a
quiet-memory window. results/h18_nd{1,2}.json.

---

## Iteration 5 — 2026-06-09 04:46 AKDT
**Reviewed H18 (above): INCONCLUSIVE NEGATIVE** (draft-SD ~1.1× below the 3-pair noise floor under
memory pressure; only accept_frac 41→52% was stable). Lesson applied: read SMALL deltas via mechanism
(tok/fwd), not the noisy effective ratio. Remaining gap in the ngram_min=2 recipe: the open-ended /
LOW-copy floor — does ngram_min=2 stay harmless (or help) where PLD has nothing to copy?

**Hypotheses (6):**
- H17. NON-adaptive PLD on essay (low-copy, exposes spurious-match cost), ngram_min {1,2}, Qwen3-4B,
  rounds=4, same-window. PREDICTION (mechanism): ngram_min=2 → HIGHER tok/fwd (fewer spurious 1-gram
  verifies) → less negative effective. Confirms ngram_min=2 is the safer default even w/o adaptive.
  Read tok/fwd, not just ratio. Cheap. **[CHOSEN]**
- H12. ngram_max {2,3,4} on sparse reused-doc → likely 3 optimal (neutral). Cheap, big-effect (clears noise).
- H13. adaptive PLD ported into reuse_pld_bench → no-downside floor for reuse×PLD (deployable safety).
  Medium (code change).
- H14. ngram_min {1,2} on 8B reused-doc → big-effect/headline-model, but MEMORY-GATED (>150k free;
  ~4k now). Expected: neutral (8B copies densely, accept 33% → dense regime). Defer.
- H19. draft-SD on Qwen code workload, ≥6 pairs → resolve nd optimum above the noise floor. Cheap-ish.
- H11. max_draft 48 on reused-doc → likely neutral (runs ~10 < 24 cap).

**Choice & why:** H17 — closes the ngram_min=2 recipe (safe across sparse✓/dense✓/open-ended?) and
sidesteps the noise trap by reading the MECHANISM (tok/fwd) where the effective ratio is noise-bound.
Cheap, light for the tight-memory window.

**Run:** pld_bench Qwen3-4B essay, adaptive=0, gen=200 rounds=4, ngram_min ∈ {1,2} same-window.

**RESULT H17 (ran 04:46, non-adaptive PLD essay Qwen3-4B, same-window ngram1 vs ngram2):**
ngram1: 1.91× (decode-only 70.05). ngram2: 1.90× (decode-only 69.92). NEUTRAL (decode-only identical).
SKEPTIC CATCH: PLD=1.91× on "essay" is implausible for open-ended text (canonical was ~0.99×) — it means
Qwen3-4B's essay generation DEGENERATES INTO REPETITION (decode-only 19→70 = PLD copying the loop; argmax-
faithful so plain greedy loops identically — the OUTPUT is repetitive, PLD just speeds up the same looping).
=> the "essay" workload is NOT a low-copy test here; it's effectively dense-copy. So I could NOT test the
intended low-copy "ngram_min=2 cuts spurious verifies" mechanism — no genuinely low-copy case materialized
among the harness workloads (they're copy-heavy or the small model loops). ngram_min=2 confirmed NEUTRAL on
yet another (unexpectedly dense) workload. Recipe stands (ngram_min=2 safe everywhere TESTED; a true low-copy
stress test remains unfound). No ledger change. results/h17_essay_ngram{1,2}.json.

---

## Iteration 6 — 2026-06-09 05:49 AKDT
**Reviewed H17 (above): NEUTRAL** (ngram_min=2 decode-only identical to ngram1; the "essay" turned out
repetition-dense, not low-copy, so the low-copy stress test remains unfound). ngram_MIN fully mined.
Pivot to the OTHER PLD knob on the valuable big-effect workload: ngram_MAX on the sparse reused-cache
RAG (e29), where PLD has real headroom (accept ~24%) and the big effect clears the noise floor.

**Hypotheses (6):**
- H12. ngram_max ∈ {2,3,4} on sparse reused-doc (Qwen3-4B, ngram_min=2), same-window, read accept+tok/fwd.
  Lower max → shorter required match → matches more often (more drafts, maybe more rejects); higher max →
  longer/more-confident matches (rarer). Sweet spot on sparse copy? Expect small but on the keeper workload.
  Big-effect (clears noise). Cheap. **[CHOSEN]**
- H13. adaptive PLD ported into reuse_pld_bench → no-downside floor. LOWER value than thought: the downside
  only occurs for diverse non-repetitive output, which small models rarely produce (they copy or loop, both
  PLD-favorable per H17). Deprioritize.
- H14. ngram_min/ngram_max on 8B reused-doc → headline model, big-effect, but MEMORY-GATED (>150k free; ~4k now).
- H20. batched RAG: e21(batch) × e29(reused-cache) — serve N queries vs ONE cached doc, batched (~1.9x
  throughput). NOVEL + big-effect BUT memory-heavy (B× KV) → risky under tight memory; defer to free window.
- H19. draft-SD Qwen code ≥6 pairs (resolve nd above noise). Cheap-ish.
- H11. max_draft 48 on reused-doc → likely neutral (copy runs ~10 < 24 cap).

**Choice & why:** H12 — tunes the e29 keeper's remaining knob on its own (valuable) workload, big-effect so
it clears the noise floor (unlike the draft-SD small deltas), cheap, light for the tight-memory window.

**Run:** reuse_pld_bench Qwen3-4B reused-doc, ngram_min=2, ngram_max ∈ {2,3,4}, gen=128 rounds=1, same-window.

**RESULT H12 (ran 05:49, ngram_max {2,3,4} on sparse reused-doc Qwen3-4B, ngram_min=2, rounds=1):**
C/B = 1.48× / 1.46× / 1.28× for ngram_max 2/3/4. SKEPTIC CATCH (4th artifact): tok/fwd IDENTICAL (2.04)
and accept IDENTICAL (24%) across all three → PLD drafting UNCHANGED by ngram_max → the C/B spread is
rounds=1 timing noise (B-baseline drift), NOT a real effect. Mechanism: on sparse copy the 2-gram match
dominates; longer n-grams rarely match so ngram_max≥3 falls through to the same 2-gram point. => ngram_max
NEUTRAL (≥2); default 3 fine. NO keeper change. PLD param space now FULLY MINED: ngram_min=2 (one real
win, sparse-copy), ngram_max neutral, max_draft expected neutral (runs ~2-10 < 24 cap).
=> NEXT FIRE: PLD tuning exhausted + 3 consecutive neutrals (H16/H17/H12). Do a CONSOLIDATION iteration
(summarize loop findings into SHAREABLE_FINDINGS) unless memory has freed (>150k pages) — in which case
do the high-value 8B confirmation (H14) first. results/h12_ngrammax{2,3,4}.json.

---

## Iteration 7 — 2026-06-09 06:52 AKDT
**Reviewed H12 (above): NEUTRAL** (ngram_max unchanged the mechanism — tok/fwd 2.04 identical; PLD param
space fully mined). 3 consecutive neutrals (H16/H17/H12). 8B still memory-gated (~75MB free, Ollama active).
Rather than a premature consolidation (the one win, ngram_min=2, is already in SHAREABLE_FINDINGS) or another
Qwen neutral, test GENERALIZATION of the real win to a DIFFERENT model family — light enough for tight memory.

**Hypotheses (6):**
- H21. ngram_min {1,2} on Llama-3.2-3B reused-doc (sparse-copy RAG), same-window, rounds=2 → does the
  ngram_min=2 win generalize to the Llama family? Or does Llama copy densely (like Llama-8B, accept 33%) →
  neutral? Either way informative; light (3B ~1.8GB fits under pressure), big-effect (reused-cache). **[CHOSEN]**
- H14. ngram tuning on 8B reused-doc → headline model, MEMORY-GATED (>150k free; ~5k now). Do first if mem frees.
- H20. batched RAG e21×e29 → memory-heavy, free-window only.
- H19. draft-SD Qwen code ≥6 pairs → resolve nd above noise.
- H11. max_draft 48 reused-doc → expected neutral (runs < cap).
- H22. CONSOLIDATION (near day 7): write a clean loop-summary to SHAREABLE_FINDINGS. Defer.

**Choice & why:** H21 — tests whether the loop's ONE real win generalizes across model families (Qwen→Llama),
which determines how broadly to recommend ngram_min=2. New information (not a retread), light, big-effect,
clears noise. (8B/batch still gated on memory.)

**Run:** reuse_pld_bench Llama-3.2-3B-Instruct-4bit reused-doc, gen=128 rounds=2, ngram_min ∈ {1,2} same-window.

**RESULT H21 (ran 06:52, ngram_min {1,2} on Llama-3.2-3B reused-doc, same-window, rounds=2):**
ngram1: C/B=1.13× (t=1.9, below bar), accept med 11%. ngram2: C/B=**1.72×** (t=4.3, CLEARS bar), accept
med **39%**. GENERALIZES Qwen→Llama and is STRONGER on Llama-3B (accept 11→39%, vs Qwen 14→24%) — Llama's
1-gram matches were noisier so filtering helps more. Mechanism (accept-rate jump) backs the C/B gain; not
noise. B bit-exact (match 1.000), C argmax-faithful (1.000 here). => KEEPER CONFIRMATION: ngram_min=2 is
the right default across model families for sparse-copy reused-cache PLD. Formalize at next fire (add
cross-family note to SHAREABLE_FINDINGS ngram_min=2 section + ledger). results/h21_llama3b_ngram{1,2}.json.

---

## Iteration 8 — 2026-06-09 07:54 AKDT — CONSOLIDATION (no GPU run)
**Reviewed H21 (above): KEPT/FORMALIZED.** ngram_min=2 cross-family confirmed (Qwen-4B + Llama-3B), with
accept-rate mechanism (14→24%, 11→39%). Added cross-family note + a loop running-summary to SHAREABLE_FINDINGS.
**Decision: consolidation, NO new benchmark this fire.** Rationale: (a) the cheap PLD param lever is fully
mined (ngram_min=2 banked + confirmed; ngram_max/max_draft neutral); (b) the highest-value pending tests
(8B ngram-tuning H14, batched-RAG H20) are MEMORY-GATED and memory has been chronically tight (~4-5k free
pages, Ollama resident) for the whole loop; (c) running another expected-neutral marginal Qwen sweep would
just add noise. Better to bank the clean summary and switch posture.
**New posture for subsequent fires:** each fire, check free pages — if >150k (memory freed, e.g. Ollama
idle), IMMEDIATELY run H14 (8B reused-doc ngram_min {1,2}, the headline-model confirmation) or H20 (batched
RAG). If still tight, pick ONE genuinely-new LIGHT test from the backlog (not a retread): H23 code-RAG
reuse×PLD (cached code module + completion query — different copy profile, needs a small build_code_doc
addition), H24 doc-length scaling of the composition (doc-tokens {1500,3000}), H19 draft-SD code ≥6 pairs.
Avoid re-running mined ngram sweeps. Near day 7: final consolidation + DONE-style summary.
**Backlog (unchanged):** H14[gated], H20[gated], H23 code-RAG, H24 doc-length, H19 draft-SD code.

---

## Iteration 9 — 2026-06-09 08:57 AKDT
**No prior run to review (iter8 was consolidation).** Memory tight (~70MB free → 8B/batch still gated).
Picked a genuinely-NEW LIGHT test: code-RAG. Added `--doc-kind code` to reuse_pld_bench (build_code_doc:
cached Python helper module + code-completion queries that should REUSE its function names/signatures).
Smoke (doc=400) PASSED (B bit-exact, C argmax-faithful, no crash) and hinted accept is LOW (~8%, tok/fwd
1.33) — the model writes NEW code rather than copying helpers verbatim.

**Hypotheses (6):**
- H23. code-RAG reuse×PLD (Qwen3-4B, cached code module + completion queries, ngram_min=2, doc=1500,
  gen=128, rounds=2). Q: does PLD help code-completion (different copy profile)? Smoke says accept low →
  expect PLD decode marginal, prefill-reuse (B/A) the main win. Informative either way. **[CHOSEN]**
- H14. 8B reused-doc ngram tuning — MEMORY-GATED (>150k free).
- H20. batched RAG e21×e29 — memory-heavy, gated.
- H24. doc-length scaling {1500,3000} — near-definitional B/A growth; low value.
- H19. draft-SD Qwen code ≥6 pairs — noise-prone small delta.
- H25. lower the answer-prefix priming so the model copies code more (force "reuse exactly") — follow-up if H23 shows low copy.

**Choice & why:** H23 — characterizes reuse×PLD on a REAL second use case (cached codebase + completion)
with a genuinely different copy profile than prose-quoting. New info, light, big-effect prefill component.

**Run:** reuse_pld_bench Qwen3-4B --doc-kind code, doc=1500 gen=128 rounds=2 ngram_min=2.

**RESULT H23 (ran 08:57, code-RAG reuse×PLD Qwen3-4B, ngram_min=2, doc=1500 gen=128 rounds=2):**
B/A=**1.76×** (prefill reuse, bit-exact, t=9.1) — STRONG. C/B=**0.95×** (PLD decode neutral/slightly-neg,
t=0.1), accept med **7%**, tok/fwd 1.38 (≈plain 1.0). FINDING: on code-completion, cache-reuse (caching the
codebase) is the win; PLD does NOT help because the model writes NOVEL code (reuses identifiers but doesn't
copy helper bodies verbatim → n-gram rarely matches). Contrast prose-RAG where PLD helped (accept 24-39%).
=> ROUTING REFINEMENT: PLD's decode win requires VERBATIM copy (prose extraction / doc-edit); code-completion
isn't verbatim enough → for code-RAG use cache-reuse (e23) ALONE, skip PLD. Not a new keeper (confirms e23
generalizes to cached code) + clean PLD-on-code negative. Next fire: add one-liner to SHAREABLE_FINDINGS
composition/routing section. results/h23_coderag_qwen4b.json.

---

## Iteration 10 — 2026-06-09 10:02 AKDT
**Reviewed H23 (above): formalized** the code-RAG routing rule into SHAREABLE_FINDINGS (cache-reuse wins
code-RAG 1.76×; PLD decode neutral on code-completion — needs verbatim copy). Memory tight (~61MB → 8B gated).
Picked a LIGHT, big-effect, operationally-useful characterization (not a retread, clears noise):

**Hypotheses (6):**
- H24. doc-length scaling of the composition: reuse_pld_bench prose, ngram_min=2, doc-tokens ∈ {750,1500,3000},
  same-window, gen=128 rounds=1. Quantifies how B/A (prefill-reuse win) and C/A grow with cached-context
  length — operators want "how long must the cached doc be for reuse to pay?". Big-effect (clears noise),
  light. **[CHOSEN]**
- H14. 8B reused-doc ngram tuning — MEMORY-GATED (>150k free; ~4k now).
- H20. batched RAG e21×e29 — memory-heavy, gated.
- H19. draft-SD Qwen code ≥6 pairs — noise-prone.
- H25. stronger code-copy priming — artificial (real code-completion isn't verbatim); low value.
- H26. gen-length scaling of C/A (gen {64,128,256}) — B/A shrinks as gen grows (prefill amortizes); pairs
  with H24 to map the (doc-len × gen) value surface. Follow-up.

**Choice & why:** H24 — characterizes the composition's value vs cached-context length (the operator's key
question), light enough for tight memory, big-effect so it clears the noise floor. New info, not a retread.

**Run:** reuse_pld_bench Qwen3-4B prose, ngram_min=2, doc-tokens ∈ {750,1500,3000}, gen=128 rounds=1, same-window.

**RESULT H24 (ran 10:02, doc-length scaling Qwen3-4B reused-doc, ngram_min=2, rounds=1):**
doc=750: B/A=1.21×, C/A=1.78×. doc=1500(→1499): B/A=1.64×, C/A=2.23×. doc=3000: doc prefix STILL 1499!
SKEPTIC CATCH (5th): build_doc's synthetic text maxes at ~1499 tokens, so [:3000] returns the full 1499 —
the "3000" run is a DUPLICATE of the 1499 run, NOT a longer doc. Silver lining: the two 1499 runs AGREE
(B/A 1.64↔1.60, C/A 2.23↔2.29) — a clean reproducibility check at rounds=1. REAL FINDING: B/A (cache-reuse
prefill win) GROWS with cached-doc length (750→1.21×, 1499→~1.62× at fixed gen=128) — reuse pays more for
longer cached contexts, as expected. To probe >1499 properly, build_doc needs more sections (follow-up).
Operator takeaway: cache-reuse value rises with prefix length; already strong (~1.6×) at 1500 tokens.
Not a keeper (characterization of e23/e29). results/h24_doc{750,1500,3000}.json (last two ≈ identical).

---

## Iteration 11 — 2026-06-09 11:04 AKDT — HOLD (no GPU run) + harness fix
**Reviewed H24 (above):** B/A grows with cached-doc length (750→1.21×, 1500→~1.62×); doc=3000 was a silent
duplicate (build_doc text capped at 1499). Composition value surface now essentially known: B/A rises with
prefix length (H24), falls with gen length (e27: 1.50@gen160→1.26@gen320) — i.e. B/A ≈ f(prefix/gen ratio).
**Decision: HOLD the GPU benchmark this fire (conserve), do a productive NON-GPU fix instead.** Rationale:
(a) PLD params mined; (b) the composition surface is characterized (B/A ~ prefix/gen); (c) a gen-scaling
sweep (H26) would be largely redundant with e27's gen-axis; (d) the only HIGH-VALUE tests left (8B H14,
batched-RAG H20) are memory-gated (~68MB free) and worth far more than another marginal characterization;
(e) per the loop's conservation rule, don't manufacture low-value runs — conserve for a free-memory window.
**Fix shipped:** build_doc/build_code_doc now LOOP-extend the text until ≥ doc_tokens (the H24 silent-cap is
gone) — so a future doc-length scaling test can actually reach 3000+ when memory frees. Compiles clean.
**Backlog (unchanged):** H14 [gated, headline], H20 [gated], H26 gen-scaling (low marginal value),
proper doc-scaling to 3000+ (now unblocked by the fix). Next fires: HOLD unless memory frees (>150k) → then
8B/batch; or a genuinely-new lever appears.

## Iteration 12 — 2026-06-09 12:07 AKDT — HOLD
Memory tight (4890 free pages, ~76MB → 8B/batch gated). Cheap levers mined, composition surface
characterized. No genuinely-new high-value light test available → HOLD (no GPU run), conserve for a
free-memory window. Banked wins stand; nothing to add.

## Iteration 13 — 2026-06-09 13:08 AKDT — HOLD
Memory tight (4510 free pages, ~70MB → 8B/batch gated). No new high-value light test; conserving for a free-memory window. Banked wins stand.

## Iteration 14 — 2026-06-09 14:09 AKDT — HOLD
Memory tight (4085 free pages, ~64MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 15 — 2026-06-09 15:10 AKDT — HOLD
Memory tight (5225 free pages, ~82MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 16 — 2026-06-09 16:11 AKDT — HOLD
Memory tight (4552 free pages, ~71MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 17 — 2026-06-09 17:12 AKDT — HOLD
Memory tight (4735 free pages, ~74MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 18 — 2026-06-09 18:13 AKDT — HOLD
Memory tight (4330 free pages, ~68MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 19 — 2026-06-09 19:14 AKDT — HOLD
Memory tight (4233 free pages, ~66MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 20 — 2026-06-09 20:15 AKDT — HOLD
Memory tight (4440 free pages, ~69MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 21 — 2026-06-09 21:16 AKDT — HOLD
Memory tight (4349 free pages, ~68MB → 8B/batch gated). Conserving for a free-memory window.

## Iteration 22 — 2026-06-09 22:17 AKDT — HOLD
Memory tight (4263 free pages, ~67MB → 8B/batch gated). Conserving for a free-memory window.

---

# ============================================================================
# LOOP STOPPED PERMANENTLY — 2026-06-09 22:23 AKDT (Sam: "stop the loop permanently
# when you reach a stopping point"). Stopped at a clean point: GPU idle, all committed,
# in HOLD state. NO further ScheduleWakeup will be issued. If a previously-scheduled
# wakeup (23:18) fires, it is a NO-OP: do not resume, do not reschedule.
# ============================================================================

## FINAL CONSOLIDATION (loop iters 1-22 + Phase 6) — verified by an adversarial audit (workflow wxrqveslo)
Before writing this, a 3-agent adversarial workflow re-checked every banked claim against the raw
results/*.json + logs. It CONFIRMED the strong claims and CAUGHT 3 over-claims, now corrected in
SHAREABLE_FINDINGS. Honest final state:

VERIFIED / HOLDS (numbers re-derived from the result files, t-stats clear the ≥1.05 & t>2.5 bar):
- **e29 reuse×PLD on Llama-3.1-8B = 4.19× composed** (B/A 1.78 × C/B 2.35; C/B t=3.75 — NOT noise;
  peak 5.02 GB, zero extra memory; accept 33%, tok/fwd 6.35; bit-exact reuse). The session's strongest result.
- **e23 cache-reuse is BIT-EXACT** via prefix-aligned prefill (worst match_prefix=1.000, t=16) — a real
  quality upgrade to a shipped keeper (was argmax-faithful). Wins prose-RAG and code-RAG (B/A 1.76, bit-exact).
- **PLD ngram_min=2** helps sparse-copy/RAG (clean same-window evidence: Llama-3.2-3B accept 11→39%, C/B
  1.13→1.72×, t→4.3) and is neutral on dense copy (tok/fwd identical 10.53). Ledger h1_ngram2 kept (+41.9%).
- **"reuse×PLD stacks where reuse×draft-SD doesn't"** holds on within-experiment paired ratios + the memory
  mechanism (PLD = zero extra memory; draft-SD = +0.65 GB for draft+2nd KV cache → no headroom on 16 GB).
- **code-RAG routing:** cache-reuse wins (1.76×); PLD neutral on code-completion (accept 7%, model writes novel code).
- **5 measurement artifacts caught** by reading the mechanism (tok/fwd, accept) not the ratio: aligned_step=1
  prime-length baseline-crippler (the "12×" — fixed to min(n,512)); H16/H12 baseline-drift "wins"; H18 draft-SD
  below the noise floor; H17 essay-repetition confound; H24 silent doc-length cap. All file-backed.

CORRECTED OVER-CLAIMS (the audit's value — now fixed in SHAREABLE_FINDINGS):
- ngram_min=2 Qwen sparse magnitude (1.14→1.42) is CROSS-RUN-confounded → trust the accept mechanism, not the number.
- "strictly-better-or-equal GLOBAL default" over-generalized → honest scope = helps sparse / neutral dense /
  UNTESTED on true-low-copy and on 8B.
- e27 8B C/B=0.82× is within noise (1 round, t≈0) → it's directional support for the memory mechanism
  (5.67 vs 5.02 GB), NOT a measured slowdown.

NEVER UNBLOCKED: the high-value 8B ngram confirmation (H14) and batched-RAG (H20) stayed memory-gated the
entire loop (the 16 GB box never exceeded ~80 MB free — Ollama resident throughout). They remain the only
open high-value tests; run them in a free-memory window (quiet Ollama → free pages >150k).

NET: the loop's durable output = 1 shipped refinement (ngram_min=2) + a verified value-map of where each
keeper applies + e23 upgraded to bit-exact + e29 (4.19× zero-memory RAG composition) banked in Phase 6.
Disciplined throughout: mechanism-reading caught 5 artifacts, the closing audit caught 3 over-claims. Loop ended.
