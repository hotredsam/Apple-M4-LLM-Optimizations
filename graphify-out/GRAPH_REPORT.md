# Graph Report - .  (2026-06-08)

## Corpus Check
- Corpus is ~40,949 words - fits in a single context window. You may not need a graph.

## Summary
- 331 nodes · 513 edges · 31 communities (22 shown, 9 thin omitted)
- Extraction: 94% EXTRACTED · 6% INFERRED · 0% AMBIGUOUS · INFERRED: 32 edges (avg confidence: 0.81)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Mission & Operating Manual|Mission & Operating Manual]]
- [[_COMMUNITY_Optimization Catalog & Runtime Recon|Optimization Catalog & Runtime Recon]]
- [[_COMMUNITY_Hardware Bound Analysis & Speculation|Hardware Bound Analysis & Speculation]]
- [[_COMMUNITY_Findings & Speculative-Decode Keepers|Findings & Speculative-Decode Keepers]]
- [[_COMMUNITY_Composition Benchmark (e27e29)|Composition Benchmark (e27/e29)]]
- [[_COMMUNITY_PLD Benchmark Harness|PLD Benchmark Harness]]
- [[_COMMUNITY_Guardrails & Quality Gate|Guardrails & Quality Gate]]
- [[_COMMUNITY_Core Bench Harness|Core Bench Harness]]
- [[_COMMUNITY_M4 Hardware & Sysinfo|M4 Hardware & Sysinfo]]
- [[_COMMUNITY_Multi-turn Reuse Benchmark|Multi-turn Reuse Benchmark]]
- [[_COMMUNITY_Experiment Ledger|Experiment Ledger]]
- [[_COMMUNITY_KV-Quant Experiment|KV-Quant Experiment]]
- [[_COMMUNITY_Prompt-Cache Reuse (e23)|Prompt-Cache Reuse (e23)]]
- [[_COMMUNITY_KL Quality Gate|KL Quality Gate]]
- [[_COMMUNITY_Experiment Template|Experiment Template]]
- [[_COMMUNITY_Auto-Resume Wrapper|Auto-Resume Wrapper]]
- [[_COMMUNITY_Sysinfo Probe|Sysinfo Probe]]
- [[_COMMUNITY_KV Quality Check|KV Quality Check]]
- [[_COMMUNITY_Draft-SD Benchmark|Draft-SD Benchmark]]
- [[_COMMUNITY_KV-Quant Runner|KV-Quant Runner]]
- [[_COMMUNITY_Paired AB Bench|Paired A/B Bench]]
- [[_COMMUNITY_Batch Throughput Bench|Batch Throughput Bench]]
- [[_COMMUNITY_Model Download|Model Download]]
- [[_COMMUNITY_Power Probe|Power Probe]]
- [[_COMMUNITY_GPU Profiler|GPU Profiler]]
- [[_COMMUNITY_Baseline Runner|Baseline Runner]]
- [[_COMMUNITY_Environment Setup|Environment Setup]]
- [[_COMMUNITY_Env Verification|Env Verification]]

## God Nodes (most connected - your core abstractions)
1. `Optimization Catalog` - 18 edges
2. `Optimization Catalog (catalog.yaml)` - 17 edges
3. `Decisions Log` - 17 edges
4. `New-Run Session Prompt (Phase 4)` - 14 edges
5. `Shareable Findings (project deliverable)` - 12 edges
6. `Project Goal (GOAL.md)` - 11 edges
7. `e15-draft Draft-model speculative decoding` - 11 edges
8. `Runtime / Tooling Notes` - 10 edges
9. `e15a Prompt-lookup / n-gram speculative decoding (PLD)` - 10 edges
10. `Next Actions (prioritized queue)` - 10 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `run_once()`  [INFERRED]
  runner/experiments/e16_prefill_sweep.py → harness/bench.py
- `run_workload()` --calls--> `plain_generate()`  [INFERRED]
  runner/experiments/e15a_run.py → harness/pld_bench.py
- `main()` --calls--> `plain_generate()`  [INFERRED]
  runner/pld_decode.py → harness/pld_bench.py
- `run_workload()` --calls--> `pld_generate()`  [INFERRED]
  runner/experiments/e15a_run.py → harness/pld_bench.py
- `main()` --calls--> `pld_generate()`  [INFERRED]
  runner/pld_decode.py → harness/pld_bench.py

## Import Cycles
- None detected.

## Hyperedges (group relationships)
- **Durable On-Disk State Files (auto-resume memory)** — claude_resume_state_md, claude_next_actions_md, claude_decisions_log_md, claude_shareable_findings_md, claude_ledger [EXTRACTED 1.00]
- **Compute/Dequant-Bound Decode Levers** — readme_dequant_compute_bound, docs_03_optimization_catalog_e09_dequant_minimization, docs_02_microarchitecture_uva_study, autoresume_quant_format_sweep [INFERRED 0.85]
- **Measure-Keep-Revert Experiment Loop** — claude_harness_bench_py, claude_harness_quality_py, claude_ledger, docs_05_experiment_protocol_decision_rule, docs_04_methodology_decide_bound_first [EXTRACTED 1.00]
- **Auto-resume durable state files** — resume_state, next_actions, decisions_log, shareable_findings, 07_autoresume_durable_state [EXTRACTED 1.00]
- **Phase 4 negative/closed results** — decisions_log_e17_hybrid_speculator, decisions_log_e18_quant_format_sweep, decisions_log_e19_cpu_draft, decisions_log_e16_prefill_step_size, catalog_e01_kv_quant [INFERRED 0.80]
- **Speculative-decoding keepers (pass-reduction family)** — catalog_e15a_pld, decisions_log_e15_draft_sd, decisions_log_e20_dynamic_draft_length, decisions_log_pass_reduction_frontier [INFERRED 0.85]

## Communities (31 total, 9 thin omitted)

### Community 0 - "Mission & Operating Manual"
Cohesion: 0.08
Nodes (45): Auto-resume Wrapper, Batch>1 / Parallel-Sampling Headroom, runner/catalog.yaml, Durable On-Disk State, Guardrails (Safety Boundary), com.user.m4lab.plist (launchd job), Quant Format & Group-Size Sweep, results/DONE Sentinel (+37 more)

### Community 1 - "Optimization Catalog & Runtime Recon"
Cohesion: 0.06
Nodes (42): Runtime / Tooling Notes, Dequant/compute-bound decode, DFlash block-diffusion drafting, EAGLE-3 (needs tree-attention), Fused quantized-KV SDPA (mlx #3404), KIVI KV-cache compression, llama.cpp / Metal, LM Studio MLX Engine (+34 more)

### Community 2 - "Hardware Bound Analysis & Speculation"
Cohesion: 0.06
Nodes (42): Dynamic Speculation Policy (Entropy-Gated Draft Length), Heterogeneous Speculation (Draft on CPU/E-cores), Confidence-Gated Single-Pass Hybrid Speculator, harness/profile_gpu.sh, 10-core Apple Family 9 GPU, Metal 4 (no matmul accelerators), Memory Coalescing (128 B lines), Dispatch/Sync Overhead Lever (+34 more)

### Community 3 - "Findings & Speculative-Decode Keepers"
Cohesion: 0.15
Nodes (30): Durable On-Disk State, PLD / n-gram speculative decoding, speculative_generate_step (mlx-lm), e15a Prompt-lookup / n-gram speculative decoding (PLD), Decisions Log, e15-draft Draft-model speculative decoding, e16 prefill_step_size sweep, e17 Confidence-gated single-pass hybrid speculator (+22 more)

### Community 4 - "Composition Benchmark (e27/e29)"
Cohesion: 0.14
Nodes (22): aligned_step(), main(), match_prefix(), _plain_decode(), _prefill_into(), # NOTE: tc held committed[:-1] on entry; we fed [cur]+dtoks = len(dtoks)+1 token, Baseline: fresh cache, full prefill [system+user], plain decode. Prefills the sy, e23: reuse [system] cache c0, prefill [user], plain decode, trim back to sys_len (+14 more)

### Community 5 - "PLD Benchmark Harness"
Cohesion: 0.15
Nodes (19): log_ledger(), main(), match_prefix_frac(), med(), resolve(), run_workload(), hybrid_generate(), main() (+11 more)

### Community 6 - "Guardrails & Quality Gate"
Cohesion: 0.20
Nodes (12): Guardrails, Effective tok/s (headline metric), Fast Track (KL < 1%), Lossless Track (KL ~ 0 vs bf16), 16GB Memory Budget (~10-11GB weights), Quality Gate (KL gate), This-Machine-Only Scope (reject portability), Auto-Resume Across 5-Hour Usage Windows (+4 more)

### Community 7 - "Core Bench Harness"
Cohesion: 0.27
Nodes (10): main(), resolve(), load_prompts(), main(), _now(), peak_mem_gb(), Return a single prompt string sized to roughly `context_tokens` by repetition., One generation. Returns dict of measured quantities using wall-clock for honesty (+2 more)

### Community 8 - "M4 Hardware & Sysinfo"
Cohesion: 0.22
Nodes (10): harness/sysinfo.py, Bandwidth Law (decode tok/s), Optimize the Weakest Machine On Purpose, ~100 GB/s Achievable Bandwidth, Apple M4 SoC (base), Hardware Ground-Truth, 16-core Neural Engine (ANE), SME/SME2 (CPU) (+2 more)

### Community 9 - "Multi-turn Reuse Benchmark"
Cohesion: 0.38
Nodes (9): main(), match_prefix(), _plain_decode(), _prefill_into(), Cache holds committed[:-1], cur=committed[-1]. Decode gen tokens. Returns gen_id, Stateful turn on a GROWING cache. cache holds committed[:-1], cur=committed[-1]., Stateless turn: fresh cache, full prefill full_ids[:-1], decode gen. full_ids =, turn_stateful() (+1 more)

### Community 10 - "Experiment Ledger"
Cohesion: 0.39
Nodes (7): cmd_export(), cmd_init(), cmd_leaderboard(), cmd_log(), cmd_stack(), cmd_status(), conn()

### Community 11 - "KV-Quant Experiment"
Cohesion: 0.47
Nodes (4): bench(), log(), main(), # NOTE: this compares the model weights, not the KV path. KV-quant quality is be

### Community 12 - "Prompt-Cache Reuse (e23)"
Cohesion: 0.53
Nodes (5): aligned_step(), main(), Prefill chunk size for the shared prefix, capped at `cap`. BIT-EXACTNESS require, Add ctx_ids to cache c (prefill) then greedy-decode `gen` tokens. Returns (gen_i, _run_request()

### Community 13 - "KL Quality Gate"
Cohesion: 0.53
Nodes (5): kl_topk_agreement(), load_prompts(), logits_for(), main(), Mean KL(ref || cand) over positions, plus top-1 agreement rate. CPU-side via lis

### Community 14 - "Experiment Template"
Cohesion: 0.53
Nodes (5): bench(), log(), main(), quality(), Run bench.py and return the parsed JSON dict (median effective tok/s, etc.).

### Community 15 - "Auto-Resume Wrapper"
Cohesion: 0.60
Nodes (3): detect_usage_limit(), write_state(), run_agent.sh script

### Community 16 - "Sysinfo Probe"
Cohesion: 0.90
Nodes (4): gpu_core_count(), main(), sh(), sysctl()

### Community 18 - "KV Quality Check"
Cohesion: 0.67
Nodes (3): greedy_tokens(), main(), Greedy-decode `gen` tokens, return the list of generated token ids.

### Community 19 - "Draft-SD Benchmark"
Cohesion: 0.67
Nodes (3): main(), One generation via mlx-lm stream_generate. Returns effective/decode tok/s + acce, run_stream()

## Knowledge Gaps
- **48 isolated node(s):** `power.sh script`, `profile_gpu.sh script`, `run_baselines.sh script`, `setup.sh script`, `verify_env.sh script` (+43 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Optimization Catalog` connect `Hardware Bound Analysis & Speculation` to `Mission & Operating Manual`?**
  _High betweenness centrality (0.024) - this node is a cross-community bridge._
- **Why does `Optimization Catalog (catalog.yaml)` connect `Optimization Catalog & Runtime Recon` to `Findings & Speculative-Decode Keepers`?**
  _High betweenness centrality (0.023) - this node is a cross-community bridge._
- **Why does `Agent Operating Manual (CLAUDE.md)` connect `Mission & Operating Manual` to `M4 Hardware & Sysinfo`, `Hardware Bound Analysis & Speculation`?**
  _High betweenness centrality (0.020) - this node is a cross-community bridge._
- **What connects `Return a single prompt string sized to roughly `context_tokens` by repetition.`, `One generation. Returns dict of measured quantities using wall-clock for honesty`, `Prefill chunk size for the shared prefix, capped at `cap`. BIT-EXACTNESS require` to the rest of the system?**
  _75 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `Mission & Operating Manual` be split into smaller, more focused modules?**
  _Cohesion score 0.07878787878787878 - nodes in this community are weakly interconnected._
- **Should `Optimization Catalog & Runtime Recon` be split into smaller, more focused modules?**
  _Cohesion score 0.06312292358803986 - nodes in this community are weakly interconnected._
- **Should `Hardware Bound Analysis & Speculation` be split into smaller, more focused modules?**
  _Cohesion score 0.06387921022067364 - nodes in this community are weakly interconnected._