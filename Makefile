# Base M4 inference lab — convenience targets. Run from the repo root.
# Most targets assume the venv exists (run `make setup` first).

SHELL := /bin/bash
PY := python
ACT := source .venv/bin/activate;

.PHONY: help setup models verify baseline status leaderboard report run resume clean-tmp ledger-init

help:
	@echo "Targets:"
	@echo "  make setup        - create venv, install deps, verify the machine is a base M4"
	@echo "  make models       - download the 4 target models (+ references for the KL gate)"
	@echo "  make verify       - quick env/GPU/claude health check before a run"
	@echo "  make baseline     - establish honest baselines (effective + decode-only) for all 4 models"
	@echo "  make run          - launch the autonomous agent with auto-resume (the 2-day run)"
	@echo "  make status       - ledger status + current best stack (safe to run anytime)"
	@echo "  make leaderboard  - kept optimizations ranked by measured gain"
	@echo "  make report       - print the shareable findings so far"
	@echo "  make clean-tmp    - remove results/tmp and _tmp benchmark scratch files"

setup:
	bash scripts/setup.sh

models:
	$(ACT) bash scripts/download_models.sh

verify:
	$(ACT) bash scripts/verify_env.sh

ledger-init:
	$(ACT) $(PY) runner/ledger.py init

# Honest baselines: effective AND decode-only, 3 contexts, >=3 runs w/ cooldowns, per model.
# Edit the model list / contexts here if your local repo ids differ.
baseline: ledger-init
	$(ACT) set -e; \
	for M in \
	  mlx-community/Llama-3.2-3B-Instruct-4bit \
	  mlx-community/Qwen3-4B-4bit \
	  mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
	  mlx-community/Qwen3-8B-4bit ; do \
	  for C in 256 2048 8192 ; do \
	    echo ">>> baseline $$M @ ctx $$C"; \
	    $(PY) harness/bench.py --model $$M --context $$C --gen 256 --runs 3 \
	      --workload essay --label "baseline" \
	      --out results/baselines/$$(echo $$M | tr '/' '_')_ctx$$C.json ; \
	  done ; \
	done; \
	echo "Baselines written to results/baselines/. Now do the bound analysis (docs/04) and begin the loop."

run:
	bash autoresume/run_agent.sh

resume: run   ## alias

status:
	$(ACT) $(PY) runner/ledger.py status

leaderboard:
	$(ACT) $(PY) runner/ledger.py leaderboard

report:
	@echo "===== state/SHAREABLE_FINDINGS.md ====="; cat state/SHAREABLE_FINDINGS.md; \
	echo ""; echo "===== ledger ====="; $(ACT) $(PY) runner/ledger.py status

clean-tmp:
	rm -f results/_tmp_* results/_e01_* results/_q_* results/bench_*.json 2>/dev/null || true
	rm -rf results/tmp/* 2>/dev/null || true
	@echo "cleaned scratch files (ledger + baselines preserved)"
