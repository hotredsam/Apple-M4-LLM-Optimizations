# Benchmark workloads

Fixed prompts across four categories so results are reproducible and so workload-sensitive
techniques (e.g., prompt-lookup speculative decoding) can be measured fairly:

- **chat** — open-ended explanation (low prompt/output overlap; speculative decoding gains small).
- **code** — code editing/refactor (high overlap; PLD/n-gram speculation shines).
- **rag** — answer grounded in provided context (high overlap; PLD shines; long prompt).
- **essay** — long-form generation (decode-dominated; good for steady-state decode tok/s).

`bench.py` pads the chosen prompt toward the requested `--context` length by repetition; the
real measured `prompt_tokens` is what gets recorded. Keep these prompts FIXED across the whole
project so deltas are attributable to the optimization, not the prompt. If you add categories,
add them here and in `bench.py`'s `--workload` choices.
