# Paid run log

## 2026-12-24: hosted models through OpenRouter, for 0.5

- Command: `uv run python scripts/run_new_local_models.py --budget 58 --models jev116 gpt6lunadec
  geminidec2 msdecision11 liquidd13ultra solardecide`
- 140,620 requests per model on edition 0.3 of the public suite, resumable, in
  `~/data/decision-index/runs-2026-12`, merged into `data/local_runs_new/` (never published).
- Worst case: Jev 1.16 $4.24, GPT-6 Luna $20.21, Gemini Decision 2 $20.21, Microsoft Decision 1.1
  $8.49, together $53.16. Liquid ($8.49) and Solar ($10.11) run only if they still fit. Hard stop
  at $58.
- Smoke test: 5 requests per model, all answered with probabilities, under $0.001 in all. Nemotron
  3.5 Decision (free) returned HTTP 400 and is left out until that is understood.
- First session, 09:43 to 10:10 PST: stopped when the OpenRouter key's own $10 limit ran out. Kept
  49,301 answers from Jev 1.16 ($2.39) and 32,786 from GPT-6 Luna ($6.38), $8.77 in all. The runner
  went on sending refused requests; it now stops on refusals and merges only complete runs. The
  refused rows (HTTP 403, no answer, no charge) were dropped from the work files.
- Estimate for the rest, from Jev 1.14's tokens on each row left: Jev 1.16 $4.18, GPT-6 Luna $14.24,
  Gemini $20.21, Microsoft $8.49 and Liquid $8.49 in all, $55.61 with what is spent. Solar
  doesn't fit.
