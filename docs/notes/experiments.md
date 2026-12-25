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
- Second session, 10:33 to 11:18 PST (the key's limit was raised): Jev 1.16 finished, 140,620
  answers, $4.07. GPT-6 Luna stopped at 113,607 ($12.19) because the kit, on resuming, retries
  failures first and gives up after five in a row, and refusals fail every time. Gemini reached
  32,920 ($7.28). The runner now sends only open rows and never repeats a final failure.
- GPT-6 Luna answers some questions with "refusal" (158 so far, 0.1%). Google's API rejects rows
  whose state is an empty string (Humicroedit, iSarcasmEval, GPQA Diamond: 3,226 rows) and 7
  BFCL-tool-selection rows with long question names. Both are left unanswered, not altered.
- Third session, 11:21 to 13:01 PST: GPT-6 Luna finished with 140,435 answers ($14.13; 185
  refusals) and Gemini with 135,819 ($12.90; 2,310 rows sent and rejected, the rest of its missing
  rows never sent). Stopped with HTTP 402 when the OpenRouter account ran out of credit ($50 bought,
  shared with other keys), not at the key's limit. Kept 116,858 answers from Microsoft ($5.42) and
  85,452 from Liquid ($4.16). $40.68 spent in all. Three Microsoft rows are too large for its API
  (HTTP 413), which now counts as final.
- Correction: Google was seen to reject only empty states and names over 64 characters. The runner
  also held back all 1,565 ACOS rows because their question names contain `#`; they were never sent.
  The filter is fixed, and they go to Gemini in the next session. Of iSarcasmEval's 4,600 rows only
  400 have an empty state, so Gemini keeps a score there.
- Estimate for the rest: Microsoft $6.03 and Liquid $5.31 in all, so about $1.76 more. Solar
  ($10.11) now fits under the $58 cap too.
- Fourth session, 19:52 to 20:03 PST, after $20 of credit was added: Microsoft finished with 140,617
  answers ($5.93; three rows too large). Gemini was sent ACOS: all 120 requests were rejected (HTTP
  400), so the first filter was right about `#` in question names, and Gemini has no ACOS score.
  That failure stopped the other models too; a failed model no longer does.
- Solar's API takes at most 26 options per question (HTTP 422). That leaves out all of BANKING77,
  API-Bank, CLINC150+OOS and POP909-CL, and part of ChessBench. Those rows are not sent, and don't
  count toward the 95% a run must answer.
- Fifth session, from 20:07 PST: Solar in 24 shards and the rest of Liquid.
- Finished 23:15 PST: Liquid with 140,620 answers ($5.11) and Solar with 126,120 ($12.12, over its
  $10.11 estimate: it counts more tokens than Jev 1.14). Solar's other 14,500 rows have more than
  26 options.
- Final cost: $54.26 by the runner's count (Jev 1.16 $4.07, GPT-6 Luna $14.13, Gemini $12.90,
  Microsoft $5.93, Liquid $5.11, Solar $12.12), and $55.58 by the OpenRouter key's own usage. Both
  are under the $58 cap.
