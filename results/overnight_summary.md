# Overnight summary — answer check (graph v2), 10–11 December 2026

Command: `python -m graph.anytime_search --mode answer-check --use-notes --answer-models main`
(Qwen 27B answers from a **300-token** searched memory; gpt-oss-120b judges.)
Run with the `memory-harness` conda env (`python` is not on the PATH here).

## Result in one line

**Target not reached.** "Correct when evidence in memory" went from **47.9% → 63.9%** on conv-42. The
gain held on a second conversation (conv-48: **50.8% → 69.0%**). The 75% target is blocked by
multi-hop questions. Without them, both conversations are at **77–78%**.

## Final numbers (baseline = commit d0dfc90, final = this commit)

| Conversation | Correct if evidence in memory | Overall correct | Evidence in memory | Oldest third | Newest third | Age gap |
|---|---|---|---|---|---|---|
| conv-42 baseline | 47.9% | 30.7% | 58.8% | 22.2% | 37.7% | +15.5 |
| **conv-42 final** | **63.9%** | **43.7%** | **61.3%** | 31.9% | 54.7% | +22.8 |
| conv-48 baseline | 50.8% | 33.0% | 63.9% | 28.6% | 35.1% | +6.5 |
| **conv-48 final** (confirmation, not tuned on) | **69.0%** | **49.2%** | **66.0%** | **53.2%** | 43.9% | **−9.4** |

Breakdowns for the final setting:

- **Without multi-hop** questions, "correct if evidence in memory" is **78.1%** (conv-42) and **77.1%** (conv-48).
- When **all** of a question's evidence turns are in memory (new column), the model is correct
  **74.2%** (conv-42, from v9) and **81.6%** (conv-48) of the time.
- **Multi-hop** stays low: 3/26 (conv-42) and 3/17 (conv-48). The judge (the LongMemEval rule) says
  "a subset of the answer → wrong". Counting and list answers therefore need *every* evidence turn,
  but "evidence in memory" counts a question as covered when just one of its evidence turns is there.

## What this means for the main goal (recall that does not depend on age)

- **The search is already age-blind.** Evidence is found as often for the oldest third as for the newest
  (conv-42 final: 62% / 64% / 57% for oldest / middle / newest).
- **The conv-42 "age gap" is mostly a question-type effect, not forgetting.** A question's age is set by
  its oldest evidence turn, so multi-hop questions (spread over the whole chat) fall in the "oldest
  third": 25 of 37 there, 1 in the newest. On conv-48, with fewer multi-hop questions, the oldest third
  now scores *higher* than the newest (53.2% vs 43.9%).
- So the remaining problem for "infinite" memory is **gathering every scattered fact into 300 tokens**,
  not finding old facts.

## What changed in the code (kept)

1. **Answer prompt** (`graph/answer_checker.py`): read every piece; list every matching item; count
   events for "how many"; give a reasoned guess for "might/would" questions; dates written as
   "the Friday before 23 January 2022" instead of working out the calendar day; "I don't know" only when
   no piece is about the question. → 47.9% → 57.3%
2. **Shorter image captions** in memory (`[shares an image: a photo of X]` → `[photo: X]`); captions are
   kept because some hold answers (for example "Sunset"). → 60.7%
3. **Gap filling when packing**: a piece that does not fit is skipped and smaller pieces still fill the
   budget (`ANYTIME_PACK_FILL_GAPS`). → 61.0%
4. **Think first** (`ANSWER_CHECK_THINK_FIRST`): this Qwen model on Groq ignores the reasoning settings
   (tested: `reasoning_effort` and `reasoning_format` return no thinking). So the model first writes the
   FACTS it uses, then `FINAL ANSWER:`; only the final answer is judged. "I don't know" answers with
   evidence in memory: 23 → 4. → 62.7%
5. **Focused memory** (`ANYTIME_FOCUS_*`): the top 3 search hits stay whole; later hits keep only their
   up-to-3 sentences closest in meaning to the question (sentence vectors are made once per
   conversation and cached). About 10 pieces now fit in 300 tokens instead of about 6. → **63.9%**
6. **New report column** (reporting only; the target metric is unchanged): "ALL evidence turns in memory"
   and accuracy on those questions.

## Tried and not kept (all on conv-42; settings remain in `config.py`, off)

| Try | Correct if in | Evidence in memory | Why it lost |
|---|---|---|---|
| v3: focus every piece (2 sentences) | 45.1% | 66.8% | cuts lost context, such as the "last week" that dates an event |
| v7: top 3 whole + notes for the rest | 56.2% | **68.8%** | best coverage (all evidence 56.8% vs 46.2%), but notes drop details and relative times ("last week" becomes the session date) |
| v8: top 3 whole + 1 best sentence | 57.0% | 64.3% | too little context per piece |
| v9: top 5 whole + notes | 58.5% | 61.8% | less coverage, no accuracy gain |
| Cap on pieces per session (offline coverage check) | — | lower | best hits are not the problem; the cap only removes good pieces |

Rerunning v6 gave identical answers (temperature 0), so changes are not run-to-run noise. With about
120 questions, though, a 1–3 point difference is within sampling error. The conv-48 check is the
stronger evidence.

## Recommended next step (to reach 75%)

The search already ranks 107 of 131 multi-hop evidence turns of conv-42 in its top 60 (median rank 6).
Only 43 fit in 300 tokens. Notes fit more of them (58) but lose details. The most promising fix is
**better notes**: have the note extractor keep the original time phrase ("last week", "last Friday")
and the concrete items (names, titles, numbers). Then use the v7-style mixed memory (top turns
whole + notes). That would combine v7's coverage with v6's answer quality.

## Notes on the run

- `claude/graph_v2_status_and_handoff.md` was not on this machine, so the work started from the repo
  and the command.
- conv-48 needed notes and reworded questions first (`--mode probe-check --use-notes
  --conversation-index 0`). Its baseline was run on an untouched copy of commit d0dfc90.
- Every run's answers and logs are in `results/answer_check_runs/` (local only: `results/` is
  gitignored; only this summary is committed).
- **Watch out:** the answer-check records file name does not include the new settings (focus, think
  first, gap filling). A rerun reuses any saved answers in
  `results/graph/anytime_search/…_answer_check_….json`. Move or delete that file before comparing
  settings (that is what was done for every run here).
- `ANSWER_CHECK_MAX_OUTPUT_TOKENS` was raised from 256 to 512 so the small model has room for the
  FACTS lines. The main model was not affected; the small model was not rerun tonight.
