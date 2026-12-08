# Memory Harness: Recursive Language Model with Multilevel Weighted-Graph Memory

Researcher: Md. Adnan Abdullah Sadi (North South University)

## What this project is

This project builds a harness (the code that wraps around a language model) that gives
the model the illusion of infinite context. The input sent to the model stays the same
size every turn, while the memory behind it keeps growing and nothing is ever lost.

It starts from the Recursive Language Model (Zhang, Kraska, Khattab, MIT, NeurIPS 2026):

- The long conversation is kept in a Python environment, not in the prompt.
- A **main model** writes code to search that conversation.
- A **helper model** reads small chunks of text when the main model sends them.

On top of this, the project adds a memory with four levels:

| Level | Name | What it holds |
|---|---|---|
| Level 0 | User profile card | A short card (about 300 tokens) about the user. Always in the input. |
| Level 1 | Recent turns | The last few turns, word for word. Always in the input. |
| Level 2 | Typed notes and weighted graph | Dated notes (fact, preference, project, setup) linked in a graph. Searched with Personalized PageRank. |
| Level 3 | Full raw history | Every turn word for word. Never deleted. |

The unchanged original Recursive Language Model is the **baseline**. Every change is
measured against it and kept only if it helps.

## Models

| Role | Model | Where it runs |
|---|---|---|
| Main model | Qwen 27B | Groq |
| Helper model | gpt-oss-20b | Groq |
| Judge model (scores answers: correct or wrong) | gpt-oss-120b, with the official LongMemEval judge prompts | Groq |

## Folder structure

```
memory-harness/
  README.md          - this file
  environment.yml    - conda environment (name: memory-harness)
  config.py          - default settings in one place
  .env               - your Groq API keys (local only, never committed)
  data/              - benchmark files and the development/test splits
  memory/            - memory levels: profile card, notes, graph, raw history
  harness/           - main loop, models, tools, add-ons
  graph/             - graph memory (Phase 3): typed notes, weighted graph, test.py
  experiments/       - one script per phase (phase1_baseline.py, ...)
  results/           - saved scores, logs and tables
```

## Setup

### 1. Create the conda environment (first time only)

```bash
conda env create -f environment.yml
conda activate memory-harness
```

When a new library is added to `environment.yml`, update the environment with:

```bash
conda env update -f environment.yml --prune
```

### 2. Add your Groq API keys

Create a file called `.env` in the project folder, with one key per line, numbered from 1:

```
GROQ_API_KEY_1=your_first_key
GROQ_API_KEY_2=your_second_key
GROQ_API_KEY_3=your_third_key
```

The `.env` file is listed in `.gitignore`, so it is never uploaded to GitHub.
The code reads the keys from this file. It never prints the keys, only the key number
(for example: `switched to key 7 of 29`).

### 3. Download the benchmarks and make the splits

```bash
python -m data.download_benchmarks

python -m data.make_splits \
    --benchmarks longmemeval_s locomo \
    --seed 42
```

The first command downloads LongMemEval-S and LoCoMo into `data/`.
The second turns them into one common format and splits each into a development part
(used for every keep/remove decision) and a test part (used only once, at the end).
The large files are not committed; the small `data/*_split_ids.json` files are, so every
machine uses the same split.

## How to run

Every experiment is a Python script run from the terminal. All settings have defaults in
`config.py`, and terminal arguments override them. For example:

```bash
python -m experiments.phase1_baseline --split dev --runs 3
```

To see every argument of a script and what it does:

```bash
python -m experiments.phase1_baseline --help
```

### Scoring run with resume (Phase 1, Stage 5)

Answers 50 development questions, judges each answer, and records six measurements
(accuracy, time, tokens, calls, failures by type, input size). Every finished question is
saved at once, so if the run stops (Ctrl+C, keys used up), the same command continues it:

```bash
python -m experiments.phase1_stage5_scoring_run \
    --benchmark longmemeval_s \
    --questions 50
```

### Full baseline (Phase 1, Stage 6)

Answers every LongMemEval-S development question (150) with two methods, 3 runs each:

- **Plain model reference**: the main model alone, with as much of the most recent history
  as fits in the 6,000-token input budget, one call, no search.
- **Harness**: the Recursive Language Model method (main model + helper model), as in Stage 5.

The whole job is about 13 million main-model tokens (2 to 3 days of Groq keys). When the
keys run out, the run stops cleanly; run the same command again the next day to continue:

```bash
python -m experiments.phase1_baseline \
    --benchmark longmemeval_s \
    --runs 3
```

It ends with the combined table (average and spread across the 3 runs) in
`results/phase1_baseline_longmemeval_s_dev_combined_table.txt`. To rebuild only the table
from the saved answers (no model calls), add `--table-only`; to include unfinished runs, add
`--include-partial`. To see how much history the plain model gets (no model calls):

```bash
python -m harness.plain_model \
    --number-of-questions 5
```

### Graph memory test (Phase 3, branch graph-memory)

The pipeline runs four parts in order: Part 1 makes the notes (Stage 1), Part 2
checks which notes are new and which are now OLD (Stage 2), Part 3 builds the
weighted graph (Stage 3, no model calls), Part 4 labels every link, for example
Melanie -> owns -> Max (Stage 3, borrowed idea 3), Part 5 writes an Obsidian-style
HTML picture of the graph to open in a browser (Stage 3, no model calls).

On a small hand-written chat with 2 updates:

```bash
python -m graph.test \
    --source sample
```

On the first 40 turns of one LoCoMo development conversation (notes and the
outdated check are saved, so a rerun costs nothing):

```bash
python -m graph.test \
    --source locomo \
    --conversation-index 0 \
    --turns 40
```

On one LongMemEval-S development conversation (same parts, saved and reused the same way):

```bash
python -m graph.test \
    --source longmemeval_conversation \
    --conversation-index 0 \
    --turns 0
```

Use `--part notes`, `--part outdated`, `--part graph`, `--part labels` or `--part picture`
to run one part only.
Part 4 also writes `results/graph/label_check_*.csv` for the hand check of the labels
(write yes or no in its `correct` column).
`--part graph` uses the saved checked notes, so graph settings can be tried for free:

```bash
python -m graph.test \
    --source locomo \
    --turns 40 \
    --part graph \
    --link-weight-counts turns \
    --half-life-days 30 \
    --old-note-factor 0
```

The Stage 2 result, on the LongMemEval knowledge-update development questions:

```bash
python -m graph.test \
    --source longmemeval \
    --compare-with shared_mentions
```

Use `--compare-with all_notes` to compare without borrowed idea 2, `--questions 5` for a
quick try, `--show-pairs` to see each OLD note and its replacement, and `--verbose` to see
every function's steps. Everything is saved in `results/graph/`.

LoCoMo-Plus (Stage 5b): an old "cue" is placed inside LoCoMo conv-42, and a new
"trigger" message shares few or no words with it. Does the search still read the cue?

```bash
python -m data.download_benchmarks \
    --benchmarks locomo_plus

python -m data.load_locomo_plus

python -m graph.test \
    --source locomo_plus \
    --part notes

python -m graph.test \
    --source locomo_plus \
    --part ladder
```

The first two commands download LoCoMo-Plus and make its split (200 development,
201 test samples). `--part notes` makes notes for the cue turns only (about 2 helper
calls per sample; conv-42's saved notes are reused). `--part ladder` makes no model calls.

The ladder (any source) also has meaning-based rungs 8 to 14: a small local embedding
model (`sentence-transformers/all-MiniLM-L6-v2`, no API keys) finds notes and starting
nodes by meaning, not only by shared words. It needs one new library:

```bash
conda env update -f environment.yml --prune
```

Rungs 12 to 14 merge the meaning search with a graph: 12 = the name graph re-ranks the
meaning search's best notes; 13 = a short walk over notes linked by meaning; 14 = the same
walk with shared-topic links too.

Add `--skip-meaning` to run the ladder without rungs 8 to 14.

The reply test (Stage 6b, 2 Groq calls per sample): the main model replies to each new
message from memory, and the judge says whether the reply uses the old cue:

```bash
python -m graph.test \
    --source locomo_plus \
    --part answer \
    --search meaning \
    --max-opened-turns 25 \
    --window 0 \
    --runs 1
```

`--reply-context recent` (last turns only), `evidence` (the cue itself: the upper limit) and
`none` (no memory: the lower limit) give the reference rows. The ladder table separates
"Opened" hits (the search pointed at the evidence turn) from "Window" hits (the evidence
was read only because it sits next to an opened turn).

To print the current default settings:

```bash
python config.py
```

## Progress

- [ ] Phase 1: Recursive Language Model baseline with Groq models
- [ ] Phase 2: Level 3 raw history and flat search
- [ ] Phase 3: Level 2 typed notes and weighted graph
- [ ] Phase 4: Level 0 profile card, Level 1 recent turns and personal context
- [ ] Phase 5: Reliability add-ons
- [ ] Phase 6: Satisfaction study and limit tests
- [ ] Phase 7: Final test-split run and writing
