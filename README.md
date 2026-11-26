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

Create a file called `.env` in the project folder with one line.
Put all your keys on that line, separated by commas, with no spaces:

```
GROQ_API_KEYS=key1,key2,key3
```

The `.env` file is listed in `.gitignore`, so it is never uploaded to GitHub.
The code reads the keys from this file. It never prints the keys, only the key number
(for example: `switched to key 7 of 29`).

### 3. On Kaggle

Install the two libraries in a notebook cell or terminal:

```bash
pip install groq python-dotenv tqdm requests
```

Then add the `.env` file the same way.

### 4. Download the benchmarks and make the splits

```bash
python -m data.download_benchmarks
python -m data.make_splits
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
