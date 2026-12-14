# Triplet Graph RAG Harness (branch `triplet-graph-rag`)

A memory harness that lets a language model answer questions about a very long
past conversation while reading only a small memory.

Every chat line is turned into small facts called **triplets** (subject, relation,
object), for example `karim | allergic to | peanuts`. The triplets form a
**knowledge graph**. For a question, the harness takes the `k` triplets closest by
meaning, walks `radius` steps around them to collect the **region** (at most
`max_fact` triplets), and gives the answer model each triplet with its original
chat line. **Plain RAG** (the `k` closest chat lines, no graph) is the baseline.
This is the method of the original notebook (G_rag_DMR.ipynb), with the same parameters.

This branch starts clean and grows **step by step**. Every run says where each
wrong answer went wrong (extraction, search or answer), so the next step fixes
only that part and is measured against the last result.

## Folder structure

```
config.py                    all default settings
data/                        benchmark loaders, the toy chat, development/test splits
memory/                      triplet extraction, the graph search, plain search, memory text
harness/                     Groq client (key switching), answer model, judge model
experiments/                 one script per step (step1_triplet_rag.py, ...)
results/                     saved answers, tables, failure lists, triplet cache (not committed)
```

## Setup

```bash
conda env create -f environment.yml
conda activate memory-harness
```

Put your Groq keys in a `.env` file in the project folder (never committed):

```
GROQ_API_KEY_1=...
GROQ_API_KEY_2=...
```

When a key reaches its daily limit, the client switches to the next key by
itself; on a per-minute limit it moves to a free key and comes back later. When
every key is used up, the run stops cleanly and the same command continues it later.

Download the benchmarks:

```bash
python -m data.load_dmr
python -m data.load_longmemeval
```

## Step 1: check each part by itself (toy chat, few calls)

```bash
python -m memory.triplet_extractor      # 1a: triplets per line
python -m memory.triplet_graph          # 1b: graph region per question
python -m memory.plain_search           # 1c: plain search per question (no Groq calls)
python -m harness.answer_model          # 1d: answers from memory
python -m harness.judge_model           # judge try-out (4 calls)
```

## Step 1: the full run

```bash
python -m experiments.step1_triplet_rag \
    --benchmark toy \
    --show-memory

python -m experiments.step1_triplet_rag \
    --benchmark dmr \
    --questions 0 \
    --k 5 \
    --radius 1 \
    --max-fact 200 \
    --plain-k 4

python -m experiments.step1_triplet_rag \
    --benchmark longmemeval_s \
    --questions 10
```

Measure only the search (does the context hold the answer?), with no answer model:

```bash
python -m experiments.step1_triplet_rag \
    --benchmark dmr \
    --questions 0 \
    --search-only
```

Results go to `results/step1/<setting name>/`: `records.jsonl`, `tables.txt`,
`contexts.txt` (question, context, source lines and answer for every question),
`search_misses.txt` (the context did NOT hold the answer: fix these first) and
`answer_misses.txt` (the context held the answer, but the answer was wrong).

## Progress

- [ ] Step 1: triplet graph RAG vs plain RAG on DMR and LongMemEval-S (scaling, failure steps)
