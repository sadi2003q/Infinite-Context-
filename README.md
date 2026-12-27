# Graph RAG Harness (branch `triplet-graph-rag`)

The graph RAG from the notebook `G_rag_DMR.ipynb`, run from the terminal on
benchmarks, with Groq models and automatic API-key switching.

Every chat line becomes facts called **triplets** (subject, relation, object), for
example `karim | allergic to | peanuts`. The triplets form a **knowledge graph**.
For a question, `search_fact` finds the `k` closest facts by meaning, `expend`
walks `radius` steps around them to collect the **region** (at most `max_fact`
facts), and the answer model reads each fact with its source line.
**Plain RAG** (the `k` closest chat lines, no graph) is the baseline.

## Folder structure

```
config.py                          all default settings
data/dmr/dmr.py                    load_dmr(split): downloads if missing, formats, returns DMR
data/longmemeval/longmemeval.py    load_longmemeval(split): the same for LongMemEval-S
data/locomo/locomo.py              load_locomo(split): the same for LoCoMo (3 dev / 7 test chats)
data/toy/toy.py                    load_toy(): the notebook's 10-line chat
harness/groq_client.py             every Groq call, with automatic key switching
harness/judge_model.py             the judge: is the answer correct? is the answer in the context?
graphrag/triplet_maker.py          Triplet, TripletList and the extraction loop (LangChain structured output)
graphrag/embedding.py              the embedding model
graphrag/graph_builder.py          clean, aliases, build_graph, draw_graph
graphrag/graph_search.py           search_fact, expend
graphrag/llm_call.py               ask_llm, graph_rag, plain_rag
graphrag/run.py                    the running file (minimal)
graphrag/run_log.py                after the search: judge checks, saving, tables, readable files
graphrag/run.ipynb                 LoCoMo, step by step: run one cell, look at the result, go on
graph_nature/                      what a graph keeps or loses from text: story, planted cases, graph_format_check.ipynb
results/                           saved triplets, graph pictures and run results (not committed)
```

## Setup

```bash
conda env update -f environment.yml
conda activate memory-harness
```

Put your Groq keys in a `.env` file in the project folder (never committed):

```
GROQ_API_KEY_1=...
GROQ_API_KEY_2=...
```

## Run step by step (notebook, LoCoMo)

Open `graphrag/run.ipynb` (Jupyter or VS Code, kernel = the `memory-harness` environment)
and run the cells from top to bottom. The Settings cell holds every number.

## Graph nature study (notebook)

Open `graph_nature/1_graph_format_check.ipynb` and run the cells from top to bottom.
Results are saved in `results/graph_nature/chapter_<number>/`.

`graph_nature/3_chapters_qwen_check.ipynb` does the same for all four chapters with Qwen 3.8 27B
and compares the chapters. Run cell 11 (a test with 8 calls) before cell 12 (about 2,208 calls).
Results are saved in `results/graph_nature/qwen3.8-27b/`.

Then open `graph_nature/2_new_information_check.ipynb`: it adds the 40 messages of `new_messages_v1.py`
to the Chapter 1 graphs with four methods and checks every change.
Results are saved in `results/graph_nature/new_information/`.

## Run from the terminal

```bash
# The notebook's toy chat, saving graph pictures
python -m graphrag.run \
    --benchmark toy \
    --draw

# DMR, all 100 development chats, search only (does the context hold the answer?)
python -m graphrag.run \
    --benchmark dmr \
    --questions 0 \
    --search-only

# DMR with answers, the notebook's parameters
python -m graphrag.run \
    --benchmark dmr \
    --questions 0 \
    --k 5 \
    --radius 1 \
    --max-fact 200 \
    --plain-k 4
```

Each result is one of: `correct`, `answer_miss` (the answer was in the context
but the model got it wrong), `search_miss` (the answer was not in the context).

Results go to `results/runs/<run name>/graph/` and `.../plain/`: `contexts.txt`
(every question with its search facts, context and answer), `search_misses.txt`,
`answer_misses.txt`, `tables.txt` and `records.jsonl`. Triplets are saved per chat in `results/triplets/`, so a rerun
makes no extraction calls.
