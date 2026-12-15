"""
Default settings for the graph RAG harness, all in one place.

Every script reads its default values from this file. Terminal arguments
(argparse) override them, for example:

    python -m graphrag.run --benchmark dmr --radius 2

To print all current settings, run:

    python config.py
"""

from pathlib import Path


# ------------------------------------------------------------------
# Folder paths
# ------------------------------------------------------------------
# All paths are built from the folder that holds this file, so the same code
# works on any machine (Mac or Ubuntu server).
PROJECT_ROOT_FOLDER = Path(__file__).resolve().parent

# Benchmark files and the development/test splits.
DATA_FOLDER = PROJECT_ROOT_FOLDER / "data"

# Saved answers, tables, failure lists and the triplet cache.
RESULTS_FOLDER = PROJECT_ROOT_FOLDER / "results"

# The file that holds the Groq API keys (never committed to GitHub).
ENV_FILE_PATH = PROJECT_ROOT_FOLDER / ".env"


# ------------------------------------------------------------------
# Groq API keys (read by harness/groq_client.py)
# ------------------------------------------------------------------
# Every key is one line in the .env file, numbered from 1:
#     GROQ_API_KEY_1=...
#     GROQ_API_KEY_2=...
GROQ_API_KEY_PREFIX = "GROQ_API_KEY_"


# ------------------------------------------------------------------
# Models
# ------------------------------------------------------------------
# Main model: answers the question from the memory found by search.
MAIN_MODEL_NAME = "qwen/qwen3.8-27b"

# Helper model: extracts the triplets from the chat lines.
HELPER_MODEL_NAME = "openai/gpt-oss-20b"

# 0.0 = least random, so repeated runs are as similar as possible.
MAIN_MODEL_TEMPERATURE = 0.0
HELPER_MODEL_TEMPERATURE = 0.0

# The most tokens a model may write in one answer.
# (A token is a small piece of text, about three quarters of a word.)
MAIN_MODEL_MAX_OUTPUT_TOKENS = 1024
HELPER_MODEL_MAX_OUTPUT_TOKENS = 4096

# Extra settings sent to Groq with every call.
# gpt-oss models think before answering; "low" keeps that short, which saves tokens.
MAIN_MODEL_EXTRA_SETTINGS = {}
HELPER_MODEL_EXTRA_SETTINGS = {"reasoning_effort": "low"}


# ------------------------------------------------------------------
# Groq limits and retries (used by harness/groq_client.py)
# ------------------------------------------------------------------
# How long to wait for one answer from Groq before giving up on it.
REQUEST_TIMEOUT_SECONDS = 120

# Per-minute limit: Groq usually says how long to wait. If not, wait this long.
DEFAULT_PER_MINUTE_WAIT_SECONDS = 20

# A small extra wait added on top of Groq's suggested wait, to be safe.
EXTRA_WAIT_SECONDS = 1

# How many per-minute limits in a row one key may hit before it is treated
# as used up for today.
MAX_PER_MINUTE_RETRIES_PER_KEY = 5

# What to do when a key hits a PER-MINUTE limit:
#   "rotate" - move at once to the next free key, come back when its wait is over
#              (fast when the keys come from different Groq accounts).
#   "wait"   - wait on the same key for the time Groq asks for.
PER_MINUTE_LIMIT_ACTION = "rotate"

# Short network or server errors: retry this many times, waiting 5 s, 10 s, 20 s.
MAX_NETWORK_ERROR_RETRIES = 3
NETWORK_ERROR_FIRST_WAIT_SECONDS = 5


# ------------------------------------------------------------------
# Judge model (harness/judge_model.py)
# ------------------------------------------------------------------
# Decides whether an answer is correct, with the official LongMemEval judge
# prompts. A different model from the main and helper models, so judging does
# not use up their daily key budget (Groq counts daily limits per model).
JUDGE_MODEL_NAME = "openai/gpt-oss-120b"
JUDGE_MODEL_TEMPERATURE = 0.0
JUDGE_MODEL_MAX_OUTPUT_TOKENS = 1024
JUDGE_MODEL_EXTRA_SETTINGS = {"reasoning_effort": "low"}


# ------------------------------------------------------------------
# Benchmarks (data/)
# ------------------------------------------------------------------
# How long to wait for the download server to answer.
DOWNLOAD_TIMEOUT_SECONDS = 60

# DMR = Deep Memory Retrieval, from the MemGPT paper (Packer et al., 2023): 500
# chats between two people, each with one "do you remember...?" question.
# Licence: Apache-2.0.
DMR_DOWNLOAD_URL = (
    "https://huggingface.co/datasets/MemGPT/MSC-Self-Instruct"
    "/resolve/main/msc_self_instruct.jsonl"
)
DMR_FOLDER = DATA_FOLDER / "dmr"
DMR_RAW_FILE = DMR_FOLDER / "raw_dmr_msc_self_instruct.jsonl"

# How many of the 500 DMR chats go to the development split (the rest = test).
DMR_DEV_CONVERSATION_COUNT = 100

# LongMemEval-S, cleaned version (September 2025) from the authors: 500 chats of
# about 115,000 tokens each, one question per chat.
LONGMEMEVAL_S_DOWNLOAD_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"
    "/resolve/main/longmemeval_s_cleaned.json"
)
LONGMEMEVAL_FOLDER = DATA_FOLDER / "longmemeval"
LONGMEMEVAL_S_RAW_FILE = LONGMEMEVAL_FOLDER / "raw_longmemeval_s_cleaned.json"

# LoCoMo: 10 long chats between two people (about 600 lines each), each with
# about 200 questions. Licence: CC BY-NC 4.0.
LOCOMO_DOWNLOAD_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_FOLDER = DATA_FOLDER / "locomo"
LOCOMO_RAW_FILE = LOCOMO_FOLDER / "raw_locomo10.json"

# Category 5 ("adversarial") questions have no answer in the chat; most papers
# leave them out, and so do we.
LOCOMO_SKIP_ADVERSARIAL = True

# Share of each LongMemEval question type that goes to development (used only
# when data/longmemeval/longmemeval_s_split_ids.json is missing; that file keeps
# the same split as the main project).
LONGMEMEVAL_DEV_SHARE = 0.3


# ------------------------------------------------------------------
# Graph RAG (graphrag/), the same settings as the notebook G_rag_DMR.ipynb
# ------------------------------------------------------------------
# Triplet maker (graphrag/triplet_maker.py): which model extracts the triplets,
# "helper" (HELPER_MODEL_NAME) or "main" (MAIN_MODEL_NAME).
TRIPLET_MODEL = "helper"

# How LangChain asks for the structured output: "function_calling" (default),
# "json_schema" or "json_mode".
TRIPLET_OUTPUT_METHOD = "function_calling"

# The most tokens one triplet reply may use. It must be set: without it Groq counts
# the model's largest possible reply against the per-minute token limit.
TRIPLET_MAX_OUTPUT_TOKENS = 1024

# The previous lines shown with each line, only to understand "he", "she", "it"
# (the notebook: conversation[max(0, i-3):i]).
TRIPLET_PREVIOUS_LINES = 3

# Saved triplets, one file per conversation, so a rerun makes no extraction calls.
TRIPLETS_FOLDER = RESULTS_FOLDER / "triplets"

# Embedding (graphrag/embedding.py): the notebook's model.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Graph search (graphrag/graph_search.py), the notebook's parameters:
# k = start facts in search_fact, radius and max_fact in expend.
GRAPH_RAG_K = 5
GRAPH_RAG_RADIUS = 1
GRAPH_RAG_MAX_FACT = 200

# Plain RAG (graphrag/llm_call.py): k closest chat lines.
PLAIN_RAG_K = 4

# Graph pictures (graphrag/graph_builder.py, --draw).
GRAPH_PICTURES_FOLDER = RESULTS_FOLDER / "graph_pictures"


# ------------------------------------------------------------------
# Experiment defaults
# ------------------------------------------------------------------
# "dev" (development) or "test". The test split is kept for the final result.
DEFAULT_SPLIT = "dev"

# How many questions a run uses by default (a fixed random sample; 0 = all).
DEFAULT_NUMBER_OF_QUESTIONS = 20


# Saved answers, tables and readable files of each run.
RUNS_FOLDER = RESULTS_FOLDER / "runs"

# Fixed random seed: the same splits and samples every time.
RANDOM_SEED = 42


# ------------------------------------------------------------------
# Showing paths in the terminal
# ------------------------------------------------------------------
def show_path(path):
    """Turn a path into short text, relative to the project folder.

    Args:
        path (str or pathlib.Path): Any file or folder path (it does not need to exist).

    Returns:
        str: The path relative to the project folder, with "/" between folders
            (for example "data/dmr/dmr_dev.jsonl"). A path outside the project
            folder is returned in full.

    Example:
        show_path(DMR_FOLDER / "dmr_dev.jsonl")  ->  "data/dmr/dmr_dev.jsonl"
    """
    full_path = Path(path).resolve()
    if not full_path.is_relative_to(PROJECT_ROOT_FOLDER):
        return str(full_path)
    return full_path.relative_to(PROJECT_ROOT_FOLDER).as_posix()


def print_all_settings():
    """Print every setting in this file (names in CAPITAL letters), one per line.

    Returns:
        None.

    Example:
        python config.py
    """
    for name, value in sorted(globals().items()):
        if name.isupper():
            if isinstance(value, Path):
                value = show_path(value)
            print(f"{name:<36} {value}")


if __name__ == "__main__":
    print_all_settings()
