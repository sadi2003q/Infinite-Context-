"""
Default settings for the triplet graph RAG harness, all in one place.

Every script reads its default values from this file. Terminal arguments
(argparse) override them, for example:

    python -m experiments.step1_triplet_rag --benchmark dmr --budget 300

To print all current settings, run:

    python config.py

How this branch grows: one step at a time. When a run shows a gap (for example
"the search missed the evidence"), only the part responsible is changed, the
change is measured against the last result, and a new setting is added here
only when a step needs it.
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
DMR_RAW_FILE = DATA_FOLDER / "raw_dmr_msc_self_instruct.jsonl"

# How many of the 500 DMR chats go to the development split (the rest = test).
DMR_DEV_CONVERSATION_COUNT = 100

# LongMemEval-S, cleaned version (September 2025) from the authors: 500 chats of
# about 115,000 tokens each, one question per chat.
LONGMEMEVAL_S_DOWNLOAD_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"
    "/resolve/main/longmemeval_s_cleaned.json"
)
LONGMEMEVAL_S_RAW_FILE = DATA_FOLDER / "raw_longmemeval_s_cleaned.json"

# Share of each LongMemEval question type that goes to development (used only
# when data/longmemeval_s_split_ids.json is missing; that file keeps the same
# split as the main project).
LONGMEMEVAL_DEV_SHARE = 0.3


# ------------------------------------------------------------------
# Step 1: triplet extraction (memory/triplet_extractor.py)
# ------------------------------------------------------------------
# A triplet is one fact in three parts: (subject, relation, object),
# for example ("karim", "allergic to", "peanuts").

# Which model extracts: "helper" (HELPER_MODEL_NAME) or "main" (MAIN_MODEL_NAME).
TRIPLET_EXTRACTION_MODEL = "helper"

# Lines are sent in groups: one model call per group, never crossing a session,
# at most this many characters (about 1,500 tokens).
TRIPLET_GROUP_MAX_CHARACTERS = 6000

# A very long line (for example a long assistant answer) is cut to this many
# characters for extraction only. The answer model still reads the full line.
TRIPLET_LINE_MAX_CHARACTERS = 2000

# How many lines before a group are shown, only to understand "he", "she", "it".
TRIPLET_CONTEXT_LINES_BEFORE = 3

# Change this number when the extraction prompt changes, so triplets made with
# the old prompt are not reused from the cache.
TRIPLET_PROMPT_VERSION = 1


# ------------------------------------------------------------------
# Step 1: meaning search (memory/embedder.py)
# ------------------------------------------------------------------
# The embedding model turns a text into numbers so that texts with similar
# MEANING get similar numbers. Runs on this computer (no Groq calls).
EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDING_BATCH_SIZE = 64


# ------------------------------------------------------------------
# Step 1: graph search (memory/triplet_graph.py)
# ------------------------------------------------------------------
# Start: the triplets closest to the question by meaning.
GRAPH_START_TRIPLETS = 10

# How many graph steps to walk from the start triplets (0 = no walk).
GRAPH_WALK_STEPS = 1

# From each node, at most this many neighbour triplets are added (the ones
# closest to the question). Without a cap, one popular node could add hundreds.
GRAPH_TRIPLETS_PER_NODE = 8

# A node with more triplets than this is a "hub" (it links almost everything),
# so the walk does not pass through it. Speakers (user, Speaker 1, ...) are always hubs.
GRAPH_HUB_MIN_TRIPLETS = 40

# If start + walked triplets do not fill the budget, the next closest triplets
# fill the rest; at most this many are looked at.
GRAPH_FILL_CANDIDATES = 300


# ------------------------------------------------------------------
# Step 1: the memory given to the answer model (memory/memory_text.py)
# ------------------------------------------------------------------
# Memory size in tokens, the SAME for every method so the comparison is fair.
# A whole DMR chat is only about 1,500 tokens: use a small budget there (for
# example 300) to see a difference between methods.
MEMORY_BUDGET_TOKENS = 1000

# A chat line put into memory is cut to this many characters.
MEMORY_LINE_MAX_CHARACTERS = 1500

# True = the memory lists the found triplets above the original chat lines.
MEMORY_SHOW_TRIPLETS = True

# About 1 token per this many characters (3 is careful; normal English is about 4).
CHARACTERS_PER_TOKEN_ESTIMATE = 3


# ------------------------------------------------------------------
# Experiment defaults
# ------------------------------------------------------------------
# "dev" (development) or "test". The test split is kept for the final result.
DEFAULT_SPLIT = "dev"

# How many questions a run uses by default (a fixed random sample; 0 = all).
DEFAULT_NUMBER_OF_QUESTIONS = 20

# Which methods to compare: "graph" (triplet graph RAG), "plain" (plain RAG).
DEFAULT_METHODS = ["graph", "plain"]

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
            (for example "data/dmr_dev.jsonl"). A path outside the project folder
            is returned in full.

    Example:
        show_path(DATA_FOLDER / "dmr_dev.jsonl")  ->  "data/dmr_dev.jsonl"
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
