"""
Default settings for the Memory Harness project, all in one place.

Every experiment script reads its default values from this file.
Terminal arguments (argparse) override these defaults, for example:

    python -m experiments.phase1_baseline --split dev --runs 3

To print all current settings, run:

    python config.py

New settings are added here as later stages need them.
"""

from pathlib import Path


# ------------------------------------------------------------------
# Folder paths
# ------------------------------------------------------------------
# All paths are built from the folder that holds this file.
# This way the same code works on any machine (Mac or Ubuntu server),
# no matter where the project folder is placed.

PROJECT_ROOT_FOLDER = Path(__file__).resolve().parent

# Benchmark files and the development/test splits.
DATA_FOLDER = PROJECT_ROOT_FOLDER / "data"

# Memory levels: profile card, notes, graph and raw history.
MEMORY_FOLDER = PROJECT_ROOT_FOLDER / "memory"

# Saved scores, step-by-step logs and tables.
RESULTS_FOLDER = PROJECT_ROOT_FOLDER / "results"

# Step-by-step logs, one folder per run inside results/ (used by harness/run_logger.py).
LOGS_FOLDER = RESULTS_FOLDER / "logs"

# The file that holds the Groq API keys (never committed to GitHub).
ENV_FILE_PATH = PROJECT_ROOT_FOLDER / ".env"


# ------------------------------------------------------------------
# Groq API keys
# ------------------------------------------------------------------
# Every key is one line in the .env file, numbered from 1:
#     GROQ_API_KEY_1=...
#     GROQ_API_KEY_2=...
# Every line whose name starts with this text, followed by a number, is read as a key.
GROQ_API_KEY_PREFIX = "GROQ_API_KEY_"


# ------------------------------------------------------------------
# Models
# ------------------------------------------------------------------
# Main model: writes the code that searches the conversation.
# Stage 1's model-list script checks that this name exists on Groq.
# If it does not, we change it here to the closest available model.
MAIN_MODEL_NAME = "qwen/qwen3.8-27b"

# Helper model: reads small chunks of text sent by the main model.
HELPER_MODEL_NAME = "openai/gpt-oss-20b"

# Temperature controls randomness in the model's answers.
# 0.0 = least random, so repeated runs are as similar as possible.
MAIN_MODEL_TEMPERATURE = 0.0
HELPER_MODEL_TEMPERATURE = 0.0

# The largest number of tokens the model may write in one answer.
# (A token is a small piece of text, about three quarters of a word.)
MAIN_MODEL_MAX_OUTPUT_TOKENS = 4096
HELPER_MODEL_MAX_OUTPUT_TOKENS = 2048

# Extra settings sent to Groq with every call, only if a model needs them.
# Example for later: {"reasoning_effort": "low"} for gpt-oss models.
# Empty for now; Stage 1's model check tells us if anything is needed.
MAIN_MODEL_EXTRA_SETTINGS = {}
HELPER_MODEL_EXTRA_SETTINGS = {}


# ------------------------------------------------------------------
# Groq limits and retries (used by harness/groq_client.py)
# ------------------------------------------------------------------
# How long to wait for one answer from Groq before giving up on it.
REQUEST_TIMEOUT_SECONDS = 120

# Per-minute limit: Groq usually says how long to wait.
# If the error message does not say, we wait this many seconds.
DEFAULT_PER_MINUTE_WAIT_SECONDS = 20

# A small extra wait added on top of Groq's suggested wait, to be safe.
EXTRA_WAIT_SECONDS = 1

# How many per-minute limits in a row one key may hit before we treat it
# as used up for today and stop using it.
MAX_PER_MINUTE_RETRIES_PER_KEY = 5

# What to do when a key hits a PER-MINUTE limit:
#   "rotate" - switch at once to the next key that is free right now, and come back to
#              this key when its wait is over. We only wait when EVERY key is cooling down.
#              This is fast when the keys come from different Groq accounts, because
#              Groq counts limits per account.
#   "wait"   - wait on the same key for the time Groq asks for, then try it again.
#              Use this if all keys belong to ONE Groq account (switching would not help).
PER_MINUTE_LIMIT_ACTION = "rotate"

# How many times we retry after a short network or server error
# (not a limit error) before stopping the run.
MAX_NETWORK_ERROR_RETRIES = 3

# How long to wait before retrying after a network or server error.
# The wait doubles each time: 5 s, then 10 s, then 20 s.
NETWORK_ERROR_FIRST_WAIT_SECONDS = 5


# ------------------------------------------------------------------
# Python environment (used by harness/python_environment.py)
# ------------------------------------------------------------------
# The model only sees this many characters of each code run's output.
# Longer output is cut, so one print(conversation_history) cannot flood the model's input.
# This value may be tuned in Stage 2 with the needle-in-a-haystack test.
CODE_OUTPUT_MAX_CHARACTERS = 2000

# One code run may take at most this many seconds; then it is stopped.
CODE_TIME_LIMIT_SECONDS = 60

# How many characters from the start of the history are shown in its description.
CONTEXT_PREVIEW_CHARACTERS = 300


# ------------------------------------------------------------------
# Harness loop (used by harness/recursive_loop.py)
# ------------------------------------------------------------------
# The most rounds of "model writes code -> harness runs it" for one question.
# When this is reached, the model is asked one last time for its final answer.
HARNESS_MAX_LOOPS = 20

# Input-size budget: the most tokens ONE request to the main model may hold.
# Every loop adds the model's reply and the code output to the messages, so the
# request grows. Groq's free tier refuses a single request above a fixed size
# (error 413), and switching keys does not help. So, before each call, the harness
# estimates the size of the next request; if it would go over this budget, the
# harness does not send it and asks the model for its final answer instead
# (like the loop limit, but counted in tokens). The question then counts as
# "ran out of budget" instead of crashing.
# 6,326 tokens was the largest request that worked in the first Stage 5 run.
# Once a 413 message shows Groq's real limit ("Limit X, Requested Y"), set this
# a little below X.
MAIN_MODEL_MAX_INPUT_TOKENS = 6000

# Used to estimate tokens from text: about 1 token per this many characters.
# Normal English is about 4; 3 is used to be careful, because code and numbers
# use more tokens per character.
CHARACTERS_PER_TOKEN_ESTIMATE = 3


# ------------------------------------------------------------------
# Helper model calls (used by harness/helper_model.py)
# ------------------------------------------------------------------
# The most helper-model calls the main model's code may make for ONE question.
# After this, ask_helper(...) makes no Groq call and tells the main model to answer.
# This protects the Groq keys: a loop over thousands of turns cannot use them all up.
# It may be changed in Stage 6, once we know how many calls fit in the daily key budget.
HELPER_MAX_CALLS_PER_QUESTION = 40

# The most characters of text the helper model reads in one call (about 5,000 tokens).
# Longer text is cut, and the answer tells the main model to send smaller pieces.
# Kept well below Groq's per-minute token limit for the helper model.
HELPER_MAX_TEXT_CHARACTERS = 20_000


# ------------------------------------------------------------------
# Judge model (used by harness/judge_model.py, from Phase 1 Stage 5)
# ------------------------------------------------------------------
# The judge model reads the question, the correct answer and the harness's answer,
# and says "yes" (correct) or "no" (wrong). The plan asks for ONE fixed judge model
# and ONE fixed set of judge prompts for every method, so scores can be compared.
# Do not change these after the baseline is measured; if you must, re-judge every
# saved run with the new judge.
#
# gpt-oss-120b is used because:
#   - it is bigger (more careful) than the helper model,
#   - it is a different model from the main and helper models, so judging does not
#     use up their daily key budget (Groq counts daily limits per model).
JUDGE_MODEL_NAME = "openai/gpt-oss-120b"
JUDGE_MODEL_TEMPERATURE = 0.0

# gpt-oss models think before answering, and the thinking counts toward this limit.
# 1024 leaves room for short thinking plus the one-word verdict.
JUDGE_MODEL_MAX_OUTPUT_TOKENS = 1024

# "low" keeps the judge's thinking short: judging yes/no does not need long thinking.
JUDGE_MODEL_EXTRA_SETTINGS = {"reasoning_effort": "low"}


# ------------------------------------------------------------------
# Stage 5: scoring run on a sample of development questions
# (experiments/phase1_stage5_scoring_run.py)
# ------------------------------------------------------------------
# How many development questions the Stage 5 result uses.
STAGE5_NUMBER_OF_QUESTIONS = 50

# Which benchmark the Stage 5 result uses by default.
STAGE5_DEFAULT_BENCHMARK = "longmemeval_s"


# ------------------------------------------------------------------
# Stage 6: the full baseline, 3 runs + the plain model reference
# (experiments/phase1_baseline.py, harness/plain_model.py, harness/combined_results.py)
# ------------------------------------------------------------------
# Which benchmark the baseline uses by default (LongMemEval only for now; LoCoMo later).
STAGE6_DEFAULT_BENCHMARK = "longmemeval_s"

# How many development questions the baseline uses. 0 = every question of the split
# (150 for LongMemEval-S dev). Do not shrink this to save time: every later phase is
# compared with this baseline on exactly these questions.
STAGE6_NUMBER_OF_QUESTIONS = 0

# The methods of the baseline, in the order they are run inside each run number.
#   "plain_model" - the main model alone, recent history only, one call (cheap, runs first)
#   "harness"     - the Recursive Language Model harness (main + helper model)
BASELINE_METHOD_NAMES = ["plain_model", "harness"]

# Plain model: tokens kept free on top of the instructions and the question, because
# the token count of the history is only estimated (3 characters per token).
PLAIN_MODEL_SAFETY_TOKENS = 200

# Plain model: if Groq still refuses the request as too large (error 413), the history
# is made smaller by this factor (0.8 = 20% smaller) and the call is tried again,
# at most this many times. After that the question counts as "no answer".
PLAIN_MODEL_SHRINK_FACTOR = 0.8
PLAIN_MODEL_MAX_SHRINK_ATTEMPTS = 3

# Used only to PRINT an estimate of the tokens and days still needed (never to stop a run).
# Main-model tokens per question, from the Stage 5 run (harness) and the input budget (plain model).
# Once some answers are saved, their real averages are used instead.
EXPECTED_MAIN_TOKENS_PER_QUESTION = {"harness": 23_000, "plain_model": 6_000}

# About how many main-model tokens all the Groq keys allow per day.
MAIN_MODEL_TOKENS_PER_DAY_ESTIMATE = 6_600_000


# ------------------------------------------------------------------
# Phase 3: graph memory (everything in the graph/ folder)
# ------------------------------------------------------------------
# Where the graph work saves its files: notes now, the graph and the
# Obsidian-style folder in later stages.
GRAPH_RESULTS_FOLDER = RESULTS_FOLDER / "graph"

# The four kinds of note (research_plan.md, section 4):
#   fact       - something true about a person's life ("Melanie adopted a puppy named Max")
#   preference - something a person likes, dislikes or prefers ("Melanie prefers painting to screens")
#   project    - an ongoing plan, goal or piece of work ("Caroline is studying to be a counselor")
#   setup      - tools, devices, places or routines a person uses ("Caroline uses a MacBook Air")
NOTE_TYPES = ["fact", "preference", "project", "setup"]

# Stage 1, note extraction: how many earlier turns are shown to the helper model
# with each turn. They are used ONLY to understand words like "he", "it" or "that
# one"; no notes are made from them.
NOTE_CONTEXT_TURNS_BEFORE = 2

# The most "mentions" (people, pets, places, things) kept for one note.
# Each mention becomes a node of the graph in Stage 3, so a short list keeps the
# graph clean.
NOTE_MAX_MENTIONS = 5

# Stage 1: how many names already used are shown to the helper model with each
# turn (most used first), so the same person or thing keeps ONE name and ONE node
# ("Deborah's mother", not also "mom" and "mother").
NOTE_KNOWN_MENTIONS_SHOWN = 40

# Graph test script (python -m graph.test): default data.
#   "sample"      - a small hand-written conversation of 8 turns with 2 updates (fast, cheap)
#   "locomo"      - the first turns of one LoCoMo development conversation
#   "longmemeval" - the LongMemEval knowledge-update development questions (Stage 2 result)
GRAPH_TEST_DEFAULT_SOURCE = "sample"

# Stage 2, marking outdated notes (graph/outdated_note_checker.py):
# which older notes a new note is compared with.
#   "shared_mentions" - only notes that share a mention (same person or thing) with
#                       the new note (borrowed idea 2: fewer helper calls)
#   "all_notes"       - every current note from earlier turns (for comparison)
OUTDATED_COMPARE_WITH = "shared_mentions"

# The most older notes sent to the checking model in one call (the most recent are kept).
OUTDATED_MAX_OLDER_NOTES = 15

# Which model does the outdated check (graph/outdated_note_checker.py):
#   "helper" - gpt-oss-20b (HELPER_MODEL_NAME), the plan's default for memory writing
#   "main"   - Qwen 27B (MAIN_MODEL_NAME); uses the MAIN model's daily budget,
#              which the Phase 1 baseline also needs
#   "judge"  - gpt-oss-120b (JUDGE_MODEL_NAME); uses the judge's daily budget
# The three are compared on the same saved notes before one is chosen.
OUTDATED_CHECK_MODEL = "helper"

# The most tokens the checking model may write in one reply (its thinking counts
# too). One judgement per older note needs more room than a one-word answer.
OUTDATED_CHECK_MAX_OUTPUT_TOKENS = 4096

# Graph test with --source longmemeval: how many knowledge-update development
# questions to use. 0 = all of them.
OUTDATED_TEST_DEFAULT_QUESTIONS = 0

# Stage 3, building the graph (graph/graph_builder.py). No model calls.
# How a link's weight is counted when several notes mention both of its ends:
#   "notes" - every note adds to the weight (the plan's rule: "number of notes
#             mentioning both ends")
#   "turns" - notes from the SAME turn add only once, so one long turn with many
#             notes cannot make a link look more important than it is
# Both are compared later in the Stage 5 search ladder.
LINK_WEIGHT_COUNTS = "notes"

# Older notes add less to a link. After this many days a note adds only half;
# after twice this many days, a quarter. "Today" is the newest note's date.
# 0 = no fading (every note adds 1).
LINK_FADE_HALF_LIFE_DAYS = 90

# How much a note marked OLD in Stage 2 adds to a link, compared with a current
# note (1.0 = the same, 0.5 = half). OLD notes are kept because questions like
# "What laptop did I use before?" need them. 0 = leave OLD notes out of the graph.
OLD_NOTE_LINK_FACTOR = 0.5

# Stage 3, relation labels (graph/relation_labeler.py, borrowed idea 3).
# How many links are sent to the helper model in ONE call (fewer calls, but a
# very long list can make the model skip links; skipped links are tried again).
RELATION_LINKS_PER_CALL = 10

# Links a reply skipped (for example a long reply that was cut off) are tried
# once more in the same run, in smaller groups of this size.
RELATION_RETRY_LINKS_PER_CALL = 3

# The most notes shown for one link (the newest ones are kept).
RELATION_MAX_NOTES_PER_LINK = 3

# Longer labels are cut to this many words.
RELATION_MAX_LABEL_WORDS = 5

# Stage 3, picture (graph/graph_picture.py): the most things (dots) drawn in the
# HTML picture. Bigger graphs show only their most connected things, so the
# browser stays smooth.
GRAPH_PICTURE_MAX_NODES = 200

# Graph test: how many of the strongest links and most connected things to print.
GRAPH_TEST_TOP_ITEMS = 10

# Graph test with --source locomo: which development conversation (0 = the first)
# and how many of its first turns to use. Every turn costs about one helper call
# for notes and one for the outdated check. 0 = every turn (about 400 to 700).
GRAPH_TEST_LOCOMO_CONVERSATION_INDEX = 0
GRAPH_TEST_LOCOMO_TURNS = 40

# Long texts (prompts, model replies) are cut to this many characters when the
# graph classes print what they are doing, so the terminal stays readable.
GRAPH_PRINT_MAX_CHARACTERS = 400

# Stage 4, searching the graph (graph/graph_search.py, graph/turn_scorer.py,
# graph/search_trace.py). No model calls.
#
# Personalized PageRank: a walker moves along the links from the question's
# nodes. At every step it walks on with this chance, or jumps back to a
# starting node (chance 1 - damping). 0.85 is the usual value.
SEARCH_PAGERANK_DAMPING = 0.85

# True = heavier links pass on more score (weighted graph).
# False = every link counts the same (the "unweighted graph" rung of Stage 5).
SEARCH_USE_LINK_WEIGHTS = True

# About how many tokens of notes the search keeps (best notes first).
SEARCH_NOTES_TOKEN_BUDGET = 500

# A node becomes a starting node when at least this share of its words is in
# the question. 1.0 = every word ("support group" needs both "support" and
# "group"); 0.5 = half of the words is enough.
SEARCH_MINIMUM_MATCH_SHARE = 1.0

# Common words that never make a node match ("what", "the", "did", ...).
# They are compared after the simple word stemming, so "does" -> "doe" is listed too.
SEARCH_STOP_WORDS = [
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "from",
    "with", "by", "about", "as", "into", "after", "before", "during", "since", "than",
    "what", "when", "where", "who", "whom", "whose", "which", "why", "how",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "doe", "did", "done", "have", "ha", "had", "has", "having",
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "i", "me", "my", "you", "your", "he", "him", "his", "she", "her", "it", "its",
    "we", "us", "our", "they", "them", "their", "this", "that", "these", "those",
    "there", "here", "some", "any", "all", "one", "ones", "much", "many", "more",
    "most", "other", "kind", "type", "thing", "something", "anything",
    "not", "no", "yes", "so", "if", "then", "also", "too", "very", "just", "ever",
    "like", "likely", "get", "got", "go", "went", "s",
    "hav", "dur", "doing", "going",
]

# How notes are scored after PageRank (graph/graph_search.py):
#   "sum"           - add the PageRank scores of the note's nodes (first version;
#                     on LoCoMo the speakers' nodes won every question)
#   "skip_speakers" - the same, but the speakers' nodes add nothing
#   "lift"          - add each node's score divided by its usual score (plain
#                     PageRank, no question), so always-busy nodes stop winning
# Stage 4 result (LoCoMo development conversation 1, 199 questions): note hit
# sum 5.0%, skip_speakers 32.2%, lift 51.3% -> lift kept.
SEARCH_NOTE_SCORING = "lift"

# Which search finds the notes (graph/hybrid_search.py, build_search):
#   "graph"          - question words -> nodes -> Personalized PageRank (Stage 4)
#   "keyword"        - keyword search over the notes (BM25), no graph
#   "hybrid_seeded"  - keyword search's best notes give extra starting nodes
#                      for the graph search
#   "hybrid_merged"  - hybrid_seeded, then its notes and the keyword search's
#                      notes are merged into one list by rank
#   "meaning"        - meaning-based search over the notes (embeddings), no graph
#   "graph_meaning"  - graph search whose starting nodes are found by words AND
#                      by meaning (node names similar in meaning to the question)
#   "meaning_seeded" - like hybrid_seeded, but the meaning-based search's best
#                      notes give the extra starting nodes
#   "meaning_merged" - meaning_seeded, then merged with the meaning-based
#                      search's notes by rank
#   "graph_rerank"   - design 1: the name graph re-ranks the meaning search's best notes
#   "meaning_links"  - design 2: walk a graph of notes linked by meaning, from
#                      the meaning search's best notes
#   "meaning_and_name_links" - design 2, with notes also linked by shared topic names
#   "beam"           - Stage 5c: LLM-guided beam over the note graph from the
#                      meaning search's best notes (BEAM_STEPS model calls per question)
# Stage 5 ladder (LoCoMo development conversation 1, window 5): keyword 77.4%
# read hit, graph 53.3%.
SEARCH_KIND = "graph"

# Hybrid search: how many of the keyword search's best notes give their nodes
# as extra starting nodes, and the starting weight of those nodes (the
# question's own nodes have weight 1.0).
HYBRID_SEED_NOTES = 5
HYBRID_SEED_NODE_WEIGHT = 0.5

# Hybrid merged: when two ranked lists are merged, a note at rank r in a list
# adds 1 / (HYBRID_MERGE_CONSTANT + r). 60 is the usual value ("reciprocal rank
# fusion"); a bigger number makes ranks matter less.
HYBRID_MERGE_CONSTANT = 60

# Meaning-based search (borrowed idea 4, brought forward to Stage 5b;
# graph/text_embedder.py, graph/meaning_search.py, graph/graph_search.py).
# Word matching cannot link "I'm overwhelmed by a project" to an old note
# "Nate learned to say no to extra work": they share no words. An embedding
# model turns each text into a list of numbers so that texts with similar
# MEANING get similar numbers; "similarity" (from -1 to 1) compares two texts.
# The model is small (about 90 MB), free, and runs on the Mac, the Ubuntu server
# and Kaggle (CPU or GPU). It is downloaded once from Hugging Face on first use.
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# How many texts the embedding model reads at once (bigger = faster, more memory).
EMBEDDING_BATCH_SIZE = 64

# Every text's numbers are saved here, so the same note or node name is never
# turned into numbers twice (one file per embedding model).
EMBEDDING_CACHE_FOLDER = GRAPH_RESULTS_FOLDER / "embedding_cache"

# ------------------------------------------------------------------
# Graph version 2, step 1: anytime search over every turn
# (graph/anytime_search.py; plan in claude/graph_v2_final_plan.md)
# ------------------------------------------------------------------
# Every original turn is searched directly, by meaning and by keywords, with no
# age anywhere in the score. This is the foundation: a turn from 9 months ago
# and a turn from 9 days ago are found the same way.

# The embedding model for this search. bge-base won the age check on conv-42
# (both: 83.4% of evidence found, age gap +5.7 points; MiniLM 75.4%, mpnet 80.4%).
# It is separate from EMBEDDING_MODEL_NAME, so earlier stages keep their model.
ANYTIME_EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"

# Probe check: 0 = reword every usable question (about 199 helper calls for
# conv-42, made once and saved); more than 0 = only N questions spread evenly
# over the conversation (so every age group gets some), for a quick try.
ANYTIME_MAX_PROBES = 0

# Which LoCoMo development conversation to load (0 = conv-48, 1 = conv-42, 2 = conv-41).
# conv-42 (629 turns) is the one used in the earlier Stage 4 and Stage 5 results.
ANYTIME_CONVERSATION_INDEX = 1

# How to search: "meaning" (embedding model), "keyword" (BM25) or "both"
# (the two ranked lists are combined, see ANYTIME_FUSION_CONSTANT).
ANYTIME_SEARCH_KIND = "both"

# How many turns the search returns (and how many count as a hit in the age check).
ANYTIME_TOP_K = 10

# A short turn such as "Yes, that one!" means little alone, so each turn is turned
# into numbers together with this many turns before it.
ANYTIME_CONTEXT_TURNS_BEFORE = 1

# Neighbouring turns look alike (each is read with the turn before it), so one
# moment of the chat can fill several result slots. A turn this close (in turns)
# to a better result counts as the same moment and is skipped, freeing the slot
# for another part of the conversation. 0 = no merging.
# Example (1): turns 341 and 342 were both in the top 10 -> now only 341 is kept,
# and it stands for turns 340-342.
ANYTIME_MERGE_DISTANCE = 1

# When showing a result, also show this many turns before and after it (display only).
ANYTIME_SHOW_WINDOW = 0

# Combining the meaning list and the keyword list ("reciprocal rank fusion"):
# each turn gets 1 / (this number + its rank) from every list it is in.
# 60 is the usual value; a bigger number makes lower ranks count a bit more.
ANYTIME_FUSION_CONSTANT = 60

# How much the keyword list counts next to the meaning list (weight 1) when
# both are combined. 0 = meaning only. Probe check on conv-42 (bge-base):
# with weight 1, combining HURT reworded questions (64.3% vs 71.4% meaning only),
# so run --mode weight-sweep and set the best weight here.
# Weight sweep result (conv-42, bge-base): 0.1-0.3 all about 76.8% on average
# (original 82.9%, reworded 70.9%), 1.0 gave 73.9%. 0.2 is the middle of that range.
ANYTIME_KEYWORD_WEIGHT = 0.2

# Step 2: how much the notes list counts next to the meaning list (weight 1) in
# the "all" search (meaning + notes + keyword). Notes are added with --use-notes.
ANYTIME_NOTE_WEIGHT = 1.0

# Step 2: put each note's date in front of its text before it is searched
# ("On 9 November 2022: Nate got a third turtle."). Without it, notes lost
# 12.5 points on time questions ("When did ...?") in the probe check.
ANYTIME_NOTE_DATE_IN_TEXT = True

# What the "notes" and "all" searches put into the model's memory:
#   "note"      - the short note (first answer check: 27.1% correct at 300 tokens;
#                 100 of 199 answers were "I don't know", 61 of them although the
#                 note came from the right turn: notes drop details)
#   "note-turn" - the note only FINDS the place; the model gets the ORIGINAL turn
ANYTIME_MEMORY_STYLE = "note-turn"

# With "note-turn": a turn with fewer words than this ("Yes, I won it!") also
# gets the turn before it, so its meaning is clear.
ANYTIME_SHORT_TURN_WORDS = 12

# Budget check: a small model can only read a few hundred tokens of memory.
# The checks also report how often the evidence fits inside these budgets.
ANYTIME_TOKEN_BUDGETS = [150, 300, 600, 1200]

# How many results each search returns before packing them into a budget
# (enough to fill the biggest budget, even with short notes).
ANYTIME_BUDGET_SEARCH_TOP_K = 60

# Packing a budget: True = a piece that does not fit is skipped and smaller,
# lower-ranked pieces still fill the space left; False = packing stops at the
# first piece that does not fit.
ANYTIME_PACK_FILL_GAPS = True

# Focused memory: a long turn keeps only the sentences closest in meaning to the
# question (the rest is cut and marked "..."), so many more turns fit in a small
# budget. This is what lets 300 tokens reach facts from all over the history.
#   ANYTIME_FOCUS_SENTENCES      - True = on, False = whole turns
#   ANYTIME_FOCUS_MIN_WORDS      - turns with fewer words are always kept whole
#   ANYTIME_FOCUS_MAX_SENTENCES  - at most this many sentences are kept per turn
#   ANYTIME_FOCUS_MARGIN         - a sentence is kept if its similarity is within
#                                  this much of the turn's best sentence
#   ANYTIME_FOCUS_WHOLE_PIECES   - the best-ranked pieces stay whole (their full
#                                  context); only pieces after them are focused
# First tries on conv-42 (answer check, 300 tokens): focusing EVERY piece (2
# sentences, 20 words) found more evidence (58.8% -> 66.8%) but the model answered
# worse (cut context, e.g. the "last week" that dates an event).
ANYTIME_FOCUS_SENTENCES = True
ANYTIME_FOCUS_MIN_WORDS = 25
ANYTIME_FOCUS_MAX_SENTENCES = 3
ANYTIME_FOCUS_MARGIN = 0.05
ANYTIME_FOCUS_WHOLE_PIECES = 3

# With a focused memory and the "note-turn" style: pieces after the whole ones
# use their short dated note when they have one ("On 10 July 2022: Nate won his
# fourth tournament.", about 15 tokens) instead of the turn (40-60 tokens). On
# conv-42 the search ranks 107 of 131 multi-hop evidence turns in its top 60
# (median rank 6), but whole turns fit only 43 of them into 300 tokens.
ANYTIME_LATER_PIECES_AS_NOTES = False

# With a focused memory: at most this many pieces per chat session among the
# shortened pieces (0 = no limit). Multi-hop answers are spread over many
# sessions, while the best search results tend to cluster in one or two.
ANYTIME_MAX_PIECES_PER_SESSION = 0

# The keyword weights --mode weight-sweep compares.
ANYTIME_SWEEP_KEYWORD_WEIGHTS = [1.0, 0.7, 0.5, 0.3, 0.2, 0.1, 0.0]

# Answer check (graph/answer_checker.py): models read ONLY the searched memory,
# within this many tokens, and answer; the judge (JUDGE_MODEL_NAME) marks them.
ANSWER_CHECK_TOKEN_BUDGET = 300

# The small answer model (about 8 billion parameters). Check that Groq still
# offers it with:  python -m harness.check_groq_models
ANSWER_CHECK_SMALL_MODEL_NAME = "llama-3.1-8b-instant"

# Which models answer: "small" (above) and/or "main" (MAIN_MODEL_NAME, Qwen 27B).
ANSWER_CHECK_MODELS = ["small", "main"]

# Which searches build the memory ("all" = meaning + notes + keyword; needs --use-notes).
ANSWER_CHECK_SEARCH_KINDS = ["all"]

# Which questions: "reworded" (from probe-check, the harder test) or "original".
ANSWER_CHECK_QUESTIONS = "reworded"

# 0 = every question; more than 0 = only N, spread evenly (a quick, cheap try).
ANSWER_CHECK_MAX_QUESTIONS = 0

# Settings for answer models other than the main model (short, steady answers).
ANSWER_CHECK_TEMPERATURE = 0.0
ANSWER_CHECK_MAX_OUTPUT_TOKENS = 512

# True = the answer model first lists the facts it uses from the memory, then
# writes "FINAL ANSWER: ..." (only that part is judged). The main model on Groq
# does no hidden thinking, so this is how it gets to count, list and match
# reworded questions. False = it answers straight away.
ANSWER_CHECK_THINK_FIRST = True

# ------------------------------------------------------------------
# Search benchmark (graph/search_benchmark.py): which search makes a small
# memory feel infinite? No model and no Groq call: every vector comes from the
# embedding cache. Measures "any / all evidence inside" the memory.
# ------------------------------------------------------------------
# Conversations to compare (0 = conv-48, 1 = conv-42); with 2 or more they are
# also joined into one long history (the length test).
SEARCH_BENCHMARK_CONVERSATIONS = [0, 1]

# Memory budgets (tokens) and the one used for age groups, multi-hop and the length test.
SEARCH_BENCHMARK_BUDGETS = [150, 300, 600]
SEARCH_BENCHMARK_MAIN_BUDGET = 300

# How many ranked turns the packers choose from.
SEARCH_BENCHMARK_POOL_SIZE = 60

# Graph settings: links kept per note / sentence, start items, PageRank.
# Damping 0.5 = half the walk jumps back to the start items each step (as in HippoRAG).
SEARCH_BENCHMARK_LINKS_PER_NODE = 6
SEARCH_BENCHMARK_SEED_ITEMS = 10
SEARCH_BENCHMARK_DAMPING = 0.5
SEARCH_BENCHMARK_PAGERANK_STEPS = 30

# Variety packer (Maximal Marginal Relevance): 1.0 = relevance only, 0.0 = difference only.
SEARCH_BENCHMARK_VARIETY_BALANCE = 0.7

# Space savers: fit MORE evidence into the same budget (multi-hop questions need
# evidence from several turns, but whole turns fill 300 tokens after about 6 pieces).
# sentence_pack: the best pieces kept whole, then single sentences from many turns.
SEARCH_BENCHMARK_SENTENCE_PACK_WHOLE_PIECES = 1
# Most sentences kept from one turn (fewer = more turns get a place).
SEARCH_BENCHMARK_SENTENCE_PACK_MAX_PER_TURN = 2
# A sentence's score = this x its turn's search relevance (0..1)
#                     + (1 - this) x the sentence's meaning similarity to the question.
SEARCH_BENCHMARK_SENTENCE_PACK_TURN_WEIGHT = 0.5
# A sentence at least this similar in meaning to one already kept is a repeat and is skipped.
SEARCH_BENCHMARK_SENTENCE_PACK_REPEAT_SIMILARITY = 0.92
# note_pack: the best pieces kept whole, then every other turn as its short dated note.
SEARCH_BENCHMARK_NOTE_PACK_WHOLE_PIECES = 3

# Two-step search (method all+second_step): search, then search again from the
# notes of the top hits, to find the second piece of a multi-hop answer.
# How many top turns start a follow-up search.
SEARCH_BENCHMARK_SECOND_STEP_SEEDS = 3
# Follow-up question = this x the question + (1 - this) x the found turn's note.
SEARCH_BENCHMARK_SECOND_STEP_QUESTION_SHARE = 0.5
# Weight of each follow-up list when merged with the first list (weight 1).
# Higher = the follow-up finds count more (more new turns, but also more noise).
SEARCH_BENCHMARK_SECOND_STEP_WEIGHT = 1.0

# "Answer inside" check: the share of the answer's words that must appear in the
# memory text (1.0 = every word; small words such as "the" are ignored).
SEARCH_BENCHMARK_ANSWER_WORD_SHARE = 1.0

# Rows printed in each leaderboard (plain meaning search and the old graph are always shown).
SEARCH_BENCHMARK_ROWS_SHOWN = 20

SEARCH_BENCHMARK_RESULTS_FOLDER = GRAPH_RESULTS_FOLDER / "search_benchmark"

# Where the age check saves its results.
ANYTIME_RESULTS_FOLDER = GRAPH_RESULTS_FOLDER / "anytime_search"

# Graph search with meaning-based starting nodes: the node names most similar in
# meaning to the question become extra starting nodes (next to the nodes whose
# words match the question exactly). At most this many, each at least this similar.
# Their starting weight is their similarity.
MEANING_START_NODES = 5
MEANING_START_MINIMUM_SIMILARITY = 0.3

# Merging meaning search with the graph (Stage 5b). Both designs keep the meaning
# search's order as the base, and add a graph bonus:
#     final score = meaning similarity + weight x (graph score / best graph score)
# so the graph can lift a note, but the meaning search still leads.
#
# Design 1, "graph_rerank" (graph/graph_rerank_search.py): the meaning search's
# best notes are re-ranked by the NAME graph. Their topic nodes start a
# Personalized PageRank; a note's graph score is the highest lift of its topic
# nodes (notes backed by other good candidates rise, lonely look-alikes fall).
RERANK_CANDIDATE_NOTES = 30
RERANK_GRAPH_WEIGHT = 0.2

# Design 2, "meaning_links" (graph/meaning_link_search.py): a graph whose dots are
# NOTES. Each note is linked to its most similar notes in meaning (no model
# calls, only the embedding model). The walk starts from the meaning search's
# best notes and takes a few short steps, so it can reach a note linked only
# through a note in between. Links do not fade with time.
MEANING_LINKS_PER_NOTE = 5
MEANING_LINK_MINIMUM_SIMILARITY = 0.4
MEANING_LINK_SEED_NOTES = 5
# Chance the walker takes another step (0.5 = mostly one or two steps).
MEANING_LINK_DAMPING = 0.5
MEANING_LINK_WALK_WEIGHT = 0.2

# Design 2 with name links too, "meaning_and_name_links": two notes are also
# linked when they mention the same topic node. Nodes mentioned by more than
# NAME_LINK_MAX_NOTES_PER_NODE notes (the speakers, very common words) make no
# links, because they connect everything and mean nothing.
NAME_LINK_WEIGHT = 0.5
NAME_LINK_MAX_NOTES_PER_NODE = 20

# Stage 5c: LLM-guided beam search over the note graph (graph/beam_search.py,
# Think-on-Graph style, the supervisor's idea). Start from the meaning search's
# best BEAM_START_NOTES notes; at each of BEAM_STEPS steps, the model sees the
# beam's neighbours (at most BEAM_NEIGHBOURS_PER_NOTE per beam note, strongest
# links first) and keeps at most BEAM_WIDTH that connect to the new message.
# Cost: BEAM_STEPS model calls per question.
BEAM_START_NOTES = 5
BEAM_STEPS = 2
BEAM_WIDTH = 3
BEAM_NEIGHBOURS_PER_NOTE = 8
# Which model chooses the beam: "helper" (gpt-oss-20b) or "main" (Qwen 27B).
BEAM_MODEL = "helper"

# How the raw turns are chosen after the notes are picked (graph/turn_scorer.py):
#   "note_order"   - open the turns of the best notes, best note first
#   "turn_scoring" - borrowed idea 1: score each turn by the share of its notes
#                    that were picked x log(its number of notes); open the best
# Stage 4 result: note_order was better than turn_scoring at every window
# (borrowed idea 1 not kept).
SEARCH_TURN_CHOICE_MODE = "note_order"

# The most raw turns opened for one question (before the window is added).
SEARCH_MAX_OPENED_TURNS = 5

# Surrounding-turns window: how many turns before and after each opened turn
# are read too. 0 = no window. The Stage 4 result compares the sizes below.
# Stage 4 result (lift, note_order): read hit 31.7% (window 0), 36.2% (1),
# 45.7% (2), 53.3% (5, about 1,700 tokens) -> window 5 kept.
SEARCH_WINDOW_SIZE = 5
SEARCH_WINDOW_SIZES_TO_COMPARE = [0, 1, 2, 5]

# How many of the best nodes are written in each trace file.
SEARCH_TRACE_TOP_NODES = 10

# Stage 4 try-out, answering from the graph (graph/graph_answerer.py, python -m
# graph.test --part ask). Which model answers:
#   "main"   - Qwen 27B (MAIN_MODEL_NAME), the plan's answering model
#   "helper" - gpt-oss-20b (HELPER_MODEL_NAME), to save the main model's budget
MEMORY_ANSWER_MODEL = "main"

# Stage 6b, the reply test (LoCoMo-Plus, graph/reply_tester.py): which judge prompt.
#   "strict" - yes only if the reply uses a specific detail of the old cue that is
#              not in the new message
#   "loose"  - the LoCoMo-Plus rule ("explicitly or implicitly reflects the cue");
#              first result: 57% "used" with NO memory vs 59% with meaning search,
#              so it cannot tell memory apart -> strict is the default.
REPLY_JUDGE_PROMPT = "strict"

# Stage 6b, re-rank step (--rerank-step): after the search, the helper model reads
# the opened turns and picks the ones that connect to the new message (at most this
# many, best first). They are shown first in the reply's memory, and the recall step
# (--recall-step) sees only them. Reason: the recall step reached 75% "used" with the
# cue alone but only 53.7% when the cue sat among 25 opened turns.
RERANK_STEP_TOP_TURNS = 3

# Stage 6, the answer test (python -m graph.test --part answer): how many runs.
# The plan asks for 3 runs of every setting.
ANSWER_TEST_RUNS = 3


# ------------------------------------------------------------------
# Stage 2 test: needle in a haystack (experiments/phase1_stage2_needle_test.py)
# ------------------------------------------------------------------
# How many words of filler text (the "haystack") hide the secret sentence (the "needle").
NEEDLE_TEST_WORD_COUNT = 200_000

# Where the needle is hidden, as a share of the text: 0.1 = near the start,
# 0.5 = the middle, 0.9 = near the end. One test is run per position.
NEEDLE_TEST_POSITIONS = [0.1, 0.5, 0.9]


# ------------------------------------------------------------------
# Benchmarks (used by the scripts in data/)
# ------------------------------------------------------------------
# The benchmarks used in Phase 1. BEAM and the preference sets are added later.
BENCHMARK_NAMES = ["longmemeval_s", "locomo"]

# LongMemEval-S, cleaned version (September 2025) from the authors.
LONGMEMEVAL_S_DOWNLOAD_URL = (
    "https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned"
    "/resolve/main/longmemeval_s_cleaned.json"
)
LONGMEMEVAL_S_RAW_FILE = DATA_FOLDER / "raw_longmemeval_s_cleaned.json"

# LoCoMo, from the authors' GitHub repository.
LOCOMO_DOWNLOAD_URL = "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
LOCOMO_RAW_FILE = DATA_FOLDER / "raw_locomo10.json"

# How long to wait for the download server to answer.
DOWNLOAD_TIMEOUT_SECONDS = 60

# Share of LongMemEval-S questions that go to the development split.
# 0.3 of 500 = about 150 questions. We may lower this once we know
# how many questions 3 full runs can afford per day with the Groq keys.
LONGMEMEVAL_DEV_SHARE = 0.3

# How many of the 10 LoCoMo conversations go to the development split.
LOCOMO_DEV_CONVERSATION_COUNT = 3

# LoCoMo category 5 (adversarial) has no real answer; most papers leave it out.
LOCOMO_SKIP_ADVERSARIAL = True

# How many random conversations make_splits.py checks after saving.
NUMBER_OF_SAMPLES_TO_CHECK = 3


# ------------------------------------------------------------------
# LoCoMo-Plus (Phase 3, Stage 5b; data/load_locomo_plus.py)
# ------------------------------------------------------------------
# LoCoMo-Plus (Li et al., ACL 2026) tests whether a model connects a new message to an
# old one that shares few or no words with it. Each of its 401 samples has:
#   - a "cue": 1 or 2 short chat lines said in the past
#     ("A: After learning to say 'no', I've felt a lot less stressed."),
#   - a "trigger": one new line said later, with no shared words
#     ("A: I volunteered for that project, and now I'm totally overwhelmed."),
#   - a time gap between them ("two weeks later").
# A good reply to the trigger should show that the cue was remembered.
# The repository has no license file, so we only download it for research use and
# write our own judge prompt (the same rule as theirs).
LOCOMO_PLUS_DOWNLOAD_URL = "https://raw.githubusercontent.com/xjtuleeyf/Locomo-Plus/main/data/locomo_plus.json"
LOCOMO_PLUS_RAW_FILE = DATA_FOLDER / "raw_locomo_plus.json"

# The LoCoMo conversation every cue and trigger is placed into. conv-42 is used because
# its notes and graph are already made (LoCoMo development conversation 1, 629 turns),
# so each sample only costs the notes of its 1 or 2 cue turns.
LOCOMO_PLUS_BASE_CONVERSATION_ID = "conv-42"

# Timing rule copied from LoCoMo-Plus (data/build_conv.py):
#   the trigger is said this many days after the last session of the conversation,
#   the cue is said "time gap" days before the trigger.
LOCOMO_PLUS_DAYS_AFTER_LAST_SESSION = 7

# Share of each relation type (causal, state, goal, value) that goes to the development
# split. 0.5 of 401 samples = 200 development, 201 test.
LOCOMO_PLUS_DEV_SHARE = 0.5


# ------------------------------------------------------------------
# Experiment defaults
# ------------------------------------------------------------------
# Which benchmark part to use: "dev" (development) or "test".
# The test split is not touched until Phase 7.
DEFAULT_SPLIT = "dev"

# How many times each setting is run (to measure run-to-run variation).
DEFAULT_NUMBER_OF_RUNS = 3

# Fixed random seed, so the development/test split is the same every time.
RANDOM_SEED = 42


# ------------------------------------------------------------------
# Showing paths in the terminal
# ------------------------------------------------------------------
def show_path(path):
    """Turn a path into short text, relative to the project folder.

    Every script uses this when it prints a path, so the terminal output stays
    short and looks the same on every machine.

    Args:
        path (str or pathlib.Path): Any file or folder path. It can be absolute
            or relative, and the file does not need to exist.

    Returns:
        str: The path relative to the project folder, written with "/" between
            folders (for example "data/raw_locomo10.json"). If the path is outside
            the project folder, the full absolute path is returned instead.

    Example:
        show_path("/home/you/Coding/Infinite-Context-/data/raw_locomo10.json")
        gives "data/raw_locomo10.json"
    """
    full_path = Path(path).resolve()

    # A path outside the project folder cannot be made relative; show it in full.
    if not full_path.is_relative_to(PROJECT_ROOT_FOLDER):
        return str(full_path)

    relative_path = full_path.relative_to(PROJECT_ROOT_FOLDER)
    return relative_path.as_posix()


# ------------------------------------------------------------------
# Print all settings
# ------------------------------------------------------------------
def print_all_settings():
    """Print every setting in this file, one per line.

    A setting is any name written in CAPITAL letters. Paths are shown relative
    to the project folder (see show_path). Functions and other names are skipped.

    Args:
        None.

    Returns:
        None. The settings are printed to the terminal.

    Example:
        Running "python config.py" calls this function and prints lines such as
        MAIN_MODEL_NAME = qwen/qwen3.8-27b
    """
    print("Current default settings (from config.py):")
    print("-" * 50)

    # Go through every name defined in this file.
    all_names_in_this_file = globals()
    for setting_name in all_names_in_this_file:

        # Settings are written in CAPITAL letters; skip everything else.
        if not setting_name.isupper():
            continue

        setting_value = all_names_in_this_file[setting_name]

        # Show paths relative to the project folder, for example data/raw_locomo10.json.
        if isinstance(setting_value, Path):
            setting_value = show_path(setting_value)

        print(f"{setting_name} = {setting_value}")

    print("-" * 50)


# This part runs only when you type:  python config.py
if __name__ == "__main__":
    print_all_settings()
