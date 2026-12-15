"""
Graph RAG, the running file: graph RAG and plain RAG on a benchmark.

For every chat:      make the triplets -> clean -> build the graph -> embed facts and lines
For every question:  graph_rag and plain_rag -> pass question, search fact, context (and answer)
                     to the run log, which checks and saves everything (graphrag/run_log.py)

Run from the project folder, for example:

    python -m graphrag.run --benchmark toy --draw
    python -m graphrag.run --benchmark dmr --questions 0 --search-only
    python -m graphrag.run --benchmark dmr --questions 0 --k 5 --radius 1 --max-fact 200

Results: results/runs/<run name>/graph/ and results/runs/<run name>/plain/
"""

import argparse
import random

from tqdm import tqdm

import config
from graphrag.embedding import embed
from graphrag.graph_builder import build_graph
from graphrag.graph_builder import clean
from graphrag.graph_builder import clean_facts
from graphrag.graph_builder import draw_graph
from graphrag.llm_call import graph_rag
from graphrag.llm_call import plain_rag
from graphrag.run_log import RunLog
from graphrag.triplet_maker import make_triplets
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.judge_model import JudgeModel

from data.toy.toy import load_toy
from data.dmr.dmr import load_dmr
from data.longmemeval.longmemeval import load_longmemeval


def parse_arguments():
    """Read the terminal arguments (defaults come from config.py)."""
    parser = argparse.ArgumentParser(description="Graph RAG vs plain RAG on a benchmark.")
    parser.add_argument("--benchmark", choices=["toy", "dmr", "longmemeval"], default="dmr", help="Which data.")
    parser.add_argument("--split", choices=["dev", "test"], default=config.DEFAULT_SPLIT, help="Development or test part.")
    parser.add_argument("--questions", type=int, default=config.DEFAULT_NUMBER_OF_QUESTIONS, help="How many questions (0 = all).")
    parser.add_argument("--k", type=int, default=config.GRAPH_RAG_K, help="Graph RAG: search_fact k.")
    parser.add_argument("--radius", type=int, default=config.GRAPH_RAG_RADIUS, help="Graph RAG: expend radius.")
    parser.add_argument("--max-fact", type=int, default=config.GRAPH_RAG_MAX_FACT, help="Graph RAG: expend max_fact.")
    parser.add_argument("--plain-k", type=int, default=config.PLAIN_RAG_K, help="Plain RAG: closest lines.")
    parser.add_argument("--triplet-model", choices=["helper", "main"], default=config.TRIPLET_MODEL,
                        help="Model that makes the triplets.")
    parser.add_argument("--search-only", action="store_true", help="No answer model; only check the contexts.")
    parser.add_argument("--draw", action="store_true", help="Save a picture of each chat's graph.")
    parser.add_argument("--fresh", action="store_true", help="Start this run again from zero.")
    return parser.parse_args()


def load_questions(arguments):
    """Load the benchmark and pick a fixed random sample of questions.

    Returns:
        list of tuple: (conversation, question), grouped so each chat's questions come together.
    """
    if arguments.benchmark == "toy":  conversations = load_toy()
    elif arguments.benchmark == "dmr": conversations = load_dmr(arguments.split)
    else: conversations = load_longmemeval(arguments.split)

    # Every question, sorted by id, shuffled with the fixed seed, then cut to --questions.
    pairs = []
    for conversation in conversations:
        for question in conversation["questions"]:
            pairs.append((
                conversation, 
                question
            ))
    pairs.sort(key=lambda pair: pair[1]["question_id"])
    
    random.Random(config.RANDOM_SEED).shuffle(pairs)
    if arguments.questions > 0:
        pairs = pairs[: arguments.questions]

    # Questions of the same chat next to each other, so each graph is built once.
    pairs.sort(key=lambda pair: pair[0]["conversation_id"])

    return pairs


def build_memory(groq_client, conversation, arguments):
    """
        Triplets 
        -> clean 
        -> graph 
        -> vectors, 
        for one chat (the notebook's cells in order).
    """
    # The chat as lines, like the notebook's `conversation` list.
    conversation_lines = []
    skip_nodes = {"user"}
    for turn in conversation["turns"]:
        conversation_lines.append(f"[{turn['session_date']}] {turn['speaker']}: {turn['text']}")
        skip_nodes.add(clean(turn["speaker"]))

    facts, unreadable_lines = make_triplets(
        groq_client, conversation_lines, conversation["conversation_id"], arguments.triplet_model
    )
    clean_facts(facts)

    
    g = build_graph(facts)
    if arguments.draw:
        draw_graph(g, config.GRAPH_PICTURES_FOLDER / f"{conversation['conversation_id']}.png")

    fact_texts = [f"{f['subject']} {f['relation']} {f['object']}" for f in facts]
    fact_vector = None
    if len(fact_texts) > 0:
        fact_vector = embed(fact_texts)

    return {
        "conversation": conversation_lines,
        "facts": facts,
        "fact_vector": fact_vector,
        "g": g,
        "line_vectors": embed(conversation_lines),
        "skip_nodes": skip_nodes,
    }


def main():
    """Run graph RAG and plain RAG on every picked question; the run logs check and save."""
    arguments = parse_arguments()
    config.GRAPH_RAG_K = arguments.k
    config.GRAPH_RAG_RADIUS = arguments.radius
    config.GRAPH_RAG_MAX_FACT = arguments.max_fact
    config.PLAIN_RAG_K = arguments.plain_k

    run_name = (f"{arguments.benchmark}_{arguments.split}_q{arguments.questions}_k{arguments.k}"
                f"_r{arguments.radius}_m{arguments.max_fact}_pk{arguments.plain_k}_{arguments.triplet_model}")
    if arguments.search_only:
        run_name = run_name + "_search"
    print(f"Run: {run_name}")

    groq_client = GroqClient()
    judge_model = JudgeModel(groq_client)
    graph_log = RunLog(run_name, "graph", judge_model, arguments.fresh)
    plain_log = RunLog(run_name, "plain", judge_model, arguments.fresh)
    ask_model = not arguments.search_only

    pairs = load_questions(arguments)
    memory = None
    memory_chat_id = None
    try:
        for conversation, question in tqdm(pairs, desc="Questions", unit="q"):
            if graph_log.is_done(question) and plain_log.is_done(question):
                continue

            # Build the chat's memory once (questions of the same chat come together).
            if memory_chat_id != conversation["conversation_id"]:
                memory = build_memory(groq_client, conversation, arguments)
                memory_chat_id = conversation["conversation_id"]

            if not graph_log.is_done(question):
                result = graph_rag(groq_client, question["question"], memory, ask_model)
                graph_log.add(question, result["found"], result["context"], result["answer"])

            if not plain_log.is_done(question):
                result = plain_rag(groq_client, question["question"], memory, ask_model)
                plain_log.add(question, result["best"], result["context"], result["answer"])

    except AllKeysUsedUpError as error:
        print(f"{error}\nProgress saved; rerun the same command tomorrow to continue.")
    except KeyboardInterrupt:
        print("Stopped (Ctrl+C). Progress saved; rerun the same command to continue.")

    graph_log.finish()
    plain_log.finish()
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
