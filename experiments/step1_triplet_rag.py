"""
Step 1: triplet graph RAG vs plain RAG, judged, through Groq.

For every question and every method ("graph", "plain"):
    search memory -> the answer model answers from that memory only -> the judge marks it.

Then every WRONG answer is given the step where it went wrong, so you can fix
only that part next:

    extraction      no triplet was taken from the evidence lines
                    -> fix memory/triplet_extractor.py (prompt, group size, ...)
    search          triplets exist, but the search did not put the evidence into memory
                    -> fix memory/triplet_graph.py (k, radius, max_fact, ...)
    search_partial  only part of the evidence reached memory (multi-line answers)
                    -> fix memory/triplet_graph.py
    answer          all evidence was in memory, but the answer was still wrong
                    -> fix harness/answer_model.py (prompt or model)
    unknown         the benchmark marks no evidence lines (DMR, abstention questions):
                    read failures.txt by hand

Every result is saved the moment it is ready, so a stopped run (or all keys
used up for the day) continues where it stopped when you run the same command.

Run from the project folder, for example:

    python -m experiments.step1_triplet_rag --benchmark toy --show-memory
    python -m experiments.step1_triplet_rag --benchmark dmr --questions 20 --radius 1
    python -m experiments.step1_triplet_rag --benchmark longmemeval_s --questions 10

Saved in results/step1/<setting name>/:
    records.jsonl   one line per question and method (everything, for later analysis)
    tables.txt      the tables printed at the end
    failures.txt    every wrong answer with its step, evidence lines, search path and memory
    contexts.txt    every question with its context (facts found), sources (original lines)
                    and answer, easy to read

See every option:  python -m experiments.step1_triplet_rag --help
"""

import argparse
import json
import random
import shutil

from tqdm import tqdm

import config
from data.benchmark_format import load_split
from data.toy_chat import make_toy_conversation
from harness.answer_model import AnswerModel
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.judge_model import JudgeModel
from memory.memory_text import format_turn
from memory.plain_search import PlainSearch
from memory.triplet_extractor import TripletExtractor
from memory.triplet_graph import TripletGraph


# Order of the failure steps in the tables.
FAILURE_STEPS = ["correct", "extraction", "search", "search_partial", "answer", "unknown"]

# Evidence lines saved with each record are cut to this many characters.
EVIDENCE_LINE_MAX_CHARACTERS = 300


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments (defaults come from config.py).

    Returns:
        argparse.Namespace: The chosen settings (see each --help line).
    """
    parser = argparse.ArgumentParser(description="Step 1: triplet graph RAG vs plain RAG, judged, through Groq.")
    parser.add_argument("--benchmark", choices=["toy", "dmr", "longmemeval_s"], default="dmr",
                        help="Which data. 'toy' = the notebook's 10-line chat. Default: dmr.")
    parser.add_argument("--split", choices=["dev", "test"], default=config.DEFAULT_SPLIT,
                        help=f"Development or test part. Default: {config.DEFAULT_SPLIT}.")
    parser.add_argument("--questions", type=int, default=config.DEFAULT_NUMBER_OF_QUESTIONS,
                        help=f"How many questions (fixed random sample; 0 = all). Default: {config.DEFAULT_NUMBER_OF_QUESTIONS}.")
    parser.add_argument("--methods", nargs="+", choices=["graph", "plain"], default=config.DEFAULT_METHODS,
                        help=f"Which searches to compare. Default: {' '.join(config.DEFAULT_METHODS)}.")
    parser.add_argument("--k", type=int, default=config.GRAPH_START_TRIPLETS,
                        help=f"Graph search: start triplets closest to the question. Default: {config.GRAPH_START_TRIPLETS}.")
    parser.add_argument("--radius", type=int, default=config.GRAPH_RADIUS,
                        help=f"Graph search: steps to walk from the start triplets. Default: {config.GRAPH_RADIUS}.")
    parser.add_argument("--max-fact", type=int, default=config.GRAPH_MAX_TRIPLETS,
                        help=f"Graph search: most triplets in the region. Default: {config.GRAPH_MAX_TRIPLETS}.")
    parser.add_argument("--plain-k", type=int, default=config.PLAIN_SEARCH_LINES,
                        help=f"Plain search: closest lines in the context. Default: {config.PLAIN_SEARCH_LINES}.")
    parser.add_argument("--extraction-model", choices=["helper", "main"], default=config.TRIPLET_EXTRACTION_MODEL,
                        help=f"Model that extracts triplets. Default: {config.TRIPLET_EXTRACTION_MODEL}.")
    parser.add_argument("--fresh", action="store_true",
                        help="Delete this setting's saved answers and start again (the triplet cache is kept).")
    parser.add_argument("--show-memory", action="store_true",
                        help="Print the memory, answer and verdict of every question.")
    parser.add_argument("--verbose", action="store_true", help="Print every step of extraction and search.")
    return parser.parse_args()


def apply_arguments_to_config(arguments):
    """Copy the search settings from the terminal into config, so every file uses them.

    Args:
        arguments (argparse.Namespace): From parse_arguments.

    Returns:
        None.
    """
    config.GRAPH_START_TRIPLETS = arguments.k
    config.GRAPH_RADIUS = arguments.radius
    config.GRAPH_MAX_TRIPLETS = arguments.max_fact
    config.PLAIN_SEARCH_LINES = arguments.plain_k


def make_run_folder(arguments):
    """Return this setting's results folder. Its name holds every setting that changes results.

    Args:
        arguments (argparse.Namespace): From parse_arguments.

    Returns:
        pathlib.Path: For example results/step1/dmr_dev_q20_k5_r1_m200_pk4_helper/

    Example:
        make_run_folder(arguments).name  ->  "dmr_dev_q20_k5_r1_m200_pk4_helper"
    """
    folder_name = (
        f"{arguments.benchmark}_{arguments.split}_q{arguments.questions}"
        f"_k{arguments.k}_r{arguments.radius}_m{arguments.max_fact}_pk{arguments.plain_k}"
        f"_{arguments.extraction_model}"
    )
    run_folder = config.RESULTS_FOLDER / "step1" / folder_name

    if arguments.fresh and run_folder.exists():
        shutil.rmtree(run_folder)
        print(f"--fresh: deleted {config.show_path(run_folder)}")

    run_folder.mkdir(parents=True, exist_ok=True)
    return run_folder


# ------------------------------------------------------------------
# Questions
# ------------------------------------------------------------------
def load_question_pairs(benchmark_name, split_name, number_of_questions):
    """Load a fixed random sample of (conversation, question) pairs.

    The pairs are sorted by question id, then shuffled with config.RANDOM_SEED,
    so the same command always uses the same questions.

    Args:
        benchmark_name (str): "toy", "dmr" or "longmemeval_s".
        split_name (str): "dev" or "test" (not used for "toy").
        number_of_questions (int): How many (0 = all).

    Returns:
        list of tuple: (conversation, question) pairs.

    Example:
        pairs = load_question_pairs("toy", "dev", 0)
        len(pairs)  ->  3
    """
    if benchmark_name == "toy":
        conversations = [make_toy_conversation()]
    else:
        conversations = load_split(benchmark_name, split_name)

    question_pairs = []
    for conversation in conversations:
        for question in conversation["questions"]:
            question_pairs.append((conversation, question))

    question_pairs.sort(key=get_pair_question_id)
    random.Random(config.RANDOM_SEED).shuffle(question_pairs)

    if number_of_questions > 0:
        question_pairs = question_pairs[:number_of_questions]
    return question_pairs


def get_pair_question_id(question_pair):
    """Return the question id of a (conversation, question) pair (used for sorting).

    Args:
        question_pair (tuple): (conversation, question).

    Returns:
        str: The question id.
    """
    return question_pair[1]["question_id"]


def group_pairs_by_conversation(question_pairs):
    """Group the pairs by conversation, keeping the sample order (each memory is built once).

    Args:
        question_pairs (list of tuple): (conversation, question) pairs.

    Returns:
        list of tuple: (conversation, list of its questions).

    Example:
        group_pairs_by_conversation(load_question_pairs("toy", "dev", 0))
        ->  [(toy conversation, [3 questions])]
    """
    groups = []
    position_by_id = {}
    for conversation, question in question_pairs:
        conversation_id = conversation["conversation_id"]
        if conversation_id not in position_by_id:
            position_by_id[conversation_id] = len(groups)
            groups.append((conversation, []))
        groups[position_by_id[conversation_id]][1].append(question)
    return groups


# ------------------------------------------------------------------
# Saving and loading records (one JSON line per question and method)
# ------------------------------------------------------------------
def load_records(records_path):
    """Load the records saved so far for this setting (broken lines are skipped).

    Args:
        records_path (pathlib.Path): The records.jsonl file (may not exist).

    Returns:
        list of dict: The saved records.
    """
    records = []
    if not records_path.exists():
        return records

    with open(records_path, "r", encoding="utf-8") as records_file:
        for line in records_file:
            line = line.strip()
            if line == "":
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def save_record(records_path, record):
    """Add one record to the end of the records file, right away.

    Args:
        records_path (pathlib.Path): The records.jsonl file.
        record (dict): One question's result for one method.

    Returns:
        None.
    """
    with open(records_path, "a", encoding="utf-8") as records_file:
        records_file.write(json.dumps(record, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------
# Where did a wrong answer go wrong?
# ------------------------------------------------------------------
def find_failure_step(is_correct, question, memory_turn_numbers, method, turns_with_triplets):
    """Name the step where an answer went wrong (see the top of this file).

    Args:
        is_correct (bool): The judge's verdict.
        question (dict): The question (with evidence_turn_numbers, evidence_source).
        memory_turn_numbers (list of int): Chat lines that were in memory.
        method (str): "graph" or "plain".
        turns_with_triplets (set of int): Turn numbers that gave at least one triplet.

    Returns:
        str: "correct", "extraction", "search", "search_partial", "answer" or "unknown".

    Example:
        find_failure_step(False, {"evidence_turn_numbers": [4, 5]}, [2, 4, 5], "graph", {2, 4, 5})
        ->  "answer"   (all evidence was in memory, the answer was still wrong)
    """
    if is_correct:
        return "correct"

    evidence = set(question.get("evidence_turn_numbers", []))
    if len(evidence) == 0:
        return "unknown"

    in_memory = evidence & set(memory_turn_numbers)

    # When the benchmark marks only whole sessions, one evidence line in memory is enough.
    if question.get("evidence_source") == "whole_answer_sessions":
        evidence_complete = len(in_memory) > 0
    else:
        evidence_complete = in_memory == evidence

    if evidence_complete:
        return "answer"
    if len(in_memory) > 0:
        return "search_partial"
    if method == "graph" and len(evidence & turns_with_triplets) == 0:
        return "extraction"
    return "search"


def evidence_found_flags(question, memory_turn_numbers):
    """Search-side measure (no model): is any / all of the evidence in memory?

    Args:
        question (dict): The question.
        memory_turn_numbers (list of int): Chat lines in memory.

    Returns:
        tuple: (any_found, all_found); both None when no evidence is marked.

    Example:
        evidence_found_flags({"evidence_turn_numbers": [4, 5]}, [2, 4])  ->  (True, False)
    """
    evidence = set(question.get("evidence_turn_numbers", []))
    if len(evidence) == 0:
        return None, None
    in_memory = evidence & set(memory_turn_numbers)
    return len(in_memory) > 0, in_memory == evidence


# ------------------------------------------------------------------
# One question, one method
# ------------------------------------------------------------------
def run_one_question(tools, conversation, question, method, turns_with_triplets):
    """Search, answer, judge and diagnose one question with one method.

    Args:
        tools (dict): "triplet_graph", "plain_search", "answer_model", "judge_model".
        conversation (dict): The conversation.
        question (dict): The question.
        method (str): "graph" or "plain".
        turns_with_triplets (set of int): Turn numbers that gave at least one triplet.

    Returns:
        dict: The record to save.

    Raises:
        AllKeysUsedUpError: Passed on from the Groq client.
    """
    # Step 1: search.
    if method == "graph":
        found = tools["triplet_graph"].graph_search(question["question"])
    else:
        found = tools["plain_search"].plain_search(question["question"])

    # Step 2: answer from that memory only.
    answer_result = tools["answer_model"].answer(question, found["memory_text"])

    # Step 3: judge.
    verdict = tools["judge_model"].judge(
        question_text=question["question"],
        correct_answer=question["answer"],
        model_answer=answer_result["final_answer"],
        question_type=question["question_type"],
        is_abstention=question.get("is_abstention", False),
    )

    # Step 4: where did it go wrong (if it did)?
    failure_step = find_failure_step(verdict.is_correct, question, found["turn_numbers"], method, turns_with_triplets)
    any_found, all_found = evidence_found_flags(question, found["turn_numbers"])

    # The evidence lines themselves, so failures.txt can show them.
    evidence_lines = []
    turn_by_number = {}
    for turn in conversation["turns"]:
        turn_by_number[turn["turn_number"]] = turn
    for turn_number in question.get("evidence_turn_numbers", [])[:10]:
        if turn_number in turn_by_number:
            evidence_lines.append(format_turn(turn_by_number[turn_number])[:EVIDENCE_LINE_MAX_CHARACTERS])

    return {
        "question_id": question["question_id"],
        "conversation_id": conversation["conversation_id"],
        "method": method,
        "question_type": question["question_type"],
        "question": question["question"],
        "correct_answer": question["answer"],
        "model_answer": answer_result["final_answer"],
        "is_correct": verdict.is_correct,
        "verdict_was_unclear": verdict.verdict_was_unclear,
        "failure_step": failure_step,
        "evidence_found": any_found,
        "all_evidence_found": all_found,
        "evidence_turn_numbers": question.get("evidence_turn_numbers", []),
        "evidence_lines": evidence_lines,
        "memory_turn_numbers": found["turn_numbers"],
        "memory_tokens": found["memory_tokens"],
        "triplet_count": found["triplet_count"],
        "trace": found["trace"],
        "search_seconds": round(found["search_seconds"], 4),
        "answer_seconds": round(answer_result["seconds"], 2),
        "error": answer_result["error"],
        "memory_stats": tools["triplet_graph"].get_stats(),
        "context_facts": found["context_facts"],
        "source_lines": found["source_lines"],
        "memory_text": found["memory_text"],
        "full_reply": answer_result["full_reply"],
    }


def show_one_record(record):
    """Print one question's result (for --show-memory).

    Args:
        record (dict): A saved record.

    Returns:
        None.
    """
    tqdm.write("-" * 70)
    tqdm.write(f"[{record['method']}] {record['question_id']} | {record['failure_step'].upper()} "
               f"| context {record['memory_tokens']} tokens")
    tqdm.write(f"Q: {record['question']}")
    tqdm.write(f"Correct: {record['correct_answer']}")
    tqdm.write(f"Answer : {record['model_answer']}")
    tqdm.write("Context:")
    tqdm.write(record["memory_text"])


# ------------------------------------------------------------------
# Tables and the failure list
# ------------------------------------------------------------------
def percent(part, whole):
    """Write part/whole as a percentage with one decimal ("-" when whole is 0).

    Args:
        part (int): Count of hits.
        whole (int): Count of all.

    Returns:
        str: For example "75.0%".
    """
    if whole == 0:
        return "-"
    return f"{100.0 * part / whole:.1f}%"


def records_of_method(records, method):
    """Return the records of one method.

    Args:
        records (list of dict): All records.
        method (str): "graph" or "plain".

    Returns:
        list of dict: That method's records.
    """
    method_records = []
    for record in records:
        if record["method"] == method:
            method_records.append(record)
    return method_records


def build_tables(records, methods, extraction_counts):
    """Write every result table as one text (printed and saved).

    Args:
        records (list of dict): Every saved record of this setting.
        methods (list of str): The methods compared.
        extraction_counts (dict): From TripletExtractor.get_counts (this run only).

    Returns:
        str: The tables.
    """
    lines = []

    # Table 1: results per method.
    lines.append("Results per method")
    lines.append(f"  {'Method':<8} {'Questions':>9} {'Correct':>8} {'Evidence':>10} {'All evid.':>10} {'Context':>8} {'Search':>8}")
    lines.append(f"  {'':<8} {'':>9} {'':>8} {'in context':>10} {'in context':>10} {'tokens':>8} {'ms':>8}")
    for method in methods:
        method_records = records_of_method(records, method)
        if len(method_records) == 0:
            continue

        correct_count = 0
        evidence_count = 0
        all_evidence_count = 0
        with_evidence_count = 0
        total_tokens = 0
        total_seconds = 0.0
        for record in method_records:
            if record["is_correct"]:
                correct_count = correct_count + 1
            if record["evidence_found"] is not None:
                with_evidence_count = with_evidence_count + 1
                if record["evidence_found"]:
                    evidence_count = evidence_count + 1
                if record["all_evidence_found"]:
                    all_evidence_count = all_evidence_count + 1
            total_tokens = total_tokens + record["memory_tokens"]
            total_seconds = total_seconds + record["search_seconds"]

        lines.append(
            f"  {method:<8} {len(method_records):>9} {percent(correct_count, len(method_records)):>8} "
            f"{percent(evidence_count, with_evidence_count):>10} {percent(all_evidence_count, with_evidence_count):>10} "
            f"{total_tokens / len(method_records):>8.0f} {1000 * total_seconds / len(method_records):>8.1f}"
        )

    # Table 2: where answers went wrong (the gaps to fix next).
    lines.append("")
    lines.append("Where answers went wrong (see failures.txt for each one)")
    header = f"  {'Step':<16}"
    for method in methods:
        header = header + f" {method:>10}"
    lines.append(header)
    for step_name in FAILURE_STEPS:
        row = f"  {step_name:<16}"
        for method in methods:
            step_count = 0
            for record in records_of_method(records, method):
                if record["failure_step"] == step_name:
                    step_count = step_count + 1
            row = row + f" {step_count:>10}"
        lines.append(row)

    # Table 3: correct per question type (only with more than one type).
    question_type_set = set()
    for record in records:
        question_type_set.add(record["question_type"])
    question_types = sorted(question_type_set)
    if len(question_types) > 1:
        lines.append("")
        lines.append("Correct per question type")
        header = f"  {'Question type':<28}"
        for method in methods:
            header = header + f" {method:>14}"
        lines.append(header)
        for question_type in question_types:
            row = f"  {question_type:<28}"
            for method in methods:
                type_count = 0
                correct_count = 0
                for record in records_of_method(records, method):
                    if record["question_type"] == question_type:
                        type_count = type_count + 1
                        if record["is_correct"]:
                            correct_count = correct_count + 1
                cell = f"{percent(correct_count, type_count)} ({type_count})"
                row = row + f" {cell:>14}"
            lines.append(row)

    # Table 4: memory size per conversation = how the graph scales.
    stats_by_conversation = {}
    for record in records:
        stats_by_conversation[record["conversation_id"]] = record["memory_stats"]
    all_stats = list(stats_by_conversation.values())
    if len(all_stats) > 0:
        lines.append("")
        lines.append(f"Graph size ({len(all_stats)} conversations)")
        lines.append(f"  {'':<16} {'average':>10} {'largest':>10}")
        for key in ["turns", "triplets", "nodes", "links", "build_seconds"]:
            values = []
            for stats in all_stats:
                values.append(stats[key])
            lines.append(f"  {key:<16} {sum(values) / len(values):>10.1f} {max(values):>10.1f}")

    # Table 5: extraction work in THIS run.
    lines.append("")
    lines.append("Triplet extraction (this run)")
    lines.append(
        f"  groups {extraction_counts['groups']:,} | from cache {extraction_counts['groups_from_cache']:,} | "
        f"model calls {extraction_counts['model_calls']:,} | unreadable {extraction_counts['unreadable_replies']} | "
        f"too large {extraction_counts['too_large_groups']} | bad line numbers {extraction_counts['triplets_with_bad_line_number']}"
    )
    return "\n".join(lines)


def write_failures_file(records, failures_path):
    """Write every wrong answer, grouped by the step where it went wrong, for reading by hand.

    Args:
        records (list of dict): Every saved record.
        failures_path (pathlib.Path): Where to write failures.txt.

    Returns:
        int: How many wrong answers were written.
    """
    wrong_count = 0
    with open(failures_path, "w", encoding="utf-8") as failures_file:
        for step_name in FAILURE_STEPS:
            if step_name == "correct":
                continue

            for record in records:
                if record["failure_step"] != step_name:
                    continue
                wrong_count = wrong_count + 1

                failures_file.write("=" * 70 + "\n")
                failures_file.write(f"STEP: {step_name.upper()} | {record['method']} | {record['question_id']} "
                                    f"| {record['question_type']}\n")
                failures_file.write(f"Q:       {record['question']}\n")
                failures_file.write(f"Correct: {record['correct_answer']}\n")
                failures_file.write(f"Answer:  {record['model_answer']}\n")
                failures_file.write(f"Evidence lines {record['evidence_turn_numbers'][:10]} | "
                                    f"in memory: {record['memory_turn_numbers'][:30]}\n")
                for evidence_line in record["evidence_lines"]:
                    failures_file.write(f"  {evidence_line}\n")
                failures_file.write("Search path:\n")
                for trace_step, labels in record["trace"].items():
                    failures_file.write(f"  {trace_step}: {labels[:8]}\n")
                failures_file.write("Context:\n")
                failures_file.write(record["memory_text"] + "\n")
    return wrong_count


def write_contexts_file(records, contexts_path):
    """Write every question with its context, sources and answer, one block per question and method.

    Example block:
        QUESTION: When is the dinner?   [toy_q1 | graph | CORRECT]
        CONTEXT (facts found):
          - dinner moved to saturday
        SOURCE (original chat lines):
          [session 1 | turn 9] user: Actually, dinner moved to Saturday.
        ANSWER:         Saturday.
        CORRECT ANSWER: Saturday (it moved from Friday).

    Args:
        records (list of dict): Every saved record.
        contexts_path (pathlib.Path): Where to write contexts.txt.

    Returns:
        None.
    """
    # Same question, both methods next to each other.
    sorted_records = sorted(records, key=get_record_sort_key)

    with open(contexts_path, "w", encoding="utf-8") as contexts_file:
        for record in sorted_records:
            if record["is_correct"]:
                verdict_text = "CORRECT"
            else:
                verdict_text = "WRONG"

            contexts_file.write("=" * 70 + "\n")
            contexts_file.write(f"QUESTION: {record['question']}   "
                                f"[{record['question_id']} | {record['method']} | {verdict_text}]\n")

            context_facts = record.get("context_facts", [])
            contexts_file.write("CONTEXT (facts found):\n")
            if len(context_facts) == 0:
                contexts_file.write("  (none: plain search uses the lines only)\n")
            for fact_text in context_facts:
                contexts_file.write(f"  - {fact_text}\n")

            contexts_file.write("SOURCE (original chat lines):\n")
            for source_line in record.get("source_lines", []):
                contexts_file.write(f"  {source_line}\n")

            contexts_file.write(f"ANSWER:         {record['model_answer']}\n")
            contexts_file.write(f"CORRECT ANSWER: {record['correct_answer']}\n")


def get_record_sort_key(record):
    """Sort key for contexts.txt: by question, then by method.

    Args:
        record (dict): A saved record.

    Returns:
        tuple: (question_id, method).
    """
    return (record["question_id"], record["method"])


def running_accuracy_text(records, methods):
    """Short text for the progress bar, for example "graph 80.0% | plain 75.0%".

    Args:
        records (list of dict): Records so far.
        methods (list of str): The methods.

    Returns:
        str: The text.
    """
    parts = []
    for method in methods:
        method_records = records_of_method(records, method)
        correct_count = 0
        for record in method_records:
            if record["is_correct"]:
                correct_count = correct_count + 1
        parts.append(f"{method} {percent(correct_count, len(method_records))}")
    return " | ".join(parts)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    """Run every question with every method, then print and save the tables and failures.

    Returns:
        None.
    """
    arguments = parse_arguments()
    apply_arguments_to_config(arguments)
    run_folder = make_run_folder(arguments)
    records_path = run_folder / "records.jsonl"

    print("=" * 70)
    print(f"Step 1 | triplet graph RAG | {arguments.benchmark} {arguments.split} | methods: {', '.join(arguments.methods)}")
    print(f"graph: k {arguments.k} | radius {arguments.radius} | max_fact {arguments.max_fact} "
          f"| plain: k {arguments.plain_k} | extraction: {arguments.extraction_model}")
    print(f"Saving to {config.show_path(run_folder)}/")
    print("=" * 70)

    # Step 1: the questions, and what is already done (resume).
    question_pairs = load_question_pairs(arguments.benchmark, arguments.split, arguments.questions)
    conversation_groups = group_pairs_by_conversation(question_pairs)

    records = load_records(records_path)
    done_keys = set()
    for record in records:
        done_keys.add((record["question_id"], record["method"]))

    questions_done = 0
    for conversation, question in question_pairs:
        all_methods_done = True
        for method in arguments.methods:
            if (question["question_id"], method) not in done_keys:
                all_methods_done = False
        if all_methods_done:
            questions_done = questions_done + 1
    print(f"Questions: {len(question_pairs)} in {len(conversation_groups)} conversations | already done: {questions_done}")

    # Step 2: the tools (every model call goes through the one Groq client).
    groq_client = GroqClient()
    triplet_extractor = TripletExtractor(groq_client, model_choice=arguments.extraction_model, verbose=arguments.verbose)
    tools = {
        "answer_model": AnswerModel(groq_client),
        "judge_model": JudgeModel(groq_client),
    }

    # Step 3: conversation by conversation.
    progress_bar = tqdm(total=len(question_pairs), initial=questions_done, desc="Questions", unit="q")
    stop_message = ""
    try:
        for conversation, questions in conversation_groups:

            # Skip a conversation whose questions are all done (no extraction needed).
            pending_questions = []
            for question in questions:
                for method in arguments.methods:
                    if (question["question_id"], method) not in done_keys:
                        pending_questions.append(question)
                        break
            if len(pending_questions) == 0:
                continue

            # Build this conversation's memory (triplets come from the cache when possible).
            triplets = triplet_extractor.extract_from_conversation(conversation)
            tools["triplet_graph"] = TripletGraph(conversation, triplets, verbose=arguments.verbose)
            tools["plain_search"] = PlainSearch(conversation)

            turns_with_triplets = set()
            for triplet in triplets:
                turns_with_triplets.add(triplet["turn_number"])

            for question in pending_questions:
                for method in arguments.methods:
                    if (question["question_id"], method) in done_keys:
                        continue

                    record = run_one_question(tools, conversation, question, method, turns_with_triplets)
                    save_record(records_path, record)
                    records.append(record)
                    done_keys.add((question["question_id"], method))

                    if arguments.show_memory:
                        show_one_record(record)

                progress_bar.update(1)
                progress_bar.set_postfix_str(running_accuracy_text(records, arguments.methods))

    except AllKeysUsedUpError as error:
        stop_message = f"{error}\nProgress saved; rerun the same command tomorrow to continue."
    except KeyboardInterrupt:
        stop_message = "Stopped by you (Ctrl+C). Progress saved; rerun the same command to continue."
    progress_bar.close()

    # Step 4: tables and the failure list.
    tables_text = build_tables(records, arguments.methods, triplet_extractor.get_counts())
    print()
    print("=" * 70)
    print(tables_text)
    print("=" * 70)
    groq_client.print_usage_summary()

    with open(run_folder / "tables.txt", "w", encoding="utf-8") as tables_file:
        tables_file.write(tables_text + "\n")
    wrong_count = write_failures_file(records, run_folder / "failures.txt")
    write_contexts_file(records, run_folder / "contexts.txt")

    print(f"Saved: {config.show_path(run_folder)}/ (records.jsonl, tables.txt, contexts.txt, "
          f"failures.txt: {wrong_count} wrong answers)")
    if stop_message != "":
        print()
        print(stop_message)


if __name__ == "__main__":
    main()
