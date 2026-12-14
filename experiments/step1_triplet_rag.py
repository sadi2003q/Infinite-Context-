"""
Step 1: triplet graph RAG vs plain RAG, through Groq, with the SEARCH measured separately.

For every question and every method ("graph", "plain"):
    1. search          -> a context (facts + original chat lines)
    2. context check   -> the judge says whether the context holds the correct answer
    3. answer + judge  -> the answer model answers from the context; the judge marks it
                          (skipped with --search-only)

Every question then gets one result:

    correct       the answer was right
    answer_miss   the context HELD the answer, but the answer model got it wrong
                  -> a model problem (set aside for now)
    search_miss   the context did NOT hold the answer
                  -> a search problem: this is what we fix first
    found         (--search-only) the context held the answer
    not_checked   abstention questions: there is no answer to find

The main search number is "Answer in context": the share of questions whose
context holds the answer. It does not depend on the answer model at all.

Every result is saved the moment it is ready, so a stopped run (or all keys
used up for the day) continues where it stopped when you run the same command.

Run from the project folder, for example:

    python -m experiments.step1_triplet_rag --benchmark toy --show-memory
    python -m experiments.step1_triplet_rag --benchmark dmr --questions 0 --search-only
    python -m experiments.step1_triplet_rag --benchmark dmr --questions 0

Saved in results/step1/<setting name>/:
    records.jsonl       one line per question and method (everything, for later analysis)
    tables.txt          the tables printed at the end
    contexts.txt        every question: context (facts found), sources (original lines), answer
    search_misses.txt   every question whose context did NOT hold the answer (fix these first)
    answer_misses.txt   every question whose context held the answer but the answer was wrong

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
from memory.plain_search import PlainSearch
from memory.triplet_extractor import TripletExtractor
from memory.triplet_graph import TripletGraph


# Every possible result of one question, in the order the tables show them.
RESULT_NAMES = ["correct", "found", "answer_miss", "search_miss", "not_checked"]


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments (defaults come from config.py).

    Returns:
        argparse.Namespace: The chosen settings (see each --help line).
    """
    parser = argparse.ArgumentParser(description="Step 1: triplet graph RAG vs plain RAG, search measured separately.")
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
    parser.add_argument("--search-only", action="store_true",
                        help="Measure the search only: check whether each context holds the answer, "
                             "and skip the answer model (fewer calls).")
    parser.add_argument("--fresh", action="store_true",
                        help="Delete this setting's saved results and start again (the triplet cache is kept).")
    parser.add_argument("--show-memory", action="store_true",
                        help="Print the context, answer and result of every question.")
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
        pathlib.Path: For example results/step1/dmr_dev_q0_k5_r1_m200_pk4_helper_search/
            ("_search" at the end when --search-only is used).

    Example:
        make_run_folder(arguments).name  ->  "dmr_dev_q0_k5_r1_m200_pk4_helper"
    """
    folder_name = (
        f"{arguments.benchmark}_{arguments.split}_q{arguments.questions}"
        f"_k{arguments.k}_r{arguments.radius}_m{arguments.max_fact}_pk{arguments.plain_k}"
        f"_{arguments.extraction_model}"
    )
    if arguments.search_only:
        folder_name = folder_name + "_search"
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
    """Group the pairs by conversation, keeping the sample order (each graph is built once).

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
    """Load the records saved so far for this setting.

    Broken lines are skipped. Records from an older version of this script (with
    no "result") are skipped too, so those questions are simply run again.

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
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "result" not in record:
                continue
            records.append(record)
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
# One question, one method
# ------------------------------------------------------------------
def name_the_result(answer_in_context, is_correct, search_only):
    """Give one question its result name (see the top of this file).

    Args:
        answer_in_context (bool or None): Did the context hold the answer?
            None for abstention questions (nothing to find).
        is_correct (bool or None): The judge's verdict (None with --search-only).
        search_only (bool): True if the answer model was skipped.

    Returns:
        str: "correct", "found", "answer_miss", "search_miss" or "not_checked".

    Example:
        name_the_result(True, False, False)  ->  "answer_miss"
        name_the_result(False, None, True)   ->  "search_miss"
    """
    if search_only:
        if answer_in_context is None:
            return "not_checked"
        if answer_in_context:
            return "found"
        return "search_miss"

    if is_correct:
        return "correct"
    if answer_in_context is None:
        return "not_checked"
    if answer_in_context:
        return "answer_miss"
    return "search_miss"


def run_one_question(tools, conversation, question, method, search_only):
    """Search, check the context, and (unless search_only) answer and judge one question.

    Args:
        tools (dict): "triplet_graph", "plain_search", "answer_model", "judge_model".
        conversation (dict): The conversation.
        question (dict): The question.
        method (str): "graph" or "plain".
        search_only (bool): True = skip the answer model and the answer judge.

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

    # Step 2: does the context hold the answer? (abstention questions have nothing to find)
    answer_in_context = None
    if not question.get("is_abstention", False):
        context_verdict = tools["judge_model"].context_has_answer(
            question_text=question["question"],
            correct_answer=question["answer"],
            context_text=found["memory_text"],
        )
        answer_in_context = context_verdict.is_correct

    # Step 3: answer from the context only, and judge the answer.
    model_answer = ""
    full_reply = ""
    is_correct = None
    error_text = ""
    if not search_only:
        answer_result = tools["answer_model"].answer(question, found["memory_text"])
        model_answer = answer_result["final_answer"]
        full_reply = answer_result["full_reply"]
        error_text = answer_result["error"]

        verdict = tools["judge_model"].judge(
            question_text=question["question"],
            correct_answer=question["answer"],
            model_answer=model_answer,
            question_type=question["question_type"],
            is_abstention=question.get("is_abstention", False),
        )
        is_correct = verdict.is_correct

    return {
        "question_id": question["question_id"],
        "conversation_id": conversation["conversation_id"],
        "method": method,
        "question_type": question["question_type"],
        "question": question["question"],
        "correct_answer": question["answer"],
        "answer_in_context": answer_in_context,
        "model_answer": model_answer,
        "is_correct": is_correct,
        "result": name_the_result(answer_in_context, is_correct, search_only),
        "context_facts": found["context_facts"],
        "source_lines": found["source_lines"],
        "trace": found["trace"],
        "memory_tokens": found["memory_tokens"],
        "triplet_count": found["triplet_count"],
        "search_seconds": round(found["search_seconds"], 4),
        "error": error_text,
        "graph_stats": tools["triplet_graph"].get_stats(),
        "memory_text": found["memory_text"],
        "full_reply": full_reply,
    }


def show_one_record(record):
    """Print one question's result (for --show-memory).

    Args:
        record (dict): A saved record.

    Returns:
        None.
    """
    tqdm.write("-" * 70)
    tqdm.write(f"[{record['method']}] {record['question_id']} | {record['result'].upper()} "
               f"| context {record['memory_tokens']} tokens")
    tqdm.write(f"Q: {record['question']}")
    tqdm.write(f"Correct answer: {record['correct_answer']}")
    tqdm.write(f"Model answer  : {record['model_answer']}")
    tqdm.write("Context:")
    tqdm.write(record["memory_text"])


# ------------------------------------------------------------------
# Tables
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


def count_method_numbers(method_records):
    """Count the numbers of one method for the main table.

    Args:
        method_records (list of dict): One method's records.

    Returns:
        dict: questions, checked (questions with an answer to find), in_context,
            answered (judged), correct, total_tokens, total_search_seconds.
    """
    numbers = {"questions": len(method_records), "checked": 0, "in_context": 0, "answered": 0,
               "correct": 0, "total_tokens": 0, "total_search_seconds": 0.0}

    for record in method_records:
        if record.get("answer_in_context") is not None:
            numbers["checked"] = numbers["checked"] + 1
            if record["answer_in_context"]:
                numbers["in_context"] = numbers["in_context"] + 1
        if record.get("is_correct") is not None:
            numbers["answered"] = numbers["answered"] + 1
            if record["is_correct"]:
                numbers["correct"] = numbers["correct"] + 1
        numbers["total_tokens"] = numbers["total_tokens"] + record["memory_tokens"]
        numbers["total_search_seconds"] = numbers["total_search_seconds"] + record["search_seconds"]
    return numbers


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

    # Table 1: the search number (answer in context) and the final number (correct).
    lines.append("Results per method")
    lines.append(f"  {'Method':<8} {'Questions':>9} {'Answer in':>10} {'Correct':>8} {'Context':>8} {'Search':>8}")
    lines.append(f"  {'':<8} {'':>9} {'context':>10} {'':>8} {'tokens':>8} {'ms':>8}")
    for method in methods:
        method_records = records_of_method(records, method)
        if len(method_records) == 0:
            continue
        numbers = count_method_numbers(method_records)
        average_tokens = numbers["total_tokens"] / numbers["questions"]
        average_ms = 1000 * numbers["total_search_seconds"] / numbers["questions"]
        lines.append(
            f"  {method:<8} {numbers['questions']:>9} {percent(numbers['in_context'], numbers['checked']):>10} "
            f"{percent(numbers['correct'], numbers['answered']):>8} {average_tokens:>8.0f} {average_ms:>8.1f}"
        )

    # Table 2: how many questions got each result.
    lines.append("")
    lines.append("Result of each question (search_misses.txt and answer_misses.txt list them)")
    header = f"  {'Result':<14}"
    for method in methods:
        header = header + f" {method:>10}"
    lines.append(header)
    for result_name in RESULT_NAMES:
        row = f"  {result_name:<14}"
        row_total = 0
        for method in methods:
            result_count = 0
            for record in records_of_method(records, method):
                if record["result"] == result_name:
                    result_count = result_count + 1
            row_total = row_total + result_count
            row = row + f" {result_count:>10}"
        if row_total > 0:
            lines.append(row)

    # Table 3: answer in context per question type (only with more than one type).
    question_type_set = set()
    for record in records:
        question_type_set.add(record["question_type"])
    question_types = sorted(question_type_set)
    if len(question_types) > 1:
        lines.append("")
        lines.append("Answer in context per question type")
        header = f"  {'Question type':<28}"
        for method in methods:
            header = header + f" {method:>14}"
        lines.append(header)
        for question_type in question_types:
            row = f"  {question_type:<28}"
            for method in methods:
                type_records = []
                for record in records_of_method(records, method):
                    if record["question_type"] == question_type:
                        type_records.append(record)
                numbers = count_method_numbers(type_records)
                cell = f"{percent(numbers['in_context'], numbers['checked'])} ({numbers['checked']})"
                row = row + f" {cell:>14}"
            lines.append(row)

    # Table 4: graph size per conversation.
    stats_by_conversation = {}
    for record in records:
        stats_by_conversation[record["conversation_id"]] = record["graph_stats"]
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


# ------------------------------------------------------------------
# Readable files
# ------------------------------------------------------------------
def write_one_block(output_file, record):
    """Write one question's block: question, context, sources, start of the search, answers.

    Example block:
        QUESTION: When is the dinner?   [toy_q1 | graph | CORRECT]
        CONTEXT (facts found):
          - dinner moved to saturday
        SOURCE (original chat lines):
          [session 1 | turn 9] user: Actually, dinner moved to Saturday.
        SEARCH START: dinner moved to saturday (0.71, turn 9)
        ANSWER IN CONTEXT: yes
        MODEL ANSWER:   Saturday.
        CORRECT ANSWER: Saturday (it moved from Friday).

    Args:
        output_file (file): An open text file.
        record (dict): A saved record.

    Returns:
        None.
    """
    output_file.write("=" * 70 + "\n")
    output_file.write(f"QUESTION: {record['question']}   "
                      f"[{record['question_id']} | {record['method']} | {record['result'].upper()}]\n")

    context_facts = record.get("context_facts", [])
    output_file.write("CONTEXT (facts found):\n")
    if len(context_facts) == 0:
        output_file.write("  (none: plain search uses the lines only)\n")
    for fact_text in context_facts:
        output_file.write(f"  - {fact_text}\n")

    output_file.write("SOURCE (original chat lines):\n")
    for source_line in record.get("source_lines", []):
        output_file.write(f"  {source_line}\n")

    # Where the search started (graph: start triplets; plain: closest lines).
    start_labels = record["trace"].get("start", record["trace"].get("closest", []))
    output_file.write(f"SEARCH START: {'; '.join(start_labels)}\n")

    answer_in_context = record.get("answer_in_context")
    if answer_in_context is None:
        answer_in_context_text = "not checked"
    elif answer_in_context:
        answer_in_context_text = "yes"
    else:
        answer_in_context_text = "no"
    output_file.write(f"ANSWER IN CONTEXT: {answer_in_context_text}\n")

    if record.get("is_correct") is not None:
        output_file.write(f"MODEL ANSWER:   {record['model_answer']}\n")
    output_file.write(f"CORRECT ANSWER: {record['correct_answer']}\n")


def get_record_sort_key(record):
    """Sort key for the readable files: by question, then by method.

    Args:
        record (dict): A saved record.

    Returns:
        tuple: (question_id, method).
    """
    return (record["question_id"], record["method"])


def write_readable_files(records, run_folder):
    """Write contexts.txt (every question), search_misses.txt and answer_misses.txt.

    Args:
        records (list of dict): Every saved record.
        run_folder (pathlib.Path): This setting's results folder.

    Returns:
        dict: How many blocks each file got, for example {"search_misses.txt": 26, ...}.
    """
    sorted_records = sorted(records, key=get_record_sort_key)

    # Which results go into which file (None = every record).
    file_rules = [
        ("contexts.txt", None),
        ("search_misses.txt", "search_miss"),
        ("answer_misses.txt", "answer_miss"),
    ]

    block_counts = {}
    for file_name, wanted_result in file_rules:
        block_count = 0
        with open(run_folder / file_name, "w", encoding="utf-8") as output_file:
            for record in sorted_records:
                if wanted_result is not None and record["result"] != wanted_result:
                    continue
                write_one_block(output_file, record)
                block_count = block_count + 1
        block_counts[file_name] = block_count
    return block_counts


def running_progress_text(records, methods, search_only):
    """Short text for the progress bar, for example "graph 73.0% in ctx | plain 71.0% in ctx".

    Args:
        records (list of dict): Records so far.
        methods (list of str): The methods.
        search_only (bool): Show only "answer in context" (True) or also "correct" (False).

    Returns:
        str: The text.
    """
    parts = []
    for method in methods:
        numbers = count_method_numbers(records_of_method(records, method))
        text = f"{method} {percent(numbers['in_context'], numbers['checked'])} in ctx"
        if not search_only:
            text = text + f", {percent(numbers['correct'], numbers['answered'])} right"
        parts.append(text)
    return " | ".join(parts)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    """Run every question with every method, then print and save the tables and readable files.

    Returns:
        None.
    """
    arguments = parse_arguments()
    apply_arguments_to_config(arguments)
    run_folder = make_run_folder(arguments)
    records_path = run_folder / "records.jsonl"

    if arguments.search_only:
        mode_text = "search only"
    else:
        mode_text = "search + answer"
    print("=" * 70)
    print(f"Step 1 | {arguments.benchmark} {arguments.split} | methods: {', '.join(arguments.methods)} | {mode_text}")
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

            # Build this conversation's graph (triplets come from the cache when possible).
            triplets = triplet_extractor.extract_from_conversation(conversation)
            tools["triplet_graph"] = TripletGraph(conversation, triplets, verbose=arguments.verbose)
            tools["plain_search"] = PlainSearch(conversation)

            for question in pending_questions:
                for method in arguments.methods:
                    if (question["question_id"], method) in done_keys:
                        continue

                    record = run_one_question(tools, conversation, question, method, arguments.search_only)
                    save_record(records_path, record)
                    records.append(record)
                    done_keys.add((question["question_id"], method))

                    if arguments.show_memory:
                        show_one_record(record)

                progress_bar.update(1)
                progress_bar.set_postfix_str(running_progress_text(records, arguments.methods, arguments.search_only))

    except AllKeysUsedUpError as error:
        stop_message = f"{error}\nProgress saved; rerun the same command tomorrow to continue."
    except KeyboardInterrupt:
        stop_message = "Stopped by you (Ctrl+C). Progress saved; rerun the same command to continue."
    progress_bar.close()

    # Step 4: tables and the readable files.
    tables_text = build_tables(records, arguments.methods, triplet_extractor.get_counts())
    print()
    print("=" * 70)
    print(tables_text)
    print("=" * 70)
    groq_client.print_usage_summary()

    with open(run_folder / "tables.txt", "w", encoding="utf-8") as tables_file:
        tables_file.write(tables_text + "\n")
    block_counts = write_readable_files(records, run_folder)

    print(f"Saved in {config.show_path(run_folder)}/: records.jsonl, tables.txt, contexts.txt, "
          f"search_misses.txt ({block_counts['search_misses.txt']}), "
          f"answer_misses.txt ({block_counts['answer_misses.txt']})")
    if stop_message != "":
        print()
        print(stop_message)


if __name__ == "__main__":
    main()
