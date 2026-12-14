"""
Graph RAG, part 6: the running file. Runs graph RAG and plain RAG on a benchmark.

For every chat:
    1. triplet_maker.make_triplets   -> facts (saved, so a rerun makes no calls)
    2. graph_builder                 -> clean the names, build the graph (and draw it with --draw)
    3. embedding                     -> fact vectors and line vectors
For every question and method ("graph", "plain"):
    4. llm_call.graph_rag / plain_rag -> context and answer
    5. the judge checks two things:
         - does the CONTEXT hold the correct answer?  (the search)
         - is the ANSWER correct?                     (the model; skipped with --search-only)

Every question gets one result:
    correct       the answer was right
    answer_miss   the context held the answer, but the model got it wrong (a model problem)
    search_miss   the context did NOT hold the answer (a search problem: fix these first)
    found         (--search-only) the context held the answer
    not_checked   abstention questions: there is no answer to find

Run from the project folder, for example:

    python -m graphrag.run --benchmark toy --show --draw
    python -m graphrag.run --benchmark dmr --questions 0 --search-only
    python -m graphrag.run --benchmark dmr --questions 0 --k 5 --radius 1 --max-fact 200

Saved in results/runs/<setting name>/:
    records.jsonl       one line per question and method
    tables.txt          the tables printed at the end
    contexts.txt        every question: question, start facts, context (Fact + Source), answer
    search_misses.txt   only the questions whose context did NOT hold the answer
    answer_misses.txt   only the questions whose context held the answer but the answer was wrong

See every option:  python -m graphrag.run --help
"""

import argparse
import json
import random
import shutil

from tqdm import tqdm

import config
from graphrag.embedding import embed
from graphrag.graph_builder import build_graph
from graphrag.graph_builder import clean
from graphrag.graph_builder import clean_facts
from graphrag.graph_builder import draw_graph
from graphrag.llm_call import graph_rag
from graphrag.llm_call import plain_rag
from graphrag.triplet_maker import make_triplets
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.groq_client import RequestTooLargeError
from harness.judge_model import JudgeModel


# Every possible result, in the order the tables show them.
RESULT_NAMES = ["correct", "found", "answer_miss", "search_miss", "not_checked"]


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments (defaults come from config.py).

    Returns:
        argparse.Namespace: The chosen settings (see each --help line).
    """
    parser = argparse.ArgumentParser(description="Graph RAG vs plain RAG on a benchmark.")
    parser.add_argument("--benchmark", choices=["toy", "dmr", "longmemeval"], default="dmr",
                        help="Which data. 'toy' = the notebook's 10-line chat. Default: dmr.")
    parser.add_argument("--split", choices=["dev", "test"], default=config.DEFAULT_SPLIT,
                        help=f"Development or test part. Default: {config.DEFAULT_SPLIT}.")
    parser.add_argument("--questions", type=int, default=config.DEFAULT_NUMBER_OF_QUESTIONS,
                        help=f"How many questions (fixed random sample; 0 = all). Default: {config.DEFAULT_NUMBER_OF_QUESTIONS}.")
    parser.add_argument("--methods", nargs="+", choices=["graph", "plain"], default=config.DEFAULT_METHODS,
                        help=f"Which methods. Default: {' '.join(config.DEFAULT_METHODS)}.")
    parser.add_argument("--k", type=int, default=config.GRAPH_RAG_K,
                        help=f"Graph RAG: start facts (search_fact k). Default: {config.GRAPH_RAG_K}.")
    parser.add_argument("--radius", type=int, default=config.GRAPH_RAG_RADIUS,
                        help=f"Graph RAG: steps to walk (expend radius). Default: {config.GRAPH_RAG_RADIUS}.")
    parser.add_argument("--max-fact", type=int, default=config.GRAPH_RAG_MAX_FACT,
                        help=f"Graph RAG: most facts in the region (expend max_fact). Default: {config.GRAPH_RAG_MAX_FACT}.")
    parser.add_argument("--plain-k", type=int, default=config.PLAIN_RAG_K,
                        help=f"Plain RAG: closest lines. Default: {config.PLAIN_RAG_K}.")
    parser.add_argument("--triplet-model", choices=["helper", "main"], default=config.TRIPLET_MODEL,
                        help=f"Model that makes the triplets. Default: {config.TRIPLET_MODEL}.")
    parser.add_argument("--search-only", action="store_true",
                        help="Only check whether each context holds the answer; no answer model.")
    parser.add_argument("--draw", action="store_true",
                        help="Save a picture of each chat's graph in results/graph_pictures/.")
    parser.add_argument("--show", action="store_true",
                        help="Print every question's context and answer while running.")
    parser.add_argument("--fresh", action="store_true",
                        help="Delete this setting's saved results and start again (saved triplets are kept).")
    return parser.parse_args()


def make_run_folder(arguments):
    """Return this setting's results folder; its name holds every setting that changes results.

    Args:
        arguments (argparse.Namespace): From parse_arguments.

    Returns:
        pathlib.Path: For example results/runs/dmr_dev_q0_k5_r1_m200_pk4_helper/
            ("_search" at the end with --search-only).
    """
    folder_name = (
        f"{arguments.benchmark}_{arguments.split}_q{arguments.questions}"
        f"_k{arguments.k}_r{arguments.radius}_m{arguments.max_fact}_pk{arguments.plain_k}"
        f"_{arguments.triplet_model}"
    )
    if arguments.search_only:
        folder_name = folder_name + "_search"
    run_folder = config.RUNS_FOLDER / folder_name

    if arguments.fresh and run_folder.exists():
        shutil.rmtree(run_folder)
        print(f"--fresh: deleted {config.show_path(run_folder)}")
    run_folder.mkdir(parents=True, exist_ok=True)
    return run_folder


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------
def load_conversations(benchmark_name, split_name):
    """Load the formatted chats of one benchmark (downloaded and formatted the first time).

    Args:
        benchmark_name (str): "toy", "dmr" or "longmemeval".
        split_name (str): "dev" or "test" (not used for "toy").

    Returns:
        list of dict: Conversations with "conversation_id", "turns" and "questions".
    """
    if benchmark_name == "toy":
        from data.toy.toy import load_toy

        return load_toy()
    if benchmark_name == "dmr":
        from data.dmr.dmr import load_dmr

        return load_dmr(split_name)

    from data.longmemeval.longmemeval import load_longmemeval

    return load_longmemeval(split_name)


def pick_questions(conversations, number_of_questions):
    """Pick a fixed random sample of questions, grouped by chat (each graph is built once).

    Args:
        conversations (list of dict): The chats.
        number_of_questions (int): How many (0 = all).

    Returns:
        list of tuple: (conversation, list of its picked questions).
    """
    # Every (conversation, question) pair, sorted by id, then shuffled with the fixed seed.
    pairs = []
    for conversation in conversations:
        for question in conversation["questions"]:
            pairs.append((question["question_id"], conversation, question))
    pairs.sort(key=lambda pair: pair[0])
    random.Random(config.RANDOM_SEED).shuffle(pairs)
    if number_of_questions > 0:
        pairs = pairs[:number_of_questions]

    # Group by conversation, keeping the sample order.
    groups = []
    position_by_id = {}
    for question_id, conversation, question in pairs:
        conversation_id = conversation["conversation_id"]
        if conversation_id not in position_by_id:
            position_by_id[conversation_id] = len(groups)
            groups.append((conversation, []))
        groups[position_by_id[conversation_id]][1].append(question)
    return groups


# ------------------------------------------------------------------
# Build one chat's memory (triplets, graph, vectors)
# ------------------------------------------------------------------
def build_memory(groq_client, conversation, arguments):
    """Make the triplets, the graph and the vectors of one chat.

    Args:
        groq_client (GroqClient): The shared client.
        conversation (dict): One formatted chat.
        arguments (argparse.Namespace): The settings (triplet model, --draw).

    Returns:
        dict: The memory used by graph_rag and plain_rag (see graphrag/llm_call.py),
            plus "unreadable_lines".
    """
    # The chat as lines, like the notebook's `conversation` list.
    conversation_lines = []
    skip_nodes = {"user"}
    for turn in conversation["turns"]:
        conversation_lines.append(f"[{turn['session_date']}] {turn['speaker']}: {turn['text']}")
        skip_nodes.add(clean(turn["speaker"]))

    # Triplets -> clean -> graph.
    facts, unreadable_lines = make_triplets(
        groq_client, conversation_lines, conversation["conversation_id"], model_choice=arguments.triplet_model
    )
    clean_facts(facts)
    g = build_graph(facts)
    if arguments.draw:
        draw_graph(g, config.GRAPH_PICTURES_FOLDER / f"{conversation['conversation_id']}.png")

    # Vectors of the facts and of the lines.
    fact_texts = [f"{f['subject']} {f['relation']} {f['object']}" for f in facts]
    fact_vector = None
    if len(fact_texts) > 0:
        fact_vector = embed(fact_texts)
    line_vectors = embed(conversation_lines)

    return {
        "conversation": conversation_lines,
        "facts": facts,
        "fact_vector": fact_vector,
        "g": g,
        "line_vectors": line_vectors,
        "skip_nodes": skip_nodes,
        "unreadable_lines": unreadable_lines,
    }


# ------------------------------------------------------------------
# One question, one method
# ------------------------------------------------------------------
def name_the_result(answer_in_context, is_correct, search_only):
    """Give one question its result (see the top of this file).

    Args:
        answer_in_context (bool or None): Did the context hold the answer? None = not checked.
        is_correct (bool or None): Was the answer right? None with --search-only.
        search_only (bool): True if no answer was made.

    Returns:
        str: "correct", "found", "answer_miss", "search_miss" or "not_checked".
    """
    if is_correct:
        return "correct"
    if answer_in_context is None:
        return "not_checked"
    if answer_in_context and search_only:
        return "found"
    if answer_in_context:
        return "answer_miss"
    return "search_miss"


def run_one_question(groq_client, judge_model, memory, conversation, question, method, search_only):
    """Search, answer (unless search_only), and check one question with one method.

    Args:
        groq_client (GroqClient): The shared client.
        judge_model (JudgeModel): The judge.
        memory (dict): The chat's memory (from build_memory).
        conversation (dict): The chat.
        question (dict): The question.
        method (str): "graph" or "plain".
        search_only (bool): True = no answer model.

    Returns:
        dict: The record to save.
    """
    # Step 1: search (and answer).
    error_text = ""
    try:
        if method == "graph":
            result = graph_rag(groq_client, question["question"], memory, ask_model=not search_only)
            start_facts = [f"{f['subject']} | {f['relation']} | {f['object']} (line {f['line']})" for f in result["found"]]
        else:
            result = plain_rag(groq_client, question["question"], memory, ask_model=not search_only)
            start_facts = [f"line {i}" for i in result["best"]]
    except RequestTooLargeError as error:
        # The context is too big for one Groq request: record it and go on.
        error_text = str(error)[:200]
        result = {"answer": "", "context": "(too large to send)"}
        start_facts = []

    # Step 2: does the context hold the answer? (abstention questions have nothing to find;
    # a context too large to send is not checked)
    answer_in_context = None
    if not question.get("is_abstention", False) and error_text == "":
        verdict = judge_model.context_has_answer(question["question"], question["answer"], result["context"])
        answer_in_context = verdict.is_correct

    # Step 3: is the answer correct?
    is_correct = None
    if not search_only:
        verdict = judge_model.judge(
            question_text=question["question"],
            correct_answer=question["answer"],
            model_answer=result["answer"],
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
        "model_answer": result["answer"],
        "answer_in_context": answer_in_context,
        "is_correct": is_correct,
        "result": name_the_result(answer_in_context, is_correct, search_only),
        "start_facts": start_facts,
        "context": result["context"],
        "context_characters": len(result["context"]),
        "graph_size": {
            "lines": len(memory["conversation"]),
            "facts": len(memory["facts"]),
            "nodes": memory["g"].number_of_nodes(),
            "links": memory["g"].number_of_edges(),
        },
        "error": error_text,
    }


# ------------------------------------------------------------------
# Saving, tables and readable files
# ------------------------------------------------------------------
def load_records(records_path):
    """Load the records saved so far (broken lines and old-format records are skipped).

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
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "result" in record:
                records.append(record)
    return records


def percent(part, whole):
    """part/whole as a percentage with one decimal, or "-" when whole is 0.

    Args:
        part (int): Count of hits.
        whole (int): Count of all.

    Returns:
        str: For example "73.0%".
    """
    if whole == 0:
        return "-"
    return f"{100.0 * part / whole:.1f}%"


def method_numbers(records, method, question_type=None):
    """Count one method's numbers (optionally for one question type only).

    Args:
        records (list of dict): All records.
        method (str): "graph" or "plain".
        question_type (str or None): Only this type, or None for all.

    Returns:
        dict: questions, checked, in_context, answered, correct, context_characters.
    """
    numbers = {"questions": 0, "checked": 0, "in_context": 0, "answered": 0, "correct": 0, "context_characters": 0}
    for record in records:
        if record["method"] != method:
            continue
        if question_type is not None and record["question_type"] != question_type:
            continue
        numbers["questions"] = numbers["questions"] + 1
        numbers["context_characters"] = numbers["context_characters"] + record["context_characters"]
        if record["answer_in_context"] is not None:
            numbers["checked"] = numbers["checked"] + 1
            if record["answer_in_context"]:
                numbers["in_context"] = numbers["in_context"] + 1
        if record["is_correct"] is not None:
            numbers["answered"] = numbers["answered"] + 1
            if record["is_correct"]:
                numbers["correct"] = numbers["correct"] + 1
    return numbers


def build_tables(records, methods):
    """Write the result tables as text.

    Args:
        records (list of dict): Every saved record.
        methods (list of str): The methods.

    Returns:
        str: The tables.
    """
    lines = []

    # Table 1: the search number (answer in context) and the final number (correct).
    lines.append("Results per method")
    lines.append(f"  {'Method':<8} {'Questions':>9} {'Answer in context':>18} {'Correct':>8} {'Context chars':>14}")
    for method in methods:
        numbers = method_numbers(records, method)
        if numbers["questions"] == 0:
            continue
        average_characters = numbers["context_characters"] / numbers["questions"]
        lines.append(
            f"  {method:<8} {numbers['questions']:>9} {percent(numbers['in_context'], numbers['checked']):>18} "
            f"{percent(numbers['correct'], numbers['answered']):>8} {average_characters:>14.0f}"
        )

    # Table 2: how many questions got each result.
    lines.append("")
    lines.append("Result of each question")
    header = f"  {'Result':<14}"
    for method in methods:
        header = header + f" {method:>8}"
    lines.append(header)
    for result_name in RESULT_NAMES:
        row = f"  {result_name:<14}"
        row_total = 0
        for method in methods:
            count = 0
            for record in records:
                if record["method"] == method and record["result"] == result_name:
                    count = count + 1
            row_total = row_total + count
            row = row + f" {count:>8}"
        if row_total > 0:
            lines.append(row)

    # Table 3: answer in context per question type (only with more than one type).
    question_types = sorted(set(record["question_type"] for record in records))
    if len(question_types) > 1:
        lines.append("")
        lines.append("Answer in context per question type")
        for question_type in question_types:
            row = f"  {question_type:<28}"
            for method in methods:
                numbers = method_numbers(records, method, question_type)
                row = row + f" {method} {percent(numbers['in_context'], numbers['checked']):>6} ({numbers['checked']})"
            lines.append(row)

    # Table 4: graph size (one entry per chat).
    size_by_chat = {}
    for record in records:
        size_by_chat[record["conversation_id"]] = record["graph_size"]
    if len(size_by_chat) > 0:
        lines.append("")
        lines.append(f"Graph size ({len(size_by_chat)} chats)    average    largest")
        for key in ["lines", "facts", "nodes", "links"]:
            values = [size[key] for size in size_by_chat.values()]
            lines.append(f"  {key:<24} {sum(values) / len(values):>8.1f} {max(values):>10}")
    return "\n".join(lines)


def write_block(output_file, record):
    """Write one question's block: question, start facts, context (Fact + Source), answers.

    Args:
        output_file (file): An open text file.
        record (dict): A saved record.

    Returns:
        None.
    """
    output_file.write("=" * 70 + "\n")
    output_file.write(f"QUESTION: {record['question']}   [{record['question_id']} | {record['method']} | {record['result'].upper()}]\n")
    output_file.write(f"START: {'; '.join(record['start_facts'])}\n")
    output_file.write("CONTEXT:\n")
    output_file.write(record["context"].rstrip("\n") + "\n")
    output_file.write(f"ANSWER IN CONTEXT: {record['answer_in_context']}\n")
    if record["is_correct"] is not None:
        output_file.write(f"MODEL ANSWER:   {record['model_answer']}\n")
    output_file.write(f"CORRECT ANSWER: {record['correct_answer']}\n")


def write_readable_files(records, run_folder):
    """Write contexts.txt (all), search_misses.txt and answer_misses.txt.

    Args:
        records (list of dict): Every saved record.
        run_folder (pathlib.Path): This setting's results folder.

    Returns:
        dict: Number of blocks in each file.
    """
    sorted_records = sorted(records, key=lambda record: (record["question_id"], record["method"]))
    file_rules = [("contexts.txt", None), ("search_misses.txt", "search_miss"), ("answer_misses.txt", "answer_miss")]

    block_counts = {}
    for file_name, wanted_result in file_rules:
        block_count = 0
        with open(run_folder / file_name, "w", encoding="utf-8") as output_file:
            for record in sorted_records:
                if wanted_result is None or record["result"] == wanted_result:
                    write_block(output_file, record)
                    block_count = block_count + 1
        block_counts[file_name] = block_count
    return block_counts


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    """Run every picked question with every method, then print and save the tables and files.

    Returns:
        None.
    """
    arguments = parse_arguments()
    config.GRAPH_RAG_K = arguments.k
    config.GRAPH_RAG_RADIUS = arguments.radius
    config.GRAPH_RAG_MAX_FACT = arguments.max_fact
    config.PLAIN_RAG_K = arguments.plain_k

    run_folder = make_run_folder(arguments)
    records_path = run_folder / "records.jsonl"

    print("=" * 70)
    print(f"Graph RAG | {arguments.benchmark} {arguments.split} | methods: {', '.join(arguments.methods)} "
          f"| search only: {arguments.search_only}")
    print(f"k {arguments.k} | radius {arguments.radius} | max_fact {arguments.max_fact} "
          f"| plain k {arguments.plain_k} | triplets: {arguments.triplet_model}")
    print(f"Saving to {config.show_path(run_folder)}/")
    print("=" * 70)

    # Step 1: questions, and what is already done (resume).
    groups = pick_questions(load_conversations(arguments.benchmark, arguments.split), arguments.questions)
    records = load_records(records_path)
    done = set()
    for record in records:
        done.add((record["question_id"], record["method"]))

    total_questions = 0
    questions_done = 0
    for conversation, questions in groups:
        for question in questions:
            total_questions = total_questions + 1
            if all((question["question_id"], method) in done for method in arguments.methods):
                questions_done = questions_done + 1
    print(f"Questions: {total_questions} in {len(groups)} chats | already done: {questions_done}")

    groq_client = GroqClient()
    judge_model = JudgeModel(groq_client)

    # Step 2: chat by chat.
    progress_bar = tqdm(total=total_questions, initial=questions_done, desc="Questions", unit="q")
    stop_message = ""
    unreadable_lines = 0
    try:
        for conversation, questions in groups:
            pending = []
            for question in questions:
                if not all((question["question_id"], method) in done for method in arguments.methods):
                    pending.append(question)
            if len(pending) == 0:
                continue

            memory = build_memory(groq_client, conversation, arguments)
            unreadable_lines = unreadable_lines + memory["unreadable_lines"]

            for question in pending:
                for method in arguments.methods:
                    if (question["question_id"], method) in done:
                        continue
                    record = run_one_question(groq_client, judge_model, memory, conversation, question,
                                              method, arguments.search_only)
                    with open(records_path, "a", encoding="utf-8") as records_file:
                        records_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                    records.append(record)
                    done.add((question["question_id"], method))

                    if arguments.show:
                        tqdm.write("-" * 70)
                        tqdm.write(f"[{method}] {question['question']}  ->  {record['result'].upper()}")
                        tqdm.write(record["context"])
                        tqdm.write(f"ANSWER: {record['model_answer']}  |  CORRECT: {record['correct_answer']}")

                progress_bar.update(1)

    except AllKeysUsedUpError as error:
        stop_message = f"{error}\nProgress saved; rerun the same command tomorrow to continue."
    except KeyboardInterrupt:
        stop_message = "Stopped by you (Ctrl+C). Progress saved; rerun the same command to continue."
    progress_bar.close()

    # Step 3: tables and readable files.
    tables_text = build_tables(records, arguments.methods)
    print()
    print("=" * 70)
    print(tables_text)
    print(f"\nLines whose triplet reply did not fit the format (in the chats used this run): {unreadable_lines}")
    print("=" * 70)
    groq_client.print_usage_summary()

    with open(run_folder / "tables.txt", "w", encoding="utf-8") as tables_file:
        tables_file.write(tables_text + "\n")
    block_counts = write_readable_files(records, run_folder)
    print(f"Saved in {config.show_path(run_folder)}/: contexts.txt, "
          f"search_misses.txt ({block_counts['search_misses.txt']}), "
          f"answer_misses.txt ({block_counts['answer_misses.txt']}), tables.txt, records.jsonl")
    if stop_message != "":
        print()
        print(stop_message)


if __name__ == "__main__":
    main()
