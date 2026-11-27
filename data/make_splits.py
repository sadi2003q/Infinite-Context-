"""
Turns each downloaded benchmark into the common format and splits it into
a development part (dev) and a test part (test).

Run from the project folder (after python -m data.download_benchmarks):

    python -m data.make_splits
    python -m data.make_splits --benchmarks locomo
    python -m data.make_splits --longmemeval-dev-share 0.2 --locomo-dev-conversations 2

How the split is made:
- LongMemEval-S: each conversation has one question. The split is made per
  question type, so dev and test both get the same mix of types.
- LoCoMo: whole conversations go to dev or test. This way, a conversation's
  memory only has to be built for the part it belongs to (saves Groq calls).

The split is saved in a small file (for example data/locomo_split_ids.json).
If that file already exists, it is reused, so the split never changes by accident.
Commit these small files to GitHub so every machine uses the same split.

What it saves:
    data/<benchmark>_split_ids.json   which conversation ids are dev and test (small, committed)
    data/<benchmark>_dev.jsonl        dev conversations in the common format (large, not committed)
    data/<benchmark>_test.jsonl       test conversations in the common format (large, not committed)
"""

import argparse
import json
import random

import config
from data.benchmark_format import count_questions
from data.benchmark_format import count_questions_per_type
from data.benchmark_format import get_processed_file_path
from data.benchmark_format import get_split_ids_file_path
from data.benchmark_format import load_conversations
from data.benchmark_format import save_conversations
from data.load_locomo import load_locomo
from data.load_longmemeval import load_longmemeval_s


# Where each benchmark's raw (downloaded) file is.
RAW_FILES = {
    "longmemeval_s": config.LONGMEMEVAL_S_RAW_FILE,
    "locomo": config.LOCOMO_RAW_FILE,
}


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - benchmarks (list of str): which benchmarks to process. Allowed:
              "longmemeval_s", "locomo". Default: both.
            - longmemeval_dev_share (float): share of LongMemEval-S questions that
              go to dev. Should be between 0 and 1. Default:
              config.LONGMEMEVAL_DEV_SHARE.
            - locomo_dev_conversations (int): how many of the 10 LoCoMo
              conversations go to dev. Should be between 0 and 10. Default:
              config.LOCOMO_DEV_CONVERSATION_COUNT.
            - seed (int): random seed for the split. Default: config.RANDOM_SEED.
            - remake_split (bool): ignore the saved split and make a new one.
              Default: False.
            - samples_to_check (int): how many random dev conversations to check.
              Default: config.NUMBER_OF_SAMPLES_TO_CHECK.
    """
    parser = argparse.ArgumentParser(
        description="Convert benchmarks to the common format and split them into dev and test."
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        choices=list(RAW_FILES.keys()),
        default=config.BENCHMARK_NAMES,
        help="Which benchmarks to process (default: all).",
    )
    parser.add_argument(
        "--longmemeval-dev-share",
        type=float,
        default=config.LONGMEMEVAL_DEV_SHARE,
        help=f"Share of LongMemEval-S questions that go to dev (default: {config.LONGMEMEVAL_DEV_SHARE}).",
    )
    parser.add_argument(
        "--locomo-dev-conversations",
        type=int,
        default=config.LOCOMO_DEV_CONVERSATION_COUNT,
        help=f"How many of the 10 LoCoMo conversations go to dev (default: {config.LOCOMO_DEV_CONVERSATION_COUNT}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Random seed for the split (default: {config.RANDOM_SEED}).",
    )
    parser.add_argument(
        "--remake-split",
        action="store_true",
        help="Ignore the saved split file and make a new split. Use with care: "
             "results made with the old split can no longer be compared.",
    )
    parser.add_argument(
        "--samples-to-check",
        type=int,
        default=config.NUMBER_OF_SAMPLES_TO_CHECK,
        help=f"How many random dev conversations to check after saving (default: {config.NUMBER_OF_SAMPLES_TO_CHECK}).",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Making the split
# ------------------------------------------------------------------
def split_longmemeval_by_question_type(conversations, dev_share, random_seed):
    """Split LongMemEval-S so dev and test have the same mix of question types.

    For each question type, the conversation ids are sorted, shuffled with the
    fixed seed, and the first part goes to dev. So the same seed always gives the
    same split.

    Args:
        conversations (list of dict): LongMemEval-S conversations in the common
            format. Each must have exactly one question.
        dev_share (float): Share of each type that goes to dev, between 0 and 1.
            The count per type is rounded (for example 30 x 0.3 = 9).
        random_seed (int): Seed for the shuffle.

    Returns:
        tuple: Two lists of conversation ids (str): dev_ids and test_ids.

    Example:
        With 30 temporal questions and dev_share 0.3, 9 temporal questions go to
        dev and 21 to test.
    """
    random_generator = random.Random(random_seed)

    # Group conversation ids by the type of their (single) question.
    ids_per_type = {}
    for conversation in conversations:
        question_type = conversation["questions"][0]["question_type"]
        if question_type not in ids_per_type:
            ids_per_type[question_type] = []
        ids_per_type[question_type].append(conversation["conversation_id"])

    dev_ids = []
    test_ids = []
    for question_type in sorted(ids_per_type):

        # Sort first, then shuffle with the fixed seed, so the result is always the same.
        ids_of_this_type = sorted(ids_per_type[question_type])
        random_generator.shuffle(ids_of_this_type)

        dev_count = round(len(ids_of_this_type) * dev_share)
        dev_ids.extend(ids_of_this_type[:dev_count])
        test_ids.extend(ids_of_this_type[dev_count:])

    return dev_ids, test_ids


def split_locomo_by_conversation(conversations, dev_conversation_count, random_seed):
    """Put whole LoCoMo conversations into dev or test.

    Whole conversations are kept together, so a conversation's memory only has
    to be built for the part it belongs to (this saves Groq calls later).

    Args:
        conversations (list of dict): LoCoMo conversations in the common format.
        dev_conversation_count (int): How many conversations go to dev. Must be
            between 0 and the number of conversations.
        random_seed (int): Seed for the shuffle.

    Returns:
        tuple: Two lists of conversation ids (str): dev_ids and test_ids.
    """
    random_generator = random.Random(random_seed)

    all_ids = []
    for conversation in conversations:
        all_ids.append(conversation["conversation_id"])

    all_ids.sort()
    random_generator.shuffle(all_ids)

    dev_ids = all_ids[:dev_conversation_count]
    test_ids = all_ids[dev_conversation_count:]
    return dev_ids, test_ids


def get_or_make_split(benchmark_name, conversations, arguments):
    """Reuse the saved split if there is one; otherwise make a new split and save it.

    The saved file also records the seed and settings used, so the split can be
    explained later.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".
        conversations (list of dict): All conversations of that benchmark, in the
            common format.
        arguments (argparse.Namespace): The terminal settings (see parse_arguments).
            Uses remake_split, seed and the dev size setting of the benchmark.

    Returns:
        tuple: Two lists of conversation ids (str): dev_ids and test_ids.
    """
    split_ids_path = get_split_ids_file_path(benchmark_name)

    # Reuse the saved split, so it stays the same on every machine and every run.
    if split_ids_path.exists() and not arguments.remake_split:
        print(f"  Using the saved split: {config.show_path(split_ids_path)}")
        with open(split_ids_path, "r", encoding="utf-8") as split_file:
            saved_split = json.load(split_file)
        return saved_split["dev"], saved_split["test"]

    # Make a new split.
    if benchmark_name == "longmemeval_s":
        dev_ids, test_ids = split_longmemeval_by_question_type(
            conversations, arguments.longmemeval_dev_share, arguments.seed
        )
        split_settings = {"dev_share": arguments.longmemeval_dev_share}
    else:
        dev_ids, test_ids = split_locomo_by_conversation(
            conversations, arguments.locomo_dev_conversations, arguments.seed
        )
        split_settings = {"dev_conversations": arguments.locomo_dev_conversations}

    # Save the split, with the settings used, so it can be reused and explained later.
    split_to_save = {
        "benchmark": benchmark_name,
        "seed": arguments.seed,
        "settings": split_settings,
        "dev": dev_ids,
        "test": test_ids,
    }
    with open(split_ids_path, "w", encoding="utf-8") as split_file:
        json.dump(split_to_save, split_file, indent=2)

    print(f"  Made a new split and saved it: {config.show_path(split_ids_path)}")
    return dev_ids, test_ids


def pick_conversations(conversations, wanted_ids):
    """Return the conversations whose ids are in a list, in the order of that list.

    Args:
        conversations (list of dict): All conversations of a benchmark.
        wanted_ids (list of str): The conversation ids to pick.

    Returns:
        list of dict: The picked conversations.

    Raises:
        ValueError: If an id in wanted_ids is not in the data. This means the raw
            file changed since the split was made.
    """
    conversation_by_id = {}
    for conversation in conversations:
        conversation_by_id[conversation["conversation_id"]] = conversation

    picked = []
    missing_ids = []
    for conversation_id in wanted_ids:
        if conversation_id in conversation_by_id:
            picked.append(conversation_by_id[conversation_id])
        else:
            missing_ids.append(conversation_id)

    # A missing id means the raw file changed since the split was made.
    if len(missing_ids) > 0:
        raise ValueError(
            f"{len(missing_ids)} ids in the saved split are not in the data "
            f"(first one: {missing_ids[0]}). The raw file may have changed."
        )
    return picked


# ------------------------------------------------------------------
# Printing and checking
# ------------------------------------------------------------------
def print_counts_table(dev_conversations, test_conversations):
    """Print a table of questions per type, plus totals, for dev, test and both.

    Args:
        dev_conversations (list of dict): The dev conversations.
        test_conversations (list of dict): The test conversations.

    Returns:
        None. The table is printed to the terminal.
    """
    dev_counts = count_questions_per_type(dev_conversations)
    test_counts = count_questions_per_type(test_conversations)

    all_types = set(dev_counts.keys())
    all_types.update(test_counts.keys())

    print()
    print(f"  {'Question type':<28} {'Dev':>6} {'Test':>6} {'Total':>6}")
    print(f"  {'-' * 28} {'-' * 6} {'-' * 6} {'-' * 6}")
    for question_type in sorted(all_types):
        dev_number = dev_counts.get(question_type, 0)
        test_number = test_counts.get(question_type, 0)
        print(f"  {question_type:<28} {dev_number:>6} {test_number:>6} {dev_number + test_number:>6}")

    print(f"  {'-' * 28} {'-' * 6} {'-' * 6} {'-' * 6}")
    dev_total = count_questions(dev_conversations)
    test_total = count_questions(test_conversations)
    print(f"  {'All questions':<28} {dev_total:>6} {test_total:>6} {dev_total + test_total:>6}")
    print(
        f"  {'Conversations':<28} {len(dev_conversations):>6} {len(test_conversations):>6} "
        f"{len(dev_conversations) + len(test_conversations):>6}"
    )


def find_problems_in_conversation(conversation):
    """Check one conversation and list every problem found.

    Checks: it has turns; turn numbers are 0, 1, 2, ... in order; it has
    questions; no question is empty; no answer is empty (except abstention
    questions); every evidence turn number points to a real turn.

    Args:
        conversation (dict): One conversation in the common format.

    Returns:
        list of str: One short description per problem. An empty list means the
            conversation is fine.
    """
    problems = []
    number_of_turns = len(conversation["turns"])

    if number_of_turns == 0:
        problems.append("has no turns")

    # Turn numbers must be 0, 1, 2, ... in order.
    for position, turn in enumerate(conversation["turns"]):
        if turn["turn_number"] != position:
            problems.append(f"turn at position {position} has number {turn['turn_number']}")
            break

    if len(conversation["questions"]) == 0:
        problems.append("has no questions")

    for question in conversation["questions"]:
        if question["question"].strip() == "":
            problems.append(f"{question['question_id']}: empty question")

        if question["answer"].strip() == "" and not question["is_abstention"]:
            problems.append(f"{question['question_id']}: empty answer")

        # Every evidence turn number must point to a real turn.
        for turn_number in question["evidence_turn_numbers"]:
            if turn_number < 0 or turn_number >= number_of_turns:
                problems.append(f"{question['question_id']}: evidence turn {turn_number} does not exist")

    return problems


def shorten(text, maximum_length):
    """Cut long text so it fits on one line, adding "..." at the end.

    Line breaks are replaced by spaces.

    Args:
        text (str): Any text.
        maximum_length (int): The largest number of characters to keep. Must be
            0 or more.

    Returns:
        str: The text unchanged if it is short enough, otherwise its first
            maximum_length characters followed by "...".
    """
    text = text.replace("\n", " ")
    if len(text) <= maximum_length:
        return text
    return text[:maximum_length] + "..."


def check_random_samples(benchmark_name, number_of_samples, random_seed):
    """Load the saved dev file again and check a few random conversations.

    This proves the saved file can be read back. It prints OK or PROBLEM for each
    sample, then one example question with its evidence turn.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".
        number_of_samples (int): How many conversations to check. If the dev split
            is smaller, all of it is checked.
        random_seed (int): Seed for picking the samples.

    Returns:
        bool: True if every checked sample is fine. False if any problem was found
            or the dev split is empty.
    """
    dev_file_path = get_processed_file_path(benchmark_name, "dev")
    loaded_conversations = load_conversations(dev_file_path)

    random_generator = random.Random(random_seed)
    sample_count = min(number_of_samples, len(loaded_conversations))
    samples = random_generator.sample(loaded_conversations, sample_count)

    # Nothing to check if the dev split is empty (for example, a dev share of 0).
    if sample_count == 0:
        print("  The dev split is empty, so there is nothing to check.")
        return False

    print()
    print(f"  Checking {sample_count} random dev conversations (loaded back from {config.show_path(dev_file_path)}):")
    all_good = True
    for conversation in samples:
        problems = find_problems_in_conversation(conversation)
        turns = len(conversation["turns"])
        questions = len(conversation["questions"])

        if len(problems) == 0:
            print(f"    OK      {conversation['conversation_id']:<22} {turns:>5} turns {questions:>4} questions")
        else:
            all_good = False
            print(f"    PROBLEM {conversation['conversation_id']:<22} {problems[0]}")

    # Show one question with its evidence, so you can see the format with your own eyes.
    example_conversation = samples[0]
    if len(example_conversation["questions"]) == 0:
        return all_good
    example_question = example_conversation["questions"][0]
    print()
    print("  Example question:")
    print(f"    Type     : {example_question['question_type']}")
    print(f"    Question : {shorten(example_question['question'], 90)}")
    print(f"    Answer   : {shorten(example_question['answer'], 90)}")
    if len(example_question["evidence_turn_numbers"]) > 0:
        first_evidence_number = example_question["evidence_turn_numbers"][0]
        evidence_turn = example_conversation["turns"][first_evidence_number]
        print(f"    Evidence : turn {first_evidence_number} ({evidence_turn['speaker']}): "
              f"{shorten(evidence_turn['text'], 70)}")
    else:
        print("    Evidence : none (abstention question)")

    return all_good


# ------------------------------------------------------------------
# Main steps
# ------------------------------------------------------------------
def load_benchmark(benchmark_name):
    """Convert one raw benchmark file into the common format.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".

    Returns:
        list of dict: All conversations of that benchmark.
    """
    if benchmark_name == "longmemeval_s":
        return load_longmemeval_s()
    return load_locomo()


def process_one_benchmark(benchmark_name, arguments):
    """Convert, split, save and check one benchmark.

    Steps: check the raw file exists, convert it, get the split, save the dev and
    test files, print the counts, check random samples.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".
        arguments (argparse.Namespace): The terminal settings (see parse_arguments).

    Returns:
        bool: True if everything worked and all checks passed. False if the raw
            file is missing or a check failed.
    """
    print()
    print("-" * 60)
    print(f"{benchmark_name}")
    print("-" * 60)

    # Step 1: make sure the raw file is here.
    raw_file_path = RAW_FILES[benchmark_name]
    if not raw_file_path.exists():
        print(f"  Raw file not found: {config.show_path(raw_file_path)}")
        print(f"  Run first:  python -m data.download_benchmarks --benchmarks {benchmark_name}")
        return False

    # Step 2: convert to the common format.
    conversations = load_benchmark(benchmark_name)

    # Step 3: get the split (saved one, or a new one).
    dev_ids, test_ids = get_or_make_split(benchmark_name, conversations, arguments)
    dev_conversations = pick_conversations(conversations, dev_ids)
    test_conversations = pick_conversations(conversations, test_ids)

    # Step 4: save dev and test files.
    print("  Saving dev and test files ...")
    save_conversations(dev_conversations, get_processed_file_path(benchmark_name, "dev"))
    save_conversations(test_conversations, get_processed_file_path(benchmark_name, "test"))

    # Step 5: print the counts and check a few samples.
    print_counts_table(dev_conversations, test_conversations)
    all_good = check_random_samples(benchmark_name, arguments.samples_to_check, arguments.seed)
    return all_good


def main():
    """Process every chosen benchmark, then print one status line per benchmark.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Results are printed and files are saved in data/.
    """
    arguments = parse_arguments()

    print("=" * 60)
    print(
        f"Make splits | {', '.join(arguments.benchmarks)} | seed {arguments.seed} | "
        f"LongMemEval dev share {arguments.longmemeval_dev_share} | "
        f"LoCoMo dev conversations {arguments.locomo_dev_conversations}"
    )
    print("=" * 60)

    results = {}
    for benchmark_name in arguments.benchmarks:
        results[benchmark_name] = process_one_benchmark(benchmark_name, arguments)

    print()
    print("=" * 60)
    for benchmark_name in arguments.benchmarks:
        status = "ready" if results[benchmark_name] else "NOT ready (see above)"
        print(f"  {benchmark_name:<16} {status}")
    print("=" * 60)
    print("Commit the small split files so every machine uses the same split:")
    print("  git add data/*_split_ids.json && git commit -m \"Add dev/test split ids\"")


if __name__ == "__main__":
    main()
