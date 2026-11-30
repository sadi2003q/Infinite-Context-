"""
Turns benchmark data into what the harness needs: a list of questions, and each
conversation written out as one long text (Phase 1, Stage 5).

The problem it solves:
    The data scripts store every benchmark in the common format (a conversation
    with a list of turns and a list of questions; see data/benchmark_format.py).
    The harness needs two things for each question:
        1. the question text (with the date it is asked, when known), and
        2. the whole conversation as ONE text, stored in `conversation_history`.

How a conversation is written as text (the main model reads it only through code):

    === Session 1 | 2023/05/20 (Sat) 02:21 ===
    [turn 0 | session 1 | user] I just got a puppy! His name is Max.
    [turn 1 | session 1 | assistant] Congratulations! ...

    === Session 2 | 2023/05/24 (Wed) 09:10 ===
    [turn 2 | session 2 | user] ...

    Every turn starts with its turn number, so the model can tell exactly where a
    fact was said, and later phases can check it against the evidence turns.

How a sample of questions is picked:
    All questions of a split are listed in a fixed order, then a fixed random
    seed picks the sample. The same seed always picks the same questions, so the
    baseline and every later phase are measured on exactly the same questions.

To see a sample without any model calls, run:

    python -m harness.question_set \
        --benchmark longmemeval_s \
        --number-of-questions 5
"""

import argparse
import random

import config
from data.benchmark_format import load_split


# ------------------------------------------------------------------
# Listing and picking questions
# ------------------------------------------------------------------
def list_all_questions(conversations):
    """List every question of a split, each paired with its conversation.

    Args:
        conversations (list of dict): Conversations in the common format
            (from data.benchmark_format.load_split).

    Returns:
        list of tuple: One (conversation, question) pair per question, in the
            order of the file. Empty if there are no questions.

    Example:
        pairs = list_all_questions(load_split("locomo", "dev"))
        conversation, question = pairs[0]
        question["question_id"]  ->  "conv-26_q0"
    """
    question_pairs = []
    for conversation in conversations:
        for question in conversation["questions"]:
            question_pairs.append((conversation, question))
    return question_pairs


def get_question_id(question_pair):
    """Return the question id of one (conversation, question) pair. Used for sorting.

    Args:
        question_pair (tuple): A (conversation, question) pair from list_all_questions.

    Returns:
        str: The question's id.

    Example:
        get_question_id((conversation, {"question_id": "conv-26_q0", ...}))  ->  "conv-26_q0"
    """
    question = question_pair[1]
    return question["question_id"]


def pick_question_sample(question_pairs, number_of_questions, random_seed):
    """Pick a fixed random sample of questions.

    The pairs are first sorted by question id, then shuffled with the seed, so the
    sample never depends on the order of the file.

    Args:
        question_pairs (list of tuple): (conversation, question) pairs from
            list_all_questions.
        number_of_questions (int): How many to pick. Must be 1 or more. If it is
            bigger than the number of questions, all of them are used.
            Use 0 to take every question.
        random_seed (int): Seed for the shuffle. The same seed gives the same sample.

    Returns:
        list of tuple: The picked (conversation, question) pairs, in the shuffled order.

    Example:
        sample = pick_question_sample(pairs, 50, 42)
        len(sample)  ->  50   (if the split has 50 or more questions)
    """
    # Sort by question id, so the sample does not depend on the file's order.
    sorted_pairs = sorted(question_pairs, key=get_question_id)

    random_generator = random.Random(random_seed)
    random_generator.shuffle(sorted_pairs)

    # 0 means "every question".
    if number_of_questions <= 0:
        return sorted_pairs

    return sorted_pairs[:number_of_questions]


def load_question_sample(benchmark_name, split_name, number_of_questions, random_seed):
    """Load one split of a benchmark and pick a fixed sample of its questions.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".
        split_name (str): "dev" or "test". The test split is not used before Phase 7.
        number_of_questions (int): How many questions to pick (0 = all of them).
        random_seed (int): Seed for picking the sample.

    Returns:
        list of tuple: The picked (conversation, question) pairs.

    Raises:
        FileNotFoundError: If the split file was not made yet
            (run python -m data.make_splits first).

    Example:
        sample = load_question_sample("longmemeval_s", "dev", 50, 42)
    """
    conversations = load_split(benchmark_name, split_name)
    question_pairs = list_all_questions(conversations)
    sample = pick_question_sample(question_pairs, number_of_questions, random_seed)
    return sample


# ------------------------------------------------------------------
# Writing a conversation as one text
# ------------------------------------------------------------------
def build_history_text(conversation):
    """Write a whole conversation as one text, session by session, turn by turn.

    Args:
        conversation (dict): One conversation in the common format. Its turns must
            be in order.

    Returns:
        str: The conversation as text. Sessions are separated by a blank line and
            start with a header line; every turn starts with [turn N | session S | speaker].

    Example:
        For a conversation with two turns in one session, the text is:
            === Session 1 | 8 May, 2023 ===
            [turn 0 | session 1 | Caroline] Hey Mel!
            [turn 1 | session 1 | Melanie] Hi Caroline!
    """
    lines = []
    current_session_number = None

    for turn in conversation["turns"]:
        # A new session starts: add a blank line (except at the very start) and a header.
        if turn["session_number"] != current_session_number:
            current_session_number = turn["session_number"]
            if len(lines) > 0:
                lines.append("")

            session_label = current_session_number + 1
            if turn["session_date"] != "":
                lines.append(f"=== Session {session_label} | {turn['session_date']} ===")
            else:
                lines.append(f"=== Session {session_label} ===")

        # The turn itself, with its number, session and speaker in front.
        session_label = turn["session_number"] + 1
        lines.append(f"[turn {turn['turn_number']} | session {session_label} | {turn['speaker']}] {turn['text']}")

    return "\n".join(lines)


def build_question_text(question):
    """Write the question as the harness asks it, with its date when the benchmark gives one.

    The date matters for questions such as "How many days ago did I ...?".

    Args:
        question (dict): One question in the common format.

    Returns:
        str: The question, followed by "(Today's date: ...)" when a date is known.

    Example:
        build_question_text({"question": "When did I buy the car?", "question_date": "2023/05/30 (Tue) 23:40"})
        ->  "When did I buy the car? (Today's date: 2023/05/30 (Tue) 23:40)"
    """
    question_text = question["question"].strip()
    question_date = question.get("question_date", "")

    if question_date != "":
        question_text = f"{question_text} (Today's date: {question_date})"

    return question_text


# ------------------------------------------------------------------
# A small look at a sample (no model calls)
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of the sample viewer.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - benchmark (str): "longmemeval_s" or "locomo". Default: config.STAGE5_DEFAULT_BENCHMARK.
            - split (str): "dev" or "test". Default: config.DEFAULT_SPLIT.
            - number_of_questions (int): how many to show. Default: 5.
            - seed (int): sample seed. Default: config.RANDOM_SEED.

    Example:
        python -m harness.question_set --benchmark locomo --number-of-questions 3
    """
    parser = argparse.ArgumentParser(description="Show a fixed sample of benchmark questions (no model calls).")
    parser.add_argument(
        "--benchmark",
        choices=config.BENCHMARK_NAMES,
        default=config.STAGE5_DEFAULT_BENCHMARK,
        help=f"Which benchmark (default: {config.STAGE5_DEFAULT_BENCHMARK}).",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default=config.DEFAULT_SPLIT,
        help=f"Which split (default: {config.DEFAULT_SPLIT}).",
    )
    parser.add_argument(
        "--number-of-questions",
        type=int,
        default=5,
        help="How many questions to show (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Seed for picking the sample (default: {config.RANDOM_SEED}).",
    )
    return parser.parse_args()


def main():
    """Print a few sampled questions and the start of one conversation text.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None.

    Example:
        python -m harness.question_set
        prints one line per question, then the first lines of the first history.
    """
    arguments = parse_arguments()
    sample = load_question_sample(arguments.benchmark, arguments.split, arguments.number_of_questions, arguments.seed)

    print("=" * 78)
    print(f"Question sample | {arguments.benchmark} {arguments.split} | {len(sample)} questions | seed {arguments.seed}")
    print("=" * 78)
    for conversation, question in sample:
        print(f"  {question['question_id']:<24} {question['question_type']:<26} {question['question'][:60]}")

    # Show how the first conversation looks as text.
    if len(sample) == 0:
        return
    first_conversation = sample[0][0]
    history_text = build_history_text(first_conversation)
    print()
    print(f"First history: {len(history_text):,} characters (about {len(history_text) // 4:,} tokens). It starts with:")
    print("-" * 78)
    for line in history_text.split("\n")[:8]:
        print(f"  {line[:110]}")
    print("-" * 78)


if __name__ == "__main__":
    main()
