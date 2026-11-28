"""
Phase 1, Stage 2 result: the "needle in a haystack" test.

One sentence, "The secret number is <number>." (the needle), is hidden inside a
200,000-word text (the haystack). The memory harness must find it.
The needle is hidden at several places (near the start, the middle, near the
end); one test is run per place.

For each test it records:
    - found or not found (is the right number in the final answer?)
    - how many loops it took, and how the run ended
    - the time taken
    - the largest input sent to the main model, next to the size of the text.
      This shows that the model's input stays small even though the text is huge.

The haystack is many different everyday sentences, so the text is not just one
line repeated. The filler never contains the word "secret" or any digit.
Each test uses a different secret number, so the model cannot reuse an earlier answer.

Results are saved after EVERY test in results/phase1_stage2_needle_test.json,
including every round's code and output (the step-by-step log). If the Groq
keys run out, rerunning the same command continues with the tests not done yet.

Run from the project folder:

    python -m experiments.phase1_stage2_needle_test

    python -m experiments.phase1_stage2_needle_test \
        --word-count 200000 \
        --positions 0.1 0.5 0.9 \
        --max-loops 20 \
        --seed 42

    python -m experiments.phase1_stage2_needle_test \
        --fresh
"""

import argparse
import json
import random
from dataclasses import asdict

from tqdm import tqdm

import config
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.recursive_loop import MemoryHarness


RESULTS_FILE_PATH = config.RESULTS_FOLDER / "phase1_stage2_needle_test.json"

QUESTION = "What is the secret number mentioned in the history?"

# Everyday filler sentences. None of them holds the word "secret" or any digit,
# so the only place a number appears is the needle.
FILLER_SENTENCES = [
    "The weather was mild and the sky stayed grey for most of the afternoon.",
    "She walked to the market and bought bread, cheese and a bag of apples.",
    "The train was late again, so everyone waited on the cold platform.",
    "He spent the evening reading an old book about sailing ships.",
    "The children played football in the park until it got dark.",
    "A small cafe on the corner served strong coffee and fresh pastries.",
    "They talked about their plans for the weekend over a long dinner.",
    "The garden needed water, so she filled the can and went outside.",
    "His phone battery ran out halfway through the meeting.",
    "The library was quiet except for the sound of pages turning.",
    "A light rain started just as they reached the bus stop.",
    "The new museum exhibit was about the history of the city's bridges.",
    "She practised the piano for an hour before going to work.",
    "The old dog slept in the sun by the front door.",
    "They painted the kitchen walls a soft shade of green.",
    "The road was busy because of a festival in the town centre.",
    "He cooked rice and vegetables and shared them with his neighbour.",
    "The students asked many questions after the lecture ended.",
    "A cool breeze came through the open window in the evening.",
    "The shop closed early because the owner was travelling.",
]


# ------------------------------------------------------------------
# Building the haystack
# ------------------------------------------------------------------
def make_filler_sentences(word_count, random_generator):
    """Pick filler sentences at random until the text has enough words.

    Args:
        word_count (int): The number of words to reach. Must be 1 or more.
            The result can be a few words longer, because whole sentences are used.
        random_generator (random.Random): The random generator, made with a fixed
            seed so the same seed always gives the same text.

    Returns:
        list of str: The chosen sentences, in order.

    Example:
        make_filler_sentences(30, random.Random(42)) gives about 3 sentences,
        for example ["The road was busy ...", "She walked to the market ...", ...]
    """
    sentences = []
    words_so_far = 0
    while words_so_far < word_count:
        sentence = random_generator.choice(FILLER_SENTENCES)
        sentences.append(sentence)
        words_so_far = words_so_far + len(sentence.split())
    return sentences


def make_haystack(word_count, needle_position, secret_number, random_seed):
    """Build the full test text: numbered filler lines with the needle hidden inside.

    Args:
        word_count (int): How many words of filler. Must be 1 or more.
        needle_position (float): Where to hide the needle, as a share of the lines,
            between 0 and 1 (0.1 = near the start, 0.9 = near the end).
        secret_number (int): The number written in the needle sentence.
        random_seed (int): Seed for choosing the filler sentences.

    Returns:
        tuple: Three values.
            - conversation_history (str): The whole text, one numbered line per sentence.
            - needle_line_number (int): The line that holds the needle, counting from 1.
            - number_of_words (int): The real number of words in the text.

    Example:
        make_haystack(30, 0.5, 4721, 42) gives a short text such as
            Line 1: The road was busy because of a festival in the town centre.
            Line 2: The secret number is 4721.
            Line 3: She walked to the market and bought bread, cheese and a bag of apples.
        and needle_line_number = 2
    """
    random_generator = random.Random(random_seed)
    sentences = make_filler_sentences(word_count, random_generator)

    # Put the needle at the chosen place.
    needle_index = int(len(sentences) * needle_position)
    needle_index = max(0, min(needle_index, len(sentences)))
    needle_sentence = f"The secret number is {secret_number}."
    sentences.insert(needle_index, needle_sentence)

    # Number every line and count the words.
    lines = []
    number_of_words = 0
    for position, sentence in enumerate(sentences, start=1):
        lines.append(f"Line {position}: {sentence}")
        number_of_words = number_of_words + len(sentence.split())

    conversation_history = "\n".join(lines)
    needle_line_number = needle_index + 1
    return conversation_history, needle_line_number, number_of_words


def make_secret_numbers(positions, random_seed):
    """Make one different 4-digit secret number for each test.

    Args:
        positions (list of float): The needle positions, one test each.
        random_seed (int): Seed, so the same seed always gives the same numbers.

    Returns:
        list of int: One number between 1000 and 9999 per position, all different.

    Example:
        make_secret_numbers([0.1, 0.5, 0.9], 42) gives three different numbers,
        for example [2824, 1409, 5506]
    """
    random_generator = random.Random(random_seed + 1)
    secret_numbers = random_generator.sample(range(1000, 10000), len(positions))
    return secret_numbers


# ------------------------------------------------------------------
# Saving and resuming
# ------------------------------------------------------------------
def make_settings(arguments):
    """Collect the settings that decide whether saved results can be reused.

    Args:
        arguments (argparse.Namespace): The terminal settings (see parse_arguments).

    Returns:
        dict: The model name, word count, seed and maximum loops.

    Example:
        {"main_model": "qwen/qwen3.8-27b", "word_count": 200000, "seed": 42, "max_loops": 20}
    """
    settings = {
        "main_model": config.MAIN_MODEL_NAME,
        "word_count": arguments.word_count,
        "seed": arguments.seed,
        "max_loops": arguments.max_loops,
    }
    return settings


def load_finished_tests(settings, start_fresh):
    """Load the tests already finished in an earlier run with the same settings.

    Args:
        settings (dict): The settings of this run (see make_settings).
        start_fresh (bool): If True, ignore any saved results.

    Returns:
        list of dict: The saved test results. Empty if there is no saved file,
            its settings differ, or start_fresh is True.

    Example:
        After a run stopped when the keys ran out, this gives the 2 finished tests,
        so only the third one is run again.
    """
    if start_fresh or not RESULTS_FILE_PATH.exists():
        return []

    with open(RESULTS_FILE_PATH, "r", encoding="utf-8") as results_file:
        saved = json.load(results_file)

    if saved.get("settings") != settings:
        print(f"  Saved results in {config.show_path(RESULTS_FILE_PATH)} used other settings; starting fresh.")
        return []

    return saved.get("tests", [])


def save_results(settings, finished_tests):
    """Save the settings and every finished test to the results file.

    Called after every test, so no finished work is ever lost.

    Args:
        settings (dict): The settings of this run.
        finished_tests (list of dict): Every finished test so far.

    Returns:
        None. The file results/phase1_stage2_needle_test.json is written.

    Example:
        save_results(settings, [first_test_result])
    """
    config.RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    content = {
        "settings": settings,
        "question": QUESTION,
        "tests": finished_tests,
    }
    with open(RESULTS_FILE_PATH, "w", encoding="utf-8") as results_file:
        json.dump(content, results_file, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------
# One test
# ------------------------------------------------------------------
def run_one_test(memory_harness, position, secret_number, arguments):
    """Build the haystack for one needle position, run the model on it, and score it.

    Args:
        memory_harness (MemoryHarness): The ready loop object.
        position (float): Where the needle is hidden, between 0 and 1.
        secret_number (int): The number in the needle.
        arguments (argparse.Namespace): The terminal settings (word count, seed).

    Returns:
        dict: The test result: position, secret number, needle line, text size,
            found or not, final answer, status, loops, calls, code errors, tokens,
            largest input, time, and every round's code and output.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for the main model.

    Example:
        run_one_test(memory_harness, 0.5, 4721, arguments)
        gives {"position": 0.5, "found": True, "final_answer": "4721", "number_of_loops": 3, ...}
    """
    conversation_history, needle_line_number, number_of_words = make_haystack(
        arguments.word_count, position, secret_number, arguments.seed
    )

    tqdm.write(
        f"  Test at position {position} | needle on line {needle_line_number:,} | "
        f"{number_of_words:,} words | {len(conversation_history):,} characters"
    )

    run_result = memory_harness.answer(QUESTION, conversation_history)
    found = str(secret_number) in run_result.final_answer

    # Turn the run's records (dataclasses) into plain dictionaries, so they can be saved as JSON.
    run_as_dictionary = asdict(run_result)

    test_result = {
        "position": position,
        "secret_number": secret_number,
        "needle_line_number": needle_line_number,
        "number_of_words": number_of_words,
        "context_characters": len(conversation_history),
        "found": found,
        "final_answer": run_result.final_answer,
        "status": run_result.status,
        "number_of_loops": run_result.number_of_loops,
        "number_of_main_calls": run_result.number_of_main_calls,
        "number_of_code_errors": run_result.number_of_code_errors,
        "prompt_tokens": run_result.prompt_tokens,
        "completion_tokens": run_result.completion_tokens,
        "largest_input_tokens": run_result.largest_input_tokens,
        "seconds_taken": round(run_result.seconds_taken, 2),
        "steps": run_as_dictionary["steps"],
    }

    tqdm.write(
        f"    -> {'FOUND' if found else 'NOT FOUND'} | answer: {run_result.final_answer[:40]} | "
        f"{run_result.number_of_loops} loops | {run_result.seconds_taken:.1f} s"
    )
    return test_result


# ------------------------------------------------------------------
# Printing the results
# ------------------------------------------------------------------
def print_results_table(finished_tests):
    """Print one row per test, then the totals.

    Args:
        finished_tests (list of dict): Every finished test.

    Returns:
        None. The table is printed to the terminal.

    Example:
        Prints rows such as
            0.5       10,021   4721     yes      4721       3      0     812     4.2
    """
    print()
    print(
        f"  {'Position':<9} {'Needle line':>11} {'Secret':>7} {'Found':>6} "
        f"{'Answer':<12} {'Loops':>5} {'Errors':>6} {'Largest input':>14} {'Seconds':>8}"
    )
    print(f"  {'-' * 9} {'-' * 11} {'-' * 7} {'-' * 6} {'-' * 12} {'-' * 5} {'-' * 6} {'-' * 14} {'-' * 8}")

    number_found = 0
    for test in finished_tests:
        if test["found"]:
            number_found = number_found + 1
        found_text = "yes" if test["found"] else "NO"
        answer_text = test["final_answer"].replace("\n", " ")[:12]
        print(
            f"  {test['position']:<9} {test['needle_line_number']:>11,} {test['secret_number']:>7} "
            f"{found_text:>6} {answer_text:<12} {test['number_of_loops']:>5} "
            f"{test['number_of_code_errors']:>6} {test['largest_input_tokens']:>14,} "
            f"{test['seconds_taken']:>8.1f}"
        )

    print()
    print(f"  Found the needle in {number_found} of {len(finished_tests)} tests")

    # Compare the text size with the model's largest input (about 4 characters per token).
    if len(finished_tests) > 0:
        context_characters = finished_tests[0]["context_characters"]
        approximate_context_tokens = context_characters // 4
        largest_input = 0
        for test in finished_tests:
            largest_input = max(largest_input, test["largest_input_tokens"])
        share = 100 * largest_input / max(1, approximate_context_tokens)
        print(
            f"  Text size: about {approximate_context_tokens:,} tokens | "
            f"largest input to the model: {largest_input:,} tokens ({share:.1f}% of the text)"
        )


# ------------------------------------------------------------------
# Terminal arguments and main steps
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - word_count (int): words of filler text. Default: config.NEEDLE_TEST_WORD_COUNT.
            - positions (list of float): where to hide the needle, each between 0 and 1.
              Default: config.NEEDLE_TEST_POSITIONS.
            - max_loops (int): most rounds per test. Default: config.HARNESS_MAX_LOOPS.
            - seed (int): random seed for the text and the secret numbers.
              Default: config.RANDOM_SEED.
            - fresh (bool): ignore saved results and run every test again. Default: False.
            - quiet (bool): do not print one line per loop. Default: False.

    Example:
        python -m experiments.phase1_stage2_needle_test --word-count 50000 --positions 0.5
    """
    parser = argparse.ArgumentParser(description="Stage 2 test: find one hidden sentence in a very long text.")
    parser.add_argument(
        "--word-count",
        type=int,
        default=config.NEEDLE_TEST_WORD_COUNT,
        help=f"Words of filler text (default: {config.NEEDLE_TEST_WORD_COUNT:,}).",
    )
    parser.add_argument(
        "--positions",
        type=float,
        nargs="+",
        default=config.NEEDLE_TEST_POSITIONS,
        help=f"Where to hide the needle, each between 0 and 1 (default: {config.NEEDLE_TEST_POSITIONS}).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=config.HARNESS_MAX_LOOPS,
        help=f"The most rounds of code per test (default: {config.HARNESS_MAX_LOOPS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Random seed for the text and the secret numbers (default: {config.RANDOM_SEED}).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore saved results and run every test again.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print one line per loop.",
    )
    return parser.parse_args()


def main():
    """Run one needle test per position, save after each one, and print the results table.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Results are printed and saved in results/phase1_stage2_needle_test.json.

    Example:
        python -m experiments.phase1_stage2_needle_test
        ends with something like:
            Found the needle in 3 of 3 tests
            Text size: about 300,000 tokens | largest input to the model: 900 tokens (0.3% of the text)
    """
    arguments = parse_arguments()
    settings = make_settings(arguments)
    secret_numbers = make_secret_numbers(arguments.positions, arguments.seed)

    print("=" * 78)
    print(
        f"Stage 2 needle test | main {config.MAIN_MODEL_NAME} | {arguments.word_count:,} words | "
        f"positions {arguments.positions} | max {arguments.max_loops} loops"
    )
    print("=" * 78)

    # Reuse tests finished in an earlier run with the same settings.
    finished_tests = load_finished_tests(settings, arguments.fresh)
    finished_keys = set()
    for test in finished_tests:
        finished_keys.add((test["position"], test["secret_number"]))
    if len(finished_tests) > 0:
        print(f"  Continuing: {len(finished_tests)} test(s) already done and saved.")

    groq_client = GroqClient()
    memory_harness = MemoryHarness(
        groq_client, max_loops=arguments.max_loops, show_steps=not arguments.quiet
    )

    # Run every test that is not done yet.
    all_tests = list(zip(arguments.positions, secret_numbers))
    try:
        for position, secret_number in tqdm(all_tests, desc="Needle tests", unit="test"):
            if (position, secret_number) in finished_keys:
                continue
            test_result = run_one_test(memory_harness, position, secret_number, arguments)
            finished_tests.append(test_result)
            save_results(settings, finished_tests)

    except AllKeysUsedUpError as error:
        save_results(settings, finished_tests)
        print()
        print(error)
        return

    print()
    print("=" * 78)
    print("Stage 2 result")
    print("=" * 78)
    print_results_table(finished_tests)
    groq_client.print_usage_summary()
    print()
    print(f"  Full results and every step: {config.show_path(RESULTS_FILE_PATH)}")


if __name__ == "__main__":
    main()
