"""
Phase 1, Stage 3 test: a toy task that needs the helper model to read many pieces.

The task:
    A made-up chat history of 50 sessions between a user and an assistant.
    In some sessions the user talks about their pet dog, but NEVER uses the word
    "dog". Some lines name him ("Max", "my puppy"); others name him not at all
    ("he wagged his tail at the vet", "my little guy fetched the ball").
    In two other sessions the user talks about eating a hot dog.

    Question: "In how many different sessions does the user talk about their own pet dog?"

Why this needs the helper model:
    - A plain word search for "dog" finds only the 2 hot-dog sessions: wrong.
    - A clever search for "Max" or "puppy" misses the lines that do not name him: wrong.
    - The history is too long for the main model to read through its small outputs.
    - So the main model's code must send pieces of the history to
      ask_helper(question, text) and add up the answers.

What you get:
    - The answer of each run next to the true number.
    - Loops, helper calls, code errors, tokens and time for each run.
    - A readable step-by-step log per run, in results/logs/<run name>/.
    - A summary of every run in results/<run name>.json. Rerunning the same command
      continues from the runs already saved.

To compare with Stage 2 (no helper), add --no-helper.

Run it from the project folder:

    python -m experiments.phase1_stage3_toy_task \
        --number-of-sessions 50 \
        --runs 1
"""

import argparse
import json
import random
import re
from datetime import date
from datetime import timedelta

from tqdm import tqdm

import config
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.helper_model import HelperModel
from harness.recursive_loop import MemoryHarness
from harness.run_logger import RunLogger


# ------------------------------------------------------------------
# The question and the made-up conversation pieces
# ------------------------------------------------------------------
QUESTION = (
    "In how many different sessions does the user talk about their own pet dog? "
    "Reply with one number."
)

# The first session about the dog: the user adopts him. The word "dog" is never used.
DOG_INTRODUCTION_LINE = "Big news: I adopted a little puppy from the shelter and named him Max."

# Later sessions about the dog. None of them uses the word "dog".
# These lines name him ("Max" or "my puppy"), so a clever word search can find them.
DOG_LINES_WITH_NAME = [
    "Took Max for a long walk by the lake this morning.",
    "Max chewed my phone charger again, so annoying.",
    "Max finally learned to sit when I tell him to!",
    "Bought a new leash and a red collar for Max today.",
    "My puppy barked at the delivery man for ten minutes straight.",
    "Gave Max a bath and the whole bathroom got wet.",
]

# These lines use neither "Max" nor "puppy". Only reading for meaning
# (barking, wagging, fetching, walking him) shows they are about the dog.
DOG_LINES_WITHOUT_NAME = [
    "Took him to the vet for his shots, and he wagged his tail the whole time.",
    "My little guy fetched the ball forty times at the park today.",
    "He barked at the thunder all night, I barely slept.",
    "Walked the little guy twice today, he sniffed every single lamp post.",
    "Had to buy a bigger bag of kibble, he eats so much now.",
    "He dug a hole in the garden and came back covered in mud, tail wagging.",
]

# Change this number whenever the toy history changes, so old saved runs are not reused.
TOY_HISTORY_VERSION = 2

# Sessions that contain the word "dog" but are NOT about a pet: the word-search trap.
HOT_DOG_LINES = [
    "Had a hot dog at the football match, it was cold by the time I ate it.",
    "The new hot dog stand near my office is surprisingly good.",
]

# Everyday lines for the rest of each session.
USER_FILLER_LINES = [
    "My manager moved the project deadline to Friday.",
    "I finished the monthly report for the client.",
    "Can you suggest a quick dinner with rice and lentils?",
    "I tried baking bread but it came out too hard.",
    "The traffic on the main road was terrible today.",
    "I am planning a short trip to Cox's Bazar next month.",
    "My laptop battery dies after two hours now.",
    "I started reading a novel about a lighthouse keeper.",
    "The electricity went out twice this evening.",
    "I need to renew my passport before the trip.",
    "My sister is visiting us this weekend.",
    "I signed up for an online statistics course.",
    "The rain flooded the street in front of my house.",
    "My neighbour's cat sat on my car roof again.",
    "I want to start running in the mornings.",
    "We had a long team meeting about the budget.",
    "My phone screen cracked when it fell off the table.",
    "I am trying to drink less tea and more water.",
    "The new cafe near the university has good coffee.",
    "I cleaned my room and found my old school notebooks.",
    "My friend recommended a podcast about history.",
    "I have a dentist appointment on Tuesday.",
    "The internet was slow all day, very frustrating.",
    "I bought fresh mangoes from the market.",
    "I am learning to cook fish curry like my mother.",
    "My cousin got a new job in Chittagong.",
    "I fixed the leaking tap in the kitchen myself.",
    "I watched a documentary about deep sea animals.",
    "The bus was so crowded I had to stand the whole way.",
    "I am thinking about buying a second-hand bicycle.",
]

ASSISTANT_REPLIES = [
    "That sounds like quite a day. How are you feeling about it?",
    "Thanks for sharing! Let me know if you want any help with that.",
    "That is good to hear. Is there anything you want to plan next?",
    "I understand. Small steps every day usually help.",
    "Interesting! Tell me more if you like.",
    "That can be frustrating. Would a short checklist help?",
    "Nice! It sounds like you are keeping busy.",
    "Good idea. Do you want some tips on that?",
    "I hope it gets better soon.",
    "That sounds lovely, enjoy it!",
]


# ------------------------------------------------------------------
# Building the toy history
# ------------------------------------------------------------------
def choose_special_sessions(number_of_sessions, random_generator):
    """Choose which sessions talk about the dog and which talk about hot dogs.

    About 18% of the sessions (at least 2) are about the dog. Two other sessions
    (if there are at least 5 sessions) mention a hot dog.

    Args:
        number_of_sessions (int): How many sessions the history has. Must be 3 or more.
        random_generator (random.Random): The random generator (fixed seed, so the
            same sessions are chosen every time).

    Returns:
        tuple: Two sorted lists of session numbers (counting from 1).
            - dog_sessions: sessions where the user talks about their dog.
            - hot_dog_sessions: sessions where the user mentions a hot dog.

    Example:
        choose_special_sessions(50, random.Random(42)) might give
            ([3, 8, 15, 21, 27, 33, 38, 44, 49], [11, 30])
    """
    number_of_dog_sessions = max(2, round(number_of_sessions * 0.18))
    number_of_hot_dog_sessions = 2 if number_of_sessions >= 5 else 0

    all_session_numbers = list(range(1, number_of_sessions + 1))
    chosen = random_generator.sample(all_session_numbers, number_of_dog_sessions + number_of_hot_dog_sessions)

    dog_sessions = sorted(chosen[:number_of_dog_sessions])
    hot_dog_sessions = sorted(chosen[number_of_dog_sessions:])
    return dog_sessions, hot_dog_sessions


def make_one_session(session_number, session_date, special_line, turns_per_session, random_generator):
    """Write one session: a header line, then user and assistant turns.

    Args:
        session_number (int): The session's number, counting from 1.
        session_date (date): The session's date, shown in its header.
        special_line (str or None): A line to put in one of the user's turns
            (a dog line or a hot-dog line), or None for an ordinary session.
        turns_per_session (int): How many user-and-assistant pairs. Must be 1 or more.
        random_generator (random.Random): The random generator.

    Returns:
        str: The session text, for example
            === Session 7 | 2026-01-13 ===
            [user] The traffic on the main road was terrible today.
            [assistant] That can be frustrating. Would a short checklist help?
            ...

    Example:
        make_one_session(7, date(2026, 1, 13), "Max chewed my charger.", 8, random.Random(1))
    """
    lines = [f"=== Session {session_number} | {session_date.isoformat()} ==="]

    user_lines = random_generator.sample(USER_FILLER_LINES, turns_per_session)
    if special_line is not None:
        place = random_generator.randrange(turns_per_session)
        user_lines[place] = special_line

    for user_line in user_lines:
        lines.append(f"[user] {user_line}")
        lines.append(f"[assistant] {random_generator.choice(ASSISTANT_REPLIES)}")

    return "\n".join(lines)


def build_toy_history(number_of_sessions, turns_per_session, seed):
    """Build the whole made-up history, and remember the true answer.

    Args:
        number_of_sessions (int): How many sessions. Must be 3 or more.
        turns_per_session (int): User-and-assistant pairs per session.
            Must be between 1 and the number of filler lines (30).
        seed (int): Random seed, so the same history is built every time.

    Returns:
        tuple: Three values.
            - conversation_history (str): All sessions, separated by blank lines.
            - dog_sessions (list of int): The sessions about the dog (the truth).
            - hot_dog_sessions (list of int): The sessions with the hot-dog trap.

    Example:
        conversation_history, dog_sessions, hot_dog_sessions = build_toy_history(50, 8, 42)
        len(dog_sessions)  ->  9
    """
    random_generator = random.Random(seed)
    dog_sessions, hot_dog_sessions = choose_special_sessions(number_of_sessions, random_generator)

    # The first dog session gets the introduction. The later ones take turns:
    # a line with his name, then a line without it, and so on. So about half of
    # the dog sessions can only be found by reading for meaning.
    lines_with_name = list(DOG_LINES_WITH_NAME)
    lines_without_name = list(DOG_LINES_WITHOUT_NAME)
    random_generator.shuffle(lines_with_name)
    random_generator.shuffle(lines_without_name)

    dog_lines_in_order = []
    for line_number in range(len(lines_with_name)):
        dog_lines_in_order.append(lines_with_name[line_number])
        dog_lines_in_order.append(lines_without_name[line_number])

    first_date = date(2026, 1, 1)
    sessions = []
    dog_sessions_written = 0
    hot_dog_sessions_written = 0

    for session_number in range(1, number_of_sessions + 1):
        # Pick the special line of this session, if it has one.
        special_line = None
        if session_number in dog_sessions:
            if dog_sessions_written == 0:
                special_line = DOG_INTRODUCTION_LINE
            else:
                list_position = (dog_sessions_written - 1) % len(dog_lines_in_order)
                special_line = dog_lines_in_order[list_position]
            dog_sessions_written = dog_sessions_written + 1
        elif session_number in hot_dog_sessions:
            special_line = HOT_DOG_LINES[hot_dog_sessions_written % len(HOT_DOG_LINES)]
            hot_dog_sessions_written = hot_dog_sessions_written + 1

        # One session every two days.
        session_date = first_date + timedelta(days=2 * (session_number - 1))
        session_text = make_one_session(
            session_number, session_date, special_line, turns_per_session, random_generator
        )
        sessions.append(session_text)

    conversation_history = "\n\n".join(sessions)
    return conversation_history, dog_sessions, hot_dog_sessions


def count_sessions_with_words(conversation_history, words):
    """Count the sessions that contain at least one of some words: what a word search would answer.

    Args:
        conversation_history (str): The whole history, sessions separated by blank lines.
        words (list of str): The words to look for (upper and lower case are treated the same).

    Returns:
        int: How many sessions contain at least one of the words.

    Example:
        count_sessions_with_words(history, ["dog"])           ->  2   (only the hot-dog sessions)
        count_sessions_with_words(history, ["max", "puppy"])  ->  5   (misses the unnamed lines)
    """
    number_found = 0
    for session_text in conversation_history.split("\n\n"):
        session_lower = session_text.lower()
        for word in words:
            if word.lower() in session_lower:
                number_found = number_found + 1
                break
    return number_found


def read_first_number(answer_text):
    """Read the first whole number in an answer.

    Args:
        answer_text (str): The model's final answer, for example "9 sessions".

    Returns:
        int or None: The first number found, or None if there is no number.

    Example:
        read_first_number("The user talks about Max in 9 sessions.")  ->  9
        read_first_number("I am not sure.")                           ->  None
    """
    match = re.search(r"\d+", answer_text)
    if match is None:
        return None
    return int(match.group(0))


# ------------------------------------------------------------------
# Saving and resuming
# ------------------------------------------------------------------
def make_run_name(use_helper):
    """Choose the run's name, used for the results file and the logs folder.

    Args:
        use_helper (bool): Whether the helper model is switched on.

    Returns:
        str: "phase1_stage3_toy_task", or "phase1_stage3_toy_task_no_helper".

    Example:
        make_run_name(False)  ->  "phase1_stage3_toy_task_no_helper"
    """
    if use_helper:
        return "phase1_stage3_toy_task"
    return "phase1_stage3_toy_task_no_helper"


def make_settings(arguments):
    """Collect the settings that decide whether saved runs can be reused.

    Args:
        arguments (argparse.Namespace): The terminal settings (see parse_arguments).

    Returns:
        dict: The models, the history size, the seed and the limits.

    Example:
        {"toy_history_version": 2, "main_model": "qwen/qwen3.8-27b", "helper_model": "openai/gpt-oss-20b",
         "number_of_sessions": 50, "turns_per_session": 8, "seed": 42,
         "max_loops": 20, "helper_max_calls": 40, "use_helper": True}
    """
    settings = {
        "toy_history_version": TOY_HISTORY_VERSION,
        "main_model": config.MAIN_MODEL_NAME,
        "helper_model": config.HELPER_MODEL_NAME,
        "number_of_sessions": arguments.number_of_sessions,
        "turns_per_session": arguments.turns_per_session,
        "seed": arguments.seed,
        "max_loops": arguments.max_loops,
        "helper_max_calls": arguments.helper_max_calls,
        "use_helper": not arguments.no_helper,
    }
    return settings


def load_finished_runs(results_path, settings, start_fresh):
    """Load the runs already finished earlier with the same settings.

    Args:
        results_path (Path): The results file of this run name.
        settings (dict): The settings of this run (see make_settings).
        start_fresh (bool): If True, ignore any saved runs.

    Returns:
        list of dict: The saved run summaries. Empty if there is no saved file,
            its settings differ, or start_fresh is True.

    Example:
        After a stop with 1 of 3 runs done, this gives that 1 run, so only 2 more are made.
    """
    if start_fresh or not results_path.exists():
        return []

    with open(results_path, "r", encoding="utf-8") as results_file:
        saved = json.load(results_file)

    if saved.get("settings") != settings:
        print(f"  Saved runs in {config.show_path(results_path)} used other settings; starting fresh.")
        return []

    return saved.get("runs", [])


def save_results(results_path, settings, true_answer, finished_runs):
    """Save the settings, the true answer and every finished run summary.

    Called after every run, so no finished work is lost.

    Args:
        results_path (Path): Where to save, results/<run name>.json.
        settings (dict): The settings of this run.
        true_answer (int): The true number of dog sessions.
        finished_runs (list of dict): Every finished run summary so far.

    Returns:
        None.

    Example:
        save_results(results_path, settings, 9, [first_run_summary])
    """
    config.RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    content = {
        "settings": settings,
        "question": QUESTION,
        "true_answer": true_answer,
        "runs": finished_runs,
    }
    with open(results_path, "w", encoding="utf-8") as results_file:
        json.dump(content, results_file, indent=2, ensure_ascii=False)


# ------------------------------------------------------------------
# One run
# ------------------------------------------------------------------
def run_once(memory_harness, run_logger, run_number, conversation_history, true_answer):
    """Answer the toy question once, score it, and save its step-by-step log.

    Args:
        memory_harness (MemoryHarness): The ready loop object (with or without helper).
        run_logger (RunLogger): Saves the log of this run.
        run_number (int): Which run this is, counting from 1.
        conversation_history (str): The toy history.
        true_answer (int): The true number of dog sessions.

    Returns:
        dict: A short summary of the run: answer, correct or not, loops, calls,
            errors, tokens, time and where its log was saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up.

    Example:
        run_once(memory_harness, run_logger, 1, history, 9)
        gives {"run_number": 1, "final_answer": "9", "correct": True, "number_of_loops": 3, ...}
    """
    tqdm.write(f"  Run {run_number}")
    run_result = memory_harness.answer(QUESTION, conversation_history)

    answered_number = read_first_number(run_result.final_answer)
    is_correct = answered_number == true_answer

    # Save the step-by-step log of this run.
    question_id = f"toy_dog_sessions_run{run_number}"
    extra_information = {
        "Correct answer": str(true_answer),
        "Model was right": "yes" if is_correct else "no",
    }
    text_path, record_path = run_logger.save(run_result, question_id, extra_information)

    run_summary = {
        "run_number": run_number,
        "final_answer": run_result.final_answer,
        "answered_number": answered_number,
        "correct": is_correct,
        "status": run_result.status,
        "number_of_loops": run_result.number_of_loops,
        "number_of_main_calls": run_result.number_of_main_calls,
        "number_of_helper_calls": run_result.number_of_helper_calls,
        "number_of_refused_helper_calls": run_result.number_of_refused_helper_calls,
        "number_of_code_errors": run_result.number_of_code_errors,
        "main_prompt_tokens": run_result.prompt_tokens,
        "main_completion_tokens": run_result.completion_tokens,
        "helper_prompt_tokens": run_result.helper_prompt_tokens,
        "helper_completion_tokens": run_result.helper_completion_tokens,
        "largest_input_tokens": run_result.largest_input_tokens,
        "seconds_taken": round(run_result.seconds_taken, 2),
        "log_file": config.show_path(text_path),
        "record_file": config.show_path(record_path),
    }

    tqdm.write(
        f"    -> answer: {run_result.final_answer[:30]} | {'CORRECT' if is_correct else 'WRONG'} "
        f"(true: {true_answer}) | {run_result.number_of_loops} loops | "
        f"{run_result.number_of_helper_calls} helper calls | {run_result.seconds_taken:.1f} s"
    )
    tqdm.write(f"    -> log: {config.show_path(text_path)}")
    return run_summary


# ------------------------------------------------------------------
# Printing
# ------------------------------------------------------------------
def print_task_description(conversation_history, dog_sessions, hot_dog_sessions, arguments):
    """Print the toy task: its size, the true answer and what a word search would say.

    Args:
        conversation_history (str): The toy history.
        dog_sessions (list of int): The sessions about the dog.
        hot_dog_sessions (list of int): The sessions with the hot-dog trap.
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None.

    Example:
        Prints lines such as
            History       : 50 sessions | 50,412 characters (about 12,603 tokens)
            True answer   : 9 sessions (3, 8, 15, ...)
    """
    word_search_count = count_sessions_with_words(conversation_history, ["dog"])
    name_search_count = count_sessions_with_words(conversation_history, ["max", "puppy"])
    session_list_text = ", ".join(str(number) for number in dog_sessions)
    hot_dog_list_text = ", ".join(str(number) for number in hot_dog_sessions)

    print(f"  Question      : {QUESTION}")
    print(
        f"  History       : {arguments.number_of_sessions} sessions | "
        f"{len(conversation_history):,} characters (about {len(conversation_history) // 4:,} tokens)"
    )
    print(f"  True answer   : {len(dog_sessions)} sessions ({session_list_text})")
    print(
        f"  Word search   : sessions containing \"dog\" = {word_search_count} "
        f"(only the hot-dog sessions {hot_dog_list_text}) -> a plain word search is wrong"
    )
    print(
        f"  Name search   : sessions containing \"Max\" or \"puppy\" = {name_search_count} "
        f"-> a clever word search is also wrong"
    )
    print()


def print_results_table(finished_runs, true_answer):
    """Print one row per run, then the totals.

    Args:
        finished_runs (list of dict): Every finished run summary.
        true_answer (int): The true number of dog sessions.

    Returns:
        None.

    Example:
        Prints rows such as
               1  9         yes       3       9        0       0      1,850     25,400     41.2
    """
    print()
    print(
        f"  {'Run':>3}  {'Answer':<9} {'Correct':>7} {'Loops':>5} {'Helper':>7} {'Refused':>7} "
        f"{'Errors':>6} {'Main in':>9} {'Helper in':>10} {'Seconds':>8}"
    )
    print(
        f"  {'-' * 3}  {'-' * 9} {'-' * 7} {'-' * 5} {'-' * 7} {'-' * 7} "
        f"{'-' * 6} {'-' * 9} {'-' * 10} {'-' * 8}"
    )

    number_correct = 0
    for run in finished_runs:
        if run["correct"]:
            number_correct = number_correct + 1
        answer_text = run["final_answer"].replace("\n", " ")[:9]
        print(
            f"  {run['run_number']:>3}  {answer_text:<9} {'yes' if run['correct'] else 'NO':>7} "
            f"{run['number_of_loops']:>5} {run['number_of_helper_calls']:>7} "
            f"{run['number_of_refused_helper_calls']:>7} {run['number_of_code_errors']:>6} "
            f"{run['main_prompt_tokens']:>9,} {run['helper_prompt_tokens']:>10,} {run['seconds_taken']:>8.1f}"
        )

    print()
    print(f"  Correct in {number_correct} of {len(finished_runs)} runs (true answer: {true_answer})")


# ------------------------------------------------------------------
# Terminal arguments and main steps
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - number_of_sessions (int): sessions in the toy history. Default: 50.
            - turns_per_session (int): user-and-assistant pairs per session, 1 to 30. Default: 8.
            - runs (int): how many times to answer the question. Default: 1.
            - max_loops (int): most main-model rounds per run. Default: config.HARNESS_MAX_LOOPS.
            - helper_max_calls (int): most helper calls per run.
              Default: config.HELPER_MAX_CALLS_PER_QUESTION.
            - seed (int): random seed for the history. Default: config.RANDOM_SEED.
            - no_helper (bool): switch the helper off, as in Stage 2. Default: False.
            - fresh (bool): ignore saved runs and start again. Default: False.
            - quiet (bool): do not print one line per loop and helper call. Default: False.

    Example:
        python -m experiments.phase1_stage3_toy_task --runs 3 --no-helper
    """
    parser = argparse.ArgumentParser(description="Stage 3 test: count the sessions about the user's dog (needs the helper).")
    parser.add_argument(
        "--number-of-sessions",
        type=int,
        default=50,
        help="Sessions in the toy history (default: 50).",
    )
    parser.add_argument(
        "--turns-per-session",
        type=int,
        default=8,
        help="User-and-assistant pairs per session, between 1 and 30 (default: 8).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=1,
        help="How many times to answer the question (default: 1).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=config.HARNESS_MAX_LOOPS,
        help=f"The most rounds of code per run (default: {config.HARNESS_MAX_LOOPS}).",
    )
    parser.add_argument(
        "--helper-max-calls",
        type=int,
        default=config.HELPER_MAX_CALLS_PER_QUESTION,
        help=f"The most helper calls per run (default: {config.HELPER_MAX_CALLS_PER_QUESTION}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Random seed for the toy history (default: {config.RANDOM_SEED}).",
    )
    parser.add_argument(
        "--no-helper",
        action="store_true",
        help="Switch the helper model off (the Stage 2 harness), to compare.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore saved runs and start again.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print one line per loop and per helper call.",
    )
    return parser.parse_args()


def main():
    """Build the toy history, answer the question the chosen number of times, and print the results.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Results are printed; the summary and the logs are saved in results/.

    Example:
        python -m experiments.phase1_stage3_toy_task
        ends with something like:
            Correct in 1 of 1 runs (true answer: 9)
    """
    arguments = parse_arguments()
    use_helper = not arguments.no_helper
    run_name = make_run_name(use_helper)
    results_path = config.RESULTS_FOLDER / f"{run_name}.json"
    settings = make_settings(arguments)

    # Step 1: build the toy history and work out the true answer.
    conversation_history, dog_sessions, hot_dog_sessions = build_toy_history(
        arguments.number_of_sessions, arguments.turns_per_session, arguments.seed
    )
    true_answer = len(dog_sessions)

    helper_text = f"helper {config.HELPER_MODEL_NAME}" if use_helper else "helper SWITCHED OFF"
    print("=" * 78)
    print(f"Stage 3 toy task | main {config.MAIN_MODEL_NAME} | {helper_text}")
    print(
        f"Max {arguments.max_loops} loops | "
        f"max {arguments.helper_max_calls} helper calls | {arguments.runs} run(s)"
    )
    print("=" * 78)
    print_task_description(conversation_history, dog_sessions, hot_dog_sessions, arguments)

    # Step 2: reuse runs finished earlier with the same settings.
    finished_runs = load_finished_runs(results_path, settings, arguments.fresh)
    if len(finished_runs) > 0:
        print(f"  Continuing: {len(finished_runs)} run(s) already done and saved.")

    # Step 3: set up the models, the harness and the logger.
    groq_client = GroqClient()
    helper_model = None
    if use_helper:
        helper_model = HelperModel(
            groq_client,
            max_calls_per_question=arguments.helper_max_calls,
            show_calls=not arguments.quiet,
        )
    memory_harness = MemoryHarness(
        groq_client,
        max_loops=arguments.max_loops,
        show_steps=not arguments.quiet,
        helper_model=helper_model,
    )
    run_logger = RunLogger(run_name)

    # Step 4: do every run that is not done yet, saving after each one.
    first_run_number = len(finished_runs) + 1
    run_numbers = list(range(first_run_number, arguments.runs + 1))
    try:
        for run_number in tqdm(run_numbers, desc="Toy task runs", unit="run"):
            run_summary = run_once(memory_harness, run_logger, run_number, conversation_history, true_answer)
            finished_runs.append(run_summary)
            save_results(results_path, settings, true_answer, finished_runs)

    except AllKeysUsedUpError as error:
        save_results(results_path, settings, true_answer, finished_runs)
        print()
        print(error)
        return

    # Step 5: print the results.
    print()
    print("=" * 78)
    print("Stage 3 result")
    print("=" * 78)
    print_results_table(finished_runs, true_answer)
    groq_client.print_usage_summary()
    print()
    print(f"  Summary of every run : {config.show_path(results_path)}")
    print(f"  Step-by-step logs    : {config.show_path(run_logger.run_folder)}/")


if __name__ == "__main__":
    main()
