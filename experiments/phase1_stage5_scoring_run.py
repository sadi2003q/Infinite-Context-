"""
Phase 1, Stage 5: scoring and resumable runs.

What this script does:
    1. Picks a fixed sample of development questions (50 by default) from one benchmark.
    2. Answers each question with the memory harness (main model + helper model).
    3. Lets the judge model decide whether each answer is correct.
    4. Records the six measurements of the plan for every question:
       accuracy, time, tokens, calls, failures by type, input size.
    5. Saves every finished question AT ONCE, so a stopped run continues where it stopped.
    6. At the end, prints and saves the results tables (all questions, and per question type).

Run it from the project folder:

    python -m experiments.phase1_stage5_scoring_run \
        --benchmark longmemeval_s \
        --questions 50

The stop-and-resume test (the second part of the Stage 5 result):

    Way 1 (by hand): start the command above, press Ctrl+C after about 25 questions,
    then run the SAME command again. It says "Continuing: 25 of 50 questions already
    done" and answers only the rest.

    Way 2 (automatic): add --stop-after 25. The run stops cleanly after 25 new
    questions. Run the same command again and it does the next 25.

Files written (see harness/results_store.py):
    results/<run name>_settings.json, _answers.jsonl, _summary.json, _table.txt
    results/logs/<run name>/<question id>.txt and .json  (step-by-step logs)
"""

import argparse
import time

from tqdm import tqdm

import config
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.groq_client import RequestTooLargeError
from harness.helper_model import HelperModel
from harness.judge_model import JudgeModel
from harness.measurements import build_error_record
from harness.measurements import build_question_record
from harness.measurements import build_results_tables
from harness.measurements import summarise_records
from harness.question_set import build_history_text
from harness.question_set import build_question_text
from harness.question_set import load_question_sample
from harness.recursive_loop import MemoryHarness
from harness.results_store import ResultsStore
from harness.results_store import SettingsChangedError
from harness.run_logger import RunLogger


# Change this number if the way the history is written as text changes
# (harness/question_set.py). Saved answers made with another version are then not mixed in.
HISTORY_TEXT_VERSION = 1


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - benchmark (str): "longmemeval_s" or "locomo". Default: config.STAGE5_DEFAULT_BENCHMARK.
            - split (str): "dev" or "test". Default: "dev". The test split is for Phase 7 only.
            - questions (int): how many questions to answer (0 = all of the split).
              Default: config.STAGE5_NUMBER_OF_QUESTIONS (50).
            - run_number (int): which run this is (1, 2, 3, ...). Each run number has its
              own files, so Stage 6 can make 3 runs. Default: 1.
            - seed (int): picks the question sample. Default: config.RANDOM_SEED.
            - max_loops (int): most main-model rounds per question. Default: config.HARNESS_MAX_LOOPS.
            - helper_max_calls (int): most helper calls per question.
              Default: config.HELPER_MAX_CALLS_PER_QUESTION.
            - max_input_tokens (int): the input-size budget, the most tokens one main-model
              request may hold. Default: config.MAIN_MODEL_MAX_INPUT_TOKENS.
            - no_helper (bool): switch the helper model off. Default: False.
            - stop_after (int): stop cleanly after this many NEW questions (0 = never).
              Used for the stop-and-resume test. Default: 0.
            - fresh (bool): delete this run's saved answers and start again. Default: False.
            - quiet (bool): do not print one line per loop and per helper call. Default: False.

    Example:
        python -m experiments.phase1_stage5_scoring_run --benchmark locomo --questions 50 --stop-after 25
    """
    parser = argparse.ArgumentParser(
        description="Stage 5: answer a sample of development questions, judge them, record the six "
                    "measurements, and save after every question so the run can continue after a stop."
    )
    parser.add_argument(
        "--benchmark",
        choices=config.BENCHMARK_NAMES,
        default=config.STAGE5_DEFAULT_BENCHMARK,
        help=f"Which benchmark to use (default: {config.STAGE5_DEFAULT_BENCHMARK}).",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default=config.DEFAULT_SPLIT,
        help=f"Which split to use (default: {config.DEFAULT_SPLIT}). Keep the test split for Phase 7.",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=config.STAGE5_NUMBER_OF_QUESTIONS,
        help=f"How many questions to answer; 0 means every question of the split "
             f"(default: {config.STAGE5_NUMBER_OF_QUESTIONS}).",
    )
    parser.add_argument(
        "--run-number",
        type=int,
        default=1,
        help="Which run this is (1, 2, 3, ...). Each run number keeps its own files (default: 1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Seed that picks the question sample (default: {config.RANDOM_SEED}).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=config.HARNESS_MAX_LOOPS,
        help=f"The most rounds of code per question (default: {config.HARNESS_MAX_LOOPS}).",
    )
    parser.add_argument(
        "--helper-max-calls",
        type=int,
        default=config.HELPER_MAX_CALLS_PER_QUESTION,
        help=f"The most helper calls per question (default: {config.HELPER_MAX_CALLS_PER_QUESTION}).",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=config.MAIN_MODEL_MAX_INPUT_TOKENS,
        help=f"Input-size budget: the most tokens one main-model request may hold; above it, "
             f"the model is asked for its final answer (default: {config.MAIN_MODEL_MAX_INPUT_TOKENS}).",
    )
    parser.add_argument(
        "--no-helper",
        action="store_true",
        help="Switch the helper model off (to compare with the Stage 2 harness).",
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="Stop cleanly after this many NEW questions, for the stop-and-resume test. "
             "0 means do not stop early (default: 0).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete this run's saved answers and start again from the first question.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print one line per loop and per helper call (the progress bar stays).",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Run name and settings
# ------------------------------------------------------------------
def make_run_name(arguments):
    """Choose the run's name, used for the results files and the logs folder.

    Args:
        arguments (argparse.Namespace): The terminal settings (see parse_arguments).

    Returns:
        str: For example "phase1_stage5_longmemeval_s_dev_run1", with "_no_helper"
            added when the helper is switched off.

    Example:
        make_run_name(arguments)  ->  "phase1_stage5_locomo_dev_run2"
    """
    run_name = f"phase1_stage5_{arguments.benchmark}_{arguments.split}_run{arguments.run_number}"
    if arguments.no_helper:
        run_name = run_name + "_no_helper"
    return run_name


def make_settings(arguments):
    """Collect every setting that changes the answers.

    Saved answers are reused only if ALL of these are the same, so a continued run
    never mixes answers made in different ways. (--stop-after, --fresh and --quiet
    are not here, because they do not change any answer.)

    Args:
        arguments (argparse.Namespace): The terminal settings (see parse_arguments).

    Returns:
        dict: The settings, for example
            {"benchmark": "longmemeval_s", "split": "dev", "number_of_questions": 50,
             "seed": 42, "main_model": "qwen/qwen3.8-27b", "helper_model": "openai/gpt-oss-20b",
             "judge_model": "openai/gpt-oss-120b", "max_loops": 20, "helper_max_calls": 40,
             "max_input_tokens": 6000, "use_helper": True, "history_text_version": 1}
    """
    settings = {
        "benchmark": arguments.benchmark,
        "split": arguments.split,
        "number_of_questions": arguments.questions,
        "seed": arguments.seed,
        "main_model": config.MAIN_MODEL_NAME,
        "helper_model": config.HELPER_MODEL_NAME,
        "judge_model": config.JUDGE_MODEL_NAME,
        "max_loops": arguments.max_loops,
        "helper_max_calls": arguments.helper_max_calls,
        "max_input_tokens": arguments.max_input_tokens,
        "use_helper": not arguments.no_helper,
        "history_text_version": HISTORY_TEXT_VERSION,
    }
    return settings


# ------------------------------------------------------------------
# One question
# ------------------------------------------------------------------
def answer_one_question(memory_harness, judge_model, run_logger, conversation, question):
    """Answer one question, judge the answer, save its log, and build its record.

    Args:
        memory_harness (MemoryHarness): The ready harness.
        judge_model (JudgeModel): The ready judge.
        run_logger (RunLogger): Saves the step-by-step log of the question.
        conversation (dict): The question's conversation (common format).
        question (dict): The question (common format).

    Returns:
        dict: The question's record with all six measurements
            (see harness.measurements.build_question_record).

    Raises:
        AllKeysUsedUpError: If every Groq key is used up (the caller saves and stops).
        KeyboardInterrupt: If you press Ctrl+C (the caller saves and stops).

    Example:
        record = answer_one_question(memory_harness, judge_model, run_logger, conversation, question)
        record["is_correct"]  ->  True
    """
    question_text = build_question_text(question)
    history_text = build_history_text(conversation)
    start_time = time.time()

    # Step 1: the harness answers. The harness itself handles requests that grow too
    # large (input-size budget). This catch is only a safety net: if one still escapes,
    # the question is recorded as a failure instead of stopping the whole run.
    try:
        run_result = memory_harness.answer(question_text, history_text)
    except RequestTooLargeError as error:
        tqdm.write(f"    -> could not be run: {error}")
        record = build_error_record(
            conversation, question, question_text, len(history_text),
            f"RequestTooLargeError: {error}", time.time() - start_time,
        )
        return record

    # Step 2: the judge decides whether the answer is correct.
    verdict = judge_model.judge(
        question_text=question["question"],
        correct_answer=question["answer"],
        model_answer=run_result.final_answer,
        question_type=question["question_type"],
        is_abstention=question["is_abstention"],
    )

    # Step 3: save the step-by-step log, with the judge's decision at the top.
    extra_information = {
        "Question type": question["question_type"],
        "Correct answer": question["answer"],
        "Judge says": "correct" if verdict.is_correct else "wrong",
        "Judge prompt": verdict.prompt_name,
    }
    text_path, record_path = run_logger.save(run_result, question["question_id"], extra_information)

    # Step 4: build the record with all six measurements.
    record = build_question_record(
        conversation=conversation,
        question=question,
        question_text=question_text,
        history_characters=len(history_text),
        run_result=run_result,
        verdict=verdict,
        log_file=config.show_path(text_path),
    )
    return record


def print_question_line(record):
    """Print one short line about a finished question, without breaking the progress bar.

    Args:
        record (dict): The question's record.

    Returns:
        None.

    Example:
        Prints:  -> RIGHT | answer: Max | 3 loops | 2 helper calls | 1,850 tokens in max | 24.1 s
    """
    verdict_text = "RIGHT" if record["is_correct"] else f"WRONG ({record['failure_type']})"
    if record["stopped_by_input_budget"]:
        verdict_text = verdict_text + " [stopped by input budget]"
    answer_text = record["final_answer"].replace("\n", " ")[:40]
    if answer_text == "":
        answer_text = "(none)"
    tqdm.write(
        f"    -> {verdict_text} | answer: {answer_text} | correct: {str(record['correct_answer'])[:30]} | "
        f"{record['number_of_loops']} loops | {record['number_of_helper_calls']} helper calls | "
        f"{record['largest_input_tokens']:,} tokens in max | {record['seconds_taken']:.1f} s"
    )


# ------------------------------------------------------------------
# Printing
# ------------------------------------------------------------------
def print_header(arguments, run_name):
    """Print the title of the run: models, limits and where results go.

    Args:
        arguments (argparse.Namespace): The terminal settings.
        run_name (str): The run's name.

    Returns:
        None.
    """
    helper_text = config.HELPER_MODEL_NAME if not arguments.no_helper else "SWITCHED OFF"
    questions_text = "all" if arguments.questions <= 0 else str(arguments.questions)

    print("=" * 100)
    print(f"Phase 1, Stage 5 | scoring run | {arguments.benchmark} {arguments.split} | "
          f"{questions_text} questions | run {arguments.run_number}")
    print("=" * 100)
    print(f"  Main model   : {config.MAIN_MODEL_NAME}")
    print(f"  Helper model : {helper_text}")
    print(f"  Judge model  : {config.JUDGE_MODEL_NAME}")
    print(
        f"  Limits       : {arguments.max_loops} loops | {arguments.helper_max_calls} helper calls | "
        f"{arguments.max_input_tokens:,} input tokens per request"
    )
    print(f"  Run name     : {run_name}")
    if arguments.split == "test":
        print("  WARNING      : you chose the TEST split. The plan keeps it untouched until Phase 7.")


def print_and_save_results(results_store, records, number_planned, groq_client):
    """Summarise the records, print the tables, and save the summary files.

    Args:
        results_store (ResultsStore): The run's store (where the summary is saved).
        records (list of dict): Every finished record of the run.
        number_planned (int): How many questions the run should have in total.
        groq_client (GroqClient or None): For the usage table of this command
            (None if no model was called in this command).

    Returns:
        None.
    """
    summaries = summarise_records(records)
    tables_text = build_results_tables(summaries)
    is_complete = len(records) >= number_planned

    print()
    print("=" * 100)
    if is_complete:
        print(f"Stage 5 result | {len(records)} of {number_planned} questions")
    else:
        print(f"Results so far (NOT complete) | {len(records)} of {number_planned} questions")
    print("=" * 100)
    print()
    print(tables_text)

    extra_information = {
        "questions_planned": number_planned,
        "questions_done": len(records),
        "is_complete": is_complete,
    }
    results_store.save_summary(summaries, tables_text, extra_information)

    # The Groq usage of THIS command only (an earlier, stopped command is not included).
    if groq_client is not None:
        print()
        print("Groq usage of this command (main, helper and judge separately):")
        groq_client.print_usage_summary()

    print()
    print(f"  Every answer      : {config.show_path(results_store.answers_path)}")
    print(f"  Summary           : {config.show_path(results_store.summary_path)}")
    print(f"  Tables            : {config.show_path(results_store.table_path)}")


# ------------------------------------------------------------------
# Main steps
# ------------------------------------------------------------------
def main():
    """Answer, judge and record a sample of questions, continuing from any saved progress.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Results are printed and saved in results/.

    Example:
        python -m experiments.phase1_stage5_scoring_run --questions 50
        ends with Table 1 (accuracy, time, tokens, calls, input size) and
        Table 2 (failures by type).
    """
    arguments = parse_arguments()
    run_name = make_run_name(arguments)
    print_header(arguments, run_name)

    # Step 1: pick the fixed question sample.
    question_sample = load_question_sample(arguments.benchmark, arguments.split, arguments.questions, arguments.seed)
    number_planned = len(question_sample)
    print(f"  Questions    : {number_planned} picked from {config.show_path(config.DATA_FOLDER)}/ with seed {arguments.seed}")

    # Step 2: load the answers saved earlier (or start fresh).
    settings = make_settings(arguments)
    results_store = ResultsStore(run_name, settings)
    try:
        finished_records = results_store.prepare(start_fresh=arguments.fresh)
    except SettingsChangedError as error:
        print()
        print(f"  STOPPED: {error}")
        return

    finished_question_ids = set()
    for record in finished_records:
        finished_question_ids.add(record["question_id"])

    # Keep only the questions that are not done yet, in the sample's order.
    remaining_pairs = []
    for conversation, question in question_sample:
        if question["question_id"] not in finished_question_ids:
            remaining_pairs.append((conversation, question))

    print()
    if len(finished_records) > 0:
        print(f"  Continuing: {len(finished_records)} of {number_planned} questions already done "
              f"and saved; {len(remaining_pairs)} left.")
    else:
        print(f"  Starting: {number_planned} questions to answer.")

    # Nothing left: just show the results.
    if len(remaining_pairs) == 0:
        print("  Every question is already done.")
        print_and_save_results(results_store, finished_records, number_planned, None)
        return

    # Step 3: set up the models, the harness, the judge and the logger.
    print()
    groq_client = GroqClient()
    helper_model = None
    if not arguments.no_helper:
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
        max_input_tokens=arguments.max_input_tokens,
    )
    judge_model = JudgeModel(groq_client)
    run_logger = RunLogger(run_name)

    # Step 4: answer every remaining question, saving each one as soon as it is done.
    all_records = list(finished_records)
    number_done_in_this_command = 0
    stop_reason = ""

    progress_bar = tqdm(total=number_planned, initial=len(finished_records), desc="Questions", unit="question")
    try:
        for conversation, question in remaining_pairs:
            question_position = len(all_records) + 1
            tqdm.write("")
            tqdm.write(
                f"  [{question_position}/{number_planned}] {question['question_id']} "
                f"({question['question_type']}): {question['question'][:70]}"
            )

            record = answer_one_question(memory_harness, judge_model, run_logger, conversation, question)

            # Save at once, so this question is never lost.
            results_store.add_record(record)
            all_records.append(record)
            number_done_in_this_command = number_done_in_this_command + 1

            print_question_line(record)
            number_correct = 0
            for saved_record in all_records:
                if saved_record["is_correct"]:
                    number_correct = number_correct + 1
            progress_bar.set_postfix(accuracy=f"{100.0 * number_correct / len(all_records):.0f}%")
            progress_bar.update(1)

            # The stop-and-resume test: stop cleanly after the chosen number of new questions.
            if arguments.stop_after > 0 and number_done_in_this_command >= arguments.stop_after:
                stop_reason = f"--stop-after {arguments.stop_after} reached"
                break

    except AllKeysUsedUpError as error:
        stop_reason = str(error)

    except KeyboardInterrupt:
        stop_reason = "you pressed Ctrl+C (the question in progress was not saved and will be answered again)"

    progress_bar.close()

    # Step 5: report. If the run stopped early, say how to continue.
    if stop_reason != "":
        print()
        print("-" * 100)
        print(f"  Stopped: {stop_reason}")
        print(f"  Saved: {len(all_records)} of {number_planned} questions in "
              f"{config.show_path(results_store.answers_path)}")
        print("  Run the SAME command again to continue from here.")
        print("-" * 100)

    print_and_save_results(results_store, all_records, number_planned, groq_client)


if __name__ == "__main__":
    main()
