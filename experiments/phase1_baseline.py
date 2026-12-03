"""
Phase 1, Stage 6: the full baseline (LongMemEval development split, 3 runs).

What this script does:
    1. Takes every development question of LongMemEval-S (150 questions by default),
       in the same fixed order as Stage 5 (same seed, so the first 50 are the Stage 5 ones).
    2. Answers every question with TWO methods, 3 times each (3 runs):
         - the plain model reference: the main model alone, with as much of the most
           recent history as fits in the input-size budget, one call, no search
           (harness/plain_model.py);
         - the harness: the Recursive Language Model method with the main and helper
           models, exactly as in Stage 5 (harness/recursive_loop.py).
    3. Lets the judge model decide whether each answer is correct, and records the six
       measurements for every question (harness/measurements.py).
    4. Saves every finished question AT ONCE. The whole job takes about 13 million
       main-model tokens, so 2 to 3 days of the Groq keys. When the keys run out for
       the day, the run stops cleanly; the SAME command the next day continues it.
    5. At the end (and at every stop), prints and saves the combined table: the average
       and the spread across the 3 runs, for each method (harness/combined_results.py).

The order of work (each "job" is one method in one run):
    run 1 plain model -> run 1 harness -> run 2 plain model -> run 2 harness -> run 3 ...
    The cheap plain model goes first, so a complete reference exists early.

Run it from the project folder:

    python -m experiments.phase1_baseline \
        --benchmark longmemeval_s \
        --runs 3

Only rebuild the combined table from the saved answers (no model calls):

    python -m experiments.phase1_baseline \
        --table-only

Files written (all in results/):
    phase1_baseline_<method>_<benchmark>_<split>_run<N>_settings.json, _answers.jsonl,
        _summary.json, _table.txt          (one set per method and run)
    phase1_baseline_<benchmark>_<split>_combined_table.txt   (the combined table)
    phase1_baseline_<benchmark>_<split>_combined_summary.json
    logs/<run name>/<question id>.txt and .json    (step-by-step logs)
"""

import argparse
import json
import time

from tqdm import tqdm

import config
from experiments.phase1_stage5_scoring_run import HISTORY_TEXT_VERSION
from experiments.phase1_stage5_scoring_run import answer_one_question
from experiments.phase1_stage5_scoring_run import print_question_line
from harness.combined_results import build_combined_tables
from harness.combined_results import method_label
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.helper_model import HelperModel
from harness.judge_model import JudgeModel
from harness.measurements import build_error_record
from harness.measurements import build_question_record
from harness.measurements import build_results_tables
from harness.measurements import summarise_records
from harness.plain_model import PLAIN_MODEL_PROMPT_VERSION
from harness.plain_model import PlainModelReference
from harness.plain_model import add_plain_model_fields
from harness.plain_model import save_plain_model_log
from harness.question_set import build_history_text
from harness.question_set import build_question_text
from harness.question_set import load_question_sample
from harness.recursive_loop import MemoryHarness
from harness.results_store import ResultsStore
from harness.results_store import SettingsChangedError
from harness.run_logger import RunLogger


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - benchmark (str): Default: config.STAGE6_DEFAULT_BENCHMARK ("longmemeval_s").
            - split (str): "dev" or "test". Default: "dev". The test split is for Phase 7 only.
            - questions (int): how many questions per run (0 = all of the split, 150).
              Default: config.STAGE6_NUMBER_OF_QUESTIONS (0).
            - runs (int): how many runs per method. 1 or more. Default: config.DEFAULT_NUMBER_OF_RUNS (3).
            - methods (list of str): which methods to run, from config.BASELINE_METHOD_NAMES.
              Default: both, plain model first.
            - seed (int): picks the question order. Default: config.RANDOM_SEED.
            - max_loops, helper_max_calls, max_input_tokens (int): the harness limits
              (the same defaults as Stage 5; the input budget is frozen at 6,000).
            - stop_after (int): stop cleanly after this many NEW questions (0 = never). Default: 0.
            - fresh (bool): delete every chosen run's saved answers and start again. Default: False.
            - table_only (bool): only rebuild the combined table, no model calls. Default: False.
            - include_partial (bool): put unfinished runs in the combined table too. Default: False.
            - quiet (bool): do not print one line per loop and per helper call. Default: False.

    Example:
        python -m experiments.phase1_baseline --runs 3 --methods harness --stop-after 10
    """
    parser = argparse.ArgumentParser(
        description="Stage 6: the full baseline. The plain model reference and the harness answer every "
                    "development question, 3 runs each; every question is saved at once so the run "
                    "continues after a stop; the combined table shows the average and spread across runs."
    )
    parser.add_argument(
        "--benchmark",
        choices=config.BENCHMARK_NAMES,
        default=config.STAGE6_DEFAULT_BENCHMARK,
        help=f"Which benchmark to use (default: {config.STAGE6_DEFAULT_BENCHMARK}).",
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
        default=config.STAGE6_NUMBER_OF_QUESTIONS,
        help=f"How many questions per run; 0 means every question of the split "
             f"(default: {config.STAGE6_NUMBER_OF_QUESTIONS}).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=config.DEFAULT_NUMBER_OF_RUNS,
        help=f"How many runs per method (default: {config.DEFAULT_NUMBER_OF_RUNS}).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=config.BASELINE_METHOD_NAMES,
        default=config.BASELINE_METHOD_NAMES,
        help=f"Which methods to run, in this order inside each run "
             f"(default: {' '.join(config.BASELINE_METHOD_NAMES)}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Seed that picks the question order (default: {config.RANDOM_SEED}).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=config.HARNESS_MAX_LOOPS,
        help=f"Harness: the most rounds of code per question (default: {config.HARNESS_MAX_LOOPS}).",
    )
    parser.add_argument(
        "--helper-max-calls",
        type=int,
        default=config.HELPER_MAX_CALLS_PER_QUESTION,
        help=f"Harness: the most helper calls per question (default: {config.HELPER_MAX_CALLS_PER_QUESTION}).",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=config.MAIN_MODEL_MAX_INPUT_TOKENS,
        help=f"Input-size budget for BOTH methods: the most tokens one main-model request may hold "
             f"(default: {config.MAIN_MODEL_MAX_INPUT_TOKENS}; frozen for every phase).",
    )
    parser.add_argument(
        "--stop-after",
        type=int,
        default=0,
        help="Stop cleanly after this many NEW questions (all methods and runs together). "
             "0 means do not stop early (default: 0).",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete the saved answers of every chosen method and run, and start again. "
             "You are asked to type yes first.",
    )
    parser.add_argument(
        "--table-only",
        action="store_true",
        help="Only rebuild the combined table from the saved answers (no model calls).",
    )
    parser.add_argument(
        "--include-partial",
        action="store_true",
        help="Also put unfinished runs in the combined table (for a look before all runs are done).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print one line per loop and per helper call (the progress bar stays).",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Run names and settings
# ------------------------------------------------------------------
def make_run_name(method_name, arguments, run_number):
    """Choose the name of one job (one method in one run), used for its files and logs.

    Args:
        method_name (str): "plain_model" or "harness".
        arguments (argparse.Namespace): The terminal settings.
        run_number (int): 1, 2, 3, ...

    Returns:
        str: For example "phase1_baseline_harness_longmemeval_s_dev_run2".

    Example:
        make_run_name("plain_model", arguments, 1)  ->  "phase1_baseline_plain_model_longmemeval_s_dev_run1"
    """
    return f"phase1_baseline_{method_name}_{arguments.benchmark}_{arguments.split}_run{run_number}"


def make_combined_name(arguments):
    """Choose the name of the combined table files.

    Args:
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        str: For example "phase1_baseline_longmemeval_s_dev_combined".

    Example:
        make_combined_name(arguments)  ->  "phase1_baseline_longmemeval_s_dev_combined"
    """
    return f"phase1_baseline_{arguments.benchmark}_{arguments.split}_combined"


def make_settings(method_name, arguments):
    """Collect every setting that changes the answers of one method.

    Saved answers are reused only if ALL of these are the same, so a continued run
    never mixes answers made in different ways.

    Args:
        method_name (str): "plain_model" or "harness".
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        dict: The settings. Both methods share the benchmark, split, questions, seed,
            main model, judge model, input budget and history text version. The harness
            adds its helper model and limits; the plain model adds its prompt version
            and history-choice settings.

    Example:
        make_settings("plain_model", arguments)
        ->  {"method": "plain_model", "benchmark": "longmemeval_s", ..., "plain_model_prompt_version": 1, ...}
    """
    settings = {
        "method": method_name,
        "benchmark": arguments.benchmark,
        "split": arguments.split,
        "number_of_questions": arguments.questions,
        "seed": arguments.seed,
        "main_model": config.MAIN_MODEL_NAME,
        "judge_model": config.JUDGE_MODEL_NAME,
        "max_input_tokens": arguments.max_input_tokens,
        "history_text_version": HISTORY_TEXT_VERSION,
    }

    if method_name == "harness":
        settings["helper_model"] = config.HELPER_MODEL_NAME
        settings["max_loops"] = arguments.max_loops
        settings["helper_max_calls"] = arguments.helper_max_calls
        settings["use_helper"] = True

    if method_name == "plain_model":
        settings["plain_model_prompt_version"] = PLAIN_MODEL_PROMPT_VERSION
        settings["plain_model_safety_tokens"] = config.PLAIN_MODEL_SAFETY_TOKENS
        settings["characters_per_token_estimate"] = config.CHARACTERS_PER_TOKEN_ESTIMATE

    return settings


# ------------------------------------------------------------------
# Jobs: one method in one run
# ------------------------------------------------------------------
def make_job_list(arguments):
    """List every job in the order it is done: for each run, each method.

    Args:
        arguments (argparse.Namespace): The terminal settings (runs and methods are used).

    Returns:
        list of dict: One job per (run, method), each with the keys
            "method" (str), "run_number" (int), "run_name" (str),
            "store" (ResultsStore), "records" (list, filled in later).

    Example:
        With --runs 2 and both methods:
        [plain_model run 1, harness run 1, plain_model run 2, harness run 2]
    """
    jobs = []
    for run_number in range(1, arguments.runs + 1):
        for method_name in arguments.methods:
            run_name = make_run_name(method_name, arguments, run_number)
            job = {
                "method": method_name,
                "run_number": run_number,
                "run_name": run_name,
                "store": ResultsStore(run_name, make_settings(method_name, arguments)),
                "records": [],
            }
            jobs.append(job)
    return jobs


def confirm_fresh_start(jobs):
    """Ask the user to type yes before deleting saved answers (a full baseline takes days).

    Args:
        jobs (list of dict): The jobs whose saved answers would be deleted.

    Returns:
        bool: True if the user typed yes, else False.

    Example:
        confirm_fresh_start(jobs)
        prints the files that would be deleted and waits for "yes".
    """
    files_with_answers = []
    for job in jobs:
        if job["store"].answers_path.exists():
            files_with_answers.append(config.show_path(job["store"].answers_path))

    if len(files_with_answers) == 0:
        return True

    print()
    print("  --fresh will DELETE these saved answers:")
    for file_text in files_with_answers:
        print(f"    {file_text}")
    typed_text = input("  Type yes to delete them and start again: ")
    return typed_text.strip().lower() == "yes"


def load_saved_answers(jobs, start_fresh):
    """Load the saved answers of every job (or delete them when starting fresh).

    Every job is checked BEFORE any model call, so a settings problem shows at once
    instead of after hours of running.

    Args:
        jobs (list of dict): From make_job_list. Each job's "records" is filled in.
        start_fresh (bool): If True, delete the saved answers of every job.

    Returns:
        bool: True if every job is ready, False if one has saved answers made with
            other settings (a message says what to do).

    Example:
        if not load_saved_answers(jobs, start_fresh=False):
            return
    """
    for job in jobs:
        try:
            job["records"] = job["store"].prepare(start_fresh=start_fresh)
        except SettingsChangedError as error:
            print()
            print(f"  STOPPED ({method_label(job['method'])}, run {job['run_number']}): {error}")
            return False
    return True


def find_number_done(jobs):
    """Count the finished questions of all jobs together.

    Args:
        jobs (list of dict): The jobs, with their records.

    Returns:
        int: The total number of saved records.

    Example:
        find_number_done(jobs)  ->  412
    """
    number_done = 0
    for job in jobs:
        number_done = number_done + len(job["records"])
    return number_done


# ------------------------------------------------------------------
# Printing
# ------------------------------------------------------------------
def print_header(arguments, number_planned):
    """Print the title of the run: methods, models, limits and the number of questions.

    Args:
        arguments (argparse.Namespace): The terminal settings.
        number_planned (int): Questions per run.

    Returns:
        None.
    """
    print("=" * 100)
    print(f"Phase 1, Stage 6 | full baseline | {arguments.benchmark} {arguments.split} | "
          f"{number_planned} questions | {arguments.runs} runs")
    print("=" * 100)
    method_texts = []
    for method_name in arguments.methods:
        method_texts.append(method_label(method_name))
    print(f"  Methods      : {' -> '.join(method_texts)}")
    print(f"  Main model   : {config.MAIN_MODEL_NAME}")
    if "harness" in arguments.methods:
        print(f"  Helper model : {config.HELPER_MODEL_NAME} (harness only)")
    print(f"  Judge model  : {config.JUDGE_MODEL_NAME}")
    print(
        f"  Limits       : {arguments.max_input_tokens:,} input tokens per request (both methods) | "
        f"harness: {arguments.max_loops} loops, {arguments.helper_max_calls} helper calls"
    )
    if arguments.split == "test":
        print("  WARNING      : you chose the TEST split. The plan keeps it untouched until Phase 7.")


def print_job_overview(jobs, number_planned):
    """Print one line per job: how many questions are done, and whether it is complete.

    Args:
        jobs (list of dict): The jobs, with their records.
        number_planned (int): Questions per run.

    Returns:
        None.

    Example:
        Prints lines such as
            run 1 | Plain model (recent history only)      150 / 150  complete  (accuracy 41.3%)
    """
    print()
    print("  Progress of every run:")
    for job in jobs:
        number_done = len(job["records"])
        state_text = "complete" if number_done >= number_planned else "not complete"
        accuracy_text = ""
        if number_done > 0:
            number_correct = 0
            for record in job["records"]:
                if record["is_correct"]:
                    number_correct = number_correct + 1
            accuracy_text = f"(accuracy {100.0 * number_correct / number_done:.1f}%)"
        print(
            f"    run {job['run_number']} | {method_label(job['method']):<36} "
            f"{number_done:>4} / {number_planned:<4} {state_text:<13} {accuracy_text}"
        )


def average_main_tokens_per_question(job_records, method_name):
    """The average main-model tokens per question of one method, from saved answers.

    Args:
        job_records (list of dict): Saved records of every run of this method.
        method_name (str): "plain_model" or "harness" (used for the fallback).

    Returns:
        float: The average from the saved records, or the expected value from
            config.EXPECTED_MAIN_TOKENS_PER_QUESTION when nothing is saved yet.

    Example:
        average_main_tokens_per_question([], "harness")  ->  23000.0
    """
    if len(job_records) == 0:
        return float(config.EXPECTED_MAIN_TOKENS_PER_QUESTION.get(method_name, 0))

    total_tokens = 0
    for record in job_records:
        total_tokens = total_tokens + record["main_prompt_tokens"] + record["main_completion_tokens"]
    return total_tokens / len(job_records)


def print_remaining_estimate(jobs, number_planned):
    """Print a rough estimate of the main-model tokens and days still needed.

    Only a guide: it never stops the run.

    Args:
        jobs (list of dict): The jobs, with their records.
        number_planned (int): Questions per run.

    Returns:
        None.

    Example:
        Prints:  Still to do: 612 questions | about 9.8 million main-model tokens | about 1.5 days
    """
    # Saved records of each method, from all runs together.
    records_per_method = {}
    for job in jobs:
        if job["method"] not in records_per_method:
            records_per_method[job["method"]] = []
        records_per_method[job["method"]].extend(job["records"])

    questions_left = 0
    tokens_left = 0.0
    for job in jobs:
        number_left = number_planned - len(job["records"])
        if number_left <= 0:
            continue
        questions_left = questions_left + number_left
        tokens_per_question = average_main_tokens_per_question(records_per_method[job["method"]], job["method"])
        tokens_left = tokens_left + number_left * tokens_per_question

    days_left = tokens_left / config.MAIN_MODEL_TOKENS_PER_DAY_ESTIMATE
    print()
    print(
        f"  Still to do  : {questions_left:,} questions | about {tokens_left / 1_000_000:.1f} million "
        f"main-model tokens | about {days_left:.1f} days of keys (rough guide)"
    )


# ------------------------------------------------------------------
# One question, plain model
# ------------------------------------------------------------------
def answer_with_plain_model(plain_model, judge_model, run_name, conversation, question):
    """Answer one question with the plain model, judge it, save its log, build its record.

    Args:
        plain_model (PlainModelReference): The ready plain model.
        judge_model (JudgeModel): The ready judge.
        run_name (str): The job's run name (for the log folder).
        conversation (dict): The question's conversation (common format).
        question (dict): The question (common format).

    Returns:
        dict: The question's record, with the same six measurements as a harness record,
            plus the plain model's own fields (see harness.plain_model.add_plain_model_fields).

    Raises:
        AllKeysUsedUpError: If every Groq key is used up (the caller saves and stops).
        KeyboardInterrupt: If you press Ctrl+C (the caller saves and stops).

    Example:
        record = answer_with_plain_model(plain_model, judge_model, run_name, conversation, question)
        record["number_of_main_calls"]  ->  1
    """
    question_text = build_question_text(question)
    history_text = build_history_text(conversation)

    # Step 1: the plain model answers in one call.
    plain_result = plain_model.answer(question_text, history_text)

    # Groq refused the request even after making it smaller: count it as "no answer".
    if plain_result.status == "error":
        tqdm.write(f"    -> could not be run: {plain_result.error_message[:200]}")
        record = build_error_record(
            conversation, question, question_text, len(history_text),
            f"RequestTooLargeError: {plain_result.error_message}", plain_result.seconds_taken,
        )
        record = add_plain_model_fields(record, plain_result)
        return record

    # Step 2: the judge decides whether the answer is correct.
    verdict = judge_model.judge(
        question_text=question["question"],
        correct_answer=question["answer"],
        model_answer=plain_result.final_answer,
        question_type=question["question_type"],
        is_abstention=question["is_abstention"],
    )

    # Step 3: save the log, with the judge's decision at the top.
    extra_information = {
        "Question type": question["question_type"],
        "Correct answer": question["answer"],
        "Judge says": "correct" if verdict.is_correct else "wrong",
        "Judge prompt": verdict.prompt_name,
    }
    text_path, record_path = save_plain_model_log(run_name, question["question_id"], plain_result, extra_information)

    # Step 4: build the record with the same six measurements as the harness.
    record = build_question_record(
        conversation=conversation,
        question=question,
        question_text=question_text,
        history_characters=len(history_text),
        run_result=plain_result,
        verdict=verdict,
        log_file=config.show_path(text_path),
    )
    record = add_plain_model_fields(record, plain_result)
    return record


# ------------------------------------------------------------------
# Doing the jobs
# ------------------------------------------------------------------
class BaselineModels:
    """Makes the models only when the first question needs them, and keeps them for the run.

    Attributes:
        arguments (argparse.Namespace): The terminal settings.
        groq_client (GroqClient or None): Made at the first question.
        judge_model (JudgeModel or None): Made at the first question.
        plain_model (PlainModelReference or None): Made at the first plain-model question.
        memory_harness (MemoryHarness or None): Made at the first harness question.

    Example:
        models = BaselineModels(arguments)
        judge_model = models.get_judge_model()
    """

    def __init__(self, arguments):
        """Remember the settings; nothing is made yet.

        Args:
            arguments (argparse.Namespace): The terminal settings.

        Example:
            models = BaselineModels(arguments)
        """
        self.arguments = arguments
        self.groq_client = None
        self.judge_model = None
        self.plain_model = None
        self.memory_harness = None

    def get_groq_client(self):
        """Return the shared Groq client, making it the first time.

        Returns:
            GroqClient: The client (reads the keys from .env).
        """
        if self.groq_client is None:
            self.groq_client = GroqClient()
        return self.groq_client

    def get_judge_model(self):
        """Return the judge model, making it the first time.

        Returns:
            JudgeModel: The judge (gpt-oss-120b with the LongMemEval judge prompts).
        """
        if self.judge_model is None:
            self.judge_model = JudgeModel(self.get_groq_client())
        return self.judge_model

    def get_plain_model(self):
        """Return the plain model reference, making it the first time.

        Returns:
            PlainModelReference: The plain model, with the same input budget as the harness.
        """
        if self.plain_model is None:
            self.plain_model = PlainModelReference(
                self.get_groq_client(),
                max_input_tokens=self.arguments.max_input_tokens,
                show_steps=not self.arguments.quiet,
            )
        return self.plain_model

    def get_memory_harness(self):
        """Return the harness (main model + helper model), making it the first time.

        Returns:
            MemoryHarness: The harness, set up exactly as in Stage 5.
        """
        if self.memory_harness is None:
            helper_model = HelperModel(
                self.get_groq_client(),
                max_calls_per_question=self.arguments.helper_max_calls,
                show_calls=not self.arguments.quiet,
            )
            self.memory_harness = MemoryHarness(
                self.get_groq_client(),
                max_loops=self.arguments.max_loops,
                show_steps=not self.arguments.quiet,
                helper_model=helper_model,
                max_input_tokens=self.arguments.max_input_tokens,
            )
        return self.memory_harness


def answer_one_job_question(models, job, conversation, question):
    """Answer one question with the job's method.

    Args:
        models (BaselineModels): Gives the models (made when first needed).
        job (dict): The job (its method and run name are used).
        conversation (dict): The question's conversation.
        question (dict): The question.

    Returns:
        dict: The question's record.

    Raises:
        AllKeysUsedUpError, KeyboardInterrupt: Passed on to the caller.

    Example:
        record = answer_one_job_question(models, job, conversation, question)
    """
    if job["method"] == "plain_model":
        return answer_with_plain_model(
            models.get_plain_model(), models.get_judge_model(), job["run_name"], conversation, question
        )

    # The harness: exactly the Stage 5 code path (same answer, judge, log and record).
    run_logger = RunLogger(job["run_name"])
    return answer_one_question(models.get_memory_harness(), models.get_judge_model(), run_logger, conversation, question)


def count_accuracy_text(records):
    """Write the accuracy of a list of records as short text.

    Args:
        records (list of dict): Question records.

    Returns:
        str: For example "84%", or "-" for an empty list.

    Example:
        count_accuracy_text([{"is_correct": True}, {"is_correct": False}])  ->  "50%"
    """
    if len(records) == 0:
        return "-"
    number_correct = 0
    for record in records:
        if record["is_correct"]:
            number_correct = number_correct + 1
    return f"{100.0 * number_correct / len(records):.0f}%"


def do_all_jobs(jobs, question_sample, arguments, models):
    """Answer every remaining question of every job, saving each one at once.

    Args:
        jobs (list of dict): The jobs, with their saved records (filled in place).
        question_sample (list of tuple): The (conversation, question) pairs, in order.
        arguments (argparse.Namespace): The terminal settings.
        models (BaselineModels): Gives the models.

    Returns:
        str: Why the work stopped early ("" if every job is complete).

    Example:
        stop_reason = do_all_jobs(jobs, question_sample, arguments, models)
    """
    number_planned = len(question_sample)
    total_questions = number_planned * len(jobs)
    number_done_in_this_command = 0
    stop_reason = ""

    progress_bar = tqdm(total=total_questions, initial=find_number_done(jobs), desc="All runs", unit="question")
    try:
        for job in jobs:
            # Which questions of this job are not done yet (in the sample's order).
            finished_question_ids = set()
            for record in job["records"]:
                finished_question_ids.add(record["question_id"])

            remaining_pairs = []
            for conversation, question in question_sample:
                if question["question_id"] not in finished_question_ids:
                    remaining_pairs.append((conversation, question))

            if len(remaining_pairs) == 0:
                continue

            job_label = f"run {job['run_number']} | {method_label(job['method'])}"
            tqdm.write("")
            tqdm.write("-" * 100)
            tqdm.write(f"  Starting {job_label}: {len(remaining_pairs)} of {number_planned} questions left")
            tqdm.write("-" * 100)

            for conversation, question in remaining_pairs:
                question_position = len(job["records"]) + 1
                tqdm.write("")
                tqdm.write(
                    f"  [{job_label} | {question_position}/{number_planned}] {question['question_id']} "
                    f"({question['question_type']}): {question['question'][:60]}"
                )

                record = answer_one_job_question(models, job, conversation, question)

                # Save at once, so this question is never lost.
                job["store"].add_record(record)
                job["records"].append(record)
                number_done_in_this_command = number_done_in_this_command + 1

                print_question_line(record)
                progress_bar.set_postfix(
                    run=job["run_number"],
                    method=job["method"],
                    accuracy=count_accuracy_text(job["records"]),
                )
                progress_bar.update(1)

                # Stop cleanly after the chosen number of new questions (for a test).
                if arguments.stop_after > 0 and number_done_in_this_command >= arguments.stop_after:
                    stop_reason = f"--stop-after {arguments.stop_after} reached"
                    break

            if stop_reason != "":
                break

    except AllKeysUsedUpError as error:
        stop_reason = str(error)

    except KeyboardInterrupt:
        stop_reason = "you pressed Ctrl+C (the question in progress was not saved and will be answered again)"

    progress_bar.close()
    return stop_reason


# ------------------------------------------------------------------
# Saving the results
# ------------------------------------------------------------------
def save_each_run_summary(jobs, number_planned):
    """Save the summary and tables of every job that has answers (the Stage 5 format).

    Args:
        jobs (list of dict): The jobs, with their records.
        number_planned (int): Questions per run.

    Returns:
        None. results/<run name>_summary.json and _table.txt are written for each job.

    Example:
        save_each_run_summary(jobs, 150)
    """
    for job in jobs:
        if len(job["records"]) == 0:
            continue
        summaries = summarise_records(job["records"])
        tables_text = build_results_tables(summaries)
        extra_information = {
            "method": job["method"],
            "run_number": job["run_number"],
            "questions_planned": number_planned,
            "questions_done": len(job["records"]),
            "is_complete": len(job["records"]) >= number_planned,
        }
        job["store"].save_summary(summaries, tables_text, extra_information)


def choose_runs_for_table(jobs, number_planned, include_partial):
    """Choose which runs go in the combined table: complete runs, or every run with answers.

    Args:
        jobs (list of dict): The jobs, with their records.
        number_planned (int): Questions per run.
        include_partial (bool): If True, unfinished runs with at least one answer are included.

    Returns:
        dict: Method name -> (run number -> list of records), in the order of the methods.

    Example:
        choose_runs_for_table(jobs, 150, False)
        ->  {"plain_model": {1: [...], 2: [...], 3: [...]}, "harness": {1: [...], 2: [...]}}
    """
    records_per_method = {}
    for job in jobs:
        if job["method"] not in records_per_method:
            records_per_method[job["method"]] = {}

        number_done = len(job["records"])
        is_complete = number_done >= number_planned
        if is_complete or (include_partial and number_done > 0):
            records_per_method[job["method"]][job["run_number"]] = job["records"]

    # Show the harness first in the tables, then the plain model.
    ordered = {}
    for method_name in ["harness", "plain_model"]:
        if method_name in records_per_method:
            ordered[method_name] = records_per_method[method_name]
    return ordered


def print_and_save_combined_table(jobs, arguments, number_planned):
    """Build the combined table (average and spread across runs), print it and save it.

    Args:
        jobs (list of dict): The jobs, with their records.
        arguments (argparse.Namespace): The terminal settings.
        number_planned (int): Questions per run.

    Returns:
        None. Writes results/<combined name>_table.txt and _summary.json.

    Example:
        print_and_save_combined_table(jobs, arguments, 150)
    """
    records_per_method = choose_runs_for_table(jobs, number_planned, arguments.include_partial)
    tables_text, combined_summary = build_combined_tables(records_per_method)

    # Which runs went in, so the table is never read the wrong way.
    included_lines = []
    for method_name in records_per_method:
        run_numbers = sorted(records_per_method[method_name].keys())
        run_numbers_text = ", ".join(str(number) for number in run_numbers) if len(run_numbers) > 0 else "none yet"
        included_lines.append(f"  {method_label(method_name):<36} runs included: {run_numbers_text}")

    all_complete = True
    for job in jobs:
        if len(job["records"]) < number_planned:
            all_complete = False

    print()
    print("=" * 100)
    if all_complete:
        print(f"Stage 6 result | combined table | {number_planned} questions x {arguments.runs} runs")
    else:
        partial_text = "unfinished runs included" if arguments.include_partial else "complete runs only"
        print(f"Combined table so far (NOT every run is complete; {partial_text})")
    print("=" * 100)
    for line in included_lines:
        print(line)
    print()
    print(tables_text)

    # Save the table and the numbers.
    combined_name = make_combined_name(arguments)
    config.RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)
    table_path = config.RESULTS_FOLDER / f"{combined_name}_table.txt"
    summary_path = config.RESULTS_FOLDER / f"{combined_name}_summary.json"

    with open(table_path, "w", encoding="utf-8") as table_file:
        table_file.write(f"Phase 1, Stage 6 | {arguments.benchmark} {arguments.split} | "
                         f"{number_planned} questions per run\n")
        table_file.write("\n".join(included_lines) + "\n\n")
        table_file.write(tables_text + "\n")

    summary_content = {
        "benchmark": arguments.benchmark,
        "split": arguments.split,
        "questions_per_run": number_planned,
        "runs_planned": arguments.runs,
        "all_runs_complete": all_complete,
        "include_partial": arguments.include_partial,
        "methods": combined_summary,
    }
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary_content, summary_file, indent=2, ensure_ascii=False)

    print()
    print(f"  Combined table    : {config.show_path(table_path)}")
    print(f"  Combined numbers  : {config.show_path(summary_path)}")
    print(f"  Each run's answers: {config.show_path(config.RESULTS_FOLDER)}/phase1_baseline_*_answers.jsonl")


# ------------------------------------------------------------------
# Main steps
# ------------------------------------------------------------------
def main():
    """Run the full baseline (or continue it), then print and save the combined table.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Results are printed and saved in results/.

    Example:
        python -m experiments.phase1_baseline --runs 3
        ends with Tables 1 to 4 (accuracy, cost, per question type, failures),
        each with the average and spread across the 3 runs.
    """
    start_time = time.time()
    arguments = parse_arguments()

    # Step 1: the fixed question list (the same order as Stage 5).
    question_sample = load_question_sample(arguments.benchmark, arguments.split, arguments.questions, arguments.seed)
    number_planned = len(question_sample)
    print_header(arguments, number_planned)
    print(f"  Questions    : {number_planned} from {config.show_path(config.DATA_FOLDER)}/ with seed {arguments.seed}")

    # Step 2: list the jobs and load what was saved before (or start fresh).
    jobs = make_job_list(arguments)
    start_fresh = False
    if arguments.fresh and not arguments.table_only:
        if not confirm_fresh_start(jobs):
            print("  Nothing deleted. Run again without --fresh to continue.")
            return
        start_fresh = True

    if not load_saved_answers(jobs, start_fresh):
        return

    print_job_overview(jobs, number_planned)

    # Only the table was asked for: no model calls.
    if arguments.table_only:
        print_and_save_combined_table(jobs, arguments, number_planned)
        return

    total_questions = number_planned * len(jobs)
    if find_number_done(jobs) >= total_questions:
        print()
        print("  Every run is already complete.")
        save_each_run_summary(jobs, number_planned)
        print_and_save_combined_table(jobs, arguments, number_planned)
        return

    print_remaining_estimate(jobs, number_planned)

    # Step 3: answer every remaining question, job by job.
    print()
    models = BaselineModels(arguments)
    stop_reason = do_all_jobs(jobs, question_sample, arguments, models)

    # Step 4: report. If the run stopped early, say how to continue.
    if stop_reason != "":
        print()
        print("-" * 100)
        print(f"  Stopped: {stop_reason}")
        print(f"  Saved: {find_number_done(jobs)} of {total_questions} questions (all runs together).")
        print("  Run the SAME command again to continue from here.")
        print("-" * 100)

    print_job_overview(jobs, number_planned)
    save_each_run_summary(jobs, number_planned)
    print_and_save_combined_table(jobs, arguments, number_planned)

    # The Groq usage of THIS command only.
    if models.groq_client is not None:
        print()
        print("Groq usage of this command (main, helper and judge separately):")
        models.groq_client.print_usage_summary()

    minutes_taken = (time.time() - start_time) / 60.0
    print()
    print(f"  This command took {minutes_taken:.1f} minutes.")


if __name__ == "__main__":
    main()
