"""
The step-by-step log of the memory harness (Phase 1, Stage 3).

The problem it solves:
    A run can have many loops and many helper calls. The terminal only shows one
    short line per loop, so when an answer is wrong you cannot see WHY: what code
    the main model wrote, what it got back, and what the helper model said.

What this file does:
    After a question is answered, it saves two files for that question:

    1. A readable log (.txt), to open and read from top to bottom:
           LOOP 1 -> what the main model wrote -> the output it saw
           LOOP 2 -> what it wrote -> every helper call (question, text, answer) -> output
           ...
           Summary -> final answer, loops, helper calls, tokens, time

    2. A full record (.json) with every detail, for scripts to read later.
       The plan keeps these records from Phase 1 on: the successful runs become
       training data for the future fine-tuned main model.

Where the files go:
    results/logs/<run name>/<question id>.txt
    results/logs/<run name>/<question id>.json

To see a log without any model calls (it uses a made-up run), run:

    python -m harness.run_logger
"""

import argparse
import json
import re
from dataclasses import asdict
from datetime import datetime

import config
from harness.helper_model import HelperCallRecord
from harness.recursive_loop import CodeBlockRecord
from harness.recursive_loop import HarnessRunResult
from harness.recursive_loop import LoopStepRecord


# What each run status means, written out in the readable log.
STATUS_EXPLANATIONS = {
    "answered": "the main model called submit_answer(...) within its loops",
    "answered_after_limit": "the main model answered only when asked after its last loop",
    "no_answer": "the main model never gave a final answer",
}

# Line widths for the readable log.
WIDE_LINE = "=" * 78
LOOP_LINE = "#" * 78


# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
def make_safe_file_name(name):
    """Turn any text into a safe file or folder name.

    Letters, digits, "-" and "_" are kept; every other character becomes "_".

    Args:
        name (str): The text to turn into a name, for example a question id.
            Anything that is not text is turned into text.

    Returns:
        str: A name that is safe on Mac, Linux and Windows. "unnamed" if nothing is left.

    Example:
        make_safe_file_name("locomo/conv-26 q#3")  ->  "locomo_conv-26_q_3"
    """
    safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", str(name))
    if safe_name == "":
        safe_name = "unnamed"
    return safe_name


def indent_text(text, spaces=4):
    """Put spaces in front of every line of a text, so it stands out in the log.

    Args:
        text (str): The text to indent.
        spaces (int): How many spaces to add before each line. Must be 0 or more.

    Returns:
        str: The indented text. "(empty)" (indented) if the text is empty.

    Example:
        indent_text("a\\nb", 2)  ->  "  a\\n  b"
    """
    if text.strip() == "":
        text = "(empty)"
    padding = " " * spaces
    indented_lines = []
    for line in text.rstrip().split("\n"):
        indented_lines.append(padding + line)
    return "\n".join(indented_lines)


def find_helper_calls_of_loop(helper_call_records, loop_number):
    """Pick out the helper calls made during one loop.

    Args:
        helper_call_records (list of HelperCallRecord): Every helper call of the question.
        loop_number (int): The loop to pick (the last-chance call uses max_loops + 1).

    Returns:
        list of HelperCallRecord: The calls made in that loop, in order.

    Example:
        For calls made in loops [1, 2, 2], find_helper_calls_of_loop(records, 2)
        gives the last two records.
    """
    calls_of_loop = []
    for record in helper_call_records:
        if record.loop_number == loop_number:
            calls_of_loop.append(record)
    return calls_of_loop


# ------------------------------------------------------------------
# Building the readable log
# ------------------------------------------------------------------
def build_header_lines(run_result, question_id, saved_at, extra_information):
    """Build the top of the readable log: the question, the models and any extra details.

    Args:
        run_result (HarnessRunResult): The finished run.
        question_id (str): The question's id.
        saved_at (str): When the log is saved, for example "2026-11-30 20:40:12".
        extra_information (dict): Extra details to show, as name -> value
            (for example {"Correct answer": "3"}). Empty dict for none.

    Returns:
        list of str: The header lines.

    Example:
        build_header_lines(run_result, "toy_dog_count", "2026-11-30 20:40:12", {"Correct answer": "3"})
        gives lines such as "Question      : How many times ..."
    """
    lines = []
    lines.append(WIDE_LINE)
    lines.append(f"Step-by-step log | question {question_id}")
    lines.append(WIDE_LINE)
    lines.append(f"Saved at      : {saved_at}")
    lines.append(f"Question      : {run_result.question}")
    lines.append(f"Main model    : {config.MAIN_MODEL_NAME}")
    lines.append(f"Helper model  : {config.HELPER_MODEL_NAME}")
    for name in extra_information:
        lines.append(f"{name:<14}: {extra_information[name]}")
    lines.append("")
    return lines


def build_helper_call_lines(helper_calls):
    """Build the log lines for the helper calls of one loop.

    Args:
        helper_calls (list of HelperCallRecord): The helper calls made in one loop.

    Returns:
        list of str: Three or four lines per call: the question, the text, the answer.
            Empty list if there are no calls.

    Example:
        For one call, the lines look like:
              [helper 1] question : How many times is the dog mentioned? Number only.
                         text     : 1,800 characters, starts "[session 3] Took Max to ..."
                         answer   : 1   (answered, 520 tokens in, 0.8 s)
    """
    lines = []
    if len(helper_calls) == 0:
        return lines

    lines.append(f"--- Helper calls made by this code ({len(helper_calls)}) ---")
    for record in helper_calls:
        text_start = record.text_preview[:60].replace("\n", " ")
        answer_on_one_line = record.answer.replace("\n", " | ")
        lines.append(f"  [helper {record.call_number}] question : {record.question}")
        lines.append(f"             text     : {record.text_characters:,} characters, starts \"{text_start}...\"")
        lines.append(
            f"             answer   : {answer_on_one_line}   "
            f"({record.status}, {record.prompt_tokens:,} tokens in, {record.seconds_taken:.1f} s)"
        )
    lines.append("")
    return lines


def build_loop_lines(step_record, helper_calls):
    """Build the log lines for one loop: what the model wrote, helper calls, outputs.

    Args:
        step_record (LoopStepRecord): The loop to describe.
        helper_calls (list of HelperCallRecord): The helper calls made in this loop.

    Returns:
        list of str: The lines for this loop.

    Example:
        The lines start with
            LOOP 2 | 900 tokens in | 60 tokens out | 3 helper calls | 4.1 s
        and then show the model's reply, the helper calls and each code output.
    """
    lines = []
    lines.append(LOOP_LINE)
    lines.append(
        f"LOOP {step_record.loop_number} | {step_record.prompt_tokens:,} tokens in | "
        f"{step_record.completion_tokens:,} tokens out | "
        f"{step_record.helper_calls} helper calls | {step_record.seconds_taken:.1f} s"
    )
    lines.append(LOOP_LINE)
    lines.append("")

    # What the main model wrote (its reply, including its code).
    lines.append("--- The main model wrote ---")
    lines.append(indent_text(step_record.model_text))
    if step_record.thinking_characters > 0:
        lines.append(f"    (it also thought for {step_record.thinking_characters:,} characters, not shown)")
    lines.append("")

    # The helper calls its code made.
    lines.extend(build_helper_call_lines(helper_calls))

    # What the main model saw back, one section per code block.
    if len(step_record.code_blocks) == 0:
        lines.append("--- No code block in this reply ---")
        lines.append("")
    for block_number, block_record in enumerate(step_record.code_blocks, start=1):
        notes = []
        if block_record.had_error:
            notes.append("had an error")
        if block_record.was_cut:
            notes.append("output was cut")
        note_text = ""
        if len(notes) > 0:
            note_text = " (" + ", ".join(notes) + ")"
        lines.append(f"--- Output of code block {block_number} that the main model saw{note_text} ---")
        lines.append(indent_text(block_record.output_text))
        lines.append("")

    return lines


def build_summary_lines(run_result):
    """Build the summary at the end of the readable log.

    Args:
        run_result (HarnessRunResult): The finished run.

    Returns:
        list of str: The summary lines.

    Example:
        The lines include
            Final answer        : 3
            How it ended        : answered (the main model called submit_answer(...) within its loops)
    """
    status_explanation = STATUS_EXPLANATIONS.get(run_result.status, "")

    lines = []
    lines.append(WIDE_LINE)
    lines.append("Summary")
    lines.append(WIDE_LINE)
    lines.append(f"Final answer        : {run_result.final_answer if run_result.final_answer != '' else '(none)'}")
    lines.append(f"How it ended        : {run_result.status} ({status_explanation})")
    lines.append(f"Loops used          : {run_result.number_of_loops}")
    lines.append(f"Main model calls    : {run_result.number_of_main_calls}")
    lines.append(
        f"Helper calls        : {run_result.number_of_helper_calls} made, "
        f"{run_result.number_of_refused_helper_calls} refused by the limit"
    )
    lines.append(f"Code errors         : {run_result.number_of_code_errors}")
    lines.append(f"Main model tokens   : {run_result.prompt_tokens:,} in | {run_result.completion_tokens:,} out")
    lines.append(
        f"Helper model tokens : {run_result.helper_prompt_tokens:,} in | "
        f"{run_result.helper_completion_tokens:,} out"
    )
    lines.append(f"Largest main input  : {run_result.largest_input_tokens:,} tokens")
    if run_result.stopped_by_input_budget:
        lines.append(f"Input budget        : stopped the loop early ({run_result.input_budget_note})")
    lines.append(f"Time                : {run_result.seconds_taken:.1f} s")
    return lines


def build_readable_log(run_result, question_id, saved_at, extra_information):
    """Build the whole readable log of one question.

    Args:
        run_result (HarnessRunResult): The finished run.
        question_id (str): The question's id.
        saved_at (str): When the log is saved, for example "2026-11-30 20:40:12".
        extra_information (dict): Extra details for the header, as name -> value.
            Empty dict for none.

    Returns:
        str: The full log text: header, every loop, the last-chance reply (if any)
            and the summary.

    Example:
        text = build_readable_log(run_result, "toy_dog_count", "2026-11-30 20:40:12", {})
        text.startswith("=====")  ->  True
    """
    lines = build_header_lines(run_result, question_id, saved_at, extra_information)

    # One section per loop, with the helper calls of that loop.
    for step_record in run_result.steps:
        helper_calls = find_helper_calls_of_loop(run_result.helper_call_records, step_record.loop_number)
        lines.extend(build_loop_lines(step_record, helper_calls))

    # The last-chance reply, if the model was asked for an answer after its last loop.
    if run_result.last_chance_text != "":
        last_chance_loop_number = len(run_result.steps) + 1
        helper_calls = find_helper_calls_of_loop(run_result.helper_call_records, last_chance_loop_number)
        lines.append(LOOP_LINE)
        lines.append("LAST CHANCE | all loops used; the main model was asked for its final answer")
        lines.append(LOOP_LINE)
        lines.append("")
        lines.append("--- The main model wrote ---")
        lines.append(indent_text(run_result.last_chance_text))
        lines.append("")
        lines.extend(build_helper_call_lines(helper_calls))

    lines.extend(build_summary_lines(run_result))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------
# Saving
# ------------------------------------------------------------------
class RunLogger:
    """Saves a readable log and a full record for every question of one run.

    Attributes:
        run_name (str): The name of the run, for example "phase1_stage3_toy_task".
        run_folder (Path): Where this run's logs are saved: results/logs/<run name>/.

    Example:
        run_logger = RunLogger("phase1_stage3_toy_task")
        text_path, record_path = run_logger.save(run_result, "toy_dog_count", {"Correct answer": "3"})
        config.show_path(text_path)  ->  "results/logs/phase1_stage3_toy_task/toy_dog_count.txt"
    """

    def __init__(self, run_name, logs_folder=config.LOGS_FOLDER):
        """Choose the folder for this run's logs. The folder is made at the first save.

        Args:
            run_name (str): The name of the run. Used as the folder name, so it is
                made safe first (see make_safe_file_name).
            logs_folder (Path): The folder that holds every run's logs.
                Default: config.LOGS_FOLDER (results/logs).

        Example:
            RunLogger("phase1_stage3_toy_task").run_folder
            ->  <project>/results/logs/phase1_stage3_toy_task
        """
        self.run_name = make_safe_file_name(run_name)
        self.run_folder = logs_folder / self.run_name

    def save(self, run_result, question_id, extra_information=None):
        """Save the readable log (.txt) and the full record (.json) of one question.

        Saving the same question id again replaces its two files.

        Args:
            run_result (HarnessRunResult): The finished run of one question.
            question_id (str): The question's id. Used as the file name, so it is
                made safe first.
            extra_information (dict or None): Extra details to keep with the log,
                as name -> value, for example {"Correct answer": "3"}.
                None means no extra details. Values must be text, numbers or
                True/False, so they can be saved as JSON.

        Returns:
            tuple: Two Path values.
                - text_path: the readable log, results/logs/<run>/<question id>.txt
                - record_path: the full record, results/logs/<run>/<question id>.json

        Example:
            text_path, record_path = run_logger.save(run_result, "q1", {"Correct answer": "Max"})
        """
        if extra_information is None:
            extra_information = {}

        self.run_folder.mkdir(parents=True, exist_ok=True)
        file_name = make_safe_file_name(question_id)
        saved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # File 1: the readable log.
        text_path = self.run_folder / f"{file_name}.txt"
        readable_log = build_readable_log(run_result, question_id, saved_at, extra_information)
        with open(text_path, "w", encoding="utf-8") as text_file:
            text_file.write(readable_log)

        # File 2: the full record, with every field of the run.
        record_path = self.run_folder / f"{file_name}.json"
        full_record = {
            "question_id": question_id,
            "run_name": self.run_name,
            "saved_at": saved_at,
            "main_model": config.MAIN_MODEL_NAME,
            "helper_model": config.HELPER_MODEL_NAME,
            "extra_information": extra_information,
            "run_result": asdict(run_result),
        }
        with open(record_path, "w", encoding="utf-8") as record_file:
            json.dump(full_record, record_file, indent=2, ensure_ascii=False)

        return text_path, record_path


# ------------------------------------------------------------------
# A small demonstration (no model calls)
# ------------------------------------------------------------------
def make_example_run_result():
    """Make a made-up run of the dog question, as if the harness had answered it.

    No model is called. The run has 2 loops: in loop 1 the main model looks at the
    history; in loop 2 its code calls the helper on 3 sessions and submits the total.

    Args:
        None.

    Returns:
        HarnessRunResult: A complete made-up run with 2 loops and 3 helper calls.

    Example:
        run_result = make_example_run_result()
        run_result.final_answer            ->  "2"
        run_result.number_of_helper_calls  ->  3
    """
    loop_1_code = "sessions = conversation_history.split('=== Session')\nprint(len(sessions))\n"
    loop_1 = LoopStepRecord(
        loop_number=1,
        model_text="Let me see how the history is split.\n```python\n" + loop_1_code + "```",
        thinking_characters=0,
        code_blocks=[CodeBlockRecord(code=loop_1_code, output_text="3", had_error=False, was_cut=False)],
        prompt_tokens=610,
        completion_tokens=35,
        seconds_taken=1.1,
        helper_calls=0,
    )

    loop_2_code = (
        "total = 0\n"
        "for session in sessions:\n"
        "    reply = ask_helper(\"How many times is the user's dog mentioned? Number only.\", session)\n"
        "    total = total + int(reply)\n"
        "submit_answer(total)\n"
    )
    loop_2 = LoopStepRecord(
        loop_number=2,
        model_text="The word 'dog' may not be used, so I will let the helper read each session.\n"
        "```python\n" + loop_2_code + "```",
        thinking_characters=0,
        code_blocks=[CodeBlockRecord(code=loop_2_code, output_text="(answer submitted: 2)", had_error=False, was_cut=False)],
        prompt_tokens=720,
        completion_tokens=80,
        seconds_taken=3.2,
        helper_calls=3,
    )

    # The 3 helper calls made by the code of loop 2.
    session_texts = [
        " 1 ===\n[user] Took Max to the vet today. He was very brave.",
        " 2 ===\n[user] Work was busy, I had three meetings.",
        " 3 ===\n[user] My puppy chewed my shoe again!",
    ]
    helper_answers = ["1", "0", "1"]
    helper_call_records = []
    for call_number in range(1, 4):
        record = HelperCallRecord(
            call_number=call_number,
            loop_number=2,
            question="How many times is the user's dog mentioned? Number only.",
            text_preview=session_texts[call_number - 1][:200],
            text_characters=len(session_texts[call_number - 1]),
            characters_read=len(session_texts[call_number - 1]),
            answer=helper_answers[call_number - 1],
            status="answered",
            prompt_tokens=180,
            completion_tokens=8,
            seconds_taken=0.7,
        )
        helper_call_records.append(record)

    run_result = HarnessRunResult(
        question="How many times did the user mention their dog?",
        final_answer="2",
        status="answered",
        number_of_loops=2,
        number_of_main_calls=2,
        number_of_code_errors=0,
        prompt_tokens=1330,
        completion_tokens=115,
        largest_input_tokens=720,
        seconds_taken=4.3,
        steps=[loop_1, loop_2],
        number_of_helper_calls=3,
        number_of_refused_helper_calls=0,
        helper_prompt_tokens=540,
        helper_completion_tokens=24,
        helper_call_records=helper_call_records,
    )
    return run_result


def parse_arguments():
    """Read the terminal arguments of the demonstration.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - run_name (str): the folder name under results/logs/.
              Default: "demo_run_logger".

    Example:
        python -m harness.run_logger --run-name my_test
    """
    parser = argparse.ArgumentParser(description="Save and show a step-by-step log of a made-up run (no model calls).")
    parser.add_argument(
        "--run-name",
        type=str,
        default="demo_run_logger",
        help="Folder name for the logs, under results/logs/ (default: demo_run_logger).",
    )
    return parser.parse_args()


def main():
    """Save the log of a made-up run, then print the readable log in the terminal.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Two files are saved, and the readable log is printed.

    Example:
        python -m harness.run_logger
        prints where the two files were saved, then the readable log.
    """
    arguments = parse_arguments()

    print(WIDE_LINE)
    print("Run logger demonstration | made-up run, no model calls")
    print(WIDE_LINE)

    run_result = make_example_run_result()
    run_logger = RunLogger(arguments.run_name)
    text_path, record_path = run_logger.save(run_result, "toy_dog_count", {"Correct answer": "2"})

    print(f"  Readable log : {config.show_path(text_path)}")
    print(f"  Full record  : {config.show_path(record_path)}")
    print()
    print("Contents of the readable log:")
    print()
    with open(text_path, "r", encoding="utf-8") as text_file:
        print(text_file.read())


if __name__ == "__main__":
    main()
