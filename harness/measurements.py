"""
The measurement recorder (Phase 1, Stage 5).

The plan records the SAME six measurements at every result, so every method can be
compared with every other method:

    1. Accuracy            - share of answers the judge model calls correct
    2. Time per question   - seconds the harness took (judging is not counted)
    3. Tokens used         - main model plus helper model, in and out (judge not counted)
    4. Number of calls     - main model and helper model, counted separately
    5. Failures by type    - code error, ran out of budget, wrong answer, no answer
    6. Input size          - the biggest single input sent to the main model, in tokens

This file does three jobs:
    - build_question_record : turns one answered question into one flat record
                              (a dictionary) holding all six measurements.
    - summarise_records     : averages the records, for all questions and per question type.
    - build_results_tables  : writes the summary as two readable tables.

How a failure type is chosen (only for answers the judge called wrong):
    The first rule that matches wins, so every wrong answer gets exactly one type.
        1. no_answer          - the harness gave no final answer at all
                                (or the question could not be run, for example
                                the input grew too large for the main model).
        2. ran_out_of_budget  - it answered only after using all its loops, or
                                the helper-call limit refused some of its calls.
        3. code_error         - at least one of its code blocks raised an error.
        4. wrong_answer       - it ran normally and gave an answer, but the answer is wrong.
    A correct answer has failure type "none".

To see the tables for made-up records (no model calls), run:

    python -m harness.measurements
"""

# ------------------------------------------------------------------
# Failure types
# ------------------------------------------------------------------
FAILURE_NONE = "none"
FAILURE_NO_ANSWER = "no_answer"
FAILURE_OUT_OF_BUDGET = "ran_out_of_budget"
FAILURE_CODE_ERROR = "code_error"
FAILURE_WRONG_ANSWER = "wrong_answer"

# The failure types in the order they are shown in the tables.
FAILURE_TYPES_IN_ORDER = [
    FAILURE_CODE_ERROR,
    FAILURE_OUT_OF_BUDGET,
    FAILURE_WRONG_ANSWER,
    FAILURE_NO_ANSWER,
]

# The name of the row that holds every question together.
ALL_QUESTIONS_ROW_NAME = "ALL QUESTIONS"


def find_failure_type(is_correct, status, final_answer, number_of_refused_helper_calls, number_of_code_errors):
    """Choose ONE failure type for an answer (see the rules at the top of this file).

    Args:
        is_correct (bool): The judge's verdict.
        status (str): How the harness run ended: "answered", "answered_after_limit",
            "no_answer", or "error" (the question could not be run).
        final_answer (str): The harness's final answer ("" if none).
        number_of_refused_helper_calls (int): Helper calls refused by the limit. 0 or more.
        number_of_code_errors (int): Code blocks that raised an error. 0 or more.

    Returns:
        str: "none", "no_answer", "ran_out_of_budget", "code_error" or "wrong_answer".

    Example:
        find_failure_type(True, "answered", "Max", 0, 2)               ->  "none"
        find_failure_type(False, "answered_after_limit", "Rex", 0, 0)  ->  "ran_out_of_budget"
        find_failure_type(False, "answered", "Rex", 0, 1)              ->  "code_error"
        find_failure_type(False, "answered", "Rex", 0, 0)              ->  "wrong_answer"
    """
    if is_correct:
        return FAILURE_NONE

    # Rule 1: no final answer at all.
    if final_answer.strip() == "" or status in ("no_answer", "error"):
        return FAILURE_NO_ANSWER

    # Rule 2: it ran out of loops or of helper calls.
    if status == "answered_after_limit" or number_of_refused_helper_calls > 0:
        return FAILURE_OUT_OF_BUDGET

    # Rule 3: some of its code failed.
    if number_of_code_errors > 0:
        return FAILURE_CODE_ERROR

    # Rule 4: everything ran, but the answer is wrong.
    return FAILURE_WRONG_ANSWER


# ------------------------------------------------------------------
# One record per question
# ------------------------------------------------------------------
def build_question_record(conversation, question, question_text, history_characters, run_result, verdict, log_file):
    """Build the flat record of one answered question, holding all six measurements.

    Args:
        conversation (dict): The question's conversation (common format).
        question (dict): The question (common format).
        question_text (str): The question exactly as the harness was asked it
            (with the date, see harness.question_set.build_question_text).
        history_characters (int): Length of the history text given to the harness.
        run_result (HarnessRunResult): What the harness did (from MemoryHarness.answer).
        verdict (JudgeVerdict): The judge's decision (from JudgeModel.judge).
        log_file (str): Where the step-by-step log was saved, relative to the project
            folder (for example "results/logs/<run>/<question id>.txt").

    Returns:
        dict: One flat record. Every value is text, a number or True/False, so it
            can be saved as one line of JSON.

    Example:
        record = build_question_record(conversation, question, "What is my dog's name?",
                                       480_000, run_result, verdict, "results/logs/run/q1.txt")
        record["is_correct"]      ->  True
        record["failure_type"]    ->  "none"
        record["seconds_taken"]   ->  12.4
    """
    failure_type = find_failure_type(
        is_correct=verdict.is_correct,
        status=run_result.status,
        final_answer=run_result.final_answer,
        number_of_refused_helper_calls=run_result.number_of_refused_helper_calls,
        number_of_code_errors=run_result.number_of_code_errors,
    )

    # Measurement 3: tokens used by the method itself (main plus helper; the judge is not counted).
    total_tokens = (
        run_result.prompt_tokens
        + run_result.completion_tokens
        + run_result.helper_prompt_tokens
        + run_result.helper_completion_tokens
    )

    record = {
        # Which question this is.
        "question_id": question["question_id"],
        "conversation_id": conversation["conversation_id"],
        "question_type": question["question_type"],
        "is_abstention": question["is_abstention"],
        "question": question_text,
        "correct_answer": question["answer"],
        "history_characters": history_characters,

        # What the harness answered, and how its run ended.
        "final_answer": run_result.final_answer,
        "status": run_result.status,
        "error_message": "",
        "stopped_by_input_budget": run_result.stopped_by_input_budget,
        "input_budget_note": run_result.input_budget_note,

        # Measurement 1: accuracy (the judge's verdict).
        "is_correct": verdict.is_correct,
        "judge_prompt": verdict.prompt_name,
        "judge_reply": verdict.judge_reply,
        "judge_verdict_unclear": verdict.verdict_was_unclear,

        # Measurement 2: time per question (harness only; judging kept apart).
        "seconds_taken": round(run_result.seconds_taken, 2),
        "judge_seconds": round(verdict.seconds_taken, 2),

        # Measurement 3: tokens used.
        "main_prompt_tokens": run_result.prompt_tokens,
        "main_completion_tokens": run_result.completion_tokens,
        "helper_prompt_tokens": run_result.helper_prompt_tokens,
        "helper_completion_tokens": run_result.helper_completion_tokens,
        "total_tokens": total_tokens,
        "judge_prompt_tokens": verdict.prompt_tokens,
        "judge_completion_tokens": verdict.completion_tokens,

        # Measurement 4: number of calls, main and helper separately.
        "number_of_main_calls": run_result.number_of_main_calls,
        "number_of_helper_calls": run_result.number_of_helper_calls,
        "number_of_refused_helper_calls": run_result.number_of_refused_helper_calls,
        "number_of_loops": run_result.number_of_loops,

        # Measurement 5: failures by type.
        "number_of_code_errors": run_result.number_of_code_errors,
        "failure_type": failure_type,

        # Measurement 6: input size given to the main model.
        "largest_input_tokens": run_result.largest_input_tokens,

        # Where to read every step of this question.
        "log_file": log_file,
    }
    return record


def build_error_record(conversation, question, question_text, history_characters, error_message, seconds_taken):
    """Build the record of a question that could not be run (for example, the input grew too large).

    Such a question counts as wrong, with failure type "no_answer", so it is never
    silently left out of the accuracy.

    Args:
        conversation (dict): The question's conversation (common format).
        question (dict): The question (common format).
        question_text (str): The question as the harness was asked it.
        history_characters (int): Length of the history text.
        error_message (str): A short description of what went wrong.
        seconds_taken (float): Time spent before the error. 0 or more.

    Returns:
        dict: A record with the same keys as build_question_record, with zeros for
            the numbers and status "error".

    Example:
        build_error_record(conversation, question, "When did ...?", 480_000,
                           "RequestTooLargeError: the request is too large", 35.2)
    """
    record = {
        "question_id": question["question_id"],
        "conversation_id": conversation["conversation_id"],
        "question_type": question["question_type"],
        "is_abstention": question["is_abstention"],
        "question": question_text,
        "correct_answer": question["answer"],
        "history_characters": history_characters,
        "final_answer": "",
        "status": "error",
        "error_message": error_message,
        "stopped_by_input_budget": False,
        "input_budget_note": "",
        "is_correct": False,
        "judge_prompt": "skipped",
        "judge_reply": "(no judge call: the question could not be run)",
        "judge_verdict_unclear": False,
        "seconds_taken": round(seconds_taken, 2),
        "judge_seconds": 0.0,
        "main_prompt_tokens": 0,
        "main_completion_tokens": 0,
        "helper_prompt_tokens": 0,
        "helper_completion_tokens": 0,
        "total_tokens": 0,
        "judge_prompt_tokens": 0,
        "judge_completion_tokens": 0,
        "number_of_main_calls": 0,
        "number_of_helper_calls": 0,
        "number_of_refused_helper_calls": 0,
        "number_of_loops": 0,
        "number_of_code_errors": 0,
        "failure_type": FAILURE_NO_ANSWER,
        "largest_input_tokens": 0,
        "log_file": "",
    }
    return record


# ------------------------------------------------------------------
# Averaging the records
# ------------------------------------------------------------------
def average(values):
    """Return the average of a list of numbers.

    Args:
        values (list of int or float): The numbers. Can be empty.

    Returns:
        float: The average, or 0.0 for an empty list.

    Example:
        average([2, 4, 9])  ->  5.0
        average([])         ->  0.0
    """
    if len(values) == 0:
        return 0.0
    return sum(values) / len(values)


def collect_values(records, field_name):
    """Collect one field from every record into a list.

    Args:
        records (list of dict): Question records (see build_question_record).
        field_name (str): The key to collect, for example "seconds_taken".

    Returns:
        list: The values, in the order of the records.

    Example:
        collect_values([{"seconds_taken": 3.0}, {"seconds_taken": 5.0}], "seconds_taken")  ->  [3.0, 5.0]
    """
    values = []
    for record in records:
        values.append(record[field_name])
    return values


def summarise_group(records):
    """Summarise a group of question records into the six measurements.

    Args:
        records (list of dict): The records of one group (all questions, or one type).

    Returns:
        dict: The summary of the group:
            - number_of_questions (int), number_correct (int), accuracy_percent (float)
            - average_seconds (float)
            - average_total_tokens (float), average_main_tokens (float), average_helper_tokens (float)
            - average_main_calls (float), average_helper_calls (float)
            - failure_counts (dict): failure type -> how many
            - average_input_tokens (float), largest_input_tokens (int)
            - number_of_unclear_verdicts (int)
            - number_stopped_by_input_budget (int): questions whose loop the input-size
              budget stopped early

    Example:
        summary = summarise_group(records)
        summary["accuracy_percent"]  ->  62.0
    """
    number_of_questions = len(records)

    # Measurement 1: accuracy.
    number_correct = 0
    number_of_unclear_verdicts = 0
    number_stopped_by_input_budget = 0
    for record in records:
        if record["is_correct"]:
            number_correct = number_correct + 1
        if record["judge_verdict_unclear"]:
            number_of_unclear_verdicts = number_of_unclear_verdicts + 1

        # Records saved before the input budget existed do not have this key.
        if record.get("stopped_by_input_budget", False):
            number_stopped_by_input_budget = number_stopped_by_input_budget + 1

    accuracy_percent = 0.0
    if number_of_questions > 0:
        accuracy_percent = 100.0 * number_correct / number_of_questions

    # Measurement 3: tokens, split into main and helper.
    main_tokens_per_question = []
    helper_tokens_per_question = []
    for record in records:
        main_tokens_per_question.append(record["main_prompt_tokens"] + record["main_completion_tokens"])
        helper_tokens_per_question.append(record["helper_prompt_tokens"] + record["helper_completion_tokens"])

    # Measurement 5: count each failure type.
    failure_counts = {}
    for failure_type in FAILURE_TYPES_IN_ORDER:
        failure_counts[failure_type] = 0
    for record in records:
        failure_type = record["failure_type"]
        if failure_type in failure_counts:
            failure_counts[failure_type] = failure_counts[failure_type] + 1

    # Measurement 6: input size.
    input_sizes = collect_values(records, "largest_input_tokens")
    largest_input_tokens = 0
    if len(input_sizes) > 0:
        largest_input_tokens = max(input_sizes)

    summary = {
        "number_of_questions": number_of_questions,
        "number_correct": number_correct,
        "accuracy_percent": round(accuracy_percent, 1),
        "average_seconds": round(average(collect_values(records, "seconds_taken")), 1),
        "average_total_tokens": round(average(collect_values(records, "total_tokens")), 1),
        "average_main_tokens": round(average(main_tokens_per_question), 1),
        "average_helper_tokens": round(average(helper_tokens_per_question), 1),
        "average_main_calls": round(average(collect_values(records, "number_of_main_calls")), 2),
        "average_helper_calls": round(average(collect_values(records, "number_of_helper_calls")), 2),
        "failure_counts": failure_counts,
        "average_input_tokens": round(average(input_sizes), 1),
        "largest_input_tokens": largest_input_tokens,
        "number_of_unclear_verdicts": number_of_unclear_verdicts,
        "number_stopped_by_input_budget": number_stopped_by_input_budget,
    }
    return summary


def summarise_records(records):
    """Summarise all records, and the records of each question type separately.

    Args:
        records (list of dict): Every question record of one run.

    Returns:
        dict: Row name -> group summary (see summarise_group). The first row is
            "ALL QUESTIONS"; then one row per question type, sorted by name.

    Example:
        summaries = summarise_records(records)
        summaries["ALL QUESTIONS"]["accuracy_percent"]  ->  62.0
        summaries["temporal-reasoning"]["number_of_questions"]  ->  7
    """
    # Group the records by question type.
    records_per_type = {}
    for record in records:
        question_type = record["question_type"]
        if question_type not in records_per_type:
            records_per_type[question_type] = []
        records_per_type[question_type].append(record)

    summaries = {}
    summaries[ALL_QUESTIONS_ROW_NAME] = summarise_group(records)
    for question_type in sorted(records_per_type):
        summaries[question_type] = summarise_group(records_per_type[question_type])
    return summaries


# ------------------------------------------------------------------
# Readable tables
# ------------------------------------------------------------------
def build_results_tables(summaries):
    """Write the summaries as two readable tables: the main measurements, and the failures.

    Args:
        summaries (dict): Row name -> group summary (from summarise_records).

    Returns:
        str: The two tables as text, ready to print or save.

    Example:
        print(build_results_tables(summarise_records(records)))
        prints rows such as
            ALL QUESTIONS              50     31   62.0%    24.3    18,450   5.10   3.20    2,105    6,880
    """
    lines = []

    # Table 1: accuracy, time, tokens, calls and input size.
    lines.append("Table 1. Accuracy, time, tokens, calls and input size (averages per question)")
    lines.append("")
    lines.append(
        f"  {'Question type':<26} {'Qs':>4} {'Right':>6} {'Accuracy':>9} {'Seconds':>8} "
        f"{'Tokens':>9} {'Main':>6} {'Helper':>7} {'Input avg':>10} {'Input max':>10}"
    )
    lines.append(
        f"  {'':<26} {'':>4} {'':>6} {'':>9} {'':>8} "
        f"{'':>9} {'calls':>6} {'calls':>7} {'(tokens)':>10} {'(tokens)':>10}"
    )
    lines.append(f"  {'-' * 26} {'-' * 4} {'-' * 6} {'-' * 9} {'-' * 8} {'-' * 9} {'-' * 6} {'-' * 7} {'-' * 10} {'-' * 10}")

    for row_name in summaries:
        summary = summaries[row_name]
        accuracy_text = f"{summary['accuracy_percent']:.1f}%"
        lines.append(
            f"  {row_name[:26]:<26} {summary['number_of_questions']:>4} {summary['number_correct']:>6} "
            f"{accuracy_text:>9} {summary['average_seconds']:>8.1f} "
            f"{summary['average_total_tokens']:>9,.0f} {summary['average_main_calls']:>6.2f} "
            f"{summary['average_helper_calls']:>7.2f} {summary['average_input_tokens']:>10,.0f} "
            f"{summary['largest_input_tokens']:>10,}"
        )

        # A line under the ALL QUESTIONS row separates it from the per-type rows.
        if row_name == ALL_QUESTIONS_ROW_NAME:
            lines.append(f"  {'-' * 26} {'-' * 4} {'-' * 6} {'-' * 9} {'-' * 8} {'-' * 9} {'-' * 6} {'-' * 7} {'-' * 10} {'-' * 10}")

    lines.append("")
    lines.append("  Tokens = main model + helper model, in and out (the judge is not counted).")
    lines.append("  Input = the biggest single input sent to the main model in a question.")
    budget_count = summaries[ALL_QUESTIONS_ROW_NAME]["number_stopped_by_input_budget"]
    lines.append(f"  Questions stopped early by the input-size budget: {budget_count}")

    # Table 2: failures by type.
    lines.append("")
    lines.append("Table 2. Failures by type (number of wrong answers of each type)")
    lines.append("")
    lines.append(
        f"  {'Question type':<26} {'Code error':>11} {'Out of budget':>14} "
        f"{'Wrong answer':>13} {'No answer':>10} {'Total wrong':>12}"
    )
    lines.append(f"  {'-' * 26} {'-' * 11} {'-' * 14} {'-' * 13} {'-' * 10} {'-' * 12}")

    for row_name in summaries:
        summary = summaries[row_name]
        failure_counts = summary["failure_counts"]
        total_wrong = summary["number_of_questions"] - summary["number_correct"]
        lines.append(
            f"  {row_name[:26]:<26} {failure_counts[FAILURE_CODE_ERROR]:>11} "
            f"{failure_counts[FAILURE_OUT_OF_BUDGET]:>14} {failure_counts[FAILURE_WRONG_ANSWER]:>13} "
            f"{failure_counts[FAILURE_NO_ANSWER]:>10} {total_wrong:>12}"
        )
        if row_name == ALL_QUESTIONS_ROW_NAME:
            lines.append(f"  {'-' * 26} {'-' * 11} {'-' * 14} {'-' * 13} {'-' * 10} {'-' * 12}")

    # A note if some judge verdicts should be checked by hand.
    unclear_count = summaries[ALL_QUESTIONS_ROW_NAME]["number_of_unclear_verdicts"]
    if unclear_count > 0:
        lines.append("")
        lines.append(
            f"  Note: {unclear_count} judge verdict(s) did not start with yes or no. "
            f"Check them by hand (judge_verdict_unclear = true in the answers file)."
        )

    return "\n".join(lines)


# ------------------------------------------------------------------
# A small demonstration (no model calls)
# ------------------------------------------------------------------
def make_example_records():
    """Make four made-up question records, one for each kind of outcome.

    Args:
        None.

    Returns:
        list of dict: Four records with the same keys as build_question_record.

    Example:
        records = make_example_records()
        records[0]["failure_type"]  ->  "none"
    """
    # (question type, correct, status, answer, refused helper calls, code errors, seconds, input tokens)
    example_rows = [
        ("single-session-user", True, "answered", "Max", 0, 1, 12.0, 1800),
        ("temporal-reasoning", False, "answered_after_limit", "12 days", 0, 0, 80.0, 9200),
        ("temporal-reasoning", False, "answered", "May 3", 0, 2, 30.0, 4100),
        ("multi-session", False, "no_answer", "", 0, 0, 95.0, 11000),
    ]

    records = []
    for row_number, example_row in enumerate(example_rows, start=1):
        question_type, is_correct, status, final_answer, refused, code_errors, seconds, input_tokens = example_row
        failure_type = find_failure_type(is_correct, status, final_answer, refused, code_errors)
        record = {
            "question_id": f"example_{row_number}",
            "conversation_id": f"example_{row_number}",
            "question_type": question_type,
            "is_abstention": False,
            "question": "(made up)",
            "correct_answer": "(made up)",
            "history_characters": 480_000,
            "final_answer": final_answer,
            "status": status,
            "error_message": "",
            "stopped_by_input_budget": status == "answered_after_limit",
            "input_budget_note": "",
            "is_correct": is_correct,
            "judge_prompt": "normal",
            "judge_reply": "yes" if is_correct else "no",
            "judge_verdict_unclear": False,
            "seconds_taken": seconds,
            "judge_seconds": 0.8,
            "main_prompt_tokens": input_tokens * 3,
            "main_completion_tokens": 400,
            "helper_prompt_tokens": 5000,
            "helper_completion_tokens": 300,
            "total_tokens": input_tokens * 3 + 400 + 5000 + 300,
            "judge_prompt_tokens": 200,
            "judge_completion_tokens": 30,
            "number_of_main_calls": 4,
            "number_of_helper_calls": 2,
            "number_of_refused_helper_calls": refused,
            "number_of_loops": 4,
            "number_of_code_errors": code_errors,
            "failure_type": failure_type,
            "largest_input_tokens": input_tokens,
            "log_file": "",
        }
        records.append(record)
    return records


def main():
    """Print the two results tables for four made-up records.

    Args:
        None.

    Returns:
        None.

    Example:
        python -m harness.measurements
        prints Table 1 and Table 2 for the made-up records.
    """
    print("=" * 100)
    print("Measurement recorder demonstration | 4 made-up records, no model calls")
    print("=" * 100)
    print()
    records = make_example_records()
    summaries = summarise_records(records)
    print(build_results_tables(summaries))


if __name__ == "__main__":
    main()
