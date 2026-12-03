"""
The combined results table across several runs (Phase 1, Stage 6).

The plan runs every setting 3 times, because the same model can give a different
answer to the same question on a different day. One run alone can be lucky or
unlucky. So, for every measurement, this file reports:

    - the average across the runs, and
    - the spread: the standard deviation across the runs. It says how much the runs
      differ from each other. Small spread = the result is stable.

    Example: accuracy 84%, 82% and 86% in three runs
        average = 84.0, spread = 2.0   ->  written as "84.0 ± 2.0"

It also counts, for each method, how many questions were right in ALL runs, in
SOME runs, and in NO run. Questions that are "right in some" show where the
method is unstable.

Main functions:
    - describe_values        : average, spread, lowest and highest of a list of numbers.
    - combine_method_runs    : combines the runs of ONE method, per question type.
    - count_consistency      : right in all / some / no runs, per method.
    - build_combined_tables  : the readable tables (one string) plus a JSON-ready summary.

To see the tables for made-up records (no model calls), run:

    python -m harness.combined_results
"""

import statistics

from harness.measurements import ALL_QUESTIONS_ROW_NAME
from harness.measurements import FAILURE_CODE_ERROR
from harness.measurements import FAILURE_NO_ANSWER
from harness.measurements import FAILURE_OUT_OF_BUDGET
from harness.measurements import FAILURE_TYPES_IN_ORDER
from harness.measurements import FAILURE_WRONG_ANSWER
from harness.measurements import make_example_records
from harness.measurements import summarise_records


# The measurements combined across runs (keys of harness.measurements.summarise_group).
COMBINED_MEASUREMENT_NAMES = [
    "accuracy_percent",
    "average_seconds",
    "average_total_tokens",
    "average_main_tokens",
    "average_helper_tokens",
    "average_main_calls",
    "average_helper_calls",
    "average_input_tokens",
    "largest_input_tokens",
    "number_stopped_by_input_budget",
]

# Full names of the methods, used in the tables.
METHOD_LABELS = {
    "harness": "Harness (Recursive Language Model)",
    "plain_model": "Plain model (recent history only)",
}

# Width of the method column in the tables.
METHOD_COLUMN_WIDTH = 36


# ------------------------------------------------------------------
# Average and spread
# ------------------------------------------------------------------
def describe_values(values):
    """Describe a list of numbers (one per run): average, spread, lowest, highest.

    Args:
        values (list of int or float): One number per run. Can be empty.

    Returns:
        dict: With the keys
            - "average" (float): the average.
            - "spread" (float): the sample standard deviation (how much the runs differ).
              0.0 when there are fewer than 2 values.
            - "lowest" (float) and "highest" (float).
            - "values" (list): the numbers themselves, so nothing is lost.
            All are 0.0 (and values is []) for an empty list.

    Example:
        describe_values([84.0, 82.0, 86.0])
        ->  {"average": 84.0, "spread": 2.0, "lowest": 82.0, "highest": 86.0, "values": [84.0, 82.0, 86.0]}
    """
    if len(values) == 0:
        return {"average": 0.0, "spread": 0.0, "lowest": 0.0, "highest": 0.0, "values": []}

    average_value = sum(values) / len(values)

    spread_value = 0.0
    if len(values) >= 2:
        spread_value = statistics.stdev(values)

    description = {
        "average": round(average_value, 2),
        "spread": round(spread_value, 2),
        "lowest": min(values),
        "highest": max(values),
        "values": list(values),
    }
    return description


def format_average_and_spread(description, decimals):
    """Write an average and its spread as short text, for example "84.0 ± 2.0".

    Args:
        description (dict): From describe_values.
        decimals (int): Digits after the decimal point. 0 or more. With 0, thousands
            are separated by commas (for example "23,105 ± 410").

    Returns:
        str: The text.

    Example:
        format_average_and_spread({"average": 84.0, "spread": 2.0, ...}, 1)  ->  "84.0 ± 2.0"
        format_average_and_spread({"average": 23105.3, "spread": 410.2, ...}, 0)  ->  "23,105 ± 410"
    """
    average_text = f"{description['average']:,.{decimals}f}"
    spread_text = f"{description['spread']:,.{decimals}f}"
    return f"{average_text} ± {spread_text}"


# ------------------------------------------------------------------
# Combining the runs of one method
# ------------------------------------------------------------------
def list_row_names(summaries_per_run):
    """List the row names of several run summaries: ALL QUESTIONS first, then each type.

    Args:
        summaries_per_run (list of dict): One summary per run (from summarise_records).

    Returns:
        list of str: "ALL QUESTIONS", then every question type found in any run, sorted.

    Example:
        list_row_names([{"ALL QUESTIONS": ..., "multi-session": ...}, {"ALL QUESTIONS": ..., "temporal-reasoning": ...}])
        ->  ["ALL QUESTIONS", "multi-session", "temporal-reasoning"]
    """
    question_types = set()
    for summaries in summaries_per_run:
        for row_name in summaries:
            if row_name != ALL_QUESTIONS_ROW_NAME:
                question_types.add(row_name)

    row_names = [ALL_QUESTIONS_ROW_NAME]
    for question_type in sorted(question_types):
        row_names.append(question_type)
    return row_names


def combine_method_runs(records_per_run):
    """Combine the runs of ONE method: average and spread of every measurement, per row.

    Args:
        records_per_run (dict): Run number -> list of question records of that run
            (see harness.measurements.build_question_record). At least one run.

    Returns:
        dict: Row name ("ALL QUESTIONS" or a question type) -> combined row, where a
            combined row holds:
            - "number_of_questions" (int): questions in this row (from the first run).
            - "number_of_runs" (int): runs that have this row.
            - one key per name in COMBINED_MEASUREMENT_NAMES -> describe_values(...)
            - "failure_counts": failure type -> describe_values(...) of its count per run

    Example:
        combined = combine_method_runs({1: records_run1, 2: records_run2, 3: records_run3})
        combined["ALL QUESTIONS"]["accuracy_percent"]["average"]  ->  84.0
    """
    # Step 1: summarise each run on its own (the same way as Stage 5).
    summaries_per_run = []
    for run_number in sorted(records_per_run):
        summaries_per_run.append(summarise_records(records_per_run[run_number]))

    # Step 2: for every row, collect each measurement across the runs.
    combined = {}
    for row_name in list_row_names(summaries_per_run):
        row_summaries = []
        for summaries in summaries_per_run:
            if row_name in summaries:
                row_summaries.append(summaries[row_name])

        combined_row = {
            "number_of_questions": row_summaries[0]["number_of_questions"],
            "number_of_runs": len(row_summaries),
        }

        for measurement_name in COMBINED_MEASUREMENT_NAMES:
            values = []
            for row_summary in row_summaries:
                values.append(row_summary[measurement_name])
            combined_row[measurement_name] = describe_values(values)

        failure_counts = {}
        for failure_type in FAILURE_TYPES_IN_ORDER:
            values = []
            for row_summary in row_summaries:
                values.append(row_summary["failure_counts"][failure_type])
            failure_counts[failure_type] = describe_values(values)
        combined_row["failure_counts"] = failure_counts

        combined[row_name] = combined_row

    return combined


def count_consistency(records_per_run):
    """Count how many questions were right in all runs, in some runs, and in no run.

    Only questions that appear in EVERY run are counted.

    Args:
        records_per_run (dict): Run number -> list of question records of that run.

    Returns:
        dict: {"questions_in_every_run": int, "right_in_all_runs": int,
               "right_in_some_runs": int, "right_in_no_run": int}

    Example:
        Question A right in runs 1, 2, 3; question B right only in run 2:
        count_consistency(...)  ->  {"questions_in_every_run": 2, "right_in_all_runs": 1,
                                     "right_in_some_runs": 1, "right_in_no_run": 0}
    """
    number_of_runs = len(records_per_run)

    # For every question id: in how many runs it appears, and in how many it is right.
    runs_seen_per_question = {}
    runs_right_per_question = {}
    for run_number in records_per_run:
        for record in records_per_run[run_number]:
            question_id = record["question_id"]
            runs_seen_per_question[question_id] = runs_seen_per_question.get(question_id, 0) + 1
            if record["is_correct"]:
                runs_right_per_question[question_id] = runs_right_per_question.get(question_id, 0) + 1

    consistency = {
        "questions_in_every_run": 0,
        "right_in_all_runs": 0,
        "right_in_some_runs": 0,
        "right_in_no_run": 0,
    }
    for question_id in runs_seen_per_question:
        if runs_seen_per_question[question_id] != number_of_runs:
            continue
        consistency["questions_in_every_run"] = consistency["questions_in_every_run"] + 1

        runs_right = runs_right_per_question.get(question_id, 0)
        if runs_right == number_of_runs:
            consistency["right_in_all_runs"] = consistency["right_in_all_runs"] + 1
        elif runs_right == 0:
            consistency["right_in_no_run"] = consistency["right_in_no_run"] + 1
        else:
            consistency["right_in_some_runs"] = consistency["right_in_some_runs"] + 1

    return consistency


def find_accuracy_differences(records_per_method, first_method, second_method):
    """Accuracy of one method minus another, run by run (only runs both methods have).

    Args:
        records_per_method (dict): Method name -> (run number -> list of records).
        first_method (str): For example "harness".
        second_method (str): For example "plain_model".

    Returns:
        dict or None: describe_values(...) of the differences in percentage points,
            plus "run_numbers" (list of int). None if the two methods share no run.

    Example:
        Harness 84, 82, 86 and plain model 40, 42, 41 in runs 1, 2, 3:
        find_accuracy_differences(...)["average"]  ->  43.0
    """
    if first_method not in records_per_method or second_method not in records_per_method:
        return None

    shared_run_numbers = []
    for run_number in sorted(records_per_method[first_method]):
        if run_number in records_per_method[second_method]:
            shared_run_numbers.append(run_number)
    if len(shared_run_numbers) == 0:
        return None

    differences = []
    for run_number in shared_run_numbers:
        first_summary = summarise_records(records_per_method[first_method][run_number])
        second_summary = summarise_records(records_per_method[second_method][run_number])
        first_accuracy = first_summary[ALL_QUESTIONS_ROW_NAME]["accuracy_percent"]
        second_accuracy = second_summary[ALL_QUESTIONS_ROW_NAME]["accuracy_percent"]
        differences.append(round(first_accuracy - second_accuracy, 1))

    description = describe_values(differences)
    description["run_numbers"] = shared_run_numbers
    return description


# ------------------------------------------------------------------
# Readable tables
# ------------------------------------------------------------------
def method_label(method_name):
    """Return the full name of a method for the tables.

    Args:
        method_name (str): "harness", "plain_model", or any other name.

    Returns:
        str: The full name, or the name itself if it has no full name.

    Example:
        method_label("plain_model")  ->  "Plain model (recent history only)"
    """
    return METHOD_LABELS.get(method_name, method_name)


def build_accuracy_table_lines(combined_per_method, consistency_per_method):
    """Table 1: accuracy across runs, with the right-in-all/some/none counts.

    Args:
        combined_per_method (dict): Method name -> combine_method_runs(...) result.
        consistency_per_method (dict): Method name -> count_consistency(...) result.

    Returns:
        list of str: The table's lines.

    Example:
        lines = build_accuracy_table_lines(combined_per_method, consistency_per_method)
    """
    width = METHOD_COLUMN_WIDTH
    lines = []
    lines.append("Table 1. Accuracy across runs (all questions)")
    lines.append("")
    lines.append(
        f"  {'Method':<{width}} {'Runs':>4} {'Qs':>4} {'Accuracy %':>13} {'Lowest':>7} {'Highest':>8} "
        f"{'Right in':>9} {'Right in':>9} {'Right in':>9}"
    )
    lines.append(
        f"  {'':<{width}} {'':>4} {'':>4} {'(avg ± spread)':>13} {'':>7} {'':>8} "
        f"{'all runs':>9} {'some runs':>9} {'no run':>9}"
    )
    lines.append(f"  {'-' * width} {'-' * 4} {'-' * 4} {'-' * 13} {'-' * 7} {'-' * 8} {'-' * 9} {'-' * 9} {'-' * 9}")

    for method_name in combined_per_method:
        all_row = combined_per_method[method_name][ALL_QUESTIONS_ROW_NAME]
        accuracy = all_row["accuracy_percent"]
        consistency = consistency_per_method[method_name]
        lines.append(
            f"  {method_label(method_name):<{width}} {all_row['number_of_runs']:>4} "
            f"{all_row['number_of_questions']:>4} {format_average_and_spread(accuracy, 1):>13} "
            f"{accuracy['lowest']:>7.1f} {accuracy['highest']:>8.1f} "
            f"{consistency['right_in_all_runs']:>9} {consistency['right_in_some_runs']:>9} "
            f"{consistency['right_in_no_run']:>9}"
        )
    return lines


def build_cost_table_lines(combined_per_method):
    """Table 2: the cost of one question (time, tokens, calls, input size), averaged across runs.

    Args:
        combined_per_method (dict): Method name -> combine_method_runs(...) result.

    Returns:
        list of str: The table's lines.

    Example:
        lines = build_cost_table_lines(combined_per_method)
    """
    width = METHOD_COLUMN_WIDTH
    lines = []
    lines.append("Table 2. Cost per question (average across runs ± spread)")
    lines.append("")
    lines.append(
        f"  {'Method':<{width}} {'Seconds':>13} {'Tokens':>17} {'Main calls':>12} "
        f"{'Helper calls':>12} {'Input avg':>17} {'Input max':>9} {'Stopped by':>11}"
    )
    lines.append(
        f"  {'':<{width}} {'':>13} {'(main + helper)':>17} {'':>12} "
        f"{'':>12} {'(tokens)':>17} {'(tokens)':>9} {'budget':>11}"
    )
    lines.append(f"  {'-' * width} {'-' * 13} {'-' * 17} {'-' * 12} {'-' * 12} {'-' * 17} {'-' * 9} {'-' * 11}")

    for method_name in combined_per_method:
        all_row = combined_per_method[method_name][ALL_QUESTIONS_ROW_NAME]
        lines.append(
            f"  {method_label(method_name):<{width}} "
            f"{format_average_and_spread(all_row['average_seconds'], 1):>13} "
            f"{format_average_and_spread(all_row['average_total_tokens'], 0):>17} "
            f"{format_average_and_spread(all_row['average_main_calls'], 1):>12} "
            f"{format_average_and_spread(all_row['average_helper_calls'], 1):>12} "
            f"{format_average_and_spread(all_row['average_input_tokens'], 0):>17} "
            f"{all_row['largest_input_tokens']['highest']:>9,} "
            f"{all_row['number_stopped_by_input_budget']['average']:>11.1f}"
        )
    return lines


def build_type_table_lines(combined_per_method):
    """Table 3: accuracy per question type, one column per method.

    Args:
        combined_per_method (dict): Method name -> combine_method_runs(...) result.

    Returns:
        list of str: The table's lines.

    Example:
        lines = build_type_table_lines(combined_per_method)
    """
    method_names = list(combined_per_method.keys())

    # Every row name found in any method, ALL QUESTIONS first.
    all_row_names = [ALL_QUESTIONS_ROW_NAME]
    for method_name in method_names:
        for row_name in combined_per_method[method_name]:
            if row_name not in all_row_names:
                all_row_names.append(row_name)

    column_width = 22
    lines = []
    lines.append("Table 3. Accuracy per question type (% , average across runs ± spread)")
    lines.append("")

    header = f"  {'Question type':<28} {'Qs':>4}"
    underline = f"  {'-' * 28} {'-' * 4}"
    for method_name in method_names:
        short_name = method_label(method_name).split(" (")[0]
        header = header + f" {short_name:>{column_width}}"
        underline = underline + f" {'-' * column_width}"
    lines.append(header)
    lines.append(underline)

    for row_name in all_row_names:
        number_of_questions = 0
        line = ""
        for method_name in method_names:
            combined = combined_per_method[method_name]
            if row_name in combined:
                number_of_questions = combined[row_name]["number_of_questions"]
                cell_text = format_average_and_spread(combined[row_name]["accuracy_percent"], 1)
            else:
                cell_text = "-"
            line = line + f" {cell_text:>{column_width}}"
        lines.append(f"  {row_name[:28]:<28} {number_of_questions:>4}" + line)

        if row_name == ALL_QUESTIONS_ROW_NAME:
            lines.append(underline)
    return lines


def build_failure_table_lines(combined_per_method):
    """Table 4: failures by type (average number of wrong answers per run).

    Args:
        combined_per_method (dict): Method name -> combine_method_runs(...) result.

    Returns:
        list of str: The table's lines.

    Example:
        lines = build_failure_table_lines(combined_per_method)
    """
    width = METHOD_COLUMN_WIDTH
    lines = []
    lines.append("Table 4. Failures by type (average number of wrong answers per run, all questions)")
    lines.append("")
    lines.append(
        f"  {'Method':<{width}} {'Code error':>11} {'Out of budget':>14} {'Wrong answer':>13} {'No answer':>10}"
    )
    lines.append(f"  {'-' * width} {'-' * 11} {'-' * 14} {'-' * 13} {'-' * 10}")

    for method_name in combined_per_method:
        failure_counts = combined_per_method[method_name][ALL_QUESTIONS_ROW_NAME]["failure_counts"]
        lines.append(
            f"  {method_label(method_name):<{width}} "
            f"{failure_counts[FAILURE_CODE_ERROR]['average']:>11.1f} "
            f"{failure_counts[FAILURE_OUT_OF_BUDGET]['average']:>14.1f} "
            f"{failure_counts[FAILURE_WRONG_ANSWER]['average']:>13.1f} "
            f"{failure_counts[FAILURE_NO_ANSWER]['average']:>10.1f}"
        )
    return lines


def build_combined_tables(records_per_method):
    """Build every combined table, plus a JSON-ready summary of the same numbers.

    Args:
        records_per_method (dict): Method name -> (run number -> list of question records).
            Only the runs you want in the table should be included (normally the
            complete ones). Methods with no runs are skipped.

    Returns:
        tuple: (tables_text, combined_summary)
            - tables_text (str): Tables 1 to 4 and the notes, ready to print or save.
            - combined_summary (dict): Method name -> {"run_numbers", "combined",
              "consistency"}, plus "harness_minus_plain_model" (or None).

    Example:
        tables_text, combined_summary = build_combined_tables(
            {"harness": {1: run1, 2: run2, 3: run3}, "plain_model": {1: p1, 2: p2, 3: p3}})
        print(tables_text)
    """
    # Combine each method's runs.
    combined_per_method = {}
    consistency_per_method = {}
    combined_summary = {}
    for method_name in records_per_method:
        records_per_run = records_per_method[method_name]
        if len(records_per_run) == 0:
            continue
        combined_per_method[method_name] = combine_method_runs(records_per_run)
        consistency_per_method[method_name] = count_consistency(records_per_run)
        combined_summary[method_name] = {
            "run_numbers": sorted(records_per_run.keys()),
            "combined": combined_per_method[method_name],
            "consistency": consistency_per_method[method_name],
        }

    if len(combined_per_method) == 0:
        return "No complete run yet, so there is nothing to combine.", combined_summary

    # The gap between the harness and the plain model, run by run.
    difference = find_accuracy_differences(records_per_method, "harness", "plain_model")
    combined_summary["harness_minus_plain_model"] = difference

    # Put the tables together.
    lines = []
    lines.extend(build_accuracy_table_lines(combined_per_method, consistency_per_method))
    lines.append("")
    lines.extend(build_cost_table_lines(combined_per_method))
    lines.append("")
    lines.extend(build_type_table_lines(combined_per_method))
    lines.append("")
    lines.extend(build_failure_table_lines(combined_per_method))
    lines.append("")

    if difference is not None:
        run_numbers_text = ", ".join(str(number) for number in difference["run_numbers"])
        lines.append(
            f"Harness minus plain model accuracy: {format_average_and_spread(difference, 1)} percentage points "
            f"(runs {run_numbers_text}; each run: {difference['values']})"
        )
        lines.append("")

    lines.append("Notes:")
    lines.append("  avg ± spread = average across runs ± standard deviation across runs (how much the runs differ).")
    lines.append("  Tokens = main model + helper model, in and out; the judge model is not counted.")
    lines.append("  Input max = the biggest single input sent to the main model in any question of any run.")
    lines.append("  Stopped by budget = questions whose loop the input-size budget stopped early (average per run).")
    lines.append("  Right in some runs = questions the method answered right in one run but wrong in another.")

    return "\n".join(lines), combined_summary


# ------------------------------------------------------------------
# A small demonstration (no model calls)
# ------------------------------------------------------------------
def make_example_runs():
    """Make three made-up runs for two methods, so the tables can be seen without any model.

    Args:
        None.

    Returns:
        dict: Method name -> (run number -> list of made-up records).

    Example:
        records_per_method = make_example_runs()
        len(records_per_method["harness"])  ->  3
    """
    records_per_method = {"harness": {}, "plain_model": {}}

    for run_number in [1, 2, 3]:
        # Harness: the example records, with the second question right only in run 2.
        harness_records = make_example_records()
        if run_number == 2:
            harness_records[1]["is_correct"] = True
            harness_records[1]["failure_type"] = "none"
        records_per_method["harness"][run_number] = harness_records

        # Plain model: one call, no helper, and only the first question right.
        plain_records = make_example_records()
        for record in plain_records:
            record["number_of_main_calls"] = 1
            record["number_of_helper_calls"] = 0
            record["helper_prompt_tokens"] = 0
            record["helper_completion_tokens"] = 0
            record["total_tokens"] = record["main_prompt_tokens"] + record["main_completion_tokens"]
            record["stopped_by_input_budget"] = False
            record["number_of_code_errors"] = 0
            if record["question_id"] != "example_1":
                record["is_correct"] = False
                record["failure_type"] = "wrong_answer"
        records_per_method["plain_model"][run_number] = plain_records

    return records_per_method


def main():
    """Print the combined tables for made-up runs.

    Args:
        None.

    Returns:
        None.

    Example:
        python -m harness.combined_results
        prints Tables 1 to 4 for three made-up runs of two methods.
    """
    print("=" * 100)
    print("Combined results demonstration | 3 made-up runs of 2 methods, no model calls")
    print("=" * 100)
    print()
    tables_text, combined_summary = build_combined_tables(make_example_runs())
    print(tables_text)


if __name__ == "__main__":
    main()
