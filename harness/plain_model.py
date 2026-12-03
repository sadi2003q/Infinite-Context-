"""
The plain model reference (Phase 1, Stage 6).

What it is:
    The main model ALONE, with no harness: no code, no search, no helper model.
    It gets the most recent part of the conversation that fits in the input-size
    budget (the same budget the harness has, config.MAIN_MODEL_MAX_INPUT_TOKENS),
    then the question, and answers in ONE call.

Why we need it:
    It answers the question "does searching the history with code help at all?".
    If the harness is not clearly better than this simple method, the harness is
    not worth its extra calls and tokens.

How "as much recent history as fits" is chosen:
    1. The whole conversation is written as text, the same text the harness gets
       (harness/question_set.py, build_history_text).
    2. The room left for history = the input-size budget minus the instructions and
       the question, minus a small safety margin (config.PLAIN_MODEL_SAFETY_TOKENS).
    3. Lines are taken from the END of the text (the newest turns), one by one,
       until the room is full. If the first kept line is in the middle of a session,
       that session's header line (with its date) is added on top, so the model
       still knows when those turns happened.

    Example: the history has 120,000 tokens and the room is 5,500 tokens, so the
    model sees only the newest 5,500 tokens (about 4.6% of the history).

If Groq still refuses the request as too large (error 413), the room is made
smaller (config.PLAIN_MODEL_SHRINK_FACTOR) and the call is tried again, at most
config.PLAIN_MODEL_MAX_SHRINK_ATTEMPTS times.

To see which part of a conversation the plain model would get (no model calls), run:

    python -m harness.plain_model \
        --benchmark longmemeval_s \
        --number-of-questions 3
"""

import argparse
import json
import time
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime

from tqdm import tqdm

import config
from harness.groq_client import RequestTooLargeError
from harness.groq_client import make_messages
from harness.question_set import build_history_text
from harness.question_set import build_question_text
from harness.question_set import load_question_sample
from harness.recursive_loop import estimate_text_tokens
from harness.run_logger import make_safe_file_name


# Change this number if the plain model's instructions below change.
# Saved answers made with another version are then not mixed in.
PLAIN_MODEL_PROMPT_VERSION = 1

# Every session header line in the history text starts with this
# (see harness/question_set.py, build_history_text).
SESSION_HEADER_START = "=== Session"


# ------------------------------------------------------------------
# The instructions given to the plain model
# ------------------------------------------------------------------
PLAIN_MODEL_SYSTEM_PROMPT = """You answer a question about a long conversation between a user and an assistant.
You can see only the most recent part of the conversation; older parts were left out because they do not fit.
Use only the conversation shown. If it does not contain the answer, say that you do not know.
Reply with the final answer only: short and direct."""

PLAIN_MODEL_USER_MESSAGE_TEMPLATE = """Most recent part of the conversation:

{recent_history}

Question: {question}"""


# ------------------------------------------------------------------
# The result of one question
# ------------------------------------------------------------------
@dataclass
class PlainModelResult:
    """What the plain model did for one question.

    The first fields have the SAME names as in HarnessRunResult (harness/recursive_loop.py),
    so harness.measurements.build_question_record can turn this result into a record
    exactly like a harness record. Fields the plain model never uses (loops, code,
    helper) are always 0.

    Attributes:
        question (str): The question that was asked (with its date).
        final_answer (str): The model's answer ("" if it gave none).
        status (str): "answered", "no_answer" (empty reply) or "error" (Groq refused
            the request as too large even after making it smaller).
        number_of_loops (int): Always 0 (no loop).
        number_of_main_calls (int): 1 if the model answered, else 0.
        number_of_code_errors (int): Always 0 (no code).
        prompt_tokens (int): Tokens sent to the main model (as Groq counted them).
        completion_tokens (int): Tokens the main model wrote (thinking included).
        largest_input_tokens (int): Same as prompt_tokens (there is only one call).
        seconds_taken (float): Time for the question, including any waiting for limits.
        number_of_helper_calls (int): Always 0.
        number_of_refused_helper_calls (int): Always 0.
        helper_prompt_tokens (int): Always 0.
        helper_completion_tokens (int): Always 0.
        stopped_by_input_budget (bool): Always False (the budget only decides how much
            history is shown; it never stops the plain model).
        input_budget_note (str): Always "".
        thinking_text (str): The model's thinking, if it wrote any. Often "".
        history_characters_total (int): Length of the whole history text.
        history_characters_shown (int): Length of the part of the history that was sent.
        history_lines_shown (int): How many lines of the history were sent.
        number_of_shrinks (int): How many times the history had to be made smaller
            because Groq refused the request as too large. Usually 0.
        error_message (str): Groq's refusal when status is "error", else "".
        shown_history_text (str): The exact part of the history that was sent
            (saved in the .json log only).

    Example:
        PlainModelResult(question="What is my dog's name?", final_answer="Max",
                         status="answered", number_of_loops=0, number_of_main_calls=1, ...)
    """

    question: str
    final_answer: str
    status: str
    number_of_loops: int
    number_of_main_calls: int
    number_of_code_errors: int
    prompt_tokens: int
    completion_tokens: int
    largest_input_tokens: int
    seconds_taken: float
    number_of_helper_calls: int = 0
    number_of_refused_helper_calls: int = 0
    helper_prompt_tokens: int = 0
    helper_completion_tokens: int = 0
    stopped_by_input_budget: bool = False
    input_budget_note: str = ""
    thinking_text: str = ""
    history_characters_total: int = 0
    history_characters_shown: int = 0
    history_lines_shown: int = 0
    number_of_shrinks: int = 0
    error_message: str = ""
    shown_history_text: str = ""


# ------------------------------------------------------------------
# Choosing the most recent part of the history
# ------------------------------------------------------------------
def find_session_header_above(history_lines, line_position):
    """Find the session header line that a given line belongs to.

    Args:
        history_lines (list of str): The history text split into lines.
        line_position (int): The position (counting from 0) of a line in history_lines.
            Must be between 0 and len(history_lines) - 1.

    Returns:
        str: The nearest header line at or above line_position, for example
            "=== Session 12 | 2023/05/20 (Sat) 02:21 ===". "" if there is none.

    Example:
        lines = ["=== Session 1 | 8 May ===", "[turn 0 | ...] Hi", "[turn 1 | ...] Hello"]
        find_session_header_above(lines, 2)  ->  "=== Session 1 | 8 May ==="
    """
    position = line_position
    while position >= 0:
        if history_lines[position].startswith(SESSION_HEADER_START):
            return history_lines[position]
        position = position - 1
    return ""


def cut_line_to_its_end(line, number_of_characters):
    """Keep only the last characters of a line, marking that the start was cut.

    Used only when even the newest single line is longer than the whole room.

    Args:
        line (str): The line to cut.
        number_of_characters (int): How many characters to keep. 0 or more.

    Returns:
        str: "[...] " followed by the end of the line, or the whole line if it fits.

    Example:
        cut_line_to_its_end("[turn 9 | session 3 | user] a very long message", 12)
        ->  "[...] long message"
    """
    if len(line) <= number_of_characters:
        return line
    if number_of_characters <= 0:
        return ""
    return "[...] " + line[-number_of_characters:]


def choose_recent_history(history_text, character_budget):
    """Take the newest lines of the history that fit in a number of characters.

    Lines are taken from the end, one by one, until the next line would not fit.
    If the first kept line is not a session header, the header of its session is
    added on top (so the date of those turns is known).

    Args:
        history_text (str): The whole history (from build_history_text).
        character_budget (int): The most characters the chosen part may have.
            Must be 1 or more.

    Returns:
        tuple: (recent_history_text, number_of_lines)
            - recent_history_text (str): The newest part of the history, in its
              normal order (oldest kept line first).
            - number_of_lines (int): How many lines of the history were kept
              (a header added on top is counted too).

    Example:
        history = "=== Session 1 | 8 May ===\\n[turn 0 | session 1 | user] Hi\\n[turn 1 | session 1 | assistant] Hello"
        choose_recent_history(history, 40)
        ->  ("=== Session 1 | 8 May ===\\n[turn 1 | session 1 | assistant] Hello", 2)
        (turn 0 did not fit, but the session header is added on top)
    """
    history_lines = history_text.split("\n")

    # Walk from the newest line backwards, keeping lines while they fit.
    kept_lines_newest_first = []
    characters_used = 0
    first_kept_position = len(history_lines)

    position = len(history_lines) - 1
    while position >= 0:
        line = history_lines[position]
        line_size = len(line) + 1   # +1 for the line break

        if characters_used + line_size > character_budget:
            break

        kept_lines_newest_first.append(line)
        characters_used = characters_used + line_size
        first_kept_position = position
        position = position - 1

    # Even the newest line alone is too long: keep the end of it.
    if len(kept_lines_newest_first) == 0:
        newest_line = history_lines[-1]
        cut_line = cut_line_to_its_end(newest_line, character_budget - 10)
        return cut_line, 1

    # Put the kept lines back in their normal order (oldest first).
    kept_lines = list(reversed(kept_lines_newest_first))

    # Add the session header on top if the first kept line is in the middle of a session.
    first_kept_line = kept_lines[0]
    if not first_kept_line.startswith(SESSION_HEADER_START):
        header_line = find_session_header_above(history_lines, first_kept_position)
        if header_line != "":
            kept_lines.insert(0, header_line + " (earlier turns of this session are not shown)")

    recent_history_text = "\n".join(kept_lines)
    return recent_history_text, len(kept_lines)


# ------------------------------------------------------------------
# The plain model
# ------------------------------------------------------------------
class PlainModelReference:
    """The main model alone: recent history in, one answer out, no search.

    Attributes:
        groq_client (GroqClient): Sends the call (with automatic key switching).
        max_input_tokens (int): The input-size budget, the same as the harness has.
        show_steps (bool): Whether to print one line per question about the call.

    Example:
        plain_model = PlainModelReference(groq_client, max_input_tokens=6000)
        result = plain_model.answer("What is my dog's name?", history_text)
        result.final_answer  ->  "Max"
    """

    def __init__(self, groq_client, max_input_tokens=config.MAIN_MODEL_MAX_INPUT_TOKENS, show_steps=True):
        """Get the plain model ready.

        Args:
            groq_client (GroqClient): The shared Groq client of the run.
            max_input_tokens (int): The most tokens one request may hold. Must be
                bigger than the instructions plus the question (a few hundred tokens).
                Default: config.MAIN_MODEL_MAX_INPUT_TOKENS (6,000).
            show_steps (bool): If True, print one line per question. Default: True.

        Example:
            plain_model = PlainModelReference(groq_client)
        """
        self.groq_client = groq_client
        self.max_input_tokens = max_input_tokens
        self.show_steps = show_steps

    def print_step(self, message):
        """Print one line without breaking the progress bar (only if show_steps is True).

        Args:
            message (str): The text to print.

        Returns:
            None.

        Example:
            self.print_step("plain model: 5,412 tokens in, answer received")
        """
        if self.show_steps:
            tqdm.write(message)

    def find_character_budget(self, question):
        """Work out how many characters of history fit in the input-size budget.

        Room for history = budget - instructions - question - safety margin, in tokens,
        then turned into characters with config.CHARACTERS_PER_TOKEN_ESTIMATE
        (3 characters per token: careful, so the request rarely goes over).

        Args:
            question (str): The question (with its date).

        Returns:
            int: The most characters of history that may be sent. At least 1.

        Example:
            With a 6,000-token budget and about 150 tokens of instructions and question:
            (6,000 - 150 - 200) * 3  ->  16,950 characters
        """
        empty_user_message = PLAIN_MODEL_USER_MESSAGE_TEMPLATE.format(recent_history="", question=question)
        fixed_tokens = estimate_text_tokens(PLAIN_MODEL_SYSTEM_PROMPT) + estimate_text_tokens(empty_user_message)

        room_in_tokens = self.max_input_tokens - fixed_tokens - config.PLAIN_MODEL_SAFETY_TOKENS
        room_in_characters = room_in_tokens * config.CHARACTERS_PER_TOKEN_ESTIMATE

        if room_in_characters < 1:
            room_in_characters = 1
        return room_in_characters

    def build_messages(self, question, recent_history_text):
        """Build the two messages sent to the main model.

        Args:
            question (str): The question (with its date).
            recent_history_text (str): The newest part of the history.

        Returns:
            list of dict: The system message and the user message.

        Example:
            messages = self.build_messages("What is my dog's name?", "[turn 41 | ...] My dog Max ...")
            messages[1]["content"]  ->  "Most recent part of the conversation: ... Question: What is my dog's name?"
        """
        user_message = PLAIN_MODEL_USER_MESSAGE_TEMPLATE.format(
            recent_history=recent_history_text,
            question=question,
        )
        return make_messages(PLAIN_MODEL_SYSTEM_PROMPT, user_message)

    def answer(self, question, history_text):
        """Answer one question from the most recent part of the history, in one call.

        Args:
            question (str): The question (with its date, see build_question_text).
            history_text (str): The WHOLE history text (from build_history_text).
                Only its newest part is sent.

        Returns:
            PlainModelResult: The answer and its numbers. Its status is "error" if Groq
                refused the request as too large even after making it smaller
                config.PLAIN_MODEL_MAX_SHRINK_ATTEMPTS times.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up (the caller saves and stops).

        Example:
            result = plain_model.answer("What is my dog's name? (Today's date: 2023/05/30)", history_text)
            result.status        ->  "answered"
            result.final_answer  ->  "Max"
        """
        start_time = time.time()
        character_budget = self.find_character_budget(question)
        number_of_shrinks = 0
        last_error_message = ""

        # Try the call; if Groq says it is too large, make the history smaller and try again.
        while number_of_shrinks <= config.PLAIN_MODEL_MAX_SHRINK_ATTEMPTS:
            recent_history_text, number_of_lines = choose_recent_history(history_text, character_budget)
            messages = self.build_messages(question, recent_history_text)

            try:
                reply = self.groq_client.ask_main_model(messages)
            except RequestTooLargeError as error:
                last_error_message = str(error)
                number_of_shrinks = number_of_shrinks + 1
                character_budget = int(character_budget * config.PLAIN_MODEL_SHRINK_FACTOR)
                self.print_step(
                    f"    plain model: request too large, trying again with "
                    f"{character_budget:,} characters of history (attempt {number_of_shrinks})"
                )
                continue

            # The call worked: build the result.
            final_answer = reply.text.strip()
            status = "answered"
            if final_answer == "":
                status = "no_answer"

            shown_percent = 100.0 * len(recent_history_text) / max(len(history_text), 1)
            self.print_step(
                f"    plain model: {reply.prompt_tokens:,} tokens in | {reply.completion_tokens:,} tokens out | "
                f"{shown_percent:.1f}% of the history shown"
            )

            result = PlainModelResult(
                question=question,
                final_answer=final_answer,
                status=status,
                number_of_loops=0,
                number_of_main_calls=1,
                number_of_code_errors=0,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                largest_input_tokens=reply.prompt_tokens,
                seconds_taken=time.time() - start_time,
                thinking_text=reply.thinking_text,
                history_characters_total=len(history_text),
                history_characters_shown=len(recent_history_text),
                history_lines_shown=number_of_lines,
                number_of_shrinks=number_of_shrinks,
                shown_history_text=recent_history_text,
            )
            return result

        # Every attempt was refused as too large.
        result = PlainModelResult(
            question=question,
            final_answer="",
            status="error",
            number_of_loops=0,
            number_of_main_calls=0,
            number_of_code_errors=0,
            prompt_tokens=0,
            completion_tokens=0,
            largest_input_tokens=0,
            seconds_taken=time.time() - start_time,
            history_characters_total=len(history_text),
            number_of_shrinks=number_of_shrinks,
            error_message=last_error_message,
        )
        return result


# ------------------------------------------------------------------
# Records and logs
# ------------------------------------------------------------------
def add_plain_model_fields(record, plain_result):
    """Add the plain model's own numbers to a question record.

    The record itself is built by harness.measurements.build_question_record (the
    same six measurements as the harness). This adds what only the plain model has.

    Args:
        record (dict): The question record. It is changed in place.
        plain_result (PlainModelResult): The plain model's result for the question.

    Returns:
        dict: The same record, with four more keys:
            history_characters_shown, history_lines_shown, share_of_history_shown_percent,
            number_of_shrinks.

    Example:
        record = add_plain_model_fields(record, plain_result)
        record["share_of_history_shown_percent"]  ->  4.6
    """
    share_shown = 100.0 * plain_result.history_characters_shown / max(plain_result.history_characters_total, 1)
    record["history_characters_shown"] = plain_result.history_characters_shown
    record["history_lines_shown"] = plain_result.history_lines_shown
    record["share_of_history_shown_percent"] = round(share_shown, 2)
    record["number_of_shrinks"] = plain_result.number_of_shrinks
    return record


def save_plain_model_log(run_name, question_id, plain_result, extra_information):
    """Save a readable log (.txt) and a full record (.json) of one plain-model question.

    The files go in the same place as the harness logs: results/logs/<run name>/.

    Args:
        run_name (str): The run's name (made safe for a folder name).
        question_id (str): The question's id (made safe for a file name).
        plain_result (PlainModelResult): The plain model's result.
        extra_information (dict): Extra details to show at the top, for example
            {"Correct answer": "Max", "Judge says": "correct"}. Values must be text,
            numbers or True/False.

    Returns:
        tuple: (text_path, record_path), the two Path values written.

    Example:
        text_path, record_path = save_plain_model_log("phase1_baseline_plain_model_longmemeval_s_dev_run1",
                                                      "gpt4_2655b836", plain_result, {"Correct answer": "Max"})
        config.show_path(text_path)
        ->  "results/logs/phase1_baseline_plain_model_longmemeval_s_dev_run1/gpt4_2655b836.txt"
    """
    run_folder = config.LOGS_FOLDER / make_safe_file_name(run_name)
    run_folder.mkdir(parents=True, exist_ok=True)
    file_name = make_safe_file_name(question_id)
    saved_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # File 1: the readable log.
    shown_lines = plain_result.shown_history_text.split("\n")
    lines = []
    lines.append("=" * 78)
    lines.append(f"Plain model reference | question {question_id} | saved {saved_at}")
    lines.append("=" * 78)
    lines.append(f"Question       : {plain_result.question}")
    for name in extra_information:
        lines.append(f"{name:<15}: {extra_information[name]}")
    lines.append(f"Model answer   : {plain_result.final_answer}")
    lines.append(f"Status         : {plain_result.status}")
    lines.append("")
    lines.append(
        f"History shown  : {plain_result.history_characters_shown:,} of "
        f"{plain_result.history_characters_total:,} characters, {plain_result.history_lines_shown} lines"
    )
    lines.append(f"Tokens         : {plain_result.prompt_tokens:,} in | {plain_result.completion_tokens:,} out")
    lines.append(f"Seconds        : {plain_result.seconds_taken:.1f}")
    lines.append(f"Made smaller   : {plain_result.number_of_shrinks} time(s)")
    if plain_result.error_message != "":
        lines.append(f"Error          : {plain_result.error_message}")
    lines.append("")
    lines.append("First 5 lines of the history shown (the full text is in the .json file):")
    for line in shown_lines[:5]:
        lines.append(f"    {line[:150]}")
    if plain_result.thinking_text != "":
        lines.append("")
        lines.append(f"Thinking ({len(plain_result.thinking_text):,} characters):")
        lines.append(f"    {plain_result.thinking_text[:1500]}")

    text_path = run_folder / f"{file_name}.txt"
    with open(text_path, "w", encoding="utf-8") as text_file:
        text_file.write("\n".join(lines) + "\n")

    # File 2: the full record, with every field (including the full history shown).
    record_path = run_folder / f"{file_name}.json"
    full_record = {
        "question_id": question_id,
        "run_name": run_name,
        "saved_at": saved_at,
        "main_model": config.MAIN_MODEL_NAME,
        "extra_information": extra_information,
        "plain_model_result": asdict(plain_result),
    }
    with open(record_path, "w", encoding="utf-8") as record_file:
        json.dump(full_record, record_file, indent=2, ensure_ascii=False)

    return text_path, record_path


# ------------------------------------------------------------------
# A small look at what the plain model would see (no model calls)
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of the preview.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - benchmark (str): "longmemeval_s" or "locomo". Default: config.STAGE6_DEFAULT_BENCHMARK.
            - split (str): "dev" or "test". Default: config.DEFAULT_SPLIT.
            - number_of_questions (int): how many questions to preview. Default: 3.
            - max_input_tokens (int): the input-size budget. Default: config.MAIN_MODEL_MAX_INPUT_TOKENS.

    Example:
        python -m harness.plain_model --number-of-questions 5
    """
    parser = argparse.ArgumentParser(
        description="Show how much of each history the plain model reference would see (no model calls)."
    )
    parser.add_argument(
        "--benchmark",
        choices=config.BENCHMARK_NAMES,
        default=config.STAGE6_DEFAULT_BENCHMARK,
        help=f"Which benchmark (default: {config.STAGE6_DEFAULT_BENCHMARK}).",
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
        default=3,
        help="How many questions to preview (default: 3).",
    )
    parser.add_argument(
        "--max-input-tokens",
        type=int,
        default=config.MAIN_MODEL_MAX_INPUT_TOKENS,
        help=f"Input-size budget in tokens (default: {config.MAIN_MODEL_MAX_INPUT_TOKENS}).",
    )
    return parser.parse_args()


def main():
    """Print, for a few questions, how much history the plain model would see.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None.

    Example:
        python -m harness.plain_model
        prints lines such as
            gpt4_2655b836    history 512,340 characters | shown 16,950 (3.3%) | 61 lines
    """
    arguments = parse_arguments()
    sample = load_question_sample(arguments.benchmark, arguments.split, arguments.number_of_questions, config.RANDOM_SEED)

    # A plain model with no Groq client: only the history choice is used here.
    plain_model = PlainModelReference(groq_client=None, max_input_tokens=arguments.max_input_tokens, show_steps=False)

    print("=" * 90)
    print(f"Plain model preview | {arguments.benchmark} {arguments.split} | budget "
          f"{arguments.max_input_tokens:,} tokens | no model calls")
    print("=" * 90)

    for conversation, question in sample:
        question_text = build_question_text(question)
        history_text = build_history_text(conversation)
        character_budget = plain_model.find_character_budget(question_text)
        recent_history_text, number_of_lines = choose_recent_history(history_text, character_budget)
        shown_percent = 100.0 * len(recent_history_text) / max(len(history_text), 1)
        print(
            f"  {question['question_id']:<18} history {len(history_text):>9,} characters | "
            f"shown {len(recent_history_text):>7,} ({shown_percent:4.1f}%) | {number_of_lines} lines"
        )

    # Show the start of the last preview, so you can see the header on top.
    if len(sample) > 0:
        print()
        print("Start of the last history shown:")
        print("-" * 90)
        for line in recent_history_text.split("\n")[:4]:
            print(f"  {line[:120]}")
        print("-" * 90)


if __name__ == "__main__":
    main()
