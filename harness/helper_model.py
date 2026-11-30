"""
The helper model calls of the memory harness (Phase 1, Stage 3).

The problem it solves:
    The main model can search the history with code (find a word, cut out a piece),
    but code cannot UNDERSTAND text. For a question such as
        "How many times does the user mention their dog?"
    the user may write "my dog", "Max", "my puppy" or "I took him for a walk".
    A word search misses most of these. The main model could understand them,
    but it can never read the whole history (it is far too long).

The solution (the helper-call idea comes from the Recursive Language Model
method; the names here are this project's own):
    The main model's code can call
        ask_helper(question, text)
    It sends one piece of text to the helper model (gpt-oss-20b), which reads it and
    answers the question in a few words. The main model only sees the short answer.

    Example of code the main model might write:
        sessions = conversation_history.split("=== Session")
        total = 0
        for session in sessions:
            reply = ask_helper("How many times is the user's dog mentioned? Reply with a number only.", session)
            total = total + int(reply)
        print(total)

Safety limits in this file:
    - At most config.HELPER_MAX_CALLS_PER_QUESTION helper calls per question.
      After that, ask_helper does NOT call Groq; it returns a message telling the
      main model to stop and answer. This protects the Groq keys: one loop over
      5,000 turns could otherwise make 5,000 calls for a single question.
    - At most config.HELPER_MAX_TEXT_CHARACTERS characters of text per call.
      Longer text is cut, and the answer says so, so the main model learns to
      send smaller pieces.
    - Time spent waiting for the helper model does not count towards the
      60-second time limit of the main model's code.

To see it working with a few real helper calls (no main model), run:

    python -m harness.helper_model \
        --max-calls 3
"""

import argparse
import time
from dataclasses import dataclass

from tqdm import tqdm

import config
from harness.groq_client import GroqClient
from harness.groq_client import RequestTooLargeError
from harness.groq_client import make_messages
from harness.python_environment import pause_time_limit
from harness.python_environment import resume_time_limit


# The name the main model uses to call the helper from its code.
HELPER_FUNCTION_NAME = "ask_helper"

# The answer the helper gives when the text does not hold the answer.
NOT_FOUND_TEXT = "NOT FOUND"

# The instructions given to the helper model on every call.
HELPER_SYSTEM_PROMPT = f"""You read a piece of text and answer one question about it.
Use only the text you are given. Do not guess.
Answer short and direct: a few words, a number, or a short list.
If the text does not contain the answer, reply exactly: {NOT_FOUND_TEXT}"""

# How the question and the text are put together for the helper model.
HELPER_USER_MESSAGE_TEMPLATE = """Question: {question}

Text:
{text}"""


# ------------------------------------------------------------------
# The record of one helper call
# ------------------------------------------------------------------
@dataclass
class HelperCallRecord:
    """One call to ask_helper(...), and what happened.

    Used for the step-by-step log, so you can see every helper call later.

    Attributes:
        call_number (int): Which ask_helper(...) call this was for the current question,
            counting from 1 (refused calls are counted too).
        loop_number (int): The main-model loop whose code made this call
            (max_loops + 1 for the last-chance reply; 0 if called outside the harness).
        question (str): The question the main model asked the helper.
        text_preview (str): The first 200 characters of the text (the full text is not kept).
        text_characters (int): Length of the full text the main model sent.
        characters_read (int): How many characters the helper actually read
            (smaller than text_characters if the text was cut).
        answer (str): What ask_helper returned to the main model.
        status (str): How the call ended. One of:
            "answered"       - the helper read the text and answered;
            "text_cut"       - the text was too long, so only its start was read;
            "limit_reached"  - no Groq call: the helper-call limit was already used up;
            "too_large"      - Groq refused the request as too large;
            "empty_question" - no Groq call: the question was empty.
        prompt_tokens (int): Tokens sent to the helper model (0 if no call was made).
        completion_tokens (int): Tokens the helper model wrote (0 if no call was made).
        seconds_taken (float): Time for this call, including any waiting for limits.

    Example:
        HelperCallRecord(call_number=3, loop_number=2, question="Is a dog mentioned? Reply yes or no.",
                         text_preview="[turn 40 | user] I took Max to the vet ...",
                         text_characters=1800, characters_read=1800, answer="yes",
                         status="answered", prompt_tokens=520, completion_tokens=12,
                         seconds_taken=0.8)
    """

    call_number: int
    loop_number: int
    question: str
    text_preview: str
    text_characters: int
    characters_read: int
    answer: str
    status: str
    prompt_tokens: int
    completion_tokens: int
    seconds_taken: float


# ------------------------------------------------------------------
# The helper
# ------------------------------------------------------------------
class HelperModel:
    """Gives the main model's code the function ask_helper(question, text), with limits.

    One object is made per experiment and reused for every question. Before each
    question, start_new_question() sets the call counter back to 0.

    Attributes:
        groq_client (GroqClient): The client used for every helper call.
        max_calls_per_question (int): The most helper calls for one question.
        max_text_characters (int): The most characters of text read in one call.
        show_calls (bool): Whether each call is printed in the terminal.
        number_of_attempts (int): Every ask_helper(...) call for the current question,
            including refused ones.
        number_of_calls (int): Helper calls made to Groq for the current question.
        number_of_refused_calls (int): Calls refused because the limit was reached.
        call_records (list of HelperCallRecord): Every call for the current question.
        current_loop_number (int): The main-model loop now running, set by the harness
            with set_loop_number(...), so every call record knows its loop.

    Example:
        groq_client = GroqClient()
        helper_model = HelperModel(groq_client, max_calls_per_question=40)
        helper_model.start_new_question()
        answer = helper_model.ask_helper("What is the dog's name?", "My dog Max hates rain.")
        answer   ->  "Max"
    """

    def __init__(
        self,
        groq_client,
        max_calls_per_question=config.HELPER_MAX_CALLS_PER_QUESTION,
        max_text_characters=config.HELPER_MAX_TEXT_CHARACTERS,
        show_calls=True,
    ):
        """Get ready to answer helper calls.

        Args:
            groq_client (GroqClient): A ready client. All helper calls go through it.
            max_calls_per_question (int): The most helper calls for one question.
                Must be 0 or more (0 means the helper is never called).
                Default: config.HELPER_MAX_CALLS_PER_QUESTION.
            max_text_characters (int): The most characters of text the helper reads
                in one call. Must be 1 or more. Default: config.HELPER_MAX_TEXT_CHARACTERS.
            show_calls (bool): Print one line per helper call. Default: True.

        Example:
            HelperModel(groq_client, max_calls_per_question=10, show_calls=False)
        """
        self.groq_client = groq_client
        self.max_calls_per_question = max_calls_per_question
        self.max_text_characters = max_text_characters
        self.show_calls = show_calls

        self.number_of_attempts = 0
        self.number_of_calls = 0
        self.number_of_refused_calls = 0
        self.call_records = []
        self.current_loop_number = 0

    # -------------------------------------------------- per question
    def start_new_question(self):
        """Set the counters back to zero before a new question.

        Every question gets its own full set of helper calls.

        Args:
            None.

        Returns:
            None.

        Example:
            helper_model.start_new_question()
            helper_model.number_of_calls   ->  0
        """
        self.number_of_attempts = 0
        self.number_of_calls = 0
        self.number_of_refused_calls = 0
        self.call_records = []
        self.current_loop_number = 0

    def set_loop_number(self, loop_number):
        """Remember which main-model loop is running, so each call record shows it.

        The harness calls this at the start of every loop. The step-by-step log uses
        it to show each helper call under the loop whose code made it.

        Args:
            loop_number (int): The loop now running, counting from 1
                (max_loops + 1 for the last-chance reply).

        Returns:
            None.

        Example:
            helper_model.set_loop_number(2)
            The next ask_helper(...) call is saved with loop_number 2.
        """
        self.current_loop_number = loop_number

    def count_tokens(self):
        """Add up the helper tokens used for the current question.

        Args:
            None.

        Returns:
            tuple: Two values.
                - prompt_tokens (int): Total tokens sent to the helper model.
                - completion_tokens (int): Total tokens the helper model wrote.

        Example:
            After two calls of 500 and 700 tokens in and 10 and 12 tokens out:
            helper_model.count_tokens()   ->  (1200, 22)
        """
        prompt_tokens = 0
        completion_tokens = 0
        for record in self.call_records:
            prompt_tokens = prompt_tokens + record.prompt_tokens
            completion_tokens = completion_tokens + record.completion_tokens
        return prompt_tokens, completion_tokens

    def describe_for_main_model(self):
        """Return the line that tells the main model how to use ask_helper(...).

        This line is added to the main model's instructions.

        Args:
            None.

        Returns:
            str: How to call the function, its limits, and a small example.

        Example:
            helper_model.describe_for_main_model() gives text that starts with
                ask_helper(question, text) -> str: sends `text` (at most 20,000 characters) ...
        """
        return (
            f"{HELPER_FUNCTION_NAME}(question, text) -> str: sends `text` "
            f"(at most {self.max_text_characters:,} characters) to a helper model that reads it "
            f"and answers `question` in a few words. It replies {NOT_FOUND_TEXT} if the text "
            f"does not hold the answer. Use it when you must UNDERSTAND text, not just find a word. "
            f"You have at most {self.max_calls_per_question} helper calls for this question, "
            f"so send large pieces of text, not one line at a time. Example: "
            f"{HELPER_FUNCTION_NAME}(\"How many times is the user's dog mentioned? "
            f"Reply with a number only.\", piece_of_history)"
        )

    # -------------------------------------------------- printing
    def print_call(self, record):
        """Print one short line about a helper call, without breaking a tqdm progress bar.

        Nothing is printed when show_calls is False.

        Args:
            record (HelperCallRecord): The call to describe.

        Returns:
            None.

        Example:
            Prints:      [helper 3/40] 1,800 chars read | answered | answer: yes | 0.8 s
        """
        if not self.show_calls:
            return
        short_answer = record.answer.replace("\n", " ")[:50]
        tqdm.write(
            f"        [helper {record.call_number}/{self.max_calls_per_question}] "
            f"{record.characters_read:,} chars read | {record.status} | "
            f"answer: {short_answer} | {record.seconds_taken:.1f} s"
        )

    # -------------------------------------------------- the function the main model calls
    def ask_helper(self, question, text):
        """Send one piece of text to the helper model and return its short answer.

        This is the function the main model calls from its code as
        ask_helper(question, text). It never raises an error for a normal problem
        (limit reached, text too long, empty question); it returns a message
        instead, so the main model can read it and change what it does.

        Args:
            question (str): What the helper should answer about the text. Should not
                be empty. Anything that is not text is turned into text.
            text (str): The piece of history to read. Anything that is not text
                (for example a list of turns) is turned into text. Only the first
                max_text_characters characters are read.

        Returns:
            str: The helper's short answer, NOT FOUND, or a message such as
                "HELPER LIMIT REACHED: ...". If the text was cut, a note is added
                at the end of the answer.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for the helper model.
                The whole run must stop then, so this error is not turned into a message.

        Example:
            ask_helper("What is the dog's name?", "My dog Max hates the rain.")  ->  "Max"
            ask_helper("What is the cat's name?", "My dog Max hates the rain.")  ->  "NOT FOUND"
            After all helper calls are used:
            ask_helper("...", "...")  ->  "HELPER LIMIT REACHED: you have used all 40 ..."
        """
        start_time = time.time()
        self.number_of_attempts = self.number_of_attempts + 1
        question = str(question).strip()
        text = str(text)

        # Check 1: an empty question cannot be answered. No Groq call.
        if question == "":
            answer = "HELPER ERROR: the question is empty. Call ask_helper(question, text) with a question."
            self.save_record(question, text, 0, answer, "empty_question", None, start_time)
            return answer

        # Check 2: the helper-call limit. No Groq call once it is used up.
        if self.number_of_calls >= self.max_calls_per_question:
            self.number_of_refused_calls = self.number_of_refused_calls + 1
            answer = (
                f"HELPER LIMIT REACHED: you have used all {self.max_calls_per_question} helper calls "
                f"for this question. Do not call {HELPER_FUNCTION_NAME} again. "
                f"Use what you have found so far and call submit_answer(...)."
            )
            self.save_record(question, text, 0, answer, "limit_reached", None, start_time)
            return answer

        # Check 3: cut text that is too long.
        text_was_cut = len(text) > self.max_text_characters
        text_to_read = text[:self.max_text_characters]

        # Ask the helper model. Its waiting time does not count towards the code's time limit.
        self.number_of_calls = self.number_of_calls + 1
        messages = make_messages(
            HELPER_SYSTEM_PROMPT,
            HELPER_USER_MESSAGE_TEMPLATE.format(question=question, text=text_to_read),
        )
        remaining_seconds = pause_time_limit()
        try:
            reply = self.groq_client.ask_helper_model(messages)
        except RequestTooLargeError:
            answer = "HELPER ERROR: the text was too large for the helper model. Send a smaller piece."
            self.save_record(question, text, len(text_to_read), answer, "too_large", None, start_time)
            return answer
        finally:
            resume_time_limit(remaining_seconds)

        # Build the answer the main model sees.
        answer = reply.text.strip()
        if answer == "":
            answer = "(the helper gave an empty answer)"

        status = "answered"
        if text_was_cut:
            status = "text_cut"
            answer = (
                f"{answer}\n[note: only the first {self.max_text_characters:,} of {len(text):,} "
                f"characters were read; send smaller pieces]"
            )

        self.save_record(question, text, len(text_to_read), answer, status, reply, start_time)
        return answer

    def save_record(self, question, text, characters_read, answer, status, reply, start_time):
        """Save the record of one helper call and print its line.

        Args:
            question (str): The question asked.
            text (str): The full text the main model sent (only its first 200
                characters are kept).
            characters_read (int): How many characters the helper read (0 if no call).
            answer (str): What ask_helper returns to the main model.
            status (str): How the call ended (see HelperCallRecord).
            reply (ModelReply or None): The Groq reply, or None if no Groq call was made.
            start_time (float): When the call started, from time.time().

        Returns:
            None.

        Example:
            self.save_record("Is a dog mentioned?", session_text, 1800, "yes", "answered", reply, start_time)
        """
        prompt_tokens = 0
        completion_tokens = 0
        if reply is not None:
            prompt_tokens = reply.prompt_tokens
            completion_tokens = reply.completion_tokens

        record = HelperCallRecord(
            call_number=self.number_of_attempts,
            loop_number=self.current_loop_number,
            question=question,
            text_preview=text[:200],
            text_characters=len(text),
            characters_read=characters_read,
            answer=answer,
            status=status,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            seconds_taken=time.time() - start_time,
        )
        self.call_records.append(record)
        self.print_call(record)


# ------------------------------------------------------------------
# A small demonstration with real helper calls (no main model)
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of the demonstration.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - max_calls (int): the helper-call limit for the demonstration. Default: 3,
              so the 4th call shows the limit message without using a key.
            - max_text_characters (int): the most characters read per call.
              Default: config.HELPER_MAX_TEXT_CHARACTERS.

    Example:
        python -m harness.helper_model --max-calls 3 --max-text-characters 20000
    """
    parser = argparse.ArgumentParser(description="Show what ask_helper(question, text) does, with real helper calls.")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=3,
        help="Helper-call limit for this demonstration (default: 3, so the 4th call is refused).",
    )
    parser.add_argument(
        "--max-text-characters",
        type=int,
        default=config.HELPER_MAX_TEXT_CHARACTERS,
        help=f"Most characters read per call (default: {config.HELPER_MAX_TEXT_CHARACTERS:,}).",
    )
    return parser.parse_args()


def main():
    """Make 4 helper calls by hand and show what the main model would get back each time.

    The 4 calls show: a normal answer, a NOT FOUND answer, a text that is too long
    and gets cut, and a call refused because the limit was reached. With the
    default limit of 3, only 3 real Groq calls are made.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Everything is printed to the terminal.

    Example:
        python -m harness.helper_model
        ends with a table of the 4 calls and the helper model's token usage.
    """
    arguments = parse_arguments()

    short_text = (
        "[turn 12 | user] My dog Max hates the rain, so our walks are short this week.\n"
        "[turn 13 | assistant] Poor Max! Maybe a raincoat would help.\n"
        "[turn 14 | user] Ha, I bought him one. He still refuses to go out."
    )

    # A text longer than the limit: the short text repeated many times.
    long_text_parts = []
    while len("\n".join(long_text_parts)) <= arguments.max_text_characters:
        long_text_parts.append(short_text)
    long_text = "\n".join(long_text_parts)

    # Each example: (what it shows, the question, the text)
    examples = [
        ("A normal answer", "What is the name of the user's dog?", short_text),
        ("The text does not hold the answer", "What is the name of the user's cat?", short_text),
        ("A text that is too long is cut", "Does the dog like the rain? Reply yes or no.", long_text),
        ("The limit is reached (no Groq call)", "What is the name of the user's dog?", short_text),
    ]

    print("=" * 78)
    print(
        f"Helper model demonstration | helper {config.HELPER_MODEL_NAME} | "
        f"limit {arguments.max_calls} calls | {arguments.max_text_characters:,} characters per call"
    )
    print("=" * 78)

    groq_client = GroqClient()
    helper_model = HelperModel(
        groq_client,
        max_calls_per_question=arguments.max_calls,
        max_text_characters=arguments.max_text_characters,
        show_calls=False,
    )
    helper_model.start_new_question()

    for example_number, (title, question, text) in enumerate(examples, start=1):
        print()
        print(f"[{example_number}/{len(examples)}] {title}")
        print("-" * 78)
        print(f"  Code      : ask_helper(\"{question}\", text)")
        print(f"  Text      : {len(text):,} characters")
        answer = helper_model.ask_helper(question, text)
        print("  Returned  :")
        for answer_line in answer.split("\n"):
            print(f"      {answer_line}")

    # A table of every call.
    print()
    print("=" * 78)
    print("Every helper call")
    print("=" * 78)
    print(f"  {'Call':>4} {'Status':<15} {'Chars sent':>11} {'Chars read':>11} {'Tokens in':>10} {'Seconds':>8}")
    print(f"  {'-' * 4} {'-' * 15} {'-' * 11} {'-' * 11} {'-' * 10} {'-' * 8}")
    for record in helper_model.call_records:
        print(
            f"  {record.call_number:>4} {record.status:<15} {record.text_characters:>11,} "
            f"{record.characters_read:>11,} {record.prompt_tokens:>10,} {record.seconds_taken:>8.1f}"
        )
    print()
    print(
        f"  Real helper calls: {helper_model.number_of_calls} | "
        f"refused by the limit: {helper_model.number_of_refused_calls}"
    )
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
