"""
The Python environment of the memory harness.

The big idea (borrowed from the Recursive Language Model method): the long
conversation is NOT put into the main model's input. Instead it is stored here,
as a Python variable called `conversation_history`. The main model only gets a
short description of it (type, length, a small preview). To read it, the model
writes Python code, for example:

    print(len(conversation_history))
    print(conversation_history[:500])
    for line in conversation_history.split("\\n"):
        if "secret number" in line:
            print(line)

This file runs that code and sends back what it printed. The output is cut to a
fixed size, so the model's input stays small even when the history is huge.

When the model knows the answer, it calls the function `submit_answer(...)` from
its code. It can pass text or a variable:

    submit_answer("Max")
    submit_answer(total_count)

What this file does:
- Keeps one shared set of variables, so variables made in one run stay for the next.
- Runs the model's code and catches everything it prints.
- Shows the value of the last line, like a notebook does
  (so `len(conversation_history)` alone works).
- Turns errors into one short line the model can fix, for example:
      Error on line 2: NameError: name 'conversation_histry' is not defined
- Stops code that runs longer than the time limit.
- Cuts long output and says how much was cut.
- Gives the model the `submit_answer(...)` function and remembers the answer.
- Lets other files add functions the model can call (for example, in Stage 3,
  a function that sends a chunk of text to the helper model).

To see it working without any model calls, run:

    python -m harness.python_environment
"""

import ast
import builtins
import io
import signal
import time
from contextlib import redirect_stderr
from contextlib import redirect_stdout
from dataclasses import dataclass
import traceback

import config
from harness.groq_client import AllKeysUsedUpError


# The name used for the model's code in error messages and tracebacks.
MODEL_CODE_FILE_NAME = "<model code>"

# The name of the variable that holds the long history inside the environment.
HISTORY_VARIABLE_NAME = "conversation_history"

# The name of the function the model calls to give its final answer.
ANSWER_FUNCTION_NAME = "submit_answer"


# ------------------------------------------------------------------
# The result of one code run
# ------------------------------------------------------------------
@dataclass
class CodeResult:
    """What happened when one piece of model code was run.

    Attributes:
        output_text (str): What the model sees: everything printed, plus a short
            error line if there was an error, cut to the maximum size.
        full_output_length (int): Length of the full output before cutting.
        was_cut (bool): True if the output was longer than the maximum and was cut.
        had_error (bool): True if the code raised an error or ran too long.
        timed_out (bool): True if the code ran past the time limit.
        seconds_taken (float): How long the run took.

    Example:
        CodeResult(output_text="106876", full_output_length=6, was_cut=False,
                   had_error=False, timed_out=False, seconds_taken=0.01)
    """

    output_text: str          # what the model sees (cut to the maximum size)
    full_output_length: int   # length of the full output before cutting
    was_cut: bool             # True if the output was cut
    had_error: bool           # True if the code raised an error
    timed_out: bool           # True if the code ran past the time limit
    seconds_taken: float      # how long the run took


# ------------------------------------------------------------------
# Time limit
# ------------------------------------------------------------------
class CodeTimeLimitError(Exception):
    """Raised inside the model's code when it runs past the time limit.

    It is caught by PythonEnvironment.run_code and never reaches the caller.

    Example:
        The model writes "while True: pass". After the time limit, this error
        stops the loop, and the model sees:
            Error: the code ran longer than 60 seconds and was stopped.
    """


def stop_code_at_time_limit(signal_number, stack_frame):
    """Stop the running code by raising CodeTimeLimitError.

    The operating system's alarm calls this function when the time limit is
    reached. Its two parameters are given by the operating system.

    Args:
        signal_number (int): The number of the signal (the alarm signal).
        stack_frame (frame): Where the program was when the alarm rang. Not used.

    Raises:
        CodeTimeLimitError: Always.

    Example:
        signal.signal(signal.SIGALRM, stop_code_at_time_limit)
        signal.alarm(60)    # after 60 seconds this function is called
    """
    raise CodeTimeLimitError()


def time_limit_is_supported():
    """Check whether the alarm signal that enforces the time limit exists on this machine.

    It exists on Mac and Linux. Without it, code runs without a time limit.

    Args:
        None.

    Returns:
        bool: True if the time limit can be used.

    Example:
        time_limit_is_supported() gives True on a Mac or on Ubuntu.
    """
    return hasattr(signal, "SIGALRM")


def pause_time_limit():
    """Pause the time limit of the running code, and return the seconds that were left.

    Used by ask_helper(...): waiting for the helper model (and for Groq limits) is
    not the main model's code being slow, so that time should not count.
    Call resume_time_limit(...) with the returned value when the wait is over.

    Args:
        None.

    Returns:
        int: The whole seconds that were left on the time limit. 0 if no time limit
            was running (for example when ask_helper is called outside the environment)
            or the alarm signal does not exist on this machine.

    Example:
        remaining_seconds = pause_time_limit()     # for example 52
        reply = groq_client.ask_helper_model(messages)
        resume_time_limit(remaining_seconds)       # the limit goes on with 52 s left
    """
    if not time_limit_is_supported():
        return 0
    remaining_seconds = signal.alarm(0)
    return remaining_seconds


def resume_time_limit(remaining_seconds):
    """Start the time limit again with the seconds that were left when it was paused.

    Args:
        remaining_seconds (int): The value returned by pause_time_limit(). If it is 0,
            nothing is started (no time limit was running before the pause).

    Returns:
        None.

    Example:
        resume_time_limit(52)   # the running code may now take 52 more seconds
    """
    if not time_limit_is_supported():
        return
    if remaining_seconds > 0:
        signal.alarm(remaining_seconds)


# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
def cut_output(full_output, maximum_characters):
    """Keep the start of a long output, and add a note saying how much was cut.

    Args:
        full_output (str): Everything the code printed.
        maximum_characters (int): The largest number of characters to keep.
            Must be 1 or more.

    Returns:
        tuple: Two values.
            - output_text (str): the output, or its first maximum_characters
              characters followed by "... [output cut: N more characters not shown]".
            - was_cut (bool): True if anything was cut.

    Example:
        cut_output("abcdefghij", 4) gives
            ("abcd\\n... [output cut: 6 more characters not shown]", True)
    """
    if len(full_output) <= maximum_characters:
        return full_output, False

    kept_part = full_output[:maximum_characters]
    number_cut = len(full_output) - maximum_characters
    note = f"\n... [output cut: {number_cut:,} more characters not shown]"
    return kept_part + note, True


def make_short_error_message(error):
    """Turn an error into one short line, with the line number in the model's code.

    The line number comes from the model's code only, never from this file, so
    the model knows exactly which of its lines to fix.

    Args:
        error (BaseException): The error raised while running the model's code.

    Returns:
        str: For example
            "Error on line 2: NameError: name 'conversation_histry' is not defined".
            If no line in the model's code is found, the line number is left out.

    Example:
        For model code whose line 2 is print(conversation_histry), this gives
            "Error on line 2: NameError: name 'conversation_histry' is not defined"
    """
    error_type_name = type(error).__name__
    error_text = str(error)

    # A syntax error carries its own line number.
    if isinstance(error, SyntaxError):
        return f"Error on line {error.lineno}: SyntaxError: {error.msg}"

    # For other errors, find the last line of the MODEL's code in the traceback.
    line_number = None
    for frame in traceback.extract_tb(error.__traceback__):
        if frame.filename == MODEL_CODE_FILE_NAME:
            line_number = frame.lineno

    if line_number is None:
        return f"Error: {error_type_name}: {error_text}"
    return f"Error on line {line_number}: {error_type_name}: {error_text}"


def split_last_expression(code_text):
    """Prepare the model's code to run, keeping its last line apart if it is a value.

    If the last line is an expression (for example "len(conversation_history)"),
    its value is printed after the run, the way a notebook shows it. If the last
    line is not an expression (for example "x = 5"), nothing extra is printed.

    Args:
        code_text (str): The Python code written by the model.

    Returns:
        tuple: Two compiled code objects.
            - statements_code: every line except a last expression.
            - last_expression_code: the last expression, or None if there is none.

    Raises:
        SyntaxError: If the code cannot be read as Python (for example a missing ":").

    Example:
        split_last_expression("x = 5\\nx + 1") gives the compiled "x = 5" and the
        compiled "x + 1" (whose value, 6, is then printed).
    """
    syntax_tree = ast.parse(code_text, filename=MODEL_CODE_FILE_NAME)

    last_expression = None
    if len(syntax_tree.body) > 0 and isinstance(syntax_tree.body[-1], ast.Expr):
        last_statement = syntax_tree.body.pop()
        last_expression = ast.Expression(body=last_statement.value)

    statements_code = compile(syntax_tree, MODEL_CODE_FILE_NAME, "exec")

    last_expression_code = None
    if last_expression is not None:
        last_expression_code = compile(last_expression, MODEL_CODE_FILE_NAME, "eval")

    return statements_code, last_expression_code


# ------------------------------------------------------------------
# The environment
# ------------------------------------------------------------------
class PythonEnvironment:
    """Holds the history as a Python variable and runs the model's code on it.

    All runs share one set of variables, so a variable made in one run is still
    there in the next run.

    Attributes:
        output_max_characters (int): The most characters of output the model sees
            from one run.
        time_limit_seconds (int): The longest one run may take.
        number_of_runs (int): How many pieces of code have been run so far.
        variables (dict): The shared variables. Starts with "conversation_history"
            and the "submit_answer" function.
        harness_names (set of str): Names added by the harness (not the model),
            such as "conversation_history", "submit_answer" and functions added
            with add_function.
        answer_was_submitted (bool): True once the model has called submit_answer(...).
        submitted_answer (str): The answer the model submitted ("" until then).

    Example:
        environment = PythonEnvironment("Line 1: hello\\nLine 2: The secret number is 4721.")
        result = environment.run_code("print(len(conversation_history))")
        result.output_text   ->  "44\\n"
        environment.run_code("submit_answer(4721)")
        environment.get_submitted_answer()   ->  (True, "4721")
    """

    def __init__(
        self,
        conversation_history,
        output_max_characters=config.CODE_OUTPUT_MAX_CHARACTERS,
        time_limit_seconds=config.CODE_TIME_LIMIT_SECONDS,
    ):
        """Store the history in a fresh set of variables and add submit_answer(...).

        Args:
            conversation_history (str, list or dict): The long text (or list, or
                dictionary) the model will search. It is stored as the variable
                `conversation_history`.
            output_max_characters (int): The most characters of output the model sees
                from one run. Must be 1 or more. Default:
                config.CODE_OUTPUT_MAX_CHARACTERS.
            time_limit_seconds (int): The longest one run may take, in whole seconds.
                Must be 1 or more. Default: config.CODE_TIME_LIMIT_SECONDS.

        Example:
            environment = PythonEnvironment(long_text, output_max_characters=1000)
        """
        self.output_max_characters = output_max_characters
        self.time_limit_seconds = time_limit_seconds
        self.number_of_runs = 0

        # Nothing has been submitted yet.
        self.answer_was_submitted = False
        self.submitted_answer = ""

        # One shared set of variables for every run.
        # At the start it holds the history and the submit_answer(...) function.
        self.variables = {
            "__builtins__": builtins,
            HISTORY_VARIABLE_NAME: conversation_history,
            ANSWER_FUNCTION_NAME: self.receive_submitted_answer,
        }

        # Names that the harness added (not made by the model). Used when listing variables.
        self.harness_names = {"__builtins__", HISTORY_VARIABLE_NAME, ANSWER_FUNCTION_NAME}

    # -------------------------------------------------- adding functions
    def add_function(self, name, function):
        """Make a function available to the model's code under a given name.

        Used in Stage 3 to give the model a function that sends a chunk of text to
        the helper model.

        Args:
            name (str): The name the model will use. Must be a valid Python name and
                should not be "conversation_history" or "submit_answer".
            function (callable): The function to add.

        Returns:
            None.

        Example:
            environment.add_function("ask_helper", ask_helper_function)
            The model can then write:
                ask_helper("Who is mentioned here?", conversation_history[:5000])
        """
        self.variables[name] = function
        self.harness_names.add(name)

    # -------------------------------------------------- the final answer
    def receive_submitted_answer(self, answer):
        """Store the model's final answer. The model calls this as submit_answer(...).

        Any value is accepted and turned into text, so the model can pass text,
        a number or a variable. If it is called more than once, the last call wins.

        Args:
            answer (any): The model's final answer, for example "Max", 4721,
                or a variable such as total_count.

        Returns:
            None. A short note is printed, so the model sees that it worked.

        Example:
            In the model's code:  submit_answer("Max")
            Afterwards:           environment.get_submitted_answer() gives (True, "Max")
        """
        self.submitted_answer = str(answer).strip()
        self.answer_was_submitted = True
        print(f"(answer submitted: {self.submitted_answer[:100]})")

    def get_submitted_answer(self):
        """Return the answer the model submitted with submit_answer(...), if any.

        Args:
            None.

        Returns:
            tuple: Two values.
                - found (bool): True if submit_answer(...) has been called.
                - answer (str): The submitted answer as text, or "" if none yet.

        Example:
            Before any submit_answer(...) call: (False, "")
            After submit_answer(4721):          (True, "4721")
        """
        return self.answer_was_submitted, self.submitted_answer

    # -------------------------------------------------- describing the history
    def describe_conversation_history(self):
        """Return a short description of the history, for the main model's input.

        It says the type and size of `conversation_history` and shows its first
        config.CONTEXT_PREVIEW_CHARACTERS characters. This is all the model gets to
        see of the history directly.

        Args:
            None.

        Returns:
            str: Two lines, for example
                The variable `conversation_history` is a str with 1,234,567 characters.
                It starts with: "[turn 0 | session 1 | Caroline] Hey Mel! ..."

        Example:
            environment = PythonEnvironment("Hello there")
            environment.describe_conversation_history() gives
                The variable `conversation_history` is a str with 11 characters.
                It starts with: "Hello there..."
        """
        conversation_history = self.variables[HISTORY_VARIABLE_NAME]
        preview_length = config.CONTEXT_PREVIEW_CHARACTERS

        if isinstance(conversation_history, str):
            preview = conversation_history[:preview_length].replace("\n", " ")
            return (
                f"The variable `{HISTORY_VARIABLE_NAME}` is a str with "
                f"{len(conversation_history):,} characters.\n"
                f"It starts with: \"{preview}...\""
            )

        if isinstance(conversation_history, list):
            total_characters = 0
            for item in conversation_history:
                total_characters = total_characters + len(str(item))
            first_item_preview = ""
            if len(conversation_history) > 0:
                first_item_preview = str(conversation_history[0])[:preview_length].replace("\n", " ")
            return (
                f"The variable `{HISTORY_VARIABLE_NAME}` is a list with "
                f"{len(conversation_history):,} items ({total_characters:,} characters in total).\n"
                f"The first item is: \"{first_item_preview}...\""
            )

        if isinstance(conversation_history, dict):
            key_names = list(conversation_history.keys())[:10]
            return (
                f"The variable `{HISTORY_VARIABLE_NAME}` is a dict with "
                f"{len(conversation_history):,} keys.\n"
                f"The first keys are: {key_names}"
            )

        return f"The variable `{HISTORY_VARIABLE_NAME}` is a {type(conversation_history).__name__}."

    # -------------------------------------------------- running code
    def run_code(self, code_text):
        """Run one piece of model code and return what happened.

        Steps: check the code can be read, run it while catching everything it
        prints, show the value of a last expression, turn any error into one short
        line, stop it at the time limit, and cut long output. An error in the model's
        code never crashes the program; only Ctrl+C from you stops it.

        Args:
            code_text (str): The Python code written by the model.

        Returns:
            CodeResult: The output the model sees and details about the run. If
                nothing was printed, output_text is "(the code ran and printed nothing)".

        Raises:
            KeyboardInterrupt: If you press Ctrl+C while the code runs.
            AllKeysUsedUpError: If every Groq key runs out during a helper call made
                by the code. The run must save its progress and stop.

        Example:
            environment.run_code("x = 5\\nx + 1").output_text gives "6\\n"
        """
        self.number_of_runs = self.number_of_runs + 1
        start_time = time.time()

        output_buffer = io.StringIO()
        had_error = False
        timed_out = False
        error_message = ""

        # Step 1: check the code can be read (catches syntax errors before running).
        try:
            statements_code, last_expression_code = split_last_expression(code_text)
        except SyntaxError as error:
            statements_code = None
            last_expression_code = None
            had_error = True
            error_message = make_short_error_message(error)

        # Step 2: run the code, catching everything it prints.
        if statements_code is not None:
            self.start_time_limit()
            try:
                with redirect_stdout(output_buffer), redirect_stderr(output_buffer):
                    exec(statements_code, self.variables)

                    # Show the value of the last line, like a notebook.
                    if last_expression_code is not None:
                        last_value = eval(last_expression_code, self.variables)
                        if last_value is not None:
                            print(repr(last_value))

            except CodeTimeLimitError:
                had_error = True
                timed_out = True
                error_message = f"Error: the code ran longer than {self.time_limit_seconds} seconds and was stopped."

            except KeyboardInterrupt:
                # Ctrl+C from you must still stop the whole program.
                raise

            except AllKeysUsedUpError:
                # Every Groq key ran out during a helper call inside the model's code.
                # The whole run must stop and save its progress, so this is not
                # turned into an error message for the model.
                raise

            except BaseException as error:
                # Any other error in the model's code (including exit()) is reported, not crashed on.
                had_error = True
                error_message = make_short_error_message(error)

            finally:
                self.stop_time_limit()

        # Step 3: build the output the model will see.
        full_output = output_buffer.getvalue()
        if error_message != "":
            if full_output != "" and not full_output.endswith("\n"):
                full_output = full_output + "\n"
            full_output = full_output + error_message

        if full_output.strip() == "":
            full_output = "(the code ran and printed nothing)"

        output_text, was_cut = cut_output(full_output, self.output_max_characters)

        result = CodeResult(
            output_text=output_text,
            full_output_length=len(full_output),
            was_cut=was_cut,
            had_error=had_error,
            timed_out=timed_out,
            seconds_taken=time.time() - start_time,
        )
        return result

    def start_time_limit(self):
        """Start the alarm that stops code running past the time limit.

        Does nothing on machines without the alarm signal.

        Args:
            None.

        Returns:
            None.

        Example:
            self.start_time_limit()   # the alarm rings after self.time_limit_seconds
        """
        if time_limit_is_supported():
            signal.signal(signal.SIGALRM, stop_code_at_time_limit)
            signal.alarm(self.time_limit_seconds)

    def stop_time_limit(self):
        """Switch the alarm off after the code finished.

        Does nothing on machines without the alarm signal.

        Args:
            None.

        Returns:
            None.

        Example:
            self.stop_time_limit()    # the alarm will not ring any more
        """
        if time_limit_is_supported():
            signal.alarm(0)

    # -------------------------------------------------- listing variables
    def list_model_variables(self):
        """Return the names of the variables the model made itself.

        Names added by the harness (such as "conversation_history" and
        "submit_answer") are left out.

        Args:
            None.

        Returns:
            list of str: Variable names, in the order they were made.

        Example:
            After the model runs "lines = conversation_history.split('\\n')",
            this gives ["lines"]
        """
        model_variable_names = []
        for name in self.variables:
            if name not in self.harness_names:
                model_variable_names.append(name)
        return model_variable_names


# ------------------------------------------------------------------
# A small demonstration (no model calls)
# ------------------------------------------------------------------
def run_demonstration():
    """Show, step by step, what the environment does with different kinds of code.

    No model is used: the 11 pieces of code are written by hand as examples of
    what a model might write. The history is made up: 2,000 identical filler
    lines (the "haystack") with one different line hidden at line 1235 (the
    "needle"). The time limit is set to 2 seconds here.

    Args:
        None.

    Returns:
        None. Everything is printed to the terminal.

    Example:
        python -m harness.python_environment
        prints 11 numbered examples, then the variables the model made and the
        submitted answer.
    """
    # A small made-up history with one hidden sentence (the "needle").
    lines = []
    for line_number in range(1, 2001):
        lines.append(f"Line {line_number}: the weather was fine and nothing happened.")
    lines[1234] = "Line 1235: The secret number is 4721."
    small_history = "\n".join(lines)

    environment = PythonEnvironment(small_history, time_limit_seconds=2)

    # Each example: (what it shows, the code the model might write)
    examples = [
        ("The history description the main model gets", None),
        ("Print something", "print(len(conversation_history))"),
        ("Last line is shown like a notebook", "history_lines = conversation_history.split('\\n')\nlen(history_lines)"),
        ("Variables stay between runs", "history_lines[1234]"),
        ("Search for the needle", "for line in history_lines:\n    if 'secret' in line:\n        print(line)"),
        ("Long output is cut", "print(conversation_history)"),
        ("An error becomes one short line", "print(conversation_histry[:10])"),
        ("A syntax error", "for line in history_lines\n    print(line)"),
        ("Code that runs too long is stopped (limit 2 s here)", "while True:\n    pass"),
        ("Code that prints nothing", "answer = 4721"),
        ("Submitting the final answer from a variable", "submit_answer(answer)"),
    ]

    print("=" * 70)
    print("Python environment demonstration | no model calls")
    print("=" * 70)

    for example_number, (title, code_text) in enumerate(examples, start=1):
        print()
        print(f"[{example_number}/{len(examples)}] {title}")
        print("-" * 70)

        if code_text is None:
            print(environment.describe_conversation_history())
            continue

        print("Code:")
        for code_line in code_text.split("\n"):
            print(f"    {code_line}")

        result = environment.run_code(code_text)

        # Show only the first few lines of the output on screen.
        print("Output the model sees:")
        output_lines = result.output_text.split("\n")
        for output_line in output_lines[:6]:
            print(f"    {output_line}")
        if len(output_lines) > 6:
            print(f"    ... ({len(output_lines) - 6} more lines here, still within the size limit)")

        print(
            f"Error: {'yes' if result.had_error else 'no'} | "
            f"cut: {'yes' if result.was_cut else 'no'} | "
            f"full output: {result.full_output_length:,} characters | "
            f"time: {result.seconds_taken:.2f} s"
        )

    print()
    print("=" * 70)
    print(f"Variables the model made: {environment.list_model_variables()}")
    found, answer_text = environment.get_submitted_answer()
    print(f"Submitted answer: {answer_text if found else '(none)'}")


if __name__ == "__main__":
    run_demonstration()
