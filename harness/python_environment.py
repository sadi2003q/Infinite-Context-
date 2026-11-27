"""
The Python environment of the Recursive Language Model.

The big idea: the long conversation is NOT put into the main model's input.
Instead it is stored here, as a Python variable called `context`. The main model
only gets a short description of it (type, length, a small preview). To read it,
the model writes Python code, for example:

    print(len(context))
    print(context[:500])
    for line in context.split("\\n"):
        if "secret number" in line:
            print(line)

This file runs that code and sends back what it printed. The output is cut to a
fixed size, so the model's input stays small even when the context is huge.

What this file does:
- Keeps one shared set of variables, so variables made in one run stay for the next.
- Runs the model's code and catches everything it prints.
- Shows the value of the last line, like a notebook does (so `len(context)` alone works).
- Turns errors into one short line the model can fix, for example:
      Error on line 2: NameError: name 'contxt' is not defined
- Stops code that runs longer than the time limit.
- Cuts long output and says how much was cut.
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


# The name used for the model's code in error messages and tracebacks.
MODEL_CODE_FILE_NAME = "<model code>"


# ------------------------------------------------------------------
# The result of one code run
# ------------------------------------------------------------------
@dataclass
class CodeResult:
    """What happened when one piece of model code was run."""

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
    """Raised inside the model's code when it runs past the time limit."""


def stop_code_at_time_limit(signal_number, stack_frame):
    """Called by the operating system's alarm when time runs out."""
    raise CodeTimeLimitError()


def time_limit_is_supported():
    """The alarm signal works on Mac and Linux (our machines)."""
    return hasattr(signal, "SIGALRM")


# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
def cut_output(full_output, maximum_characters):
    """Keep the start of the output, and say how much was cut. Returns (text, was_cut)."""
    if len(full_output) <= maximum_characters:
        return full_output, False

    kept_part = full_output[:maximum_characters]
    number_cut = len(full_output) - maximum_characters
    note = f"\n... [output cut: {number_cut:,} more characters not shown]"
    return kept_part + note, True


def make_short_error_message(error):
    """Turn an error into one short line, with the line number in the model's code.

    Example: "Error on line 2: NameError: name 'contxt' is not defined"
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
    """Split the code into (all lines except a last expression, the last expression).

    Example: for "x = 5\\nx + 1", the last expression is "x + 1".
    Its value is printed afterwards, the way a notebook shows it.
    If the last line is not an expression (for example "x = 5"), it returns None for it.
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
    """Holds the context as a variable and runs the model's code."""

    def __init__(
        self,
        context,
        output_max_characters=config.CODE_OUTPUT_MAX_CHARACTERS,
        time_limit_seconds=config.CODE_TIME_LIMIT_SECONDS,
    ):
        """Store the context in a fresh set of variables.

        context: the long text (or list, or dictionary) the model will search.
        """
        self.output_max_characters = output_max_characters
        self.time_limit_seconds = time_limit_seconds
        self.number_of_runs = 0

        # One shared set of variables for every run. `context` is the only one at the start.
        self.variables = {
            "__builtins__": builtins,
            "context": context,
        }

        # Names that the harness added (not made by the model). Used when listing variables.
        self.harness_names = {"__builtins__", "context"}

    # -------------------------------------------------- adding functions
    def add_function(self, name, function):
        """Make a function available to the model's code under the given name."""
        self.variables[name] = function
        self.harness_names.add(name)

    # -------------------------------------------------- describing the context
    def describe_context(self):
        """Return a short description of the context, for the main model's input.

        Example:
            The variable `context` is a str with 1,234,567 characters.
            It starts with: "[turn 0 | session 1 | Caroline] Hey Mel! ..."
        """
        context = self.variables["context"]
        preview_length = config.CONTEXT_PREVIEW_CHARACTERS

        if isinstance(context, str):
            preview = context[:preview_length].replace("\n", " ")
            return (
                f"The variable `context` is a str with {len(context):,} characters.\n"
                f"It starts with: \"{preview}...\""
            )

        if isinstance(context, list):
            total_characters = 0
            for item in context:
                total_characters = total_characters + len(str(item))
            first_item_preview = ""
            if len(context) > 0:
                first_item_preview = str(context[0])[:preview_length].replace("\n", " ")
            return (
                f"The variable `context` is a list with {len(context):,} items "
                f"({total_characters:,} characters in total).\n"
                f"The first item is: \"{first_item_preview}...\""
            )

        if isinstance(context, dict):
            key_names = list(context.keys())[:10]
            return (
                f"The variable `context` is a dict with {len(context):,} keys.\n"
                f"The first keys are: {key_names}"
            )

        return f"The variable `context` is a {type(context).__name__}."

    # -------------------------------------------------- running code
    def run_code(self, code_text):
        """Run one piece of model code and return a CodeResult."""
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
        """Start the alarm that stops code running past the time limit."""
        if time_limit_is_supported():
            signal.signal(signal.SIGALRM, stop_code_at_time_limit)
            signal.alarm(self.time_limit_seconds)

    def stop_time_limit(self):
        """Switch the alarm off after the code finished."""
        if time_limit_is_supported():
            signal.alarm(0)

    # -------------------------------------------------- reading variables
    def get_variable_as_text(self, variable_name):
        """Return (found, text) for a variable the model made.

        Used when the model ends with FINAL_VAR(name): its answer is in a variable.
        """
        if variable_name not in self.variables:
            return False, ""
        return True, str(self.variables[variable_name])

    def list_model_variables(self):
        """Return the names of the variables the model made itself (not the harness ones)."""
        model_variable_names = []
        for name in self.variables:
            if name not in self.harness_names:
                model_variable_names.append(name)
        return model_variable_names


# ------------------------------------------------------------------
# A small demonstration (no model calls)
# ------------------------------------------------------------------
def run_demonstration():
    """Show, step by step, what the environment does with different kinds of code."""
    # A small made-up context with one hidden sentence (the "needle").
    lines = []
    for line_number in range(1, 2001):
        lines.append(f"Line {line_number}: the weather was fine and nothing happened.")
    lines[1234] = "Line 1235: The secret number is 4721."
    small_context = "\n".join(lines)

    environment = PythonEnvironment(small_context, time_limit_seconds=2)

    # Each example: (what it shows, the code the model might write)
    examples = [
        ("The context description the main model gets", None),
        ("Print something", "print(len(context))"),
        ("Last line is shown like a notebook", "context_lines = context.split('\\n')\nlen(context_lines)"),
        ("Variables stay between runs", "context_lines[1234]"),
        ("Search for the needle", "for line in context_lines:\n    if 'secret' in line:\n        print(line)"),
        ("Long output is cut", "print(context)"),
        ("An error becomes one short line", "print(contxt[:10])"),
        ("A syntax error", "for line in context_lines\n    print(line)"),
        ("Code that runs too long is stopped (limit 2 s here)", "while True:\n    pass"),
        ("Code that prints nothing", "answer = 4721"),
    ]

    print("=" * 70)
    print("Python environment demonstration | no model calls")
    print("=" * 70)

    for example_number, (title, code_text) in enumerate(examples, start=1):
        print()
        print(f"[{example_number}/{len(examples)}] {title}")
        print("-" * 70)

        if code_text is None:
            print(environment.describe_context())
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
    found, answer_text = environment.get_variable_as_text("answer")
    print(f"FINAL_VAR(answer) would give: {answer_text if found else '(not found)'}")


if __name__ == "__main__":
    run_demonstration()
