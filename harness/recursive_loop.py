"""
The main loop of the Recursive Language Model.

It joins the main model and the Python environment:

    1. The main model gets the question and a SHORT description of the context
       (never the context itself).
    2. The model writes Python code inside a ```repl block.
    3. The harness runs the code in the Python environment and sends back
       the (cut) output.
    4. Steps 2 and 3 repeat until the model gives its final answer with
           FINAL(your answer)          -> the answer written directly, or
           FINAL_VAR(variable_name)    -> the answer stored in a variable.
    5. If the model uses up all its loops, it is asked one last time for an answer.

Example of one run (what the model and the harness say to each other):

    Harness -> model : Question: what is the secret number?
                       The variable `context` is a str with 106,876 characters ...
    Model   -> code  : ```repl
                       for line in context.split("\\n"):
                           if "secret" in line:
                               print(line)
                       ```
    Harness -> model : Output of code block 1:
                       Line 1235: The secret number is 4721.
    Model   -> answer: FINAL(4721)

To try it on a small made-up context (uses a few real Groq calls):

    python -m harness.recursive_loop \
        --number-of-lines 2000 \
        --max-loops 10
"""

import argparse
import re
import time
from dataclasses import dataclass
from dataclasses import field

from tqdm import tqdm

import config
from harness.groq_client import GroqClient
from harness.python_environment import PythonEnvironment


# ------------------------------------------------------------------
# The instructions given to the main model
# ------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """You answer a question about a long context that you cannot see directly.

The context is stored in a Python environment as a variable called `context`.
You can read it only by writing Python code. The environment works like this:
- Write Python code inside a block that starts with ```repl and ends with ```.
- The harness runs every block and shows you what it printed.
- You see at most {output_max_characters} characters of output per block, so print only what you need:
  search, slice, count and filter the context instead of printing all of it.
- Variables you create stay available in later blocks.
- The value of the last line of a block is shown, like in a notebook.
{function_list_text}
Work step by step: look at the context's structure first, then search for what the question needs.
Check facts with code before you answer; do not guess.

When you know the answer, write it on its own line, outside any code block, in one of two ways:
FINAL(your answer here)
FINAL_VAR(name_of_a_variable_that_holds_the_answer)
Keep the final answer short and direct."""

FIRST_USER_MESSAGE_TEMPLATE = """Question: {question}

{context_description}

Start by writing code to explore the context. Your first reply must contain a ```repl block."""

NO_CODE_NO_ANSWER_MESSAGE = (
    "Your reply had no ```repl code block and no FINAL(...) answer. "
    "Write code in a ```repl block to keep searching, or give FINAL(your answer)."
)

LAST_CHANCE_MESSAGE = (
    "You have used all your steps. Do not write more code. "
    "Reply now with your best answer as FINAL(your answer)."
)


# ------------------------------------------------------------------
# Records of what happened
# ------------------------------------------------------------------
@dataclass
class CodeBlockRecord:
    """One code block the model wrote, and what happened when it ran.

    Attributes:
        code (str): The code inside the block.
        output_text (str): The output the model saw (already cut to size).
        had_error (bool): True if the code raised an error or ran too long.
        was_cut (bool): True if the output was cut.

    Example:
        CodeBlockRecord(code="print(len(context))", output_text="106876",
                        had_error=False, was_cut=False)
    """

    code: str
    output_text: str
    had_error: bool
    was_cut: bool


@dataclass
class LoopStepRecord:
    """One round of the loop: one model reply and the code blocks it contained.

    Attributes:
        loop_number (int): Which round this was, counting from 1.
        model_text (str): The model's reply, with any thinking part removed.
        thinking_characters (int): Length of the model's thinking part (0 if none).
        code_blocks (list of CodeBlockRecord): Every code block in the reply, in order.
        prompt_tokens (int): Tokens sent to the model in this round.
        completion_tokens (int): Tokens the model wrote in this round.
        seconds_taken (float): Time for the model call plus running the code.

    Example:
        LoopStepRecord(loop_number=1, model_text="```repl\\nprint(context[:200])\\n```",
                       thinking_characters=0, code_blocks=[...],
                       prompt_tokens=850, completion_tokens=40, seconds_taken=1.3)
    """

    loop_number: int
    model_text: str
    thinking_characters: int
    code_blocks: list
    prompt_tokens: int
    completion_tokens: int
    seconds_taken: float


@dataclass
class RecursiveRunResult:
    """The result of answering one question with the Recursive Language Model.

    Attributes:
        question (str): The question that was asked.
        final_answer (str): The model's final answer ("" if it gave none).
        status (str): How the run ended. One of:
            "answered"              - the model gave FINAL(...) within its loops;
            "answered_after_limit"  - it gave FINAL(...) only when asked after the last loop;
            "no_answer"             - it never gave a final answer.
        number_of_loops (int): How many rounds were used (not counting the last-chance call).
        number_of_main_calls (int): How many times the main model was called.
        number_of_code_errors (int): How many code blocks raised an error.
        prompt_tokens (int): Total tokens sent to the main model.
        completion_tokens (int): Total tokens the main model wrote.
        largest_input_tokens (int): The biggest single input sent to the main model.
            Shows how big the model's input grew during the run.
        seconds_taken (float): Total time for the question.
        steps (list of LoopStepRecord): Every round, in order (used for the step-by-step log).

    Example:
        RecursiveRunResult(question="What is the secret number?", final_answer="4721",
                           status="answered", number_of_loops=2, ...)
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
    steps: list = field(default_factory=list)


# ------------------------------------------------------------------
# Reading the model's reply
# ------------------------------------------------------------------
# A code block starts with ``` followed by "repl" (or "python" / "py"), then a new line,
# and ends at the next ```. The (.*?) part captures the code inside.
CODE_BLOCK_PATTERN = re.compile(r"```(?:repl|python|py)[ \t]*\n(.*?)```", re.DOTALL)


def find_code_blocks(model_text):
    """Find every ```repl code block in the model's reply.

    Blocks marked ```python or ```py are accepted too, because models sometimes
    use those words. A block with no language word is not run.

    Args:
        model_text (str): The model's reply.

    Returns:
        list of str: The code inside each block, in order. Empty if there are none.

    Example:
        find_code_blocks("Let me look.\\n```repl\\nprint(len(context))\\n```")
        gives ["print(len(context))\\n"]
    """
    code_blocks = []
    for match in CODE_BLOCK_PATTERN.finditer(model_text):
        code_text = match.group(1)
        if code_text.strip() != "":
            code_blocks.append(code_text)
    return code_blocks


def remove_code_blocks(model_text):
    """Remove every ``` block from the reply, so FINAL(...) is only searched in the normal text.

    Args:
        model_text (str): The model's reply.

    Returns:
        str: The reply without any fenced blocks.

    Example:
        remove_code_blocks("```repl\\nx = 1\\n```\\nFINAL(1)") gives "\\nFINAL(1)"
    """
    return re.sub(r"```.*?```", "", model_text, flags=re.DOTALL)


def read_text_inside_brackets(text, opening_position):
    """Read the text between an opening bracket and its matching closing bracket.

    Brackets inside the answer are counted, so "FINAL(f(x) = 2)" gives "f(x) = 2".
    If the closing bracket is missing, everything after the opening bracket is taken.

    Args:
        text (str): The text that holds the brackets.
        opening_position (int): Position of the "(" in text. Must point to a "(".

    Returns:
        str: The text inside the brackets, with spaces trimmed at both ends.

    Example:
        read_text_inside_brackets("FINAL(f(x) = 2) done", 5) gives "f(x) = 2"
    """
    depth = 0
    for position in range(opening_position, len(text)):
        character = text[position]
        if character == "(":
            depth = depth + 1
        elif character == ")":
            depth = depth - 1
            if depth == 0:
                return text[opening_position + 1:position].strip()

    # No matching closing bracket: take the rest of the text.
    return text[opening_position + 1:].strip()


def find_final_answer(model_text, environment):
    """Look for FINAL(...) or FINAL_VAR(...) in the normal text of the reply.

    Code blocks are ignored. If both appear, the one written last wins.
    For FINAL_VAR, the variable is read from the Python environment.

    Args:
        model_text (str): The model's reply.
        environment (PythonEnvironment): The environment, used to read FINAL_VAR variables.

    Returns:
        tuple: Two values.
            - found (bool): True if a final answer was given.
            - answer (str): The answer text ("" if not found). If FINAL_VAR names a
              variable that does not exist, found is True and the answer explains that.

    Example:
        find_final_answer("I found it.\\nFINAL(4721)", environment) gives (True, "4721")
        find_final_answer("FINAL_VAR(answer)", environment) gives (True, "4721")
            when the model earlier ran: answer = 4721
    """
    normal_text = remove_code_blocks(model_text)

    final_position = normal_text.rfind("FINAL(")
    final_var_position = normal_text.rfind("FINAL_VAR(")

    if final_position == -1 and final_var_position == -1:
        return False, ""

    # FINAL_VAR(...) written last: read the variable.
    if final_var_position > final_position:
        opening_position = final_var_position + len("FINAL_VAR")
        variable_name = read_text_inside_brackets(normal_text, opening_position)
        variable_name = variable_name.strip("'\" ")
        found, variable_text = environment.get_variable_as_text(variable_name)
        if found:
            return True, variable_text.strip()
        return True, f"(FINAL_VAR named a variable that does not exist: {variable_name})"

    # FINAL(...) written last: read the text inside.
    opening_position = final_position + len("FINAL")
    return True, read_text_inside_brackets(normal_text, opening_position)


def build_code_output_message(code_block_records):
    """Build the message that sends the code outputs back to the model.

    Args:
        code_block_records (list of CodeBlockRecord): The blocks run in this round.

    Returns:
        str: One section per block, numbered from 1.

    Example:
        For one block that printed "106876", the message is:
            Output of code block 1:
            106876
    """
    sections = []
    for block_number, record in enumerate(code_block_records, start=1):
        sections.append(f"Output of code block {block_number}:\n{record.output_text}")
    return "\n\n".join(sections)


def build_function_list_text(extra_functions):
    """Build the part of the instructions that lists extra functions the model may call.

    Args:
        extra_functions (dict): Function name (str) mapped to a pair
            (function, description). The description says what it does and how to call it.
            Empty dict for none.

    Returns:
        str: One line per function, or "" if there are none.

    Example:
        {"ask_helper": (ask_helper, "ask_helper(text) sends text to a helper model")}
        gives "- You can also call: ask_helper(text) sends text to a helper model\\n"
    """
    lines = []
    for function_name in extra_functions:
        description = extra_functions[function_name][1]
        lines.append(f"- You can also call: {description}\n")
    return "".join(lines)


# ------------------------------------------------------------------
# The loop
# ------------------------------------------------------------------
class RecursiveLanguageModel:
    """Answers questions about a long context by letting the main model search it with code.

    One object can answer many questions. Every question gets a fresh Python
    environment, so variables from one question never leak into the next.

    Attributes:
        groq_client (GroqClient): The client used for every main-model call.
        max_loops (int): The most rounds per question.
        show_steps (bool): Whether each round is printed in the terminal.
        extra_functions (dict): Extra functions the model may call, as
            name -> (function, description). Empty until Stage 3 adds helper calls.

    Example:
        groq_client = GroqClient()
        recursive_model = RecursiveLanguageModel(groq_client)
        result = recursive_model.answer("What is the secret number?", long_text)
        print(result.final_answer, result.status)
    """

    def __init__(self, groq_client, max_loops=config.RLM_MAX_LOOPS, show_steps=True, extra_functions=None):
        """Get ready to answer questions.

        Args:
            groq_client (GroqClient): A ready client. All main-model calls go through it.
            max_loops (int): The most rounds per question. Must be 1 or more.
                Default: config.RLM_MAX_LOOPS.
            show_steps (bool): Print one line per round. Default: True.
            extra_functions (dict or None): Extra functions for the model's code, as
                name -> (function, description). None means no extra functions.

        Example:
            RecursiveLanguageModel(groq_client, max_loops=10, show_steps=False)
        """
        self.groq_client = groq_client
        self.max_loops = max_loops
        self.show_steps = show_steps
        if extra_functions is None:
            extra_functions = {}
        self.extra_functions = extra_functions

    # -------------------------------------------------- small helpers
    def print_step(self, message):
        """Print one progress line without breaking a tqdm progress bar.

        Nothing is printed when show_steps is False.

        Args:
            message (str): The text to print.

        Returns:
            None.

        Example:
            self.print_step("    [loop 2/20] 1 code block | 38 characters of output | 1.2 s")
        """
        if self.show_steps:
            tqdm.write(message)

    def build_starting_messages(self, question, environment):
        """Build the first two messages: the instructions and the question.

        Args:
            question (str): The question to answer.
            environment (PythonEnvironment): The environment holding the context,
                used to describe the context.

        Returns:
            list of dict: A system message and a user message.

        Example:
            The user message looks like:
                Question: What is the secret number?

                The variable `context` is a str with 106,876 characters.
                It starts with: "Line 1: ..."
        """
        system_text = SYSTEM_PROMPT_TEMPLATE.format(
            output_max_characters=environment.output_max_characters,
            function_list_text=build_function_list_text(self.extra_functions),
        )
        user_text = FIRST_USER_MESSAGE_TEMPLATE.format(
            question=question,
            context_description=environment.describe_context(),
        )
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ]
        return messages

    def make_environment(self, context):
        """Make a fresh Python environment with the context and the extra functions.

        Args:
            context (str, list or dict): The long context for one question.

        Returns:
            PythonEnvironment: A new environment.

        Example:
            environment = self.make_environment("Line 1: ...\\nLine 2: ...")
        """
        environment = PythonEnvironment(context)
        for function_name in self.extra_functions:
            function = self.extra_functions[function_name][0]
            environment.add_function(function_name, function)
        return environment

    def run_code_blocks(self, code_blocks, environment):
        """Run every code block of one reply, in order, in the same environment.

        Args:
            code_blocks (list of str): The code of each block.
            environment (PythonEnvironment): Where the code runs.

        Returns:
            list of CodeBlockRecord: One record per block, in order.

        Example:
            self.run_code_blocks(["x = 5", "x + 1"], environment)
            gives two records; the second has output_text "6"
        """
        records = []
        for code_text in code_blocks:
            code_result = environment.run_code(code_text)
            record = CodeBlockRecord(
                code=code_text,
                output_text=code_result.output_text,
                had_error=code_result.had_error,
                was_cut=code_result.was_cut,
            )
            records.append(record)
        return records

    # -------------------------------------------------- answering one question
    def answer(self, question, context):
        """Answer one question about a long context.

        Args:
            question (str): The question. Must not be empty.
            context (str, list or dict): The long context. It is never sent to the
                model directly; the model reads it only through code.

        Returns:
            RecursiveRunResult: The final answer, how the run ended, and all numbers
                and steps of the run.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for the main model.
                The experiment script should save its progress and stop.

        Example:
            result = recursive_model.answer("What is the secret number?", long_text)
            result.final_answer   ->  "4721"
            result.status         ->  "answered"
            result.number_of_loops ->  2
        """
        start_time = time.time()
        environment = self.make_environment(context)
        messages = self.build_starting_messages(question, environment)

        steps = []
        final_answer = ""
        status = "no_answer"
        number_of_main_calls = 0
        number_of_code_errors = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        largest_input_tokens = 0

        # The main loop: the model writes code, the harness runs it, until FINAL(...).
        for loop_number in range(1, self.max_loops + 1):
            step_start_time = time.time()

            # Step 1: ask the main model.
            reply = self.groq_client.ask_main_model(messages)
            number_of_main_calls = number_of_main_calls + 1
            total_prompt_tokens = total_prompt_tokens + reply.prompt_tokens
            total_completion_tokens = total_completion_tokens + reply.completion_tokens
            largest_input_tokens = max(largest_input_tokens, reply.prompt_tokens)

            messages.append({"role": "assistant", "content": reply.text})

            # Step 2: run its code blocks (before reading FINAL, so FINAL_VAR sees new variables).
            code_blocks = find_code_blocks(reply.text)
            code_block_records = self.run_code_blocks(code_blocks, environment)
            for record in code_block_records:
                if record.had_error:
                    number_of_code_errors = number_of_code_errors + 1

            # Step 3: record this round.
            step_record = LoopStepRecord(
                loop_number=loop_number,
                model_text=reply.text,
                thinking_characters=len(reply.thinking_text),
                code_blocks=code_block_records,
                prompt_tokens=reply.prompt_tokens,
                completion_tokens=reply.completion_tokens,
                seconds_taken=time.time() - step_start_time,
            )
            steps.append(step_record)
            self.print_loop_line(step_record)

            # Step 4: stop if the model gave its final answer.
            found, answer_text = find_final_answer(reply.text, environment)
            if found:
                final_answer = answer_text
                status = "answered"
                break

            # Step 5: send the outputs back, or remind the model what to do.
            if len(code_block_records) > 0:
                next_message = build_code_output_message(code_block_records)
            else:
                next_message = NO_CODE_NO_ANSWER_MESSAGE
            messages.append({"role": "user", "content": next_message})

        # All loops used without an answer: ask one last time.
        if status == "no_answer":
            final_answer, status, last_reply = self.ask_last_chance(messages, environment)
            number_of_main_calls = number_of_main_calls + 1
            total_prompt_tokens = total_prompt_tokens + last_reply.prompt_tokens
            total_completion_tokens = total_completion_tokens + last_reply.completion_tokens
            largest_input_tokens = max(largest_input_tokens, last_reply.prompt_tokens)

        result = RecursiveRunResult(
            question=question,
            final_answer=final_answer,
            status=status,
            number_of_loops=len(steps),
            number_of_main_calls=number_of_main_calls,
            number_of_code_errors=number_of_code_errors,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            largest_input_tokens=largest_input_tokens,
            seconds_taken=time.time() - start_time,
            steps=steps,
        )
        return result

    def ask_last_chance(self, messages, environment):
        """After the last loop, ask the model once more for its final answer.

        The last message in messages must be a user message (the outputs of the last
        round); the last-chance request is added to it, so the model sees both.

        Args:
            messages (list of dict): The whole conversation with the model so far.
            environment (PythonEnvironment): Used to read a FINAL_VAR variable.

        Returns:
            tuple: Three values.
                - final_answer (str): The answer, or "" if none was given.
                - status (str): "answered_after_limit" or "no_answer".
                - reply (ModelReply): The model's reply, so its tokens can be counted.

        Example:
            final_answer, status, reply = self.ask_last_chance(messages, environment)
            gives ("4721", "answered_after_limit", <reply>) if the model replies FINAL(4721)
        """
        last_message = messages[-1]
        last_message["content"] = last_message["content"] + "\n\n" + LAST_CHANCE_MESSAGE

        reply = self.groq_client.ask_main_model(messages)
        found, answer_text = find_final_answer(reply.text, environment)

        if found:
            self.print_step("    [last chance] the model gave a final answer")
            return answer_text, "answered_after_limit", reply

        self.print_step("    [last chance] no final answer")
        return "", "no_answer", reply

    def print_loop_line(self, step_record):
        """Print one short line about a round of the loop.

        Args:
            step_record (LoopStepRecord): The round to describe.

        Returns:
            None.

        Example:
            Prints:  [loop 2/20] 1 code block (0 errors) | output 38 chars | 850 tokens in | 1.2 s
        """
        number_of_blocks = len(step_record.code_blocks)
        number_of_errors = 0
        output_characters = 0
        for record in step_record.code_blocks:
            output_characters = output_characters + len(record.output_text)
            if record.had_error:
                number_of_errors = number_of_errors + 1

        block_word = "code block" if number_of_blocks == 1 else "code blocks"
        self.print_step(
            f"    [loop {step_record.loop_number}/{self.max_loops}] "
            f"{number_of_blocks} {block_word} ({number_of_errors} errors) | "
            f"output {output_characters:,} chars | "
            f"{step_record.prompt_tokens:,} tokens in | "
            f"{step_record.seconds_taken:.1f} s"
        )


# ------------------------------------------------------------------
# A small try-out with real model calls
# ------------------------------------------------------------------
def make_needle_context(number_of_lines, needle_line_number, secret_number):
    """Make a made-up context: many identical filler lines with one hidden sentence.

    Args:
        number_of_lines (int): How many lines in total. Must be 1 or more.
        needle_line_number (int): Which line holds the secret, counting from 1.
            Must be between 1 and number_of_lines.
        secret_number (int): The number hidden in the secret line.

    Returns:
        str: The lines joined by line breaks.

    Example:
        make_needle_context(3, 2, 4721) gives
            Line 1: the weather was fine and nothing happened.
            Line 2: The secret number is 4721.
            Line 3: the weather was fine and nothing happened.
    """
    lines = []
    for line_number in range(1, number_of_lines + 1):
        if line_number == needle_line_number:
            lines.append(f"Line {line_number}: The secret number is {secret_number}.")
        else:
            lines.append(f"Line {line_number}: the weather was fine and nothing happened.")
    return "\n".join(lines)


def parse_arguments():
    """Read the terminal arguments of the try-out.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - number_of_lines (int): lines in the made-up context. Default: 2000.
            - max_loops (int): most rounds. Default: config.RLM_MAX_LOOPS.

    Example:
        python -m harness.recursive_loop --number-of-lines 5000 --max-loops 8
    """
    parser = argparse.ArgumentParser(description="Try the Recursive Language Model loop on a made-up context.")
    parser.add_argument(
        "--number-of-lines",
        type=int,
        default=2000,
        help="How many lines the made-up context has (default: 2000).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=config.RLM_MAX_LOOPS,
        help=f"The most rounds of code for the question (default: {config.RLM_MAX_LOOPS}).",
    )
    return parser.parse_args()


def main():
    """Ask the main model to find a hidden number in a made-up context, and show every round.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Each round, the final answer and the numbers are printed.

    Example:
        python -m harness.recursive_loop
        prints one line per round, then something like:
            Final answer : 4721   (correct)
    """
    arguments = parse_arguments()
    secret_number = 4721
    needle_line_number = max(1, int(arguments.number_of_lines * 0.62))
    question = "What is the secret number mentioned in the context?"

    context = make_needle_context(arguments.number_of_lines, needle_line_number, secret_number)

    print("=" * 70)
    print(
        f"Recursive Language Model try-out | main {config.MAIN_MODEL_NAME} | "
        f"{arguments.number_of_lines:,} lines | max {arguments.max_loops} loops"
    )
    print("=" * 70)
    print(f"Question: {question}")
    print(f"(The secret is hidden on line {needle_line_number:,}.)")
    print()

    groq_client = GroqClient()
    recursive_model = RecursiveLanguageModel(groq_client, max_loops=arguments.max_loops)
    result = recursive_model.answer(question, context)

    # Show the code the model wrote in each round, so you can follow its thinking.
    print()
    print("-" * 70)
    print("What the model did")
    print("-" * 70)
    for step in result.steps:
        print(f"Loop {step.loop_number}:")
        for block_number, block in enumerate(step.code_blocks, start=1):
            print(f"  Code block {block_number}:")
            for code_line in block.code.rstrip().split("\n"):
                print(f"      {code_line}")
            first_output_line = block.output_text.split("\n")[0]
            print(f"  Output (first line): {first_output_line[:100]}")
        if len(step.code_blocks) == 0:
            print("  (no code)")

    is_correct = str(secret_number) in result.final_answer
    print()
    print("=" * 70)
    print(f"  Final answer   : {result.final_answer}   ({'correct' if is_correct else 'WRONG'})")
    print(f"  Status         : {result.status}")
    print(f"  Loops used     : {result.number_of_loops} of {arguments.max_loops}")
    print(f"  Code errors    : {result.number_of_code_errors}")
    print(f"  Largest input  : {result.largest_input_tokens:,} tokens")
    print(f"  Context size   : {len(context):,} characters (never sent to the model)")
    print(f"  Time           : {result.seconds_taken:.1f} s")
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
