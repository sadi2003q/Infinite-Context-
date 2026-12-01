"""
The main loop of the memory harness.

This loop follows the Recursive Language Model method (Zhang, Kraska, Khattab, MIT):
the long history stays in a Python environment, and the main model reads it by
writing code. The names used here are this project's own.

It joins the main model and the Python environment:

    1. The main model gets the question and a SHORT description of the history
       (never the history itself).
    2. The model writes Python code inside a ```python block.
    3. The harness runs the code in the Python environment and sends back
       the (cut) output.
    4. Steps 2 and 3 repeat until the model calls submit_answer(...) from its code.
       It can pass text or a variable:
           submit_answer("4721")
           submit_answer(secret_number)
    5. If the model uses up all its loops, it is asked one last time for an answer.

From Stage 3, the model's code can also call ask_helper(question, text) to let the
helper model read a piece of the history (see harness/helper_model.py). This is
switched on by giving MemoryHarness a HelperModel.

Example of one run (what the model and the harness say to each other):

    Harness -> model : Question: what is the secret number?
                       The variable `conversation_history` is a str with 106,876 characters ...
    Model   -> code  : ```python
                       for line in conversation_history.split("\\n"):
                           if "secret" in line:
                               print(line)
                       ```
    Harness -> model : Output of code block 1:
                       Line 1235: The secret number is 4721.
    Model   -> code  : ```python
                       submit_answer(4721)
                       ```
    Harness          : answer received: 4721 -> stop

To try it on a small made-up history (uses a few real Groq calls):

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
from harness.groq_client import RequestTooLargeError
from harness.helper_model import HELPER_FUNCTION_NAME
from harness.python_environment import ANSWER_FUNCTION_NAME
from harness.python_environment import HISTORY_VARIABLE_NAME
from harness.python_environment import PythonEnvironment


# ------------------------------------------------------------------
# The instructions given to the main model
# ------------------------------------------------------------------
SYSTEM_PROMPT_TEMPLATE = """You answer a question about a long conversation history that you cannot see directly.

The history is stored in a Python environment as a variable called `{history_variable_name}`.
You can read it only by writing Python code. The environment works like this:
- Write Python code inside a block that starts with ```python and ends with ```.
- The harness runs every block and shows you what it printed.
- You see at most {output_max_characters} characters of output per block, so print only what you need:
  search, slice, count and filter the history instead of printing all of it.
- Variables you create stay available in later blocks.
- The value of the last line of a block is shown, like in a notebook.
{function_list_text}
Work step by step: look at the history's structure first, then search for what the question needs.
Check facts with code before you answer; do not guess.

When you know the answer, call {answer_function_name}(...) inside a ```python block.
You can pass text or a variable, for example:
{answer_function_name}("Max")
{answer_function_name}(total_count)
Keep the final answer short and direct."""

FIRST_USER_MESSAGE_TEMPLATE = """Question: {question}

{history_description}

Start by writing code to explore the history. Your first reply must contain a ```python block."""

NO_CODE_NO_ANSWER_MESSAGE = (
    f"Your reply had no ```python code block and did not call {ANSWER_FUNCTION_NAME}(...). "
    f"Write code in a ```python block to keep searching, "
    f"or call {ANSWER_FUNCTION_NAME}(your answer) inside a ```python block."
)

INPUT_BUDGET_MESSAGE = (
    "The output of your last code is not shown, because the input-size limit "
    "for this question has been reached."
)

LAST_CHANCE_MESSAGE = (
    "You have used all your steps. Do not search any more. "
    f"Reply now with one ```python block that only calls {ANSWER_FUNCTION_NAME}(your best answer)."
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
        CodeBlockRecord(code="print(len(conversation_history))", output_text="106876",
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
        seconds_taken (float): Time for the model call plus running the code
            (including any helper calls the code made).
        helper_calls (int): Helper-model calls the code made in this round
            (0 if the helper is switched off).

    Example:
        LoopStepRecord(loop_number=1,
                       model_text="```python\\nprint(conversation_history[:200])\\n```",
                       thinking_characters=0, code_blocks=[...],
                       prompt_tokens=850, completion_tokens=40, seconds_taken=1.3,
                       helper_calls=0)
    """

    loop_number: int
    model_text: str
    thinking_characters: int
    code_blocks: list
    prompt_tokens: int
    completion_tokens: int
    seconds_taken: float
    helper_calls: int = 0


@dataclass
class HarnessRunResult:
    """The result of answering one question with the memory harness.

    Attributes:
        question (str): The question that was asked.
        final_answer (str): The model's final answer ("" if it gave none).
        status (str): How the run ended. One of:
            "answered"              - the model called submit_answer(...) within its loops;
            "answered_after_limit"  - it called submit_answer(...) only when asked
                                      after the last loop;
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
        number_of_helper_calls (int): Helper-model calls made to Groq for this question
            (0 if the helper is switched off).
        number_of_refused_helper_calls (int): Helper calls refused because the
            helper-call limit was reached.
        helper_prompt_tokens (int): Total tokens sent to the helper model.
        helper_completion_tokens (int): Total tokens the helper model wrote.
        helper_call_records (list of HelperCallRecord): Every helper call, in order
            (used for the step-by-step log).
        last_chance_text (str): The main model's reply when it was asked for its answer
            after the last loop ("" if it answered within its loops).
        stopped_by_input_budget (bool): True if the loop stopped early because the next
            request to the main model would have been too large (see
            config.MAIN_MODEL_MAX_INPUT_TOKENS), or Groq refused one as too large.
        input_budget_note (str): Why the input budget stopped the loop, for the log
            (for example Groq's own error text). "" if it did not stop the loop.

    Example:
        HarnessRunResult(question="What is the secret number?", final_answer="4721",
                         status="answered", number_of_loops=2, ...,
                         number_of_helper_calls=0)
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
    number_of_helper_calls: int = 0
    number_of_refused_helper_calls: int = 0
    helper_prompt_tokens: int = 0
    helper_completion_tokens: int = 0
    helper_call_records: list = field(default_factory=list)
    last_chance_text: str = ""
    stopped_by_input_budget: bool = False
    input_budget_note: str = ""


# ------------------------------------------------------------------
# Reading the model's reply
# ------------------------------------------------------------------
# A code block starts with ``` followed by "python" (or "py"), then a new line,
# and ends at the next ```. The (.*?) part captures the code inside.
CODE_BLOCK_PATTERN = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.DOTALL)


def find_code_blocks(model_text):
    """Find every ```python code block in the model's reply.

    Blocks marked ```py are accepted too, because models sometimes use that word.
    A block with no language word is not run.

    Args:
        model_text (str): The model's reply.

    Returns:
        list of str: The code inside each block, in order. Empty if there are none.

    Example:
        find_code_blocks("Let me look.\\n```python\\nprint(len(conversation_history))\\n```")
        gives ["print(len(conversation_history))\\n"]
    """
    code_blocks = []
    for match in CODE_BLOCK_PATTERN.finditer(model_text):
        code_text = match.group(1)
        if code_text.strip() != "":
            code_blocks.append(code_text)
    return code_blocks


def remove_code_blocks(model_text):
    """Remove every ``` block from the reply, leaving only the normal text.

    Used to look for a submit_answer(...) the model wrote as plain text by mistake.

    Args:
        model_text (str): The model's reply.

    Returns:
        str: The reply without any fenced blocks.

    Example:
        remove_code_blocks("```python\\nx = 1\\n```\\nsubmit_answer(1)") gives "\\nsubmit_answer(1)"
    """
    return re.sub(r"```.*?```", "", model_text, flags=re.DOTALL)


def read_text_inside_brackets(text, opening_position):
    """Read the text between an opening bracket and its matching closing bracket.

    Brackets inside the answer are counted, so "submit_answer(f(x) = 2)" gives "f(x) = 2".
    If the closing bracket is missing, everything after the opening bracket is taken.

    Args:
        text (str): The text that holds the brackets.
        opening_position (int): Position of the "(" in text. Must point to a "(".

    Returns:
        str: The text inside the brackets, with spaces trimmed at both ends.

    Example:
        read_text_inside_brackets("submit_answer(f(x) = 2) done", 13) gives "f(x) = 2"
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


def find_submitted_answer(model_text, environment):
    """Check whether the model has given its final answer with submit_answer(...).

    The normal way: the model called submit_answer(...) inside a ```python block,
    so the environment already holds the answer.

    A safety net: sometimes a model writes submit_answer(...) as plain text,
    outside any code block. Then the harness runs that one call itself. If that
    fails (for example submit_answer(Max) without quotes), the text inside the
    brackets is taken as the answer.

    Args:
        model_text (str): The model's reply. Its code blocks must already have been run.
        environment (PythonEnvironment): The environment that holds any submitted answer.

    Returns:
        tuple: Two values.
            - found (bool): True if a final answer was given.
            - answer (str): The answer text ("" if not found).

    Example:
        After the model ran ```python submit_answer(4721) ```:
            find_submitted_answer(reply_text, environment) gives (True, "4721")
        If the reply was plain text "I found it. submit_answer(Max)":
            find_submitted_answer(reply_text, environment) gives (True, "Max")
    """
    # The normal way: the answer was submitted from a code block.
    found, answer_text = environment.get_submitted_answer()
    if found:
        return True, answer_text

    # The safety net: look for submit_answer(...) written as plain text.
    normal_text = remove_code_blocks(model_text)
    call_text = ANSWER_FUNCTION_NAME + "("
    call_position = normal_text.rfind(call_text)
    if call_position == -1:
        return False, ""

    opening_position = call_position + len(ANSWER_FUNCTION_NAME)
    text_inside = read_text_inside_brackets(normal_text, opening_position)

    # Try to run the call, so submit_answer(total_count) still reads the variable.
    environment.run_code(f"{ANSWER_FUNCTION_NAME}({text_inside})")
    found, answer_text = environment.get_submitted_answer()
    if found:
        return True, answer_text

    # The call did not run (for example plain words without quotes): use the text itself.
    return True, text_inside.strip("'\" ")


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
        {"ask_helper": (ask_helper, "ask_helper(question, text) sends text to a helper model")}
        gives "- You can also call: ask_helper(question, text) sends text to a helper model\\n"
    """
    lines = []
    for function_name in extra_functions:
        description = extra_functions[function_name][1]
        lines.append(f"- You can also call: {description}\n")
    return "".join(lines)


# ------------------------------------------------------------------
# Estimating the size of the next request (the input-size budget)
# ------------------------------------------------------------------
def estimate_text_tokens(text):
    """Estimate how many tokens a text uses, without calling any model.

    Uses config.CHARACTERS_PER_TOKEN_ESTIMATE (3 characters per token, a careful
    estimate), rounded up.

    Args:
        text (str): Any text.

    Returns:
        int: The estimated number of tokens. 0 for empty text.

    Example:
        estimate_text_tokens("Output of code block 1: 42")  ->  9   (26 characters / 3, rounded up)
    """
    number_of_characters = len(text)
    characters_per_token = config.CHARACTERS_PER_TOKEN_ESTIMATE
    estimated_tokens = (number_of_characters + characters_per_token - 1) // characters_per_token
    return estimated_tokens


def estimate_next_request_tokens(messages, last_reply, next_message):
    """Estimate the size of the next request to the main model, before sending it.

    The next request = everything sent last time + the model's last reply + the new
    message. The size of "everything sent last time" is known exactly, because Groq
    reports it (last_reply.prompt_tokens). Only the two new pieces are estimated.
    The model's thinking is not counted, because it is not sent back to the model.

    Args:
        messages (list of dict): The whole conversation with the main model so far,
            including its last reply (used only if Groq did not report token counts).
        last_reply (ModelReply): The main model's last reply.
        next_message (str): The message about to be added (the code outputs).

    Returns:
        int: The estimated number of tokens of the next request.

    Example:
        The last request had 3,000 tokens, the reply is 300 characters and the code
        output is 1,500 characters:
            3,000 + 100 + 500  ->  3,600
    """
    # Normal case: Groq told us the exact size of the last request.
    if last_reply.prompt_tokens > 0:
        estimated_tokens = (
            last_reply.prompt_tokens
            + estimate_text_tokens(last_reply.text)
            + estimate_text_tokens(next_message)
        )
        return estimated_tokens

    # Groq did not report it: estimate the whole conversation from its characters.
    all_text_parts = []
    for message in messages:
        all_text_parts.append(message["content"])
    all_text_parts.append(next_message)
    return estimate_text_tokens("".join(all_text_parts))


# ------------------------------------------------------------------
# The loop
# ------------------------------------------------------------------
class MemoryHarness:
    """Answers questions about a long history by letting the main model search it with code.

    One object can answer many questions. Every question gets a fresh Python
    environment, so variables from one question never leak into the next.

    Attributes:
        groq_client (GroqClient): The client used for every main-model call.
        max_loops (int): The most rounds per question.
        max_input_tokens (int): The input-size budget: the most tokens one request to
            the main model may hold.
        show_steps (bool): Whether each round is printed in the terminal.
        helper_model (HelperModel or None): Gives the model's code ask_helper(question, text).
            None means the helper is switched off (as in Stage 2).
        extra_functions (dict): Extra functions the model may call, as
            name -> (function, description). Includes ask_helper when helper_model is given.

    Example:
        groq_client = GroqClient()
        helper_model = HelperModel(groq_client)
        memory_harness = MemoryHarness(groq_client, helper_model=helper_model)
        result = memory_harness.answer("What is the secret number?", long_text)
        print(result.final_answer, result.status)
    """

    def __init__(
        self,
        groq_client,
        max_loops=config.HARNESS_MAX_LOOPS,
        show_steps=True,
        extra_functions=None,
        helper_model=None,
        max_input_tokens=config.MAIN_MODEL_MAX_INPUT_TOKENS,
    ):
        """Get ready to answer questions.

        Args:
            groq_client (GroqClient): A ready client. All main-model calls go through it.
            max_loops (int): The most rounds per question. Must be 1 or more.
                Default: config.HARNESS_MAX_LOOPS.
            show_steps (bool): Print one line per round. Default: True.
            extra_functions (dict or None): Extra functions for the model's code, as
                name -> (function, description). None means no extra functions.
            helper_model (HelperModel or None): If given, the model's code can call
                ask_helper(question, text), with the helper's limits. None switches the
                helper off. Default: None.
            max_input_tokens (int): The input-size budget for one main-model request,
                in tokens. Must be more than the first request (about 1,000 tokens).
                Default: config.MAIN_MODEL_MAX_INPUT_TOKENS.

        Example:
            MemoryHarness(groq_client, max_loops=10, show_steps=False)
            MemoryHarness(groq_client, helper_model=HelperModel(groq_client))
        """
        self.groq_client = groq_client
        self.max_loops = max_loops
        self.max_input_tokens = max_input_tokens
        self.show_steps = show_steps
        self.helper_model = helper_model

        # Copy the extra functions, so the caller's dictionary is never changed.
        self.extra_functions = {}
        if extra_functions is not None:
            for function_name in extra_functions:
                self.extra_functions[function_name] = extra_functions[function_name]

        # Add ask_helper(...) when the helper is switched on. From here on it is
        # handled like any other extra function: added to the environment and
        # described in the model's instructions.
        if helper_model is not None:
            self.extra_functions[HELPER_FUNCTION_NAME] = (
                helper_model.ask_helper,
                helper_model.describe_for_main_model(),
            )

    # -------------------------------------------------- small helpers
    def count_helper_calls(self):
        """Return how many helper calls have been made to Groq for the current question.

        Args:
            None.

        Returns:
            int: The number of real helper calls, or 0 if the helper is switched off.

        Example:
            Before a round: 4. After a round whose code called ask_helper 3 times: 7.
        """
        if self.helper_model is None:
            return 0
        return self.helper_model.number_of_calls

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
            environment (PythonEnvironment): The environment holding the history,
                used to describe the history.

        Returns:
            list of dict: A system message and a user message.

        Example:
            The user message looks like:
                Question: What is the secret number?

                The variable `conversation_history` is a str with 106,876 characters.
                It starts with: "Line 1: ..."
        """
        system_text = SYSTEM_PROMPT_TEMPLATE.format(
            history_variable_name=HISTORY_VARIABLE_NAME,
            answer_function_name=ANSWER_FUNCTION_NAME,
            output_max_characters=environment.output_max_characters,
            function_list_text=build_function_list_text(self.extra_functions),
        )
        user_text = FIRST_USER_MESSAGE_TEMPLATE.format(
            question=question,
            history_description=environment.describe_conversation_history(),
        )
        messages = [
            {"role": "system", "content": system_text},
            {"role": "user", "content": user_text},
        ]
        return messages

    def make_environment(self, conversation_history):
        """Make a fresh Python environment with the history and the extra functions.

        Args:
            conversation_history (str, list or dict): The long history for one question.

        Returns:
            PythonEnvironment: A new environment.

        Example:
            environment = self.make_environment("Line 1: ...\\nLine 2: ...")
        """
        environment = PythonEnvironment(conversation_history)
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
    def answer(self, question, conversation_history):
        """Answer one question about a long history.

        Args:
            question (str): The question. Must not be empty.
            conversation_history (str, list or dict): The long history. It is never
                sent to the model directly; the model reads it only through code.

        Returns:
            HarnessRunResult: The final answer, how the run ended, and all numbers
                and steps of the run.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for the main model.
                The experiment script should save its progress and stop.
            (A request that is too large is NOT raised: the loop stops early and the
            model is asked for its final answer; see stopped_by_input_budget.)

        Example:
            result = memory_harness.answer("What is the secret number?", long_text)
            result.final_answer    ->  "4721"
            result.status          ->  "answered"
            result.number_of_loops ->  2
        """
        start_time = time.time()

        # Every question gets its own full set of helper calls.
        if self.helper_model is not None:
            self.helper_model.start_new_question()

        environment = self.make_environment(conversation_history)
        messages = self.build_starting_messages(question, environment)

        steps = []
        final_answer = ""
        status = "no_answer"
        number_of_main_calls = 0
        number_of_code_errors = 0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        largest_input_tokens = 0
        stopped_by_input_budget = False
        input_budget_note = ""
        skip_last_chance = False

        # The main loop: the model writes code, the harness runs it, until submit_answer(...).
        for loop_number in range(1, self.max_loops + 1):
            step_start_time = time.time()
            helper_calls_before_round = self.count_helper_calls()

            # Tell the helper which loop is running, so the log can show its calls per loop.
            if self.helper_model is not None:
                self.helper_model.set_loop_number(loop_number)

            # Step 1: ask the main model. If Groq still refuses the request as too
            # large (the estimate was too low), stop the loop the same way as the budget.
            try:
                reply = self.groq_client.ask_main_model(messages)
            except RequestTooLargeError as error:
                stopped_by_input_budget = True
                input_budget_note = str(error)
                self.print_step(f"    [input budget] Groq refused loop {loop_number} as too large")

                # In loop 1 there is no code output to hide, so no last chance is possible.
                if loop_number == 1:
                    skip_last_chance = True
                    break

                # Hide the newest code output, so the final-answer request is smaller.
                messages[-1]["content"] = INPUT_BUDGET_MESSAGE
                break

            number_of_main_calls = number_of_main_calls + 1
            total_prompt_tokens = total_prompt_tokens + reply.prompt_tokens
            total_completion_tokens = total_completion_tokens + reply.completion_tokens
            largest_input_tokens = max(largest_input_tokens, reply.prompt_tokens)

            messages.append({"role": "assistant", "content": reply.text})

            # Step 2: run its code blocks (this is where ask_helper(...) and
            # submit_answer(...) are called).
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
                helper_calls=self.count_helper_calls() - helper_calls_before_round,
            )
            steps.append(step_record)
            self.print_loop_line(step_record)

            # Step 4: stop if the model gave its final answer.
            found, answer_text = find_submitted_answer(reply.text, environment)
            if found:
                final_answer = answer_text
                status = "answered"
                break

            # Step 5: send the outputs back, or remind the model what to do.
            if len(code_block_records) > 0:
                next_message = build_code_output_message(code_block_records)
            else:
                next_message = NO_CODE_NO_ANSWER_MESSAGE

            # Step 6: the input-size budget. If the next request would be too large,
            # do not send it: hide the output and ask for the final answer instead.
            estimated_tokens = estimate_next_request_tokens(messages, reply, next_message)
            if estimated_tokens > self.max_input_tokens:
                stopped_by_input_budget = True
                input_budget_note = (
                    f"the next request would be about {estimated_tokens:,} tokens, "
                    f"over the budget of {self.max_input_tokens:,}"
                )
                self.print_step(f"    [input budget] {input_budget_note}; asking for the final answer")
                messages.append({"role": "user", "content": INPUT_BUDGET_MESSAGE})
                break

            messages.append({"role": "user", "content": next_message})

        # All loops used without an answer: ask one last time.
        # (This also runs when the input-size budget stopped the loop early.)
        last_chance_text = ""
        if status == "no_answer" and not skip_last_chance:
            if self.helper_model is not None:
                self.helper_model.set_loop_number(self.max_loops + 1)
            final_answer, status, last_reply = self.ask_last_chance(messages, environment)

            # last_reply is None if Groq refused even the final-answer request as too large.
            if last_reply is None:
                last_chance_text = "(the final-answer request was also refused as too large)"
            else:
                last_chance_text = last_reply.text
                number_of_main_calls = number_of_main_calls + 1
                total_prompt_tokens = total_prompt_tokens + last_reply.prompt_tokens
                total_completion_tokens = total_completion_tokens + last_reply.completion_tokens
                largest_input_tokens = max(largest_input_tokens, last_reply.prompt_tokens)

        # Collect the helper numbers for this question.
        number_of_helper_calls = 0
        number_of_refused_helper_calls = 0
        helper_prompt_tokens = 0
        helper_completion_tokens = 0
        helper_call_records = []
        if self.helper_model is not None:
            number_of_helper_calls = self.helper_model.number_of_calls
            number_of_refused_helper_calls = self.helper_model.number_of_refused_calls
            helper_prompt_tokens, helper_completion_tokens = self.helper_model.count_tokens()
            helper_call_records = list(self.helper_model.call_records)

        result = HarnessRunResult(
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
            number_of_helper_calls=number_of_helper_calls,
            number_of_refused_helper_calls=number_of_refused_helper_calls,
            helper_prompt_tokens=helper_prompt_tokens,
            helper_completion_tokens=helper_completion_tokens,
            helper_call_records=helper_call_records,
            last_chance_text=last_chance_text,
            stopped_by_input_budget=stopped_by_input_budget,
            input_budget_note=input_budget_note,
        )
        return result

    def ask_last_chance(self, messages, environment):
        """After the last loop, ask the model once more for its final answer.

        The last message in messages must be a user message (the outputs of the last
        round); the last-chance request is added to it, so the model sees both.
        Any code block in the reply is run, so submit_answer(...) inside it works.

        Args:
            messages (list of dict): The whole conversation with the model so far.
            environment (PythonEnvironment): Where the reply's code runs and the
                answer is stored.

        Returns:
            tuple: Three values.
                - final_answer (str): The answer, or "" if none was given.
                - status (str): "answered_after_limit" or "no_answer".
                - reply (ModelReply or None): The model's reply, so its tokens can be
                  counted. None if Groq refused the request as too large.

        Example:
            final_answer, status, reply = self.ask_last_chance(messages, environment)
            gives ("4721", "answered_after_limit", <reply>) if the model replies with
            a ```python block holding submit_answer(4721)
        """
        last_message = messages[-1]
        last_message["content"] = last_message["content"] + "\n\n" + LAST_CHANCE_MESSAGE

        # Even this request can be refused as too large; then there is no answer.
        try:
            reply = self.groq_client.ask_main_model(messages)
        except RequestTooLargeError:
            self.print_step("    [last chance] refused as too large; no final answer")
            return "", "no_answer", None

        # Run the reply's code, so a submit_answer(...) inside a block is received.
        code_blocks = find_code_blocks(reply.text)
        self.run_code_blocks(code_blocks, environment)

        found, answer_text = find_submitted_answer(reply.text, environment)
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
            With the helper switched on, the number of helper calls is added:
                     [loop 2/20] 1 code block (0 errors) | output 38 chars | 850 tokens in | 5 helper calls | 6.3 s
        """
        number_of_blocks = len(step_record.code_blocks)
        number_of_errors = 0
        output_characters = 0
        for record in step_record.code_blocks:
            output_characters = output_characters + len(record.output_text)
            if record.had_error:
                number_of_errors = number_of_errors + 1

        block_word = "code block" if number_of_blocks == 1 else "code blocks"

        helper_text = ""
        if self.helper_model is not None:
            helper_text = f"{step_record.helper_calls} helper calls | "

        self.print_step(
            f"    [loop {step_record.loop_number}/{self.max_loops}] "
            f"{number_of_blocks} {block_word} ({number_of_errors} errors) | "
            f"output {output_characters:,} chars | "
            f"{step_record.prompt_tokens:,} tokens in | "
            f"{helper_text}"
            f"{step_record.seconds_taken:.1f} s"
        )


# ------------------------------------------------------------------
# A small try-out with real model calls
# ------------------------------------------------------------------
def make_needle_history(number_of_lines, needle_line_number, secret_number):
    """Make a made-up history: many identical filler lines with one hidden sentence.

    Args:
        number_of_lines (int): How many lines in total. Must be 1 or more.
        needle_line_number (int): Which line holds the secret, counting from 1.
            Must be between 1 and number_of_lines.
        secret_number (int): The number hidden in the secret line.

    Returns:
        str: The lines joined by line breaks.

    Example:
        make_needle_history(3, 2, 4721) gives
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
            - number_of_lines (int): lines in the made-up history. Default: 2000.
            - max_loops (int): most rounds. Default: config.HARNESS_MAX_LOOPS.

    Example:
        python -m harness.recursive_loop --number-of-lines 5000 --max-loops 8
    """
    parser = argparse.ArgumentParser(description="Try the memory harness loop on a made-up history.")
    parser.add_argument(
        "--number-of-lines",
        type=int,
        default=2000,
        help="How many lines the made-up history has (default: 2000).",
    )
    parser.add_argument(
        "--max-loops",
        type=int,
        default=config.HARNESS_MAX_LOOPS,
        help=f"The most rounds of code for the question (default: {config.HARNESS_MAX_LOOPS}).",
    )
    return parser.parse_args()


def main():
    """Ask the main model to find a hidden number in a made-up history, and show every round.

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
    question = "What is the secret number mentioned in the history?"

    conversation_history = make_needle_history(arguments.number_of_lines, needle_line_number, secret_number)

    print("=" * 70)
    print(
        f"Memory harness try-out | main {config.MAIN_MODEL_NAME} | "
        f"{arguments.number_of_lines:,} lines | max {arguments.max_loops} loops"
    )
    print("=" * 70)
    print(f"Question: {question}")
    print(f"(The secret is hidden on line {needle_line_number:,}.)")
    print()

    groq_client = GroqClient()
    memory_harness = MemoryHarness(groq_client, max_loops=arguments.max_loops)
    result = memory_harness.answer(question, conversation_history)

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
    print(f"  History size   : {len(conversation_history):,} characters (never sent to the model)")
    print(f"  Time           : {result.seconds_taken:.1f} s")
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
