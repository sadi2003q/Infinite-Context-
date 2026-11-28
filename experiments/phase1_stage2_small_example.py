"""
Phase 1, Stage 2: a small, fully visible example of the memory harness loop.

It uses a tiny conversation (6 turns between Caroline and Melanie) and asks:
    "What is the name of Melanie's dog?"

Then it shows EVERY step, so you can see exactly what happens:
    Step 0 - what the Python environment holds at the start,
             and the only thing the main model is told about the history
    Step 1, 2, ... - for each round:
             the model's full reply, the code it wrote,
             what the environment holds after running the code (new variables marked),
             and the exact output sent back to the model
    End    - the final answer and the numbers

It follows the same steps as MemoryHarness.answer() in
harness/recursive_loop.py, using the same functions, but prints everything
in between. It uses a few real calls to the main model.

Run from the project folder:

    python -m experiments.phase1_stage2_small_example

    python -m experiments.phase1_stage2_small_example \
        --max-loops 6 \
        --show-system-prompt
"""

import argparse

import config
from harness.groq_client import GroqClient
from harness.recursive_loop import MemoryHarness
from harness.recursive_loop import NO_CODE_NO_ANSWER_MESSAGE
from harness.recursive_loop import build_code_output_message
from harness.recursive_loop import find_code_blocks
from harness.recursive_loop import find_submitted_answer


# ------------------------------------------------------------------
# The small example
# ------------------------------------------------------------------
SMALL_CONVERSATION_TURNS = [
    "[turn 0 | session 1 | 8 May 2023 | Caroline] Hey Mel! How was your week?",
    "[turn 1 | session 1 | 8 May 2023 | Melanie] Busy! I painted a sunrise last weekend.",
    "[turn 2 | session 1 | 8 May 2023 | Caroline] Lovely! I went to a support group yesterday.",
    "[turn 3 | session 2 | 20 May 2023 | Caroline] I am planning to start a painting class.",
    "[turn 4 | session 2 | 20 May 2023 | Melanie] That is great, you will love it!",
    "[turn 5 | session 2 | 20 May 2023 | Melanie] My dog Max hates the rain, by the way.",
]

QUESTION = "What is the name of Melanie's dog?"
CORRECT_ANSWER = "Max"


# ------------------------------------------------------------------
# Printing helpers
# ------------------------------------------------------------------
def print_big_title(title):
    """Print a big section title between two lines of "=".

    Args:
        title (str): The title text.

    Returns:
        None.

    Example:
        print_big_title("STEP 0: the start") prints
            ======================================================================
            STEP 0: the start
            ======================================================================
    """
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_small_title(title):
    """Print a small title with a line of "-" under it.

    Args:
        title (str): The title text.

    Returns:
        None.

    Example:
        print_small_title("Code the model wrote") prints
            Code the model wrote
            ----------------------------------------------------------------------
    """
    print()
    print(title)
    print("-" * 70)


def print_indented(text, indent="    "):
    """Print text with every line pushed to the right, so it stands out.

    Args:
        text (str): The text to print. Can have many lines.
        indent (str): What to put in front of each line. Default: 4 spaces.

    Returns:
        None.

    Example:
        print_indented("a = 1\\nprint(a)") prints
                a = 1
                print(a)
    """
    for line in text.rstrip().split("\n"):
        print(f"{indent}{line}")


def shorten(text, maximum_length):
    """Cut long text so it fits on one line, adding "..." at the end.

    Args:
        text (str): Any text. Line breaks are shown as spaces.
        maximum_length (int): The largest number of characters to keep.

    Returns:
        str: The text unchanged if short enough, otherwise cut with "...".

    Example:
        shorten("Hey Mel! How was your week?", 10) gives "Hey Mel! H..."
    """
    text = text.replace("\n", " ")
    if len(text) <= maximum_length:
        return text
    return text[:maximum_length] + "..."


def describe_one_variable(value):
    """Describe a variable's type and size in a few words.

    Args:
        value (any): The variable's value.

    Returns:
        str: For example "str, 437 characters" or "list, 6 items".

    Example:
        describe_one_variable("hello") gives "str, 5 characters"
        describe_one_variable([1, 2, 3]) gives "list, 3 items"
    """
    type_name = type(value).__name__
    if isinstance(value, str):
        return f"{type_name}, {len(value):,} characters"
    if isinstance(value, (list, tuple, dict, set)):
        return f"{type_name}, {len(value):,} items"
    return type_name


def print_environment_variables(environment, names_seen_before):
    """Print every variable in the Python environment, marking new ones.

    The built-in Python names (__builtins__) are not shown. Functions added by the
    harness (such as submit_answer) are listed on one line at the end, not as variables.

    Args:
        environment (PythonEnvironment): The environment to show.
        names_seen_before (set of str): Variable names that existed before this step.
            Names not in it are marked "NEW".

    Returns:
        set of str: Every variable name shown now, to pass to the next step.

    Example:
        After the model runs "lines = conversation_history.split(...)", it prints
            conversation_history   (str, 437 characters)
                value: '[turn 0 | session 1 | ...
            lines                  (list, 6 items)  NEW
                value: ['[turn 0 | session 1 | ...
            functions the model can call: submit_answer
    """
    names_now = set()
    harness_function_names = []
    print("    environment.variables = {")
    for name in environment.variables:
        if name == "__builtins__":
            continue

        value = environment.variables[name]

        # Functions the harness added are listed apart, at the end.
        if name in environment.harness_names and callable(value):
            harness_function_names.append(name)
            continue

        names_now.add(name)
        new_marker = "" if name in names_seen_before else "  NEW"
        print(f"        {name:<22} ({describe_one_variable(value)}){new_marker}")
        print(f"            value: {shorten(repr(value), 80)}")
    print("    }")
    print(f"    functions the model can call: {', '.join(harness_function_names)}")
    return names_now


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - max_loops (int): most rounds for the question. Default: 6.
            - show_system_prompt (bool): also print the model's full instructions.
              Default: False.

    Example:
        python -m experiments.phase1_stage2_small_example --max-loops 4 --show-system-prompt
    """
    parser = argparse.ArgumentParser(description="Show every step of the memory harness loop on a tiny example.")
    parser.add_argument(
        "--max-loops",
        type=int,
        default=6,
        help="The most rounds of code for the question (default: 6).",
    )
    parser.add_argument(
        "--show-system-prompt",
        action="store_true",
        help="Also print the full instructions given to the main model.",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Main steps
# ------------------------------------------------------------------
def show_start(environment, messages, show_system_prompt):
    """Print Step 0: what the environment holds, and what the model is told.

    Args:
        environment (PythonEnvironment): The fresh environment with the history.
        messages (list of dict): The starting messages (system and user).
        show_system_prompt (bool): Also print the full system message.

    Returns:
        set of str: The variable names that exist at the start (only "conversation_history").

    Example:
        names = show_start(environment, messages, show_system_prompt=False)
        gives {"conversation_history"}
    """
    print_big_title("STEP 0: the start")

    print_small_title("What the Python environment holds (the model NEVER sees this)")
    names_now = print_environment_variables(environment, names_seen_before=set())

    if show_system_prompt:
        print_small_title("The model's instructions (system message)")
        print_indented(messages[0]["content"])

    print_small_title("The ONLY thing the model is told (first user message)")
    print_indented(messages[1]["content"])
    return names_now


def show_one_round(
        loop_number,
        max_loops,
        reply,
        code_blocks,
        code_block_records,
        environment,
        names_seen_before,
        is_final
):
    """Print one round: the model's reply, its code, the environment after, and the output sent back.

    Args:
        loop_number (int): Which round this is, counting from 1.
        max_loops (int): The most rounds allowed.
        reply (ModelReply): The model's reply in this round.
        code_blocks (list of str): The code blocks found in the reply.
        code_block_records (list of CodeBlockRecord): What happened when each block ran.
        environment (PythonEnvironment): The environment after running the code.
        names_seen_before (set of str): Variable names that existed before this round.
        is_final (bool): True if this reply holds the final answer. Then nothing is sent
            back, so the "sent back" part is not shown.

    Returns:
        set of str: The variable names that exist after this round.

    Example:
        names = show_one_round(
            1, 6, reply, ["print(len(conversation_history))"], records,
            environment, {"conversation_history"}, False
        )
    """
    print_big_title(f"STEP {loop_number} of at most {max_loops}")

    print_small_title("The model's full reply")
    print_indented(reply.text)
    if reply.thinking_text != "":
        print(f"    (the model also thought for {len(reply.thinking_text):,} characters; not shown)")
    print(f"    ({reply.prompt_tokens:,} tokens in, {reply.completion_tokens:,} tokens out, {reply.seconds_taken:.1f} s)")

    if len(code_blocks) == 0:
        print_small_title("Code the model wrote")
        print("    (no code in this reply)")
        return names_seen_before

    for block_number, record in enumerate(code_block_records, start=1):
        print_small_title(f"Code block {block_number}: the harness runs it inside the environment")
        print_indented(record.code)
        error_text = "yes" if record.had_error else "no"
        cut_text = "yes" if record.was_cut else "no"
        print(f"    (error: {error_text} | output cut: {cut_text})")

    print_small_title("What the Python environment holds now")
    names_now = print_environment_variables(environment, names_seen_before)

    if not is_final:
        print_small_title("What is sent back to the model (only what was printed)")
        print_indented(build_code_output_message(code_block_records))
    return names_now


def main():
    """Run the small example and show every step of the memory harness loop.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Every step is printed to the terminal.

    Example:
        python -m experiments.phase1_stage2_small_example
        ends with something like:
            Final answer : Max   (correct)
    """
    arguments = parse_arguments()
    conversation_history = "\n".join(SMALL_CONVERSATION_TURNS)

    print("=" * 70)
    print(
        f"Small example | main {config.MAIN_MODEL_NAME} | "
        f"{len(SMALL_CONVERSATION_TURNS)} turns | max {arguments.max_loops} loops"
    )
    print("=" * 70)
    print(f"Question       : {QUESTION}")
    print(f"Correct answer : {CORRECT_ANSWER} (the model is not told this)")

    # Set up: the client, the loop object, a fresh environment and the starting messages.
    groq_client = GroqClient()
    memory_harness = MemoryHarness(groq_client, max_loops=arguments.max_loops, show_steps=False)
    environment = memory_harness.make_environment(conversation_history)
    messages = memory_harness.build_starting_messages(QUESTION, environment)

    names_seen = show_start(environment, messages, arguments.show_system_prompt)

    # The loop: the same steps as MemoryHarness.answer(), printed one by one.
    final_answer = ""
    status = "no_answer"
    loops_used = 0
    for loop_number in range(1, arguments.max_loops + 1):
        loops_used = loop_number

        # Step 1: ask the main model.
        reply = groq_client.ask_main_model(messages)
        messages.append({"role": "assistant", "content": reply.text})

        # Step 2: run its code blocks inside the environment.
        code_blocks = find_code_blocks(reply.text)
        code_block_records = memory_harness.run_code_blocks(code_blocks, environment)

        # Step 3: check for a final answer (after the code ran, because submit_answer(...)
        # is normally called inside a code block).
        found, answer_text = find_submitted_answer(reply.text, environment)

        # Step 4: show everything about this round.
        names_seen = show_one_round(
            loop_number, arguments.max_loops, reply, code_blocks, code_block_records, environment, names_seen, found
        )

        # Step 5: stop if the model gave its final answer.
        if found:
            final_answer = answer_text
            status = "answered"
            break

        # Step 6: send the outputs back (or a reminder) for the next round.
        if len(code_block_records) > 0:
            next_message = build_code_output_message(code_block_records)
        else:
            next_message = NO_CODE_NO_ANSWER_MESSAGE
            print_small_title("What is sent back to the model (a reminder)")
            print_indented(next_message)
        messages.append({"role": "user", "content": next_message})

    # The end.
    is_correct = CORRECT_ANSWER.lower() in final_answer.lower()
    print_big_title("END")
    print(f"  Final answer : {final_answer if final_answer else '(none)'}   ({'correct' if is_correct else 'WRONG'})")
    print(f"  Status       : {status}")
    print(f"  Rounds used  : {loops_used} of {arguments.max_loops}")
    print(f"  History size : {len(conversation_history):,} characters (never sent to the model)")
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
