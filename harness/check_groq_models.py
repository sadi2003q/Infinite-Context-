"""
Stage 1 check: is the Groq connection working?

It runs four steps:
    1. Load the API keys from .env.
    2. List every model Groq offers, and check that our main and helper models are there.
    3. Send one short test message to the main model and one to the helper model.
    4. Test the key-switching logic with FAKE limit messages (no real calls, no keys wasted):
         - reading the limit kind and the waiting time from Groq's messages
         - a daily limit       -> "switched to key 2 of 29"
         - a per-minute limit  -> moves to the next free key (rotate mode)
                                  or waits on the same key (wait mode)
         - every key used up   -> the clean stop message

Run from the project folder:

    python -m harness.check_groq_models

    python -m harness.check_groq_models \
        --main-model qwen/qwen3-32b \
        --helper-model openai/gpt-oss-20b

    python -m harness.check_groq_models \
        --skip-model-calls

It uses 2 real model calls in total (one per model), so it costs almost nothing.
"""

import argparse

import groq

import config
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.groq_client import RequestTooLargeError
from harness.groq_client import make_messages
from harness.groq_client import read_limit_kind
from harness.groq_client import read_wait_seconds


# ------------------------------------------------------------------
# Fake Groq limit messages (written the same way Groq writes them)
# ------------------------------------------------------------------
FAKE_DAILY_LIMIT_MESSAGE = (
    "Error code: 429 - Rate limit reached for model `openai/gpt-oss-20b` in organization "
    "`org_test` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199990, "
    "Requested 500. Please try again in 3m20s."
)

FAKE_PER_MINUTE_LIMIT_MESSAGE = (
    "Error code: 429 - Rate limit reached for model `openai/gpt-oss-20b` in organization "
    "`org_test` service tier `on_demand` on requests per minute (RPM): Limit 30, Used 30, "
    "Requested 1. Please try again in 1.5s."
)

# Each row: (message, expected limit kind, expected wait in seconds)
READING_TEST_CASES = [
    (FAKE_DAILY_LIMIT_MESSAGE, "daily", 200.0),
    (FAKE_PER_MINUTE_LIMIT_MESSAGE, "per_minute", 1.5),
    ("... on tokens per minute (TPM): ... Please try again in 350ms.", "per_minute", 0.35),
    ("... on requests per day (RPD): ... Please try again in 2m3.5s.", "daily", 123.5),
    ("Something else went wrong.", "unknown", None),
]


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - main_model (str): main model to check. Default: config.MAIN_MODEL_NAME.
            - helper_model (str): helper model to check. Default:
              config.HELPER_MODEL_NAME.
            - skip_model_calls (bool): skip the two real test messages.
              Default: False.
    """
    parser = argparse.ArgumentParser(description="Check the Groq connection, the model names and key switching.")
    parser.add_argument(
        "--main-model",
        default=config.MAIN_MODEL_NAME,
        help=f"Main model to check (default: {config.MAIN_MODEL_NAME}).",
    )
    parser.add_argument(
        "--helper-model",
        default=config.HELPER_MODEL_NAME,
        help=f"Helper model to check (default: {config.HELPER_MODEL_NAME}).",
    )
    parser.add_argument(
        "--skip-model-calls",
        action="store_true",
        help="Skip step 3 (the two real test messages). Steps 1, 2 and 4 still run.",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Small printing helpers
# ------------------------------------------------------------------
def print_step_title(step_number, total_steps, title):
    """Print a title for one step, like "[2/4] List Groq models", with a line under it.

    Args:
        step_number (int): This step's number, counting from 1.
        total_steps (int): How many steps there are.
        title (str): What the step does.

    Returns:
        None.
    """
    print()
    print(f"[{step_number}/{total_steps}] {title}")
    print("-" * 70)


def shorten(text, maximum_length):
    """Cut long text so it fits on one line, adding "..." at the end.

    Line breaks are replaced by spaces and spaces at both ends are trimmed.

    Args:
        text (str or any): The value to show. Non-text values are turned into text.
        maximum_length (int): The largest number of characters to keep.

    Returns:
        str: The text unchanged if short enough, otherwise cut with "...".
    """
    text = str(text).replace("\n", " ").strip()
    if len(text) <= maximum_length:
        return text
    return text[:maximum_length] + "..."


def pass_or_fail(is_ok):
    """Turn True or False into the word "PASS" or "FAIL".

    Args:
        is_ok (bool): The result of a check.

    Returns:
        str: "PASS" if is_ok is True, otherwise "FAIL".
    """
    if is_ok:
        return "PASS"
    return "FAIL"


# ------------------------------------------------------------------
# Step 2: model list
# ------------------------------------------------------------------
def find_similar_models(all_model_names, wanted_model_name):
    """Suggest models whose names are close to a wanted model name.

    The family is the part of the name before "/" (for example "qwen" in
    "qwen/qwen3.8-27b"). Every model whose name contains it is suggested.

    Args:
        all_model_names (list of str): Every model name Groq offers.
        wanted_model_name (str): The model name that was not found.

    Returns:
        list of str: Similar model names, in the same order as all_model_names.
            Empty if none are similar.
    """
    # The family is the first part of the name: 'qwen/qwen3.6-27b' -> 'qwen'.
    family = wanted_model_name.split("/")[0].lower()

    similar_models = []
    for model_name in all_model_names:
        if family in model_name.lower():
            similar_models.append(model_name)
    return similar_models


def check_model_list(groq_client, main_model_name, helper_model_name):
    """List every model Groq offers, mark ours, and check that ours are there.

    If a model is missing, it prints the closest names so you can pick one.

    Args:
        groq_client (GroqClient): A ready client.
        main_model_name (str): The main model name to look for.
        helper_model_name (str): The helper model name to look for.

    Returns:
        tuple: Two values (bool): main_found and helper_found.
    """
    all_model_names = groq_client.list_available_models()
    print(f"  Groq offers {len(all_model_names)} models:")
    print()

    # Print every model, and mark our two.
    for model_name in all_model_names:
        marker = " "
        note = ""
        if model_name == main_model_name:
            marker = "*"
            note = "  <- main model"
        if model_name == helper_model_name:
            marker = "*"
            note = "  <- helper model"
        print(f"    {marker} {model_name}{note}")

    main_found = main_model_name in all_model_names
    helper_found = helper_model_name in all_model_names

    print()
    print(f"  Main model   {main_model_name:<34} {'found' if main_found else 'NOT FOUND'}")
    print(f"  Helper model {helper_model_name:<34} {'found' if helper_found else 'NOT FOUND'}")

    # If a model is missing, suggest the closest names.
    for model_name, found in [(main_model_name, main_found), (helper_model_name, helper_found)]:
        if found:
            continue
        similar_models = find_similar_models(all_model_names, model_name)
        if len(similar_models) > 0:
            print(f"  Similar to {model_name}: {', '.join(similar_models)}")
            print("  -> change the model name in config.py, or try one with --main-model / --helper-model")

    return main_found, helper_found


# ------------------------------------------------------------------
# Step 3: one real test message per model
# ------------------------------------------------------------------
def send_test_message(groq_client, model_name, role):
    """Send one short test message to a model and print its reply and numbers.

    The model is asked to reply with one exact sentence. Errors are caught and
    printed as "FAILED: ..." instead of stopping the script.

    Args:
        groq_client (GroqClient): A ready client.
        model_name (str): The Groq model name to test.
        role (str): "main" or "helper". Picks the temperature, output limit and
            extra settings from config.py.

    Returns:
        bool: True if the model sent back a non-empty reply, otherwise False.
    """
    messages = make_messages(
        "You are a test assistant. Follow the instruction exactly.",
        f"Reply with exactly this sentence and nothing else: Hello from the {role} model.",
    )

    # Use the settings from config.py for this role.
    if role == "main":
        temperature = config.MAIN_MODEL_TEMPERATURE
        max_output_tokens = config.MAIN_MODEL_MAX_OUTPUT_TOKENS
        extra_settings = config.MAIN_MODEL_EXTRA_SETTINGS
    else:
        temperature = config.HELPER_MODEL_TEMPERATURE
        max_output_tokens = config.HELPER_MODEL_MAX_OUTPUT_TOKENS
        extra_settings = config.HELPER_MODEL_EXTRA_SETTINGS

    print(f"  {role.capitalize()} model ({model_name}):")
    try:
        reply = groq_client.ask(
            messages=messages,
            model_name=model_name,
            role=role,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            extra_settings=extra_settings,
        )

    except AllKeysUsedUpError as error:
        print(f"    FAILED: {error}")
        return False

    except RequestTooLargeError as error:
        print(f"    FAILED: {error}")
        return False

    except groq.APIStatusError as error:
        # For example 404 (model not found) or 400 (a setting the model does not accept).
        print(f"    FAILED: error {error.status_code}: {shorten(error.message, 150)}")
        return False

    except groq.APIConnectionError as error:
        print(f"    FAILED: could not reach Groq ({type(error).__name__}). Check the internet connection.")
        return False

    print(f"    Reply    : {shorten(reply.text, 80)}")
    if reply.thinking_text != "":
        print(f"    Thinking : {len(reply.thinking_text)} characters (kept apart from the reply)")
    print(f"    Tokens   : {reply.prompt_tokens} in, {reply.completion_tokens} out")
    print(f"    Time     : {reply.seconds_taken:.2f} s")
    return reply.text != ""


# ------------------------------------------------------------------
# Step 4: fake limit tests (no real calls)
# ------------------------------------------------------------------
def test_reading_limit_messages():
    """Check that the limit kind and the waiting time are read correctly from Groq messages.

    Uses the examples in READING_TEST_CASES and prints one row per example.
    No real calls are made.

    Args:
        None.

    Returns:
        bool: True if every example was read correctly.
    """
    print(f"  {'Message (start)':<44} {'Kind':<11} {'Wait (s)':>9}  Result")
    print(f"  {'-' * 44} {'-' * 11} {'-' * 9}  {'-' * 6}")

    all_correct = True
    for message, expected_kind, expected_wait in READING_TEST_CASES:
        found_kind = read_limit_kind(message)
        found_wait = read_wait_seconds(message)

        kind_is_correct = found_kind == expected_kind
        if expected_wait is None:
            wait_is_correct = found_wait is None
        else:
            wait_is_correct = found_wait is not None and abs(found_wait - expected_wait) < 0.001

        is_correct = kind_is_correct and wait_is_correct
        if not is_correct:
            all_correct = False

        wait_text = "-" if found_wait is None else f"{found_wait:.2f}"
        short_message = shorten(message.replace("Error code: 429 - ", ""), 42)
        print(f"  {short_message:<44} {found_kind:<11} {wait_text:>9}  {pass_or_fail(is_correct)}")

    return all_correct


def test_daily_limit_switch():
    """Check that a fake daily limit on the first key switches to the second key.

    No real calls are made and no key is really used up.

    Args:
        None.

    Returns:
        bool: True if the switch went from key position 0 to 1. Also True (with a
            "Skipped" note) when there are fewer than 2 keys.
    """
    groq_client = GroqClient(show_messages=True)
    model_name = config.HELPER_MODEL_NAME

    if groq_client.number_of_keys < 2:
        print("  Skipped: this test needs at least 2 keys.")
        return True

    position_before = groq_client.get_current_key_position(model_name)
    groq_client.handle_limit_error(model_name, FAKE_DAILY_LIMIT_MESSAGE, None, 0)
    position_after = groq_client.current_key_position_per_model[model_name]

    switched_correctly = position_before == 0 and position_after == 1
    print(f"  Daily limit -> moved from {groq_client.key_label(position_before)} "
          f"to {groq_client.key_label(position_after)}: {pass_or_fail(switched_correctly)}")
    return switched_correctly


def test_per_minute_wait():
    """Check what a fake per-minute limit does, for the mode set in config.py.

    - "rotate" (config.PER_MINUTE_LIMIT_ACTION): the first key starts cooling down and
      the client moves to the second key at once, without waiting.
    - "wait": the client waits about 2.5 seconds (the 1.5 s in the fake message plus
      config.EXTRA_WAIT_SECONDS) and keeps the same key.
    No real calls are made.

    Args:
        None.

    Returns:
        bool: True if the client did what the chosen mode says. In "rotate" mode with
            fewer than 2 keys, the test is skipped and counts as passed.

    Example:
        "rotate" mode prints:
            Per-minute limit (rotate) -> moved from key 1 of 33 to key 2 of 33 without waiting: PASS
    """
    groq_client = GroqClient(show_messages=True)
    model_name = config.HELPER_MODEL_NAME
    position_before = groq_client.get_current_key_position(model_name)

    # "rotate": expect a switch to the next key, with no waiting.
    if config.PER_MINUTE_LIMIT_ACTION == "rotate":
        if groq_client.number_of_keys < 2:
            print("  Skipped: rotating needs at least 2 keys.")
            return True

        groq_client.handle_limit_error(model_name, FAKE_PER_MINUTE_LIMIT_MESSAGE, None, 0)
        position_after = groq_client.current_key_position_per_model[model_name]
        first_key_is_cooling = position_before in groq_client.cooling_until_per_model[model_name]

        rotated_correctly = (
            position_after == position_before + 1
            and first_key_is_cooling
            and groq_client.total_seconds_waited == 0
        )
        print(
            f"  Per-minute limit (rotate) -> moved from {groq_client.key_label(position_before)} "
            f"to {groq_client.key_label(position_after)} without waiting: {pass_or_fail(rotated_correctly)}"
        )
        return rotated_correctly

    # "wait": expect a short wait on the same key.
    waits_on_this_key = groq_client.handle_limit_error(model_name, FAKE_PER_MINUTE_LIMIT_MESSAGE, None, 0)
    position_after = groq_client.current_key_position_per_model[model_name]

    kept_same_key = position_before == position_after and waits_on_this_key == 1
    print(f"  Per-minute limit (wait) -> stayed on {groq_client.key_label(position_after)}: "
          f"{pass_or_fail(kept_same_key)}")
    return kept_same_key


def test_all_keys_used_up():
    """Check that using up every key ends in the clean stop message.

    Uses a client with 2 fake keys and two fake daily limits. No real calls are made.

    Args:
        None.

    Returns:
        bool: True if AllKeysUsedUpError was raised with its message.
    """
    groq_client = GroqClient(api_keys=["fake_key_a", "fake_key_b"], show_messages=True)
    model_name = config.HELPER_MODEL_NAME
    groq_client.get_current_key_position(model_name)

    try:
        groq_client.handle_limit_error(model_name, FAKE_DAILY_LIMIT_MESSAGE, None, 0)
        groq_client.handle_limit_error(model_name, FAKE_DAILY_LIMIT_MESSAGE, None, 0)
    except AllKeysUsedUpError as error:
        print(f"  Stop message: \"{error}\"")
        print("  All keys used up -> clean stop: PASS")
        return True

    print("  All keys used up -> clean stop: FAIL (no stop message)")
    return False


# ------------------------------------------------------------------
# Main steps
# ------------------------------------------------------------------
def main():
    """Run the four checks and print a summary table.

    Steps: load the keys, list the models, send one test message per model
    (unless --skip-model-calls), and test key switching with fake messages.

    Args:
        None. Settings come from the terminal (see parse_arguments).

    Returns:
        None. Results are printed to the terminal.
    """
    arguments = parse_arguments()
    total_steps = 4
    results = []

    print("=" * 70)
    print(f"Check Groq | main {arguments.main_model} | helper {arguments.helper_model}")
    print("=" * 70)

    # Step 1: load the keys.
    print_step_title(1, total_steps, "Load API keys")
    groq_client = GroqClient(show_messages=True)
    results.append(("API keys loaded", True, f"{groq_client.number_of_keys} keys"))

    # Step 2: list the models.
    print_step_title(2, total_steps, "List Groq models")
    main_found, helper_found = check_model_list(groq_client, arguments.main_model, arguments.helper_model)
    results.append(("Main model on Groq", main_found, arguments.main_model))
    results.append(("Helper model on Groq", helper_found, arguments.helper_model))

    # Step 3: one real message per model.
    print_step_title(3, total_steps, "Send one test message to each model")
    if arguments.skip_model_calls:
        print("  Skipped (--skip-model-calls).")
    else:
        main_replied = send_test_message(groq_client, arguments.main_model, "main")
        print()
        helper_replied = send_test_message(groq_client, arguments.helper_model, "helper")
        results.append(("Main model replied", main_replied, ""))
        results.append(("Helper model replied", helper_replied, ""))
        groq_client.print_usage_summary()

    # Step 4: fake limit tests.
    print_step_title(4, total_steps, "Key switching with fake limit messages (no real calls)")
    reading_ok = test_reading_limit_messages()
    print()
    daily_ok = test_daily_limit_switch()
    print()
    per_minute_ok = test_per_minute_wait()
    print()
    used_up_ok = test_all_keys_used_up()
    results.append(("Read limit messages", reading_ok, ""))
    results.append(("Daily limit switches key", daily_ok, ""))
    results.append((f"Per-minute limit ({config.PER_MINUTE_LIMIT_ACTION})", per_minute_ok, ""))
    results.append(("All keys used up stops", used_up_ok, ""))

    # Summary.
    print()
    print("=" * 70)
    print("Summary")
    print("=" * 70)
    for check_name, is_ok, detail in results:
        print(f"  {check_name:<28} {pass_or_fail(is_ok):<6} {detail}")

    number_passed = 0
    for _, is_ok, _ in results:
        if is_ok:
            number_passed = number_passed + 1
    print("-" * 70)
    print(f"  {number_passed} of {len(results)} checks passed")


if __name__ == "__main__":
    main()
