"""
The ONE door to Groq. Every model call in the project goes through this file.

What it does:
- Reads all Groq API keys from the .env file in the project folder, written as:
      GROQ_API_KEY_1=...
      GROQ_API_KEY_2=...
      ...
- Sends messages to the main model or the helper model and returns the reply.
- Handles Groq's limits by itself:
    * DAILY limit (tokens or requests per day): this key is used up for today
      for this model, so it switches to the next key and carries on.
    * PER-MINUTE limit (tokens or requests per minute): with
      config.PER_MINUTE_LIMIT_ACTION = "rotate" (the default), this key "cools down"
      for the time Groq asks for, and the call moves at once to the next key that is
      free. The key is used again once its wait is over. It only waits when EVERY key
      is cooling down. With "wait", it waits on the same key instead.
      A per-minute limit never uses up a key: it is free again after the wait.
    * Every key used up for a model: it raises AllKeysUsedUpError. The
      experiment script catches it, saves its progress and stops cleanly.
- Retries short network or server errors a few times before giving up.
- Counts calls, tokens and time for the main and helper models separately,
  because every result table needs these numbers.
- Prints only the key NUMBER (for example "key 7 of 29"), never the key itself.

Groq's daily limits are counted per model. So a key that is used up for the
main model may still work for the helper model. This file tracks used-up keys
for each model separately.

How an experiment script uses it:

    from harness.groq_client import AllKeysUsedUpError, GroqClient, make_messages

    groq_client = GroqClient()
    try:
        messages = make_messages("You are a helpful assistant.", "Say hello.")
        reply = groq_client.ask_main_model(messages)
        print(reply.text)
    except AllKeysUsedUpError as error:
        save_progress()          # the experiment's own function
        print(error)

For an answer in a fixed format (LangChain structured output, used by the
triplet maker), use groq_client.ask_with_format(...): same key switching.
"""

import os
import re
import time
from dataclasses import dataclass

import groq
from dotenv import load_dotenv
from tqdm import tqdm

import config


# ------------------------------------------------------------------
# Special errors that experiment scripts can catch
# ------------------------------------------------------------------
class AllKeysUsedUpError(Exception):
    """Raised when every API key has hit its daily limit for one model.

    The experiment script should catch it, save its progress, print the error
    message and stop. Rerunning the same command the next day continues the run.

    Example:
        try:
            reply = groq_client.ask_main_model(messages)
        except AllKeysUsedUpError as error:
            save_progress()
            print(error)
    """


# How much of Groq's own error text is kept in a RequestTooLargeError message.
GROQ_ERROR_TEXT_MAX_CHARACTERS = 400


class RequestTooLargeError(Exception):
    """Raised when one request is bigger than the model accepts (Groq error 413).

    Waiting or switching keys does not help: send less text in one call.
    """


# ------------------------------------------------------------------
# The reply returned for every call
# ------------------------------------------------------------------
@dataclass
class ModelReply:
    """One answer from a model, plus the numbers recorded for every call.

    Attributes:
        text (str): The answer itself, with any thinking part removed.
        thinking_text (str): The model's thinking, if it wrote any inside
            <think> ... </think>. Often "".
        model_name (str): Which model answered (for example "openai/gpt-oss-20b").
        role (str): "main" or "helper".
        prompt_tokens (int): Tokens sent to the model (0 if Groq did not say).
        completion_tokens (int): Tokens the model wrote (0 if Groq did not say).
        seconds_taken (float): Time for this call, including any waiting for limits.
    """

    text: str                # the answer itself (thinking removed, if any)
    thinking_text: str       # the model's thinking, if it wrote any (often empty)
    model_name: str          # which model answered
    role: str                # "main" or "helper"
    prompt_tokens: int       # tokens sent to the model
    completion_tokens: int   # tokens the model wrote
    seconds_taken: float     # time for this call, including any waiting


# ------------------------------------------------------------------
# Reading the API keys
# ------------------------------------------------------------------
def read_key_number(variable_name):
    """Return the number at the end of a key name, or None if it is not a key name.

    A key name is config.GROQ_API_KEY_PREFIX ("GROQ_API_KEY_") followed by digits only.

    Args:
        variable_name (str): The name of an environment variable.

    Returns:
        int or None: The key number, or None for any other name.

    Example:
        "GROQ_API_KEY_7" gives 7; "GROQ_API_KEY_X" gives None; "HOME" gives None.
    """
    if not variable_name.startswith(config.GROQ_API_KEY_PREFIX):
        return None

    number_part = variable_name[len(config.GROQ_API_KEY_PREFIX):]
    if not number_part.isdigit():
        return None

    return int(number_part)


def find_keys_in_text(text):
    """Find every "GROQ_API_KEY_<number>=<key>" in a piece of text.

    It works whether the pairs are on separate lines or were joined into one line
    (some secret boxes, like Kaggle's, can turn line breaks into spaces).

    Args:
        text (str): Any text, for example the whole .env file.

    Returns:
        list of tuple: (key_number, key_value) pairs, in the order they were found.

    Example:
        find_keys_in_text("GROQ_API_KEY_1=abc GROQ_API_KEY_2=def")  ->  [(1, "abc"), (2, "def")]
    """
    pattern = re.escape(config.GROQ_API_KEY_PREFIX) + r"(\d+)\s*=\s*[\"']?([^\s\"',]+)"
    found_pairs = []
    for match in re.finditer(pattern, text):
        key_number = int(match.group(1))
        key_value = match.group(2)
        found_pairs.append((key_number, key_value))
    return found_pairs


def load_api_keys():
    """Read every GROQ_API_KEY_<number> key from the .env file and the environment, sorted by number.

    The .env file is loaded into the environment first, so a key set directly in
    the terminal environment is also found. Lines with an empty value are skipped.
    Gaps in the numbers (for example no key 5) are fine. If several keys were
    joined into one value (line breaks lost, as can happen with a Kaggle secret),
    they are split apart again. The environment variable GROQ_ENV may also hold
    the whole text of a .env file.

    Args:
        None. Reads config.ENV_FILE_PATH and the environment variables.

    Returns:
        tuple: Two lists of the same length, in order of key number.
            - api_keys (list of str): the keys themselves.
            - key_numbers (list of int): their numbers in the .env file, used only
              for printing (for example "key 7 of 29").

    Raises:
        SystemExit: If no key is found. The program stops with a short message
            saying whether .env was missing or had no numbered key lines.
    """
    # Step 1: load the .env file into the environment variables.
    env_file_found = load_dotenv(config.ENV_FILE_PATH)

    # Step 2: write every key variable back as text ("NAME=value"), plus GROQ_ENV if set,
    # so one search can find all keys, even ones that were joined into one value.
    all_key_text = ""
    for variable_name in os.environ:
        if read_key_number(variable_name) is not None:
            all_key_text += f"{variable_name}={os.environ[variable_name]}\n"
    all_key_text += os.environ.get("GROQ_ENV", "")

    # Step 3: collect the keys; if a number appears twice, keep the first one found.
    numbered_keys = []
    numbers_seen = set()
    for key_number, key_value in find_keys_in_text(all_key_text):
        if key_number in numbers_seen:
            continue
        numbers_seen.add(key_number)
        numbered_keys.append((key_number, key_value))

    # Sort by number, so key 1 is used first, then key 2, and so on.
    numbered_keys.sort()

    key_numbers = []
    api_keys = []
    for key_number, key_value in numbered_keys:
        key_numbers.append(key_number)
        api_keys.append(key_value)

    # Step 4: stop with a clear message (no long error trace) if nothing was found.
    if len(api_keys) == 0:
        env_file_text = config.show_path(config.ENV_FILE_PATH)
        if env_file_found:
            reason = f"{env_file_text} was found, but it has no lines named {config.GROQ_API_KEY_PREFIX}<number>."
        else:
            reason = f"{env_file_text} was not found in the project folder."
        raise SystemExit(
            f"No Groq API keys found. {reason}\n"
            f"Write them in {env_file_text} like this:\n"
            f"    {config.GROQ_API_KEY_PREFIX}1=your_first_key\n"
            f"    {config.GROQ_API_KEY_PREFIX}2=your_second_key"
        )

    return api_keys, key_numbers


# ------------------------------------------------------------------
# Reading Groq's limit error messages
# ------------------------------------------------------------------
# A Groq limit message looks like this:
#   "Rate limit reached for model `openai/gpt-oss-20b` ... on tokens per minute (TPM):
#    Limit 250000, Used 249000, Requested 3000. Please try again in 1.2s."
# These two functions read the kind of limit and the waiting time from it.

def read_limit_kind(error_text):
    """Find out which kind of limit a Groq error message is about.

    Args:
        error_text (str): The text of a Groq limit error.

    Returns:
        str: One of
            - "daily": a per-day limit, tokens (TPD) or requests (RPD);
            - "per_minute": a per-minute limit, tokens (TPM) or requests (RPM);
            - "unknown": the message names neither.

    Example:
        "... on tokens per day (TPD): Limit 200000 ..." gives "daily"
    """
    lowered_text = error_text.lower()

    if "per day" in lowered_text or "(tpd)" in lowered_text or "(rpd)" in lowered_text:
        return "daily"

    if "per minute" in lowered_text or "(tpm)" in lowered_text or "(rpm)" in lowered_text:
        return "per_minute"

    return "unknown"


def read_wait_seconds(error_text):
    """Read how long Groq asks us to wait, from its error message.

    Understands hours (h), minutes (m), seconds (s) and milliseconds (ms), alone
    or together.

    Args:
        error_text (str): The text of a Groq limit error.

    Returns:
        float or None: The waiting time in seconds, or None if the message does
            not contain "try again in ...".

    Example:
        "Please try again in 2m3.5s." gives 123.5
        "Please try again in 350ms." gives 0.35
    """
    found = re.search(r"try again in ([0-9hms.]+)", error_text)
    if found is None:
        return None

    wait_text = found.group(1)

    # Split '2m3.5s' into pieces: ('2', 'm'), ('3.5', 's').
    # 'ms' is listed first so that '350ms' is not read as minutes.
    pieces = re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", wait_text)
    if len(pieces) == 0:
        return None

    total_seconds = 0.0
    for number_text, unit in pieces:
        number = float(number_text)
        if unit == "h":
            total_seconds = total_seconds + number * 3600
        elif unit == "m":
            total_seconds = total_seconds + number * 60
        elif unit == "s":
            total_seconds = total_seconds + number
        elif unit == "ms":
            total_seconds = total_seconds + number / 1000
    return total_seconds


def read_retry_after_header(error):
    """Read the "retry-after" header (in seconds) from a Groq error, if it has one.

    Used only when the error message itself does not say how long to wait.

    Args:
        error (groq.APIStatusError): An error raised by the Groq library.

    Returns:
        float or None: The seconds to wait, or None if there is no such header or
            its value is not a number.
    """
    response = getattr(error, "response", None)
    if response is None:
        return None

    header_value = response.headers.get("retry-after")
    if header_value is None:
        return None

    try:
        return float(header_value)
    except ValueError:
        return None


# ------------------------------------------------------------------
# Splitting thinking from the answer
# ------------------------------------------------------------------
def split_thinking_from_answer(raw_text):
    """Split a model's raw text into the answer and its thinking part.

    Some models (like Qwen) write their thinking inside <think> ... </think>
    before the answer. Keeping it apart keeps the answer clean.

    Args:
        raw_text (str or None): The text the model returned. None is treated as "".

    Returns:
        tuple: Two texts, both with spaces trimmed.
            - answer_text (str): everything outside the thinking part.
            - thinking_text (str): the text inside <think> ... </think>, or "".

    Example:
        "<think>Let me check.</think>Hello!" gives ("Hello!", "Let me check.")
    """
    if raw_text is None:
        return "", ""

    if "<think>" not in raw_text or "</think>" not in raw_text:
        return raw_text.strip(), ""

    start_position = raw_text.find("<think>")
    end_position = raw_text.find("</think>")
    thinking_text = raw_text[start_position + len("<think>"):end_position]
    answer_text = raw_text[:start_position] + raw_text[end_position + len("</think>"):]
    return answer_text.strip(), thinking_text.strip()


def make_messages(system_text, user_text):
    """Build the message list Groq expects, from a system text and a user text.

    Args:
        system_text (str): Instructions that set the model's behaviour.
        user_text (str): The actual request or question.

    Returns:
        list of dict: Two messages, each with the keys "role" and "content".

    Example:
        make_messages("You are a helpful assistant.", "Say hello.")
    """
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    return messages


# ------------------------------------------------------------------
# The client
# ------------------------------------------------------------------
class GroqClient:
    """Sends messages to Groq, switching between API keys automatically.

    Create one client per run and use it for every call, so the key state and the
    usage counters stay in one place.

    Attributes:
        api_keys (list of str): All keys, in order of key number.
        key_numbers (list of int): The key numbers from .env, used for printing.
        number_of_keys (int): How many keys there are.
        show_messages (bool): Whether key switches and waits are printed.
        show_per_minute_messages (bool): Whether the short per-minute limit
            messages are printed too (switching to a cooled key, short waits).
            Read from config.SHOW_PER_MINUTE_KEY_MESSAGES; False if it is not set.
        current_key_position_per_model (dict): Model name mapped to the position
            (counting from 0) of the key it uses now.
        used_up_key_positions_per_model (dict): Model name mapped to the set of key
            positions used up today for that model.
        cooling_until_per_model (dict): Model name mapped to a dict of key position ->
            the time (from time.time()) when that key is free again after a
            per-minute limit. Keys not in the dict are free.
        per_minute_hits_per_model (dict): Model name mapped to a dict of key position ->
            how many per-minute limits in a row that key has hit.
        usage_per_role (dict): "main" or "helper" mapped to its counters (calls,
            prompt_tokens, completion_tokens, seconds).
        number_of_key_switches (int): How many times a key was switched in this run.
        total_seconds_waited (float): Total time spent waiting for limits and errors.
    """

    def __init__(self, api_keys=None, show_messages=True):
        """Load the API keys and get ready to send messages.

        Args:
            api_keys (list of str or None): The keys to use. Leave as None (the normal
                way) to read them from the .env file with load_api_keys. Given keys
                are numbered 1, 2, 3, ... for printing.
            show_messages (bool): If True, print key switches and waits. Default: True.

        Raises:
            SystemExit: If api_keys is None and no key is found in .env.
        """
        if api_keys is None:
            api_keys, key_numbers = load_api_keys()
        else:
            # Keys given directly: number them 1, 2, 3, ...
            key_numbers = list(range(1, len(api_keys) + 1))

        self.api_keys = api_keys
        self.key_numbers = key_numbers
        self.number_of_keys = len(api_keys)
        self.show_messages = show_messages

        # Per-minute limits happen all the time and are handled by themselves,
        # so their messages are hidden unless config.py turns them on with
        # SHOW_PER_MINUTE_KEY_MESSAGES = True. Daily limits are always shown.
        self.show_per_minute_messages = getattr(config, "SHOW_PER_MINUTE_KEY_MESSAGES", False)

        # For each model: which key it uses now, and which keys are used up today.
        # Key positions start at 0 inside the code (position 0 = the first key).
        self.current_key_position_per_model = {}
        self.used_up_key_positions_per_model = {}

        # For each model: when each cooling key is free again, and how many
        # per-minute limits in a row each key has hit.
        self.cooling_until_per_model = {}
        self.per_minute_hits_per_model = {}

        # One Groq connection object per key, made only when first needed.
        self.connection_per_key_position = {}

        # Counters for the results tables, kept separately for "main" and "helper".
        self.usage_per_role = {}

        # Groq's own text of the first limit message is shown once (see ask_with_format).
        self.limit_message_shown = False
        self.number_of_key_switches = 0
        self.total_seconds_waited = 0.0

        self.print_message(f"[keys] {self.number_of_keys} API keys loaded")

    # -------------------------------------------------- small helpers
    def print_message(self, message):
        """Print a message without breaking any tqdm progress bar on screen.

        Nothing is printed when show_messages is False.

        Args:
            message (str): The text to print.

        Returns:
            None.
        """
        if self.show_messages:
            tqdm.write(message)

    def print_per_minute_message(self, message):
        """Print a message about a per-minute limit, only if those are turned on.

        Per-minute limits are short and handled by themselves, so by default they
        are not printed (see show_per_minute_messages).

        Args:
            message (str): The text to print.

        Returns:
            None.
        """
        if self.show_per_minute_messages:
            self.print_message(message)

    def key_label(self, key_position):
        """Return a label for a key that is safe to print, like "key 7 of 29".

        The number is the one from the .env file (GROQ_API_KEY_7 gives key 7).
        The key itself is never shown.

        Args:
            key_position (int): The key's position in the list, counting from 0.
                Must be smaller than number_of_keys.

        Returns:
            str: The label.
        """
        return f"key {self.key_numbers[key_position]} of {self.number_of_keys}"

    def get_connection(self, key_position):
        """Return the Groq connection object for one key, making it the first time it is needed.

        The connection is made with max_retries=0, so the Groq library never retries
        by itself: this class decides when to wait and when to switch keys.

        Args:
            key_position (int): The key's position in the list, counting from 0.

        Returns:
            groq.Groq: The connection object for that key.
        """
        if key_position not in self.connection_per_key_position:
            # max_retries=0: the Groq library must NOT retry by itself,
            # because this file decides when to wait and when to switch keys.
            self.connection_per_key_position[key_position] = groq.Groq(
                api_key=self.api_keys[key_position],
                max_retries=0,
                timeout=config.REQUEST_TIMEOUT_SECONDS,
            )
        return self.connection_per_key_position[key_position]

    def get_current_key_position(self, model_name):
        """Return the position of the key a model uses now.

        The first time a model is used, it starts at the first key (position 0) with
        no used-up keys.

        Args:
            model_name (str): The Groq model name.

        Returns:
            int: The key position, counting from 0.
        """
        if model_name not in self.current_key_position_per_model:
            self.current_key_position_per_model[model_name] = 0
            self.used_up_key_positions_per_model[model_name] = set()
            self.cooling_until_per_model[model_name] = {}
            self.per_minute_hits_per_model[model_name] = {}
        return self.current_key_position_per_model[model_name]

    def wait(self, seconds, reason, is_per_minute_limit=False):
        """Wait some seconds, print why, and add the time to total_seconds_waited.

        Args:
            seconds (float): How long to wait. Must be 0 or more.
            reason (str): A short reason shown in the message.
            is_per_minute_limit (bool): True when the wait is for a per-minute limit.
                Its message is then hidden unless per-minute messages are turned on.

        Returns:
            None.
        """
        message = f"    [keys] {reason}; waiting {seconds:.1f} s"
        if is_per_minute_limit:
            self.print_per_minute_message(message)
        else:
            self.print_message(message)
        time.sleep(seconds)
        self.total_seconds_waited = self.total_seconds_waited + seconds

    # -------------------------------------------------- switching keys
    def mark_key_used_up_and_switch(self, model_name, reason):
        """Mark the model's current key as used up, and move the model to the next free key.

        It looks at the keys after the current one and goes round to the start if
        needed. A key used up for one model can still be used by another model.

        Args:
            model_name (str): The Groq model name. get_current_key_position must have
                been called for it before.
            reason (str): Why the key is used up, shown in the message (for example
                "hit its daily limit").

        Returns:
            None. The model's current key position is changed.

        Raises:
            AllKeysUsedUpError: If every key is used up for this model.
        """
        old_position = self.current_key_position_per_model[model_name]
        used_up_positions = self.used_up_key_positions_per_model[model_name]
        used_up_positions.add(old_position)

        # Look at the keys after the current one, going round to the start if needed.
        for step in range(1, self.number_of_keys + 1):
            candidate_position = (old_position + step) % self.number_of_keys
            if candidate_position not in used_up_positions:
                self.current_key_position_per_model[model_name] = candidate_position
                self.number_of_key_switches = self.number_of_key_switches + 1
                self.print_message(
                    f"    [keys] {self.key_label(old_position)} {reason} for {model_name}; "
                    f"switched to {self.key_label(candidate_position)}"
                )
                return

        # No free key is left for this model.
        raise AllKeysUsedUpError(
            f"All {self.number_of_keys} API keys have run out for today. "
            f"Progress saved; rerun tomorrow to continue."
        )

    # -------------------------------------------------- cooling keys (per-minute limits)
    def switch_to_key(self, model_name, new_position, reason):
        """Move a model to another key, count the switch and print one line.

        Nothing happens if the model already uses that key. The line is printed only
        when per-minute messages are turned on, because this switch is used for
        keys that are cooling down after a per-minute limit.

        Args:
            model_name (str): The Groq model name. get_current_key_position must have
                been called for it before.
            new_position (int): The key position to use from now on, counting from 0.
            reason (str): Why the switch happens, shown before "switched to ...".

        Returns:
            None.

        Example:
            self.switch_to_key("qwen/qwen3.8-27b", 1, "key 1 of 33 hit the per-minute limit (free again in 25 s)")
            prints:  [keys] key 1 of 33 hit the per-minute limit (free again in 25 s); switched to key 2 of 33
        """
        old_position = self.current_key_position_per_model[model_name]
        if new_position == old_position:
            return
        self.current_key_position_per_model[model_name] = new_position
        self.number_of_key_switches = self.number_of_key_switches + 1
        self.print_per_minute_message(f"    [keys] {reason}; switched to {self.key_label(new_position)}")

    def find_free_key_position(self, model_name):
        """Find the next key that is neither used up nor cooling down for this model.

        It looks at the keys AFTER the current one first and goes round to the start,
        so the keys take turns and the key that just hit a limit is tried last.

        Args:
            model_name (str): The Groq model name. get_current_key_position must have
                been called for it before.

        Returns:
            int or None: The position of a free key, or None if every key that is not
                used up is still cooling down.

        Example:
            With 3 keys, the current key 1 cooling and key 2 free:
            find_free_key_position(model_name)  ->  1   (position 1 = key 2)
        """
        current_position = self.current_key_position_per_model[model_name]
        used_up_positions = self.used_up_key_positions_per_model[model_name]
        cooling_until = self.cooling_until_per_model[model_name]
        now = time.time()

        for step in range(1, self.number_of_keys + 1):
            candidate_position = (current_position + step) % self.number_of_keys
            if candidate_position in used_up_positions:
                continue
            free_again_at = cooling_until.get(candidate_position, 0.0)
            if free_again_at <= now:
                return candidate_position
        return None

    def find_soonest_free_key_position(self, model_name):
        """Among the keys that are not used up, find the one whose cooling ends first.

        Args:
            model_name (str): The Groq model name. get_current_key_position must have
                been called for it before.

        Returns:
            int or None: The key position, or None if every key is used up for today.

        Example:
            Key 1 free again in 20 s, key 2 in 5 s  ->  1   (position 1 = key 2)
        """
        used_up_positions = self.used_up_key_positions_per_model[model_name]
        cooling_until = self.cooling_until_per_model[model_name]

        soonest_position = None
        soonest_time = None
        for key_position in range(self.number_of_keys):
            if key_position in used_up_positions:
                continue
            free_again_at = cooling_until.get(key_position, 0.0)
            if soonest_time is None or free_again_at < soonest_time:
                soonest_position = key_position
                soonest_time = free_again_at
        return soonest_position

    def make_sure_current_key_is_ready(self, model_name, reason=None):
        """Before a call: if the current key is cooling down, move to a free key, or wait.

        Steps:
            1. The current key is free: nothing to do.
            2. Another key is free: switch to it at once (no waiting).
            3. Every key is cooling down: wait until the first one is free, then use it.
        With config.PER_MINUTE_LIMIT_ACTION = "wait", keys never cool down, so this
        does nothing.

        Args:
            model_name (str): The Groq model name. get_current_key_position must have
                been called for it before.
            reason (str or None): What to print before "switched to ...". None prints
                "<current key> is cooling down".

        Returns:
            None. The model's current key may change.

        Raises:
            AllKeysUsedUpError: If every key is used up for this model.

        Example:
            Key 1 is cooling for 20 more seconds and key 2 is free:
            self.make_sure_current_key_is_ready(model_name) switches to key 2 at once.
        """
        current_position = self.current_key_position_per_model[model_name]
        used_up_positions = self.used_up_key_positions_per_model[model_name]
        cooling_until = self.cooling_until_per_model[model_name]

        if reason is None:
            reason = f"{self.key_label(current_position)} is cooling down"

        # Step 1: the current key is free.
        current_is_free = cooling_until.get(current_position, 0.0) <= time.time()
        if current_is_free and current_position not in used_up_positions:
            return

        # Step 2: another key is free right now.
        free_position = self.find_free_key_position(model_name)
        if free_position is not None:
            self.switch_to_key(model_name, free_position, reason)
            return

        # Step 3: every key is cooling down; wait for the first one to be free.
        soonest_position = self.find_soonest_free_key_position(model_name)
        if soonest_position is None:
            raise AllKeysUsedUpError(
                f"All {self.number_of_keys} API keys have run out for today. "
                f"Progress saved; rerun tomorrow to continue."
            )
        seconds_left = cooling_until.get(soonest_position, 0.0) - time.time()
        if seconds_left > 0:
            self.wait(
                seconds_left,
                f"all keys are cooling down for {model_name}; "
                f"{self.key_label(soonest_position)} is free first",
                is_per_minute_limit=True,
            )
        self.switch_to_key(model_name, soonest_position, reason)

    def handle_limit_error(self, model_name, error_text, retry_after_seconds, waits_on_this_key):
        """Decide what to do after a limit error: switch keys, or wait.

        Rules:
            - Daily limit: the key is used up for today; switch to the next key.
            - Per-minute or unknown limit: the wait is the time Groq asks for (from the
              message, else the retry-after header, else
              config.DEFAULT_PER_MINUTE_WAIT_SECONDS), plus config.EXTRA_WAIT_SECONDS.
                * "rotate" (config.PER_MINUTE_LIMIT_ACTION): the key cools down for that
                  time, and the call moves at once to a free key. It waits only when
                  every key is cooling down.
                * "wait": wait on the same key, then try it again.
            - A key that hits config.MAX_PER_MINUTE_RETRIES_PER_KEY per-minute limits in
              a row (and one more) is treated as used up, in both modes.
        It is kept as its own function so check_groq_models.py can test it with fake
        messages, without any real calls.

        Args:
            model_name (str): The Groq model name. get_current_key_position must have
                been called for it before.
            error_text (str): The text of the limit error.
            retry_after_seconds (float or None): The retry-after header value, if any.
            waits_on_this_key (int): "wait" mode only: how many times the current key
                has already waited during this call. Must be 0 or more.

        Returns:
            int: "wait" mode: the new number of waits on the current key (one more
                after a wait, 0 after a switch). "rotate" mode: always 0.

        Raises:
            AllKeysUsedUpError: If a switch is needed and no free key is left.

        Example:
            "rotate" mode, key 1 gets "Please try again in 25s" on a per-minute limit:
            key 1 cools down for 26 s and the next call uses key 2 at once.
        """
        limit_kind = read_limit_kind(error_text)
        key_position = self.current_key_position_per_model[model_name]

        # Daily limit: this key is done for today for this model.
        if limit_kind == "daily":
            self.mark_key_used_up_and_switch(model_name, "hit its daily limit")
            return 0

        # The wait Groq asks for (from the message, or the header, or our default).
        wait_seconds = read_wait_seconds(error_text)
        if wait_seconds is None:
            wait_seconds = retry_after_seconds
        if wait_seconds is None:
            wait_seconds = config.DEFAULT_PER_MINUTE_WAIT_SECONDS
        wait_seconds = wait_seconds + config.EXTRA_WAIT_SECONDS

        # "rotate": let this key cool down and move to a free key straight away.
        if config.PER_MINUTE_LIMIT_ACTION == "rotate":
            hits_per_key = self.per_minute_hits_per_model[model_name]
            hits_per_key[key_position] = hits_per_key.get(key_position, 0) + 1

            # A key that keeps hitting its limit is treated as used up for today.
            if hits_per_key[key_position] > config.MAX_PER_MINUTE_RETRIES_PER_KEY:
                self.mark_key_used_up_and_switch(model_name, "kept hitting its limit")
                return 0

            self.cooling_until_per_model[model_name][key_position] = time.time() + wait_seconds
            self.make_sure_current_key_is_ready(
                model_name,
                f"{self.key_label(key_position)} hit the per-minute limit (free again in {wait_seconds:.0f} s)",
            )
            return 0

        # "wait": wait on the same key, unless it has waited too often already.
        if waits_on_this_key >= config.MAX_PER_MINUTE_RETRIES_PER_KEY:
            self.mark_key_used_up_and_switch(model_name, "kept hitting its limit")
            return 0

        self.wait(wait_seconds, f"{self.key_label(key_position)} hit the per-minute limit", is_per_minute_limit=True)
        return waits_on_this_key + 1

    # -------------------------------------------------- counting usage
    def record_usage(self, role, prompt_tokens, completion_tokens, seconds_taken):
        """Add one call's numbers to the counters of its role.

        Args:
            role (str): "main" or "helper". Any other name gets its own counters.
            prompt_tokens (int): Tokens sent in this call. Must be 0 or more.
            completion_tokens (int): Tokens written in this call. Must be 0 or more.
            seconds_taken (float): Time of this call. Must be 0 or more.

        Returns:
            None.
        """
        if role not in self.usage_per_role:
            self.usage_per_role[role] = {
                "calls": 0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "seconds": 0.0,
            }
        usage = self.usage_per_role[role]
        usage["calls"] = usage["calls"] + 1
        usage["prompt_tokens"] = usage["prompt_tokens"] + prompt_tokens
        usage["completion_tokens"] = usage["completion_tokens"] + completion_tokens
        usage["seconds"] = usage["seconds"] + seconds_taken

    def print_usage_summary(self):
        """Print a table of calls, tokens and time per role, plus key switches and waiting time.

        Args:
            None.

        Returns:
            None. The table is printed to the terminal.
        """
        print()
        print(f"  {'Model role':<10} {'Calls':>7} {'Tokens in':>12} {'Tokens out':>12} {'Seconds':>9}")
        print(f"  {'-' * 10} {'-' * 7} {'-' * 12} {'-' * 12} {'-' * 9}")
        for role in sorted(self.usage_per_role):
            usage = self.usage_per_role[role]
            print(
                f"  {role:<10} {usage['calls']:>7} {usage['prompt_tokens']:>12,} "
                f"{usage['completion_tokens']:>12,} {usage['seconds']:>9.1f}"
            )
        print(f"  Key switches: {self.number_of_key_switches} | time spent waiting: {self.total_seconds_waited:.1f} s")

    # -------------------------------------------------- the main call
    def ask(self, messages, model_name, role, temperature, max_output_tokens, extra_settings):
        """Send messages to one model and return its reply.

        It keeps trying until there is an answer: on per-minute limits it moves to a
        free key (or waits, see config.PER_MINUTE_LIMIT_ACTION), it switches keys on
        daily limits or refused keys, and it retries network or server
        errors with a growing wait (5 s, 10 s, 20 s, from
        config.NETWORK_ERROR_FIRST_WAIT_SECONDS).

        Args:
            messages (list of dict): The messages, each with "role" and "content"
                (see make_messages).
            model_name (str): The Groq model name.
            role (str): "main" or "helper". Used for the usage counters.
            temperature (float): Randomness of the answer. 0.0 is the least random.
                Groq accepts values from 0 to 2.
            max_output_tokens (int): The most tokens the model may write. Must be
                1 or more.
            extra_settings (dict): Extra settings passed to Groq as they are (for
                example {"reasoning_effort": "low"}). Use {} for none.

        Returns:
            ModelReply: The answer and its numbers.

        Raises:
            AllKeysUsedUpError: If every key is used up for this model.
            RequestTooLargeError: If the request is too big for the model (error 413).
            groq.APIConnectionError or groq.InternalServerError: If a network or server
                error repeats more than config.MAX_NETWORK_ERROR_RETRIES times.
            groq.APIStatusError: For any other Groq error, for example 404 (unknown
                model name) or 400 (a setting the model does not accept).
        """
        start_time = time.time()
        waits_on_this_key = 0
        network_error_count = 0

        # Keep trying until we get an answer or a stop condition is reached.
        while True:
            # Use a key that is not cooling down (moves to a free key, or waits if all are cooling).
            self.get_current_key_position(model_name)
            self.make_sure_current_key_is_ready(model_name)
            key_position = self.current_key_position_per_model[model_name]
            connection = self.get_connection(key_position)

            try:
                response = connection.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_output_tokens,
                    **extra_settings,
                )

            # Limit reached (daily or per-minute).
            except groq.RateLimitError as error:
                # Show Groq's own message once per run, so the reason can be read.
                # A per-minute limit is shown only if per-minute messages are turned on.
                is_daily_limit = read_limit_kind(str(error)) == "daily"
                should_show = is_daily_limit or self.show_per_minute_messages
                if should_show and not self.limit_message_shown:
                    self.limit_message_shown = True
                    groq_text = str(error).replace("\n", " ")[:GROQ_ERROR_TEXT_MAX_CHARACTERS]
                    tqdm.write(f"    [keys] first limit message from Groq: {groq_text}")
                waits_on_this_key = self.handle_limit_error(
                    model_name, str(error), read_retry_after_header(error), waits_on_this_key
                )
                continue

            # The key itself does not work (wrong, deleted, or not allowed).
            except (groq.AuthenticationError, groq.PermissionDeniedError):
                self.mark_key_used_up_and_switch(model_name, "was refused (invalid key?)")
                waits_on_this_key = 0
                continue

            # A short network problem, a timeout, or a Groq server problem: wait and retry.
            except (groq.APIConnectionError, groq.InternalServerError) as error:
                network_error_count = network_error_count + 1
                if network_error_count > config.MAX_NETWORK_ERROR_RETRIES:
                    raise
                wait_seconds = config.NETWORK_ERROR_FIRST_WAIT_SECONDS * (2 ** (network_error_count - 1))
                self.wait(wait_seconds, f"network or server error ({type(error).__name__})")
                continue

            # Any other error from Groq.
            except groq.APIStatusError as error:
                # 413 = the request is too big for this model. Waiting will not help.
                if error.status_code == 413:
                    # Keep Groq's own words: they say the limit and the requested size,
                    # for example "Limit 6000, Requested 7214". Cut to one short line.
                    groq_text = str(error).replace("\n", " ")[:GROQ_ERROR_TEXT_MAX_CHARACTERS]
                    raise RequestTooLargeError(
                        f"The request is too large for {model_name}. Send less text in one call. "
                        f"Groq said: {groq_text}"
                    ) from error
                raise

            # Success: this key's run of per-minute limits is over.
            self.per_minute_hits_per_model[model_name][key_position] = 0

            # Read the answer and the token counts.
            raw_text = response.choices[0].message.content
            answer_text, thinking_text = split_thinking_from_answer(raw_text)

            prompt_tokens = 0
            completion_tokens = 0
            if response.usage is not None:
                prompt_tokens = response.usage.prompt_tokens
                completion_tokens = response.usage.completion_tokens

            seconds_taken = time.time() - start_time
            self.record_usage(role, prompt_tokens, completion_tokens, seconds_taken)

            reply = ModelReply(
                text=answer_text,
                thinking_text=thinking_text,
                model_name=model_name,
                role=role,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                seconds_taken=seconds_taken,
            )
            return reply

    def ask_main_model(self, messages):
        """Send messages to the main model, with its settings from config.py.

        Uses MAIN_MODEL_NAME, MAIN_MODEL_TEMPERATURE, MAIN_MODEL_MAX_OUTPUT_TOKENS and
        MAIN_MODEL_EXTRA_SETTINGS.

        Args:
            messages (list of dict): The messages (see make_messages).

        Returns:
            ModelReply: The answer and its numbers.

        Raises:
            Same errors as ask.
        """
        return self.ask(
            messages=messages,
            model_name=config.MAIN_MODEL_NAME,
            role="main",
            temperature=config.MAIN_MODEL_TEMPERATURE,
            max_output_tokens=config.MAIN_MODEL_MAX_OUTPUT_TOKENS,
            extra_settings=config.MAIN_MODEL_EXTRA_SETTINGS,
        )

    def ask_helper_model(self, messages):
        """Send messages to the helper model, with its settings from config.py.

        Uses HELPER_MODEL_NAME, HELPER_MODEL_TEMPERATURE,
        HELPER_MODEL_MAX_OUTPUT_TOKENS and HELPER_MODEL_EXTRA_SETTINGS.

        Args:
            messages (list of dict): The messages (see make_messages).

        Returns:
            ModelReply: The answer and its numbers.

        Raises:
            Same errors as ask.
        """
        return self.ask(
            messages=messages,
            model_name=config.HELPER_MODEL_NAME,
            role="helper",
            temperature=config.HELPER_MODEL_TEMPERATURE,
            max_output_tokens=config.HELPER_MODEL_MAX_OUTPUT_TOKENS,
            extra_settings=config.HELPER_MODEL_EXTRA_SETTINGS,
        )

    # -------------------------------------------------- LangChain structured output
    def ask_with_format(self, prompt_text, output_format, model_name, role, temperature,
                        extra_settings, output_method, max_output_tokens):
        """Ask a model for an answer in a fixed format, with LangChain's structured output.

        This is the notebook's llm.with_structured_output(TripletList), but every
        call uses the current key and the same key switching as ask():
        daily limit -> next key, per-minute limit -> another free key, network
        error -> wait and retry.

        Args:
            prompt_text (str): The full prompt.
            output_format (type): A pydantic class describing the answer, for example
                TripletList (see graphrag/triplet_maker.py).
            model_name (str): The Groq model name.
            role (str): Name for the usage counters, for example "triplets".
            temperature (float): Randomness, 0 to 2. 0.0 is the least random.
            extra_settings (dict): Extra ChatGroq settings, for example
                {"reasoning_effort": "low"}. Use {} for none.
            output_method (str): "function_calling", "json_schema" or "json_mode".
            max_output_tokens (int): The most tokens the reply may use. Must be set:
                without it Groq counts the model's largest possible reply against the
                per-minute token limit, and every key is refused at once.

        Returns:
            pydantic object or None: The answer in the given format, or None when the
                model's reply did not fit the format (counted, the run goes on).

        Raises:
            AllKeysUsedUpError: If every key is used up for this model.
            RequestTooLargeError: If the request is too big for the model (error 413).

        Example:
            result = groq_client.ask_with_format("Extract facts from ...", TripletList,
                                                 "openai/gpt-oss-20b", "triplets", 0.0, {}, "function_calling", 1024)
            result.triplet_list  ->  [Triplet(subject="Karim", relation="allergic to", object="peanuts")]
        """
        from langchain_groq import ChatGroq

        start_time = time.time()
        waits_on_this_key = 0
        network_error_count = 0

        # Keep trying until there is an answer or a stop condition is reached.
        while True:
            # Use a key that is not cooling down.
            self.get_current_key_position(model_name)
            self.make_sure_current_key_is_ready(model_name)
            key_position = self.current_key_position_per_model[model_name]

            # The notebook's two lines, with the current key:
            #   llm = ChatGoogleGenerativeAI(...)  ->  ChatGroq(...)
            #   extractor = llm.with_structured_output(TripletList)
            # max_retries=0: limits are handled here (key switching), not inside LangChain.
            chat_model = ChatGroq(
                model=model_name,
                api_key=self.api_keys[key_position],
                temperature=temperature,
                max_tokens=max_output_tokens,
                max_retries=0,
                timeout=config.REQUEST_TIMEOUT_SECONDS,
                **extra_settings,
            )
            formatted_model = chat_model.with_structured_output(output_format, method=output_method, include_raw=True)

            try:
                result = formatted_model.invoke(prompt_text)

            # Limit reached (daily or per-minute).
            except groq.RateLimitError as error:
                waits_on_this_key = self.handle_limit_error(
                    model_name, str(error), read_retry_after_header(error), waits_on_this_key
                )
                continue

            # The key itself does not work.
            except (groq.AuthenticationError, groq.PermissionDeniedError):
                self.mark_key_used_up_and_switch(model_name, "was refused (invalid key?)")
                waits_on_this_key = 0
                continue

            # A short network or server problem: wait and retry.
            except (groq.APIConnectionError, groq.InternalServerError) as error:
                network_error_count = network_error_count + 1
                if network_error_count > config.MAX_NETWORK_ERROR_RETRIES:
                    raise
                wait_seconds = config.NETWORK_ERROR_FIRST_WAIT_SECONDS * (2 ** (network_error_count - 1))
                self.wait(wait_seconds, f"network or server error ({type(error).__name__})")
                continue

            # Any other Groq error.
            except groq.APIStatusError as error:
                if error.status_code == 413:
                    groq_text = str(error).replace("\n", " ")[:GROQ_ERROR_TEXT_MAX_CHARACTERS]
                    raise RequestTooLargeError(
                        f"The request is too large for {model_name}. Groq said: {groq_text}"
                    ) from error
                # 400 here usually means the model's reply did not fit the format
                # (for example "tool_use_failed"). Count it and go on with no answer.
                if error.status_code == 400:
                    self.record_usage(role, 0, 0, time.time() - start_time)
                    return None
                raise

            # Success: this key's run of per-minute limits is over.
            self.per_minute_hits_per_model[model_name][key_position] = 0

            # Count the tokens (LangChain keeps them on the raw reply).
            usage = result["raw"].usage_metadata or {}
            self.record_usage(
                role,
                usage.get("input_tokens", 0),
                usage.get("output_tokens", 0),
                time.time() - start_time,
            )

            # result["parsed"] is None when the reply could not be read in the format.
            return result["parsed"]

    # -------------------------------------------------- listing models
    def list_available_models(self):
        """Return the names of every model Groq offers, sorted alphabetically.

        Uses the first key. This does not count against model limits.

        Args:
            None.

        Returns:
            list of str: Model names, for example ["openai/gpt-oss-20b", ...].

        Raises:
            groq.APIStatusError or groq.APIConnectionError: If Groq cannot be reached
                or the first key is refused.
        """
        connection = self.get_connection(0)
        model_list = connection.models.list()

        model_names = []
        for model_entry in model_list.data:
            model_names.append(model_entry.id)
        model_names.sort()
        return model_names
