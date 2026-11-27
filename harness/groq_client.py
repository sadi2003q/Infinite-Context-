"""
The ONE door to Groq. Every model call in the project goes through this file.

What it does:
- Reads all Groq API keys from the .env file (GROQ_API_KEYS=key1,key2,...).
  On Kaggle it can also read them from a Kaggle Secret with the same name.
- Sends messages to the main model or the helper model and returns the reply.
- Handles Groq's limits by itself:
    * DAILY limit (tokens or requests per day): this key is used up for today
      for this model, so it switches to the next key and carries on.
    * PER-MINUTE limit (tokens or requests per minute): it waits the time Groq
      asks for, then tries the SAME key again (no key is wasted).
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

To check the connection, run:  python -m harness.check_groq_models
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
    """Raised when every API key has hit its daily limit for a model."""


class MissingApiKeysError(Exception):
    """Raised when no API keys can be found in .env, the environment or Kaggle Secrets."""


class RequestTooLargeError(Exception):
    """Raised when one request is bigger than a model accepts. Waiting will not help."""


# ------------------------------------------------------------------
# The reply returned for every call
# ------------------------------------------------------------------
@dataclass
class ModelReply:
    """One answer from a model, plus the numbers we record for every call."""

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
def split_keys_text(keys_text):
    """Turn 'key1,key2,key3' into ['key1', 'key2', 'key3'], skipping empty pieces."""
    api_keys = []
    for piece in keys_text.split(","):
        piece = piece.strip()
        if piece != "":
            api_keys.append(piece)
    return api_keys


def read_keys_from_kaggle_secret():
    """On Kaggle, read the keys from a Kaggle Secret. Returns '' anywhere else."""
    try:
        from kaggle_secrets import UserSecretsClient
    except ImportError:
        # Not on Kaggle: the kaggle_secrets library only exists there.
        return ""

    try:
        secrets_client = UserSecretsClient()
        return secrets_client.get_secret(config.GROQ_API_KEYS_VARIABLE_NAME)
    except Exception:
        # On Kaggle, but the secret was not added to this notebook.
        return ""


def load_api_keys():
    """Find the Groq API keys. Looks in .env first, then the environment, then Kaggle Secrets."""
    # Step 1: load the .env file (if it exists) into the environment variables.
    load_dotenv(config.ENV_FILE_PATH)

    # Step 2: read the keys from the environment variable.
    keys_text = os.environ.get(config.GROQ_API_KEYS_VARIABLE_NAME, "")

    # Step 3: if nothing was found, try Kaggle Secrets.
    if keys_text.strip() == "":
        keys_text = read_keys_from_kaggle_secret()

    api_keys = split_keys_text(keys_text)

    if len(api_keys) == 0:
        raise MissingApiKeysError(
            f"No Groq API keys found. Add this line to {config.show_path(config.ENV_FILE_PATH)}:\n"
            f"    {config.GROQ_API_KEYS_VARIABLE_NAME}=key1,key2,key3\n"
            f"(On Kaggle, you can add a secret named {config.GROQ_API_KEYS_VARIABLE_NAME} instead.)"
        )
    return api_keys


# ------------------------------------------------------------------
# Reading Groq's limit error messages
# ------------------------------------------------------------------
# A Groq limit message looks like this:
#   "Rate limit reached for model `openai/gpt-oss-20b` ... on tokens per minute (TPM):
#    Limit 250000, Used 249000, Requested 3000. Please try again in 1.2s."
# These two functions read the kind of limit and the waiting time from it.

def read_limit_kind(error_text):
    """Return 'daily', 'per_minute' or 'unknown' from a limit error message."""
    lowered_text = error_text.lower()

    if "per day" in lowered_text or "(tpd)" in lowered_text or "(rpd)" in lowered_text:
        return "daily"

    if "per minute" in lowered_text or "(tpm)" in lowered_text or "(rpm)" in lowered_text:
        return "per_minute"

    return "unknown"


def read_wait_seconds(error_text):
    """Read 'try again in 2m3.5s' (or '7.5s', or '350ms') and return the seconds as a number.

    Returns None if the message does not say how long to wait.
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
    """Read the 'retry-after' header (seconds) from a Groq error, if it has one."""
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
    """Some models (like Qwen) put their thinking inside <think> ... </think>.

    This returns (answer_text, thinking_text), so the answer is clean.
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
    """Build the message list that Groq expects, from a system text and a user text."""
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    return messages


# ------------------------------------------------------------------
# The client
# ------------------------------------------------------------------
class GroqClient:
    """Sends messages to Groq, switching between API keys automatically."""

    def __init__(self, api_keys=None, show_messages=True):
        """Load the keys and get ready.

        api_keys: a list of keys. Leave empty to read them from .env (the normal way).
        show_messages: print key switches and waits in the terminal.
        """
        if api_keys is None:
            api_keys = load_api_keys()

        self.api_keys = api_keys
        self.number_of_keys = len(api_keys)
        self.show_messages = show_messages

        # For each model: which key it uses now, and which keys are used up today.
        # Key positions start at 0 inside the code; we print them starting at 1.
        self.current_key_position_per_model = {}
        self.used_up_key_positions_per_model = {}

        # One Groq connection object per key, made only when first needed.
        self.connection_per_key_position = {}

        # Counters for the results tables, kept separately for "main" and "helper".
        self.usage_per_role = {}
        self.number_of_key_switches = 0
        self.total_seconds_waited = 0.0

        self.print_message(f"[keys] {self.number_of_keys} API keys loaded")

    # -------------------------------------------------- small helpers
    def print_message(self, message):
        """Print a message without breaking any tqdm progress bar on screen."""
        if self.show_messages:
            tqdm.write(message)

    def key_label(self, key_position):
        """Return text like 'key 7 of 29' (never the key itself)."""
        return f"key {key_position + 1} of {self.number_of_keys}"

    def get_connection(self, key_position):
        """Return the Groq connection object for one key, making it the first time."""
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
        """Return the key position this model uses now (starts at the first key)."""
        if model_name not in self.current_key_position_per_model:
            self.current_key_position_per_model[model_name] = 0
            self.used_up_key_positions_per_model[model_name] = set()
        return self.current_key_position_per_model[model_name]

    def wait(self, seconds, reason):
        """Wait some seconds, and say why."""
        self.print_message(f"    [keys] {reason}; waiting {seconds:.1f} s")
        time.sleep(seconds)
        self.total_seconds_waited = self.total_seconds_waited + seconds

    # -------------------------------------------------- switching keys
    def mark_key_used_up_and_switch(self, model_name, reason):
        """Mark the current key as used up for this model, and move to the next free key.

        Raises AllKeysUsedUpError when no free key is left.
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

    def handle_limit_error(self, model_name, error_text, retry_after_seconds, waits_on_this_key):
        """Decide what to do after a limit error: wait on the same key, or switch keys.

        Returns the new number of waits on the current key (0 after a switch).
        This is kept separate so the check script can test it with a fake message.
        """
        limit_kind = read_limit_kind(error_text)

        # Daily limit: this key is done for today for this model.
        if limit_kind == "daily":
            self.mark_key_used_up_and_switch(model_name, "hit its daily limit")
            return 0

        # Per-minute (or unknown) limit: wait, unless this key has waited too often already.
        if waits_on_this_key >= config.MAX_PER_MINUTE_RETRIES_PER_KEY:
            self.mark_key_used_up_and_switch(model_name, "kept hitting its limit")
            return 0

        # Wait the time Groq asks for (from the message, or the header, or our default).
        wait_seconds = read_wait_seconds(error_text)
        if wait_seconds is None:
            wait_seconds = retry_after_seconds
        if wait_seconds is None:
            wait_seconds = config.DEFAULT_PER_MINUTE_WAIT_SECONDS
        wait_seconds = wait_seconds + config.EXTRA_WAIT_SECONDS

        key_position = self.current_key_position_per_model[model_name]
        self.wait(wait_seconds, f"{self.key_label(key_position)} hit the per-minute limit")
        return waits_on_this_key + 1

    # -------------------------------------------------- counting usage
    def record_usage(self, role, prompt_tokens, completion_tokens, seconds_taken):
        """Add one call's numbers to the counters for its role ('main' or 'helper')."""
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
        """Print a small table of calls, tokens and time per role."""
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
        """Send messages to one model and return a ModelReply.

        Handles limits, key switches and network errors. Raises AllKeysUsedUpError
        when every key is used up for this model.
        """
        start_time = time.time()
        waits_on_this_key = 0
        network_error_count = 0

        # Keep trying until we get an answer or a stop condition is reached.
        while True:
            key_position = self.get_current_key_position(model_name)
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
                    raise RequestTooLargeError(
                        f"The request is too large for {model_name}. Send less text in one call."
                    ) from error
                raise

            # Success: read the answer and the token counts.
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
        """Send messages to the main model, with the settings from config.py."""
        return self.ask(
            messages=messages,
            model_name=config.MAIN_MODEL_NAME,
            role="main",
            temperature=config.MAIN_MODEL_TEMPERATURE,
            max_output_tokens=config.MAIN_MODEL_MAX_OUTPUT_TOKENS,
            extra_settings=config.MAIN_MODEL_EXTRA_SETTINGS,
        )

    def ask_helper_model(self, messages):
        """Send messages to the helper model, with the settings from config.py."""
        return self.ask(
            messages=messages,
            model_name=config.HELPER_MODEL_NAME,
            role="helper",
            temperature=config.HELPER_MODEL_TEMPERATURE,
            max_output_tokens=config.HELPER_MODEL_MAX_OUTPUT_TOKENS,
            extra_settings=config.HELPER_MODEL_EXTRA_SETTINGS,
        )

    # -------------------------------------------------- listing models
    def list_available_models(self):
        """Return the names of every model Groq offers, sorted (uses the first key)."""
        connection = self.get_connection(0)
        model_list = connection.models.list()

        model_names = []
        for model_entry in model_list.data:
            model_names.append(model_entry.id)
        model_names.sort()
        return model_names
