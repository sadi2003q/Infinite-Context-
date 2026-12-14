"""
Step 1a: turning chat lines into small facts called triplets.

A triplet is one fact in three parts: (subject, relation, object).

    Line: "user: My friend Karim is allergic to peanuts."
    Triplets: ("karim", "friend of", "user")
              ("karim", "allergic to", "peanuts")

The triplets later become a knowledge graph: subjects and objects are nodes,
relations are links (see memory/triplet_graph.py).

What changed from the Colab notebook (G_rag_DMR.ipynb), for scaling:
1. Groq instead of Google: every call goes through harness/groq_client.py, so
   API keys switch by themselves on daily and per-minute limits.
2. Groups of lines: one model call per group of lines (up to
   config.TRIPLET_GROUP_MAX_CHARACTERS), not one call per line. A 60-line DMR
   chat needs about 5 calls instead of 60.
3. Cache: every group's triplets are saved to a file the moment they arrive.
   The key is the group's TEXT, not its position, so:
     - a stopped run continues where it stopped (no call is paid twice), and
     - LongMemEval, where the same session appears in many questions, extracts
       each session only once.
4. Speakers: "I", "me", "my" become the speaker's label ("user", "Speaker 1"),
   with no hand-written alias list.

How to use it:

    from harness.groq_client import GroqClient
    from memory.triplet_extractor import TripletExtractor

    triplet_extractor = TripletExtractor(GroqClient())
    triplets = triplet_extractor.extract_from_conversation(conversation)
    triplets[0]  ->  {"subject": "karim", "relation": "allergic to",
                   "object": "peanuts", "turn_number": 4}

Check this step by itself (prints every line and the triplets taken from it):

    python -m memory.triplet_extractor
    python -m memory.triplet_extractor --benchmark dmr --conversation-index 0

Public functions: extract_from_conversation(conversation), get_counts()
Private functions (start with "_"): small steps used inside the class.
"""

import argparse
import hashlib
import json

from tqdm import tqdm

import config
from harness.groq_client import RequestTooLargeError
from harness.groq_client import make_messages


# The system message for every extraction call.
EXTRACTION_SYSTEM_PROMPT = "You turn chat lines into knowledge-graph facts. Reply with JSON only."

# The extraction prompt. {context_lines} and {numbered_lines} are filled in per group.
EXTRACTION_PROMPT_TEMPLATE = """Extract facts from the NUMBERED chat lines as (subject, relation, object) triplets.

Rules:
- Use the earlier lines only to understand words like he, she, it, that. Take no facts from them.
- Call each speaker by their label, exactly as written before the colon (for example "user", "assistant", "Speaker 1"). Replace I, me, my with that label.
- Subjects and objects are short: a name or a short noun phrase. Relations are short: 1 to 4 words, for example "allergic to", "lives in", "plans to cook".
- Keep concrete details: names, numbers, amounts, places, titles, dates and times ("dinner", "moved to", "Saturday").
- Greetings, questions and pure suggestions give no facts. For long explanations, keep only the main points.
- Every triplet says the number of the line it came from.

Earlier lines (for understanding only):
{context_lines}

Numbered lines:
{numbered_lines}

Reply in exactly this JSON format (an empty list is fine):
{{"triplets": [{{"subject": "...", "relation": "...", "object": "...", "line": 0}}]}}"""

# Words that mean "the speaker of this line".
SPEAKER_WORDS = {"i", "me", "my", "myself", "mine"}

# Small words removed from the start of a name ("the dinner" -> "dinner").
LEADING_WORDS = ["the ", "a ", "an "]

# Earlier lines shown as context are cut to this many characters.
CONTEXT_LINE_MAX_CHARACTERS = 300


class TripletExtractor:
    """Extracts (subject, relation, object) triplets from a conversation, with a cache.

    Attributes:
        groq_client (GroqClient): The shared client (key switching is inside it).
        model_name (str): The Groq model that extracts.
        cache_path (pathlib.Path): One JSON Lines file per model; one line per group.
        triplets_by_key (dict): {group key: list of raw triplets}, loaded from the cache.
        counts (dict): Numbers for the result tables (calls, cached groups, ...).
        verbose (bool): If True, prints what each function receives and returns.

    Example:
        triplet_extractor = TripletExtractor(groq_client)
        triplets = triplet_extractor.extract_from_conversation(conversation)
    """

    def __init__(self, groq_client, model_choice=config.TRIPLET_EXTRACTION_MODEL, verbose=False):
        """Get ready and load the saved triplets of earlier runs.

        Args:
            groq_client (GroqClient): A ready client.
            model_choice (str): "helper" (config.HELPER_MODEL_NAME) or
                "main" (config.MAIN_MODEL_NAME). Default: config.TRIPLET_EXTRACTION_MODEL.
            verbose (bool): Print every step. Default: False.

        Raises:
            ValueError: If model_choice is not "helper" or "main".

        Example:
            TripletExtractor(groq_client, model_choice="helper")
        """
        if model_choice == "helper":
            self.model_name = config.HELPER_MODEL_NAME
            self.temperature = config.HELPER_MODEL_TEMPERATURE
            self.extra_settings = config.HELPER_MODEL_EXTRA_SETTINGS
        elif model_choice == "main":
            self.model_name = config.MAIN_MODEL_NAME
            self.temperature = config.MAIN_MODEL_TEMPERATURE
            self.extra_settings = config.MAIN_MODEL_EXTRA_SETTINGS
        else:
            raise ValueError(f"model_choice must be 'helper' or 'main', not {model_choice!r}")

        self.groq_client = groq_client
        self.verbose = verbose

        safe_model_name = self.model_name.replace("/", "__")
        cache_folder = config.RESULTS_FOLDER / "triplet_cache"
        cache_folder.mkdir(parents=True, exist_ok=True)
        self.cache_path = cache_folder / f"{safe_model_name}.jsonl"
        self.triplets_by_key = self._load_cache()

        self.counts = {
            "groups": 0,
            "groups_from_cache": 0,
            "model_calls": 0,
            "unreadable_replies": 0,
            "too_large_groups": 0,
            "triplets_with_bad_line_number": 0,
            "triplets": 0,
        }

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def extract_from_conversation(self, conversation, show_progress=True):
        """Extract the triplets of every turn of one conversation.

        Args:
            conversation (dict): A conversation in the common format (with "turns").
            show_progress (bool): Show a progress bar when model calls are needed.
                Default: True.

        Returns:
            list of dict: The triplets, in turn order, each with
                "subject", "relation", "object" (cleaned, lower case) and
                "turn_number" (the turn it came from).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up. Groups done so far
                are already saved, so the next run continues from there.

        Example:
            triplets = triplet_extractor.extract_from_conversation(conversation)
            facts[0]  ->  {"subject": "user", "relation": "studies at",
                           "object": "north south university", "turn_number": 0}
        """
        groups = self._make_groups(conversation["turns"])

        # Count how many groups still need a model call (for the progress bar).
        groups_to_call = 0
        for group in groups:
            if self._group_key(group) not in self.triplets_by_key:
                groups_to_call = groups_to_call + 1

        progress_bar = tqdm(
            total=groups_to_call,
            desc="  extracting triplets",
            unit="call",
            leave=False,
            disable=(not show_progress or groups_to_call == 0),
        )

        all_triplets = []
        for group in groups:
            raw_triplets, was_called = self._get_group_triplets(group)
            if was_called:
                progress_bar.update(1)

            group_triplets = self._clean_raw_triplets(raw_triplets, group)
            all_triplets.extend(group_triplets)

        progress_bar.close()
        self.counts["triplets"] = self.counts["triplets"] + len(all_triplets)
        self._print("extract_from_conversation", f"{len(groups)} groups -> {len(all_triplets)} triplets")
        return all_triplets

    def get_counts(self):
        """Return a copy of the counters (for the result tables).

        Returns:
            dict: groups, groups_from_cache, model_calls, unreadable_replies,
                too_large_groups, triplets_with_bad_line_number, triplets.

        Example:
            triplet_extractor.get_counts()["model_calls"]  ->  12
        """
        return dict(self.counts)

    # ==================================================================
    # PRIVATE FUNCTIONS
    # ==================================================================
    def _make_groups(self, turns):
        """Split the turns into groups for extraction (one model call per group).

        A group never crosses a session and holds at most
        config.TRIPLET_GROUP_MAX_CHARACTERS characters of (cut) line text.
        Each group also keeps a few earlier lines of the same session as context.

        Args:
            turns (list of dict): Turns in the common format, in order.

        Returns:
            list of dict: Each group has "turns" (the turns to extract from) and
                "context_turns" (earlier turns, for understanding only).

        Example:
            groups = self._make_groups(conversation["turns"])
            len(groups[0]["turns"])  ->  12
        """
        groups = []
        current_turns = []
        current_characters = 0
        session_turns_so_far = []
        current_session_number = None

        for turn in turns:
            line_characters = min(len(turn["text"]), config.TRIPLET_LINE_MAX_CHARACTERS)

            # A new session starts: close the open group and reset the context.
            if turn["session_number"] != current_session_number:
                if len(current_turns) > 0:
                    groups.append(self._make_one_group(current_turns, session_turns_so_far))
                current_turns = []
                current_characters = 0
                session_turns_so_far = []
                current_session_number = turn["session_number"]

            # The group is full: close it and start a new one in the same session.
            if len(current_turns) > 0 and current_characters + line_characters > config.TRIPLET_GROUP_MAX_CHARACTERS:
                groups.append(self._make_one_group(current_turns, session_turns_so_far))
                session_turns_so_far = session_turns_so_far + current_turns
                current_turns = []
                current_characters = 0

            current_turns.append(turn)
            current_characters = current_characters + line_characters

        # The last open group.
        if len(current_turns) > 0:
            groups.append(self._make_one_group(current_turns, session_turns_so_far))

        self.counts["groups"] = self.counts["groups"] + len(groups)
        return groups

    def _make_one_group(self, group_turns, earlier_session_turns):
        """Build one group: its turns plus the last few earlier turns as context.

        Args:
            group_turns (list of dict): The turns to extract from (1 or more).
            earlier_session_turns (list of dict): Earlier turns of the same session.

        Returns:
            dict: {"turns": [...], "context_turns": [...]}.
        """
        context_count = config.TRIPLET_CONTEXT_LINES_BEFORE
        context_turns = []
        if context_count > 0:
            context_turns = earlier_session_turns[-context_count:]
        return {"turns": list(group_turns), "context_turns": context_turns}

    def _group_key(self, group):
        """Make the cache key of a group from its TEXT (not its position).

        The same session text gives the same key in every conversation, so
        LongMemEval sessions that appear in many questions are extracted once.

        Args:
            group (dict): A group from _make_groups.

        Returns:
            str: A 40-character fingerprint (SHA-1) of the prompt version and the text.

        Example:
            self._group_key(group)  ->  "3f2a9c..."
        """
        key_parts = [config.TRIPLET_PROMPT_VERSION]
        for turn in group["context_turns"]:
            key_parts.append(["context", turn["speaker"], turn["text"][:CONTEXT_LINE_MAX_CHARACTERS]])
        for turn in group["turns"]:
            key_parts.append(["line", turn["speaker"], turn["text"][: config.TRIPLET_LINE_MAX_CHARACTERS]])

        key_text = json.dumps(key_parts, ensure_ascii=False)
        return hashlib.sha1(key_text.encode("utf-8")).hexdigest()

    def _get_group_triplets(self, group):
        """Return a group's raw triplets, from the cache or from one model call.

        Args:
            group (dict): A group from _make_groups.

        Returns:
            tuple: (raw_triplets, was_called)
                - raw_triplets (list of dict): subject, relation, object, line
                  (line = position inside the group, from 0).
                - was_called (bool): True if a model call was made.

        Raises:
            AllKeysUsedUpError: Passed on from the Groq client.
        """
        group_key = self._group_key(group)

        # Already extracted in an earlier run (or for an earlier question).
        if group_key in self.triplets_by_key:
            self.counts["groups_from_cache"] = self.counts["groups_from_cache"] + 1
            return self.triplets_by_key[group_key], False

        # Ask the model.
        prompt_text = self._build_prompt(group)
        messages = make_messages(EXTRACTION_SYSTEM_PROMPT, prompt_text)
        try:
            reply = self.groq_client.ask(
                messages=messages,
                model_name=self.model_name,
                role="extract",
                temperature=self.temperature,
                max_output_tokens=config.HELPER_MODEL_MAX_OUTPUT_TOKENS,
                extra_settings=self.extra_settings,
            )
        except RequestTooLargeError as error:
            # Too big for one call: skip this group (not saved, so it is tried again next run).
            tqdm.write(f"  [skip] a group of {len(group['turns'])} lines is too large: {str(error)[:120]}")
            self.counts["too_large_groups"] = self.counts["too_large_groups"] + 1
            return [], True

        self.counts["model_calls"] = self.counts["model_calls"] + 1
        raw_triplets = self._parse_reply(reply.text)

        # Unreadable reply: use no triplets now, save it as unreadable (tried again next run).
        is_unreadable = raw_triplets is None
        if is_unreadable:
            self.counts["unreadable_replies"] = self.counts["unreadable_replies"] + 1
            raw_triplets = []
        else:
            self.triplets_by_key[group_key] = raw_triplets

        self._save_one_group(group_key, raw_triplets, is_unreadable)
        self._print("_get_group_triplets", f"{len(group['turns'])} lines -> {len(raw_triplets)} triplets")
        return raw_triplets, True

    def _build_prompt(self, group):
        """Fill the extraction prompt with a group's lines.

        Args:
            group (dict): A group from _make_groups.

        Returns:
            str: The prompt. Lines are numbered from 0 inside the group.

        Example:
            Numbered lines part of the prompt:
                [0] user: My friend Karim is coming for dinner on Friday.
                [1] assistant: Sounds fun. Do you have a menu in mind?
        """
        context_lines = []
        for turn in group["context_turns"]:
            context_lines.append(f"{turn['speaker']}: {turn['text'][:CONTEXT_LINE_MAX_CHARACTERS]}")
        if len(context_lines) == 0:
            context_lines.append("(none)")

        numbered_lines = []
        for position in range(len(group["turns"])):
            turn = group["turns"][position]
            line_text = turn["text"][: config.TRIPLET_LINE_MAX_CHARACTERS]
            numbered_lines.append(f"[{position}] {turn['speaker']}: {line_text}")

        prompt_text = EXTRACTION_PROMPT_TEMPLATE.format(
            context_lines="\n".join(context_lines),
            numbered_lines="\n".join(numbered_lines),
        )
        return prompt_text

    def _parse_reply(self, reply_text):
        """Read the triplets out of the model's JSON reply.

        Text before the first "{" and after the last "}" is ignored, so a reply
        wrapped in ```json ... ``` still works.

        Args:
            reply_text (str): The model's reply.

        Returns:
            list of dict or None: Triplets with subject, relation, object (str) and
                line (int). None if the reply cannot be read at all.

        Example:
            self._parse_reply('{"triplets": [{"subject": "Karim", "relation": "allergic to",
                               "object": "peanuts", "line": 0}]}')
            ->  [{"subject": "Karim", "relation": "allergic to", "object": "peanuts", "line": 0}]
        """
        start_position = reply_text.find("{")
        end_position = reply_text.rfind("}")
        if start_position == -1 or end_position <= start_position:
            return None

        try:
            reply_data = json.loads(reply_text[start_position : end_position + 1])
        except json.JSONDecodeError:
            return None

        if not isinstance(reply_data, dict) or not isinstance(reply_data.get("triplets"), list):
            return None

        raw_triplets = []
        for item in reply_data["triplets"]:
            if not isinstance(item, dict):
                continue

            subject = str(item.get("subject", "")).strip()
            relation = str(item.get("relation", "")).strip()
            object_name = str(item.get("object", "")).strip()
            if subject == "" or relation == "" or object_name == "":
                continue

            # The line number may come as 3 or "3".
            try:
                line_position = int(item.get("line", -1))
            except (TypeError, ValueError):
                line_position = -1

            raw_triplets.append(
                {"subject": subject, "relation": relation, "object": object_name, "line": line_position}
            )
        return raw_triplets

    def _clean_raw_triplets(self, raw_triplets, group):
        """Clean the raw triplets of one group and attach their turn numbers.

        Args:
            raw_triplets (list of dict): From the cache or _parse_reply.
            group (dict): The group they came from.

        Returns:
            list of dict: Triplets with subject, relation, object, turn_number.
                Triplets whose line number is not in the group are dropped.
        """
        clean_triplets = []
        for raw_triplet in raw_triplets:
            line_position = raw_triplet["line"]
            if line_position < 0 or line_position >= len(group["turns"]):
                self.counts["triplets_with_bad_line_number"] = self.counts["triplets_with_bad_line_number"] + 1
                continue

            turn = group["turns"][line_position]
            speaker = turn["speaker"]
            clean_triplet = {
                "subject": self._clean_name(raw_triplet["subject"], speaker),
                "relation": raw_triplet["relation"].lower().strip(),
                "object": self._clean_name(raw_triplet["object"], speaker),
                "turn_number": turn["turn_number"],
            }
            if clean_triplet["subject"] == "" or clean_triplet["object"] == "":
                continue
            clean_triplets.append(clean_triplet)
        return clean_triplets

    def _clean_name(self, name, speaker):
        """Clean a subject or object name so the same thing gets the same node.

        Steps: lower case, trim spaces and quote marks, drop "the/a/an" at the
        start, and turn "I/me/my" into the speaker's label.

        Args:
            name (str): The raw name from the model.
            speaker (str): The speaker of the line the triplet came from.

        Returns:
            str: The cleaned name ("" if nothing is left).

        Example:
            self._clean_name("The Dinner ", "user")  ->  "dinner"
            self._clean_name("I", "Speaker 1")       ->  "speaker 1"
        """
        cleaned = name.lower().strip()
        cleaned = cleaned.strip("\"'`.,;:!?()[]{} ")
        cleaned = " ".join(cleaned.split())

        for leading_word in LEADING_WORDS:
            if cleaned.startswith(leading_word):
                cleaned = cleaned[len(leading_word) :]
                break

        if cleaned in SPEAKER_WORDS:
            cleaned = speaker.lower().strip()
        return cleaned

    def _load_cache(self):
        """Load the saved groups of earlier runs (unreadable ones are skipped, so they are retried).

        Returns:
            dict: {group key: list of raw triplets}.
        """
        triplets_by_key = {}
        if not self.cache_path.exists():
            return triplets_by_key

        with open(self.cache_path, "r", encoding="utf-8") as cache_file:
            for line in cache_file:
                line = line.strip()
                if line == "":
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    # A line cut off by a stopped run: skip it, it will be made again.
                    continue
                if entry.get("unreadable"):
                    continue
                triplets_by_key[entry["key"]] = entry["triplets"]

        tqdm.write(f"[extract] {len(triplets_by_key):,} saved groups loaded from {config.show_path(self.cache_path)}")
        return triplets_by_key

    def _save_one_group(self, group_key, raw_triplets, is_unreadable):
        """Add one group's triplets to the end of the cache file, right away.

        Args:
            group_key (str): From _group_key.
            raw_triplets (list of dict): The group's triplets (may be empty).
            is_unreadable (bool): True if the model's reply could not be read.

        Returns:
            None.
        """
        entry = {"key": group_key, "triplets": raw_triplets, "unreadable": is_unreadable}
        with open(self.cache_path, "a", encoding="utf-8") as cache_file:
            cache_file.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _print(self, function_name, message):
        """Print one line about a step, only when verbose is on.

        Args:
            function_name (str): Shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"  [{function_name}] {message}")


# ------------------------------------------------------------------
# Check this step by itself
# ------------------------------------------------------------------
def load_one_conversation(benchmark_name, split_name, conversation_index):
    """Load one conversation to check: the toy chat or one benchmark chat.

    Args:
        benchmark_name (str): "toy", "dmr" or "longmemeval_s".
        split_name (str): "dev" or "test" (not used for "toy").
        conversation_index (int): Which chat of the split, from 0.

    Returns:
        dict: One conversation in the common format.

    Example:
        conversation = load_one_conversation("toy", "dev", 0)
    """
    if benchmark_name == "toy":
        from data.toy_chat import make_toy_conversation

        return make_toy_conversation()

    from data.benchmark_format import load_split

    conversations = load_split(benchmark_name, split_name)
    return conversations[conversation_index]


def print_triplets_per_line(conversation, triplets, show_empty_lines):
    """Print every chat line with the triplets taken from it.

    Lines with no triplet are marked "(no triplets)": if one of them holds a
    fact you need, the gap is in extraction.

    Args:
        conversation (dict): The conversation.
        triplets (list of dict): From extract_from_conversation.
        show_empty_lines (bool): Also print lines with no triplet.

    Returns:
        None.
    """
    triplets_by_turn = {}
    for triplet in triplets:
        turn_number = triplet["turn_number"]
        if turn_number not in triplets_by_turn:
            triplets_by_turn[turn_number] = []
        triplets_by_turn[turn_number].append(triplet)

    for turn in conversation["turns"]:
        turn_triplets = triplets_by_turn.get(turn["turn_number"], [])
        if len(turn_triplets) == 0 and not show_empty_lines:
            continue

        print(f"[turn {turn['turn_number']}] {turn['speaker']}: {turn['text'][:100]}")
        if len(turn_triplets) == 0:
            print("      (no triplets)")
        for triplet in turn_triplets:
            print(f"      -> {triplet['subject']} | {triplet['relation']} | {triplet['object']}")


def main():
    """Extract the triplets of one chat and print them line by line, with the counts.

    Returns:
        None.
    """
    from harness.groq_client import AllKeysUsedUpError
    from harness.groq_client import GroqClient

    parser = argparse.ArgumentParser(description="Step 1a check: extract and print the triplets of one chat.")
    parser.add_argument("--benchmark", choices=["toy", "dmr", "longmemeval_s"], default="toy",
                        help="Which chat to use. Default: toy (the notebook's 10 lines).")
    parser.add_argument("--split", choices=["dev", "test"], default=config.DEFAULT_SPLIT,
                        help=f"Split of the benchmark. Default: {config.DEFAULT_SPLIT}.")
    parser.add_argument("--conversation-index", type=int, default=0,
                        help="Which chat of the split, from 0. Default: 0.")
    parser.add_argument("--hide-empty-lines", action="store_true",
                        help="Do not print lines that gave no triplet.")
    parser.add_argument("--verbose", action="store_true", help="Print every step.")
    arguments = parser.parse_args()

    conversation = load_one_conversation(arguments.benchmark, arguments.split, arguments.conversation_index)
    print("=" * 70)
    print(f"Step 1a check | triplets of {conversation['conversation_id']} | {len(conversation['turns'])} lines")
    print("=" * 70)

    groq_client = GroqClient()
    triplet_extractor = TripletExtractor(groq_client, verbose=arguments.verbose)
    try:
        triplets = triplet_extractor.extract_from_conversation(conversation)
    except AllKeysUsedUpError as error:
        print(error)
        return

    print_triplets_per_line(conversation, triplets, show_empty_lines=not arguments.hide_empty_lines)

    counts = triplet_extractor.get_counts()
    print("-" * 70)
    print(f"Triplets: {len(triplets)} | groups: {counts['groups']} (from cache: {counts['groups_from_cache']}) "
          f"| model calls: {counts['model_calls']} | unreadable replies: {counts['unreadable_replies']} "
          f"| bad line numbers: {counts['triplets_with_bad_line_number']}")
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
