"""
Phase 3, Stage 2: marking outdated notes.

When a new note replaces an older one, the older note is marked "OLD". It is
never deleted, so the history stays complete.

Example:
    Turn 1, note: "Melanie has no pets."                  -> becomes OLD
    Turn 5, note: "Melanie adopted a puppy named Max."    -> stays current

How it works, for each new note:
    1. Find the older notes worth comparing with. By default these are only the
       current notes from earlier turns that share a mention with the new note
       (the same person or thing). This is borrowed idea 2 (research_plan.md,
       section 7b): fewer comparisons, so fewer and smaller model calls.
    2. Ask the checking model, in ONE call, two yes/no questions for EVERY older
       note: "same detail?" and "can both be true now?" (small questions are
       easier for a model to get right than one big "which notes are replaced?").
    3. The CODE decides: a note is marked OLD only if "same detail" is yes AND
       "both true now" is no AND an old and a new value are given. What changed
       is kept on the OLD note. Anything unclear keeps the old note current.

Which model does the check (config.OUTDATED_CHECK_MODEL, or --outdated-model):
    "helper" - gpt-oss-20b (config.HELPER_MODEL_NAME), the plan's default
    "main"   - Qwen 27B (config.MAIN_MODEL_NAME); shares the main model's daily budget
    "judge"  - gpt-oss-120b (config.JUDGE_MODEL_NAME); shares the judge's daily budget

How to use it:

    from harness.groq_client import GroqClient
    from graph.outdated_note_checker import OutdatedNoteChecker

    groq_client = GroqClient()
    checker = OutdatedNoteChecker(groq_client)
    checked_notes = checker.check_all_notes(notes)

All model calls go through harness/groq_client.py (automatic key switching).
"""

import json

from tqdm import tqdm

import config
from harness.groq_client import make_messages


# ------------------------------------------------------------------
# The models that can do the check, with their settings from config.py
# ------------------------------------------------------------------
# Every choice uses the same output limit (config.OUTDATED_CHECK_MAX_OUTPUT_TOKENS),
# because a reply with one judgement per older note (plus the model's thinking)
# is longer than a judge's one-word answer.
OUTDATED_CHECK_MODEL_SETTINGS = {
    "helper": {
        "model_name": config.HELPER_MODEL_NAME,
        "temperature": config.HELPER_MODEL_TEMPERATURE,
        "extra_settings": config.HELPER_MODEL_EXTRA_SETTINGS,
    },
    "main": {
        "model_name": config.MAIN_MODEL_NAME,
        "temperature": config.MAIN_MODEL_TEMPERATURE,
        "extra_settings": config.MAIN_MODEL_EXTRA_SETTINGS,
    },
    "judge": {
        "model_name": config.JUDGE_MODEL_NAME,
        "temperature": config.JUDGE_MODEL_TEMPERATURE,
        "extra_settings": config.JUDGE_MODEL_EXTRA_SETTINGS,
    },
}


# ------------------------------------------------------------------
# The instructions given to the checking model
# ------------------------------------------------------------------
# Our own first prompt. Borrowed idea 6 (research_plan.md, section 7b) may later
# compare it with a prompt based on AriGraph's outdated-check prompt.
OUTDATED_CHECK_SYSTEM_PROMPT = """You keep a memory of notes about people up to date.
You get ONE new note and a numbered list of older notes.

For EVERY older note, answer two yes/no questions:

  same_detail   - Is the older note about the SAME person and the SAME detail as
                  the new note? (the same pet count, the same laptop, the same job,
                  the same home, the same goal or plan...)
  both_true_now - Can the older note and the new note BOTH be true right now?
                  Answer true when the new note only adds something, says the same
                  thing in other words, describes a different thing or event, or
                  tells a memory from the past.

Only when same_detail is true AND both_true_now is false, also give old_value and
new_value: the old and the new value of that detail.

Examples:
- old "Melanie has no pets."  new "Melanie adopted a puppy named Max."
  -> same_detail true, both_true_now false, old_value "no pets", new_value "a puppy named Max"
- old "User aims to reach level 100 in Apex Legends."  new "User aims to hit level 150."
  -> same_detail true, both_true_now false, old_value "level 100", new_value "level 150"
- old "The user owns 3 bikes."  new "The user owns 4 bikes."
  -> same_detail true, both_true_now false, old_value "3 bikes", new_value "4 bikes"
- old "Jolene has a snake named Susie."  new "Jolene's snake Seraphim slept next to her."
  -> same_detail false (a second snake, not a change), both_true_now true
- old "Deborah's mother passed away."  new "Deborah's mother sat by the window every night."
  -> both_true_now true (the new note is a memory from the past)
- old "Deborah's photo shows her parents' wedding."  new "Deborah shares a photo of a window seat."
  -> same_detail false (different photos), both_true_now true
- old "Melanie likes painting."  new "Melanie painted a sunset at the beach."
  -> same_detail false, both_true_now true

Answer for every older note, in order. Reply with JSON only, no other text:
{"judgements": [
  {"number": 1, "same_detail": true, "both_true_now": false, "old_value": "no pets", "new_value": "a puppy named Max"},
  {"number": 2, "same_detail": false, "both_true_now": true, "old_value": "", "new_value": ""}
]}"""


class OutdatedNoteChecker:
    """Marks older notes as OLD when a newer note replaces them, using a checking model.

    Attributes:
        groq_client (GroqClient): The shared Groq client (harness/groq_client.py).
        verbose (bool): If True, every function prints what it received and returned.
        compare_with (str): Which older notes a new note is compared with:
            "shared_mentions" (only notes sharing a mention; borrowed idea 2) or
            "all_notes" (every current note from earlier turns).
        max_older_notes (int): The most older notes sent in one call
            (the most recent ones are kept).
        check_model (str): Which model does the check: "helper", "main" or "judge".
        number_of_model_calls (int): Calls to the checking model made by this checker.
        number_of_skipped_notes (int): New notes with no older note to compare
            with, so no model call was needed.
        number_of_unreadable_replies (int): Replies that were not valid JSON.
        number_of_notes_marked_old (int): Notes marked OLD so far.
        number_of_dropped_replacements (int): Answers that were not clear (not
            true/false, or "replaced" without a clear old and new value); they are
            ignored, so the older note stays current.

    Example:
        checker = OutdatedNoteChecker(groq_client, compare_with="shared_mentions")
        checked_notes = checker.check_all_notes(notes)
    """

    def __init__(
        self,
        groq_client,
        verbose=False,
        compare_with=config.OUTDATED_COMPARE_WITH,
        max_older_notes=config.OUTDATED_MAX_OLDER_NOTES,
        check_model=config.OUTDATED_CHECK_MODEL,
    ):
        """Get the checker ready. No model call is made here.

        Args:
            groq_client (GroqClient): The shared Groq client. Every model call goes
                through it, so key switching works as in Phase 1.
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            compare_with (str): "shared_mentions" or "all_notes".
                Default: config.OUTDATED_COMPARE_WITH ("shared_mentions").
            max_older_notes (int): The most older notes in one call. Must be
                1 or more. Default: config.OUTDATED_MAX_OLDER_NOTES (15).
            check_model (str): "helper", "main" or "judge" (see the top of this file).
                Default: config.OUTDATED_CHECK_MODEL ("helper").

        Returns:
            None.

        Raises:
            ValueError: If compare_with or check_model is not an allowed value.

        Example:
            checker = OutdatedNoteChecker(groq_client, verbose=True)
        """
        if compare_with not in ["shared_mentions", "all_notes"]:
            raise ValueError(f"compare_with must be 'shared_mentions' or 'all_notes', not '{compare_with}'")
        if check_model not in OUTDATED_CHECK_MODEL_SETTINGS:
            raise ValueError(f"check_model must be 'helper', 'main' or 'judge', not '{check_model}'")

        self.groq_client = groq_client
        self.verbose = verbose
        self.compare_with = compare_with
        self.max_older_notes = max_older_notes
        self.check_model = check_model

        # Simple counters for the summary at the end of a run.
        self.number_of_model_calls = 0
        self.number_of_skipped_notes = 0
        self.number_of_unreadable_replies = 0
        self.number_of_notes_marked_old = 0
        self.number_of_dropped_replacements = 0

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def check_all_notes(self, notes, show_progress_bar=True):
        """Go through the notes in turn order and mark every replaced note as OLD.

        This copies what happens while a conversation goes on: each note is
        compared only with the notes from EARLIER turns, as if it had just arrived.
        The notes are changed in place, and also returned.

        Args:
            notes (list of dict): Notes from NoteExtractor, in turn order. Each note
                needs the keys note_id, text, mentions, turn_number and status.
            show_progress_bar (bool): If True, show a tqdm progress bar. Default: True.

        Returns:
            list of dict: The same notes. Replaced notes now have status "OLD",
                a "replaced_by" key holding the id of the newer note, and a
                "replaced_reason" key saying what changed ("no pets -> a puppy named Max").

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today (from groq_client).

        Example:
            checked_notes = checker.check_all_notes(notes)
            # checked_notes[0]["status"] -> "OLD"
            # checked_notes[0]["replaced_by"] -> "turn5_note1"
        """
        # Step 1: start with every note marked as current.
        for note in notes:
            note["status"] = "current"
            note["replaced_by"] = None
            note["replaced_reason"] = None

        # Step 2: check each note against the notes that came before it.
        progress_bar = tqdm(notes, desc="Checking notes  ", unit="note", disable=not show_progress_bar)
        for position, new_note in enumerate(progress_bar):
            earlier_notes = notes[:position]
            self.check_new_note(new_note, earlier_notes)
            progress_bar.set_postfix(old=self.number_of_notes_marked_old)
        progress_bar.close()

        return notes

    def check_new_note(self, new_note, existing_notes):
        """Compare ONE new note with the existing notes and mark the ones it replaces as OLD.

        Steps (each one is a private function below):
            1. _find_older_notes   - pick the older notes worth comparing with
            2. _build_prompt       - write the message for the checking model
            3. _ask_check_model    - send it to the checking model and get the reply text
            4. _parse_reply        - read the yes/no answers; keep only clear replacements
            5. _mark_old           - mark those notes as OLD, keeping the reason

        Args:
            new_note (dict): The note that just arrived.
            existing_notes (list of dict): Notes saved before it (any status).

        Returns:
            list of str: The ids of the notes marked OLD. Empty if none.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            marked_ids = checker.check_new_note(new_note, existing_notes)
            # -> ["turn1_note1"]
        """
        self._print("check_new_note", f"new note: {new_note['note_id']} | {new_note['text']}")

        # Step 1: pick the older notes to compare with.
        older_notes = self._find_older_notes(new_note, existing_notes)
        if len(older_notes) == 0:
            self.number_of_skipped_notes = self.number_of_skipped_notes + 1
            self._print("check_new_note", "no older note to compare with; no model call")
            return []

        # Steps 2 to 4: ask the checking model about every older note.
        prompt_text = self._build_prompt(new_note, older_notes)
        reply_text = self._ask_check_model(prompt_text)
        replacements = self._parse_reply(reply_text, len(older_notes))

        # Step 5: mark them as OLD, with what changed. The list numbers start at 1.
        marked_ids = []
        for replacement in replacements:
            old_note = older_notes[replacement["number"] - 1]
            change_text = f"{replacement['old_value']} -> {replacement['new_value']}"
            self._mark_old(old_note, new_note, change_text)
            marked_ids.append(old_note["note_id"])

        return marked_ids

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _find_older_notes(self, new_note, existing_notes):
        """Pick the older notes that the new note could replace.

        A note is picked only if:
            - it is still current (an OLD note is already replaced),
            - it comes from an earlier turn (notes of the same turn do not replace
              each other),
            - with compare_with = "shared_mentions": it shares at least one mention
              with the new note (capital letters are ignored).
        Only the last max_older_notes picked notes are kept (the most recent).

        Args:
            new_note (dict): The new note.
            existing_notes (list of dict): Notes saved before it.

        Returns:
            list of dict: The older notes to compare with, oldest first. Can be [].

        Example:
            new note mentions ["Melanie", "Max"]; existing notes:
                "Melanie has no pets."        (mentions Melanie)  -> picked
                "Caroline bought a MacBook."  (mentions Caroline) -> not picked
        """
        # The new note's mentions in small letters, for comparing.
        new_mentions = []
        for mention in new_note["mentions"]:
            new_mentions.append(mention.lower())

        older_notes = []
        for existing_note in existing_notes:

            # Skip notes that are already OLD.
            if existing_note["status"] != "current":
                continue

            # Skip notes from the same turn (or a later one).
            if existing_note["turn_number"] >= new_note["turn_number"]:
                continue

            # With "shared_mentions", skip notes about other people or things.
            if self.compare_with == "shared_mentions":
                shares_a_mention = False
                for mention in existing_note["mentions"]:
                    if mention.lower() in new_mentions:
                        shares_a_mention = True
                if not shares_a_mention:
                    continue

            older_notes.append(existing_note)

        # Keep only the most recent ones, so the prompt stays small.
        older_notes = older_notes[-self.max_older_notes:]

        self._print("_find_older_notes", f"{len(older_notes)} older notes to compare with")
        return older_notes

    def _build_prompt(self, new_note, older_notes):
        """Write the user message for the checking model: the new note, then the numbered older notes.

        Args:
            new_note (dict): The new note.
            older_notes (list of dict): The older notes to compare with. Must not be empty.

        Returns:
            str: The message text.

        Example:
            NEW NOTE (date: 20 June, 2023): Melanie adopted a puppy named Max.

            OLDER NOTES:
            1. (date: 8 May, 2023) Melanie has no pets.
        """
        lines = []
        lines.append(f"NEW NOTE (date: {new_note['date']}): {new_note['text']}")
        lines.append("")
        lines.append("OLDER NOTES:")
        for number, older_note in enumerate(older_notes, start=1):
            lines.append(f"{number}. (date: {older_note['date']}) {older_note['text']}")

        prompt_text = "\n".join(lines)
        self._print("_build_prompt", f"prompt:\n{self._indent(prompt_text)}")
        return prompt_text

    def _ask_check_model(self, prompt_text):
        """Send the prompt to the checking model (helper, main or judge) and return its reply text.

        Args:
            prompt_text (str): The user message (from _build_prompt).

        Returns:
            str: The reply text (thinking removed by groq_client).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today for this model.

        Example:
            reply_text = checker._ask_check_model(prompt_text)
            # -> '{"judgements": [{"number": 1, "same_detail": true, "both_true_now": false, ...}]}'
        """
        model_settings = OUTDATED_CHECK_MODEL_SETTINGS[self.check_model]
        messages = make_messages(OUTDATED_CHECK_SYSTEM_PROMPT, prompt_text)

        reply = self.groq_client.ask(
            messages=messages,
            model_name=model_settings["model_name"],
            role=f"outdated_check_{self.check_model}",
            temperature=model_settings["temperature"],
            max_output_tokens=config.OUTDATED_CHECK_MAX_OUTPUT_TOKENS,
            extra_settings=model_settings["extra_settings"],
        )
        self.number_of_model_calls = self.number_of_model_calls + 1

        self._print("_ask_check_model", f"reply ({model_settings['model_name']}): {reply.text}")
        return reply.text

    def _parse_reply(self, reply_text, number_of_older_notes):
        """Read the yes/no answers from the reply, and keep only the clear replacements.

        The reply should be JSON like
            {"judgements": [{"number": 1, "same_detail": true, "both_true_now": false,
                             "old_value": "no pets", "new_value": "a puppy named Max"}]}
        Only the part from the first "{" to the last "}" is read.

        The CODE decides (not the model): an older note is replaced only if
            same_detail is true  AND  both_true_now is false  AND
            old_value and new_value are both given and different.
        Everything else keeps the older note current ("when unsure, keep"):
            - numbers outside the list, repeats, entries that are not dictionaries,
            - answers that are not true/false (counted as dropped),
            - a "replaced" answer with no clear old and new value (counted as dropped).
        A reply that cannot be read gives [].

        Args:
            reply_text (str): The reply text (from _ask_check_model).
            number_of_older_notes (int): How many older notes were in the list.

        Returns:
            list of dict: [{"number": int (from 1), "old_value": str, "new_value": str}],
                in order. Can be [].

        Example:
            checker._parse_reply('{"judgements": [{"number": 1, "same_detail": true, '
                                 '"both_true_now": false, "old_value": "3", "new_value": "4"}, '
                                 '{"number": 2, "same_detail": false, "both_true_now": true}]}', 2)
            # -> [{"number": 1, "old_value": "3", "new_value": "4"}]
        """
        # Step 1: cut out the JSON part and read it.
        start_position = reply_text.find("{")
        end_position = reply_text.rfind("}")

        reply_content = None
        if start_position != -1 and end_position > start_position:
            json_text = reply_text[start_position:end_position + 1]
            try:
                reply_content = json.loads(json_text)
            except json.JSONDecodeError:
                reply_content = None

        if not isinstance(reply_content, dict):
            self.number_of_unreadable_replies = self.number_of_unreadable_replies + 1
            self._print("_parse_reply", "WARNING: unreadable reply; nothing marked OLD")
            return []

        raw_judgements = reply_content.get("judgements", [])
        if not isinstance(raw_judgements, list):
            raw_judgements = []

        # Step 2: go through the answers, one older note at a time.
        replacements = []
        used_numbers = []
        for raw_judgement in raw_judgements:
            if not isinstance(raw_judgement, dict):
                continue

            number = raw_judgement.get("number")
            if not isinstance(number, int) or isinstance(number, bool):
                continue
            if number < 1 or number > number_of_older_notes:
                continue
            if number in used_numbers:
                continue
            used_numbers.append(number)

            same_detail = raw_judgement.get("same_detail")
            both_true_now = raw_judgement.get("both_true_now")

            # Both answers must be real true/false values.
            if not isinstance(same_detail, bool) or not isinstance(both_true_now, bool):
                self.number_of_dropped_replacements = self.number_of_dropped_replacements + 1
                self._print("_parse_reply", f"dropped (answers are not true/false): {raw_judgement}")
                continue

            # The code's rule: same detail, and the two cannot both be true now.
            if not same_detail or both_true_now:
                continue

            # A replacement must say clearly what changed.
            old_value = str(raw_judgement.get("old_value", "")).strip()
            new_value = str(raw_judgement.get("new_value", "")).strip()
            if old_value == "" or new_value == "" or old_value.lower() == new_value.lower():
                self.number_of_dropped_replacements = self.number_of_dropped_replacements + 1
                self._print("_parse_reply", f"dropped (no clear change): {raw_judgement}")
                continue

            replacements.append({"number": number, "old_value": old_value, "new_value": new_value})

        self._print(
            "_parse_reply",
            f"{len(used_numbers)} of {number_of_older_notes} older notes answered; replacements kept: {replacements}",
        )
        return replacements

    def _mark_old(self, old_note, new_note, change_text):
        """Mark one note as OLD and remember which note replaced it, and why. Nothing is deleted.

        Args:
            old_note (dict): The note that is no longer true. Changed in place.
            new_note (dict): The newer note that replaces it.
            change_text (str): What changed, for example "no pets -> a puppy named Max".

        Returns:
            None.

        Example:
            checker._mark_old(old_note, new_note, "no pets -> a puppy named Max")
            # old_note["status"] -> "OLD"; old_note["replaced_by"] -> "turn5_note1"
            # old_note["replaced_reason"] -> "no pets -> a puppy named Max"
        """
        old_note["status"] = "OLD"
        old_note["replaced_by"] = new_note["note_id"]
        old_note["replaced_reason"] = change_text
        self.number_of_notes_marked_old = self.number_of_notes_marked_old + 1

        self._print("_mark_old", f"{old_note['note_id']} is now OLD (replaced by {new_note['note_id']}: {change_text})")

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.

        Example:
            self._print("_parse_reply", "replaced note numbers: [1]")
            # prints:  [OutdatedNoteChecker._parse_reply] replaced note numbers: [1]
        """
        if self.verbose:
            tqdm.write(f"[OutdatedNoteChecker.{function_name}] {message}")

    def _indent(self, text):
        """Indent every line of a text by 4 spaces, for readable printing.

        Args:
            text (str): Any text.

        Returns:
            str: The same text with 4 spaces before every line.

        Example:
            self._indent("a\\nb")  # -> "    a\\n    b"
        """
        indented_lines = []
        for line in text.split("\n"):
            indented_lines.append("    " + line)
        return "\n".join(indented_lines)
