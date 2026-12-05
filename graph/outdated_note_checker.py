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
       section 7b): fewer comparisons, so fewer and smaller helper-model calls.
    2. Ask the helper model ONE question: "which of these older notes does the
       new note replace, and what changed (old value -> new value)?"
    3. Mark the notes it names as OLD, keeping what changed. A note named without
       a clear change is ignored. When the model is unsure, it names nothing, so
       the old note stays current.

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
# The instructions given to the helper model
# ------------------------------------------------------------------
# Our own first prompt. Borrowed idea 6 (research_plan.md, section 7b) may later
# compare it with a prompt based on AriGraph's outdated-check prompt.
OUTDATED_CHECK_SYSTEM_PROMPT = """You keep a memory of notes about people up to date.
You get ONE new note and a numbered list of older notes.

Say which older notes the new note REPLACES. An older note is replaced ONLY when
all three are true:
  1. both notes are about the SAME person and the SAME detail (the same pet count,
     the same laptop, the same job, the same home, the same plan...),
  2. the new note gives a DIFFERENT value for that detail,
  3. the two values cannot both be true now (the old one has stopped being true).

Replaced (examples):
- "Melanie has no pets." is replaced by "Melanie adopted a puppy named Max."
  (detail: Melanie's pets; "no pets" -> "a puppy named Max")
- "The user owns 3 bikes." is replaced by "The user owns 4 bikes."
  (detail: number of bikes; "3" -> "4")
- "Caroline uses an old Windows laptop." is replaced by "Caroline replaced her laptop with a MacBook Air."
  (detail: Caroline's laptop; "Windows laptop" -> "MacBook Air")

NOT replaced (both can be true at the same time):
- "Jolene has a snake named Susie." and "Jolene's second snake Seraphim slept next to her."
  (owning one more thing does not remove the first one)
- "Deborah's photo shows her parents' wedding." and "Deborah shares a photo of a window seat."
  (different photos, different events)
- "Deborah loves helping people find peace through yoga." and "Deborah loves sharing yoga with others."
  (the same idea said in other words, or one more detail)
- "Melanie likes painting." and "Melanie painted a sunset at the beach."
- "The user has a dog." and "The user's dog is named Max."

Most new notes replace NOTHING. If you are not sure, do NOT list the note.

For every replaced note, say what changed: the old value and the new value.

Reply with JSON only, no other text:
{"replaced": [{"number": 1, "old_value": "no pets", "new_value": "a puppy named Max"}]}
If the new note replaces nothing, reply: {"replaced": []}"""


class OutdatedNoteChecker:
    """Marks older notes as OLD when a newer note replaces them, using the helper model.

    Attributes:
        groq_client (GroqClient): The shared Groq client (harness/groq_client.py).
        verbose (bool): If True, every function prints what it received and returned.
        compare_with (str): Which older notes a new note is compared with:
            "shared_mentions" (only notes sharing a mention; borrowed idea 2) or
            "all_notes" (every current note from earlier turns).
        max_older_notes (int): The most older notes sent in one helper call
            (the most recent ones are kept).
        number_of_helper_calls (int): Helper-model calls made by this checker.
        number_of_skipped_notes (int): New notes with no older note to compare
            with, so no helper call was needed.
        number_of_unreadable_replies (int): Replies that were not valid JSON.
        number_of_notes_marked_old (int): Notes marked OLD so far.
        number_of_dropped_replacements (int): Replacements the model named without a
            clear change (no old or new value, or the same value twice); they are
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
    ):
        """Get the checker ready. No model call is made here.

        Args:
            groq_client (GroqClient): The shared Groq client. Every model call goes
                through it, so key switching works as in Phase 1.
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            compare_with (str): "shared_mentions" or "all_notes".
                Default: config.OUTDATED_COMPARE_WITH ("shared_mentions").
            max_older_notes (int): The most older notes in one helper call. Must be
                1 or more. Default: config.OUTDATED_MAX_OLDER_NOTES (15).

        Returns:
            None.

        Raises:
            ValueError: If compare_with is not one of the two allowed values.

        Example:
            checker = OutdatedNoteChecker(groq_client, verbose=True)
        """
        if compare_with not in ["shared_mentions", "all_notes"]:
            raise ValueError(f"compare_with must be 'shared_mentions' or 'all_notes', not '{compare_with}'")

        self.groq_client = groq_client
        self.verbose = verbose
        self.compare_with = compare_with
        self.max_older_notes = max_older_notes

        # Simple counters for the summary at the end of a run.
        self.number_of_helper_calls = 0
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
            2. _build_prompt       - write the message for the helper model
            3. _ask_helper_model   - send it and get the reply text
            4. _parse_reply        - read which older notes are replaced, and what changed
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
            self._print("check_new_note", "no older note to compare with; no helper call")
            return []

        # Steps 2 to 4: ask the helper model which older notes are replaced.
        prompt_text = self._build_prompt(new_note, older_notes)
        reply_text = self._ask_helper_model(prompt_text)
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
        """Write the user message for the helper model: the new note, then the numbered older notes.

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

    def _ask_helper_model(self, prompt_text):
        """Send the prompt to the helper model and return the text of its reply.

        Args:
            prompt_text (str): The user message (from _build_prompt).

        Returns:
            str: The reply text (thinking removed by groq_client).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            reply_text = checker._ask_helper_model(prompt_text)
            # -> '{"replaced": [1]}'
        """
        messages = make_messages(OUTDATED_CHECK_SYSTEM_PROMPT, prompt_text)
        reply = self.groq_client.ask_helper_model(messages)
        self.number_of_helper_calls = self.number_of_helper_calls + 1

        self._print("_ask_helper_model", f"reply: {reply.text}")
        return reply.text

    def _parse_reply(self, reply_text, number_of_older_notes):
        """Read which older notes are replaced, and what changed, from the helper model's reply.

        The reply should be JSON like
            {"replaced": [{"number": 1, "old_value": "no pets", "new_value": "a puppy named Max"}]}
        Only the part from the first "{" to the last "}" is read.

        A replacement is kept only if it has a valid number AND a clear change:
        a non-empty old value and a non-empty new value that are different.
        Anything else is ignored ("when unsure, keep the old note current"):
            - numbers outside the list, repeats, and entries that are not numbers,
            - a bare number with no old and new value (counted as dropped),
            - the same old and new value (counted as dropped).
        A reply that cannot be read gives [].

        Args:
            reply_text (str): The reply text (from _ask_helper_model).
            number_of_older_notes (int): How many older notes were in the list.

        Returns:
            list of dict: [{"number": int (from 1), "old_value": str, "new_value": str}],
                in order. Can be [].

        Example:
            checker._parse_reply('{"replaced": [{"number": 1, "old_value": "3", "new_value": "4"}, 2]}', 3)
            # -> [{"number": 1, "old_value": "3", "new_value": "4"}]   (2 has no change, dropped)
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

        raw_entries = reply_content.get("replaced", [])
        if not isinstance(raw_entries, list):
            raw_entries = []

        # Step 2: keep only entries with a valid number and a clear change.
        replacements = []
        used_numbers = []
        for raw_entry in raw_entries:

            # A bare number (no old and new value) is not a clear change.
            if not isinstance(raw_entry, dict):
                self.number_of_dropped_replacements = self.number_of_dropped_replacements + 1
                self._print("_parse_reply", f"dropped (no change given): {raw_entry}")
                continue

            number = raw_entry.get("number")
            if not isinstance(number, int) or isinstance(number, bool):
                continue
            if number < 1 or number > number_of_older_notes:
                continue
            if number in used_numbers:
                continue

            old_value = str(raw_entry.get("old_value", "")).strip()
            new_value = str(raw_entry.get("new_value", "")).strip()
            if old_value == "" or new_value == "" or old_value.lower() == new_value.lower():
                self.number_of_dropped_replacements = self.number_of_dropped_replacements + 1
                self._print("_parse_reply", f"dropped (no clear change): {raw_entry}")
                continue

            replacements.append({"number": number, "old_value": old_value, "new_value": new_value})
            used_numbers.append(number)

        self._print("_parse_reply", f"replacements kept: {replacements}")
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
