"""
Phase 3, Stage 1: note extraction.

The helper model reads a conversation one turn at a time and writes short
"typed notes" about it. A turn is one message by one speaker. A note is one short
sentence worth remembering later, with:
    - a type: fact, preference, project or setup (see config.NOTE_TYPES),
    - the things it mentions (people, pets, places, things); in Stage 3 these
      become the nodes of the graph,
    - who said it, the date, and a pointer back to its raw turn.

Example:
    Turn 1, Melanie: "Great news: last week I adopted a puppy. His name is Max."
    becomes the note
        type     : fact
        text     : Melanie adopted a puppy named Max.
        mentions : Melanie, Max
        pointer  : turn 1

How to use it:

    from harness.groq_client import GroqClient
    from graph.note_extractor import NoteExtractor

    groq_client = GroqClient()
    note_extractor = NoteExtractor(groq_client, verbose=True)
    notes = note_extractor.extract_notes_from_conversation(turns, save_path)

Public functions (call these from other files):
    extract_notes_from_turn(turn, previous_turns, known_mentions)
    extract_notes_from_conversation(turns, save_path, start_fresh)
    save_notes(...) and load_notes(...)

Private functions (start with "_"): small steps used inside the class. They can
still be called directly from graph/test.py to test one step at a time.

With verbose=True, every function prints what it received and what it returned.

All model calls go through harness/groq_client.py (automatic key switching).
"""

import json
from pathlib import Path

from tqdm import tqdm

import config
from harness.groq_client import make_messages


# ------------------------------------------------------------------
# The instructions given to the helper model
# ------------------------------------------------------------------
# This is our own first prompt. Borrowed idea 6 (research_plan.md, section 7b)
# compares it later with a prompt based on AriGraph's fact-extraction prompt.
NOTE_EXTRACTION_SYSTEM_PROMPT = """You turn ONE chat message into short memory notes.
A memory note is something worth remembering weeks later, so a future assistant can
answer questions about the people in the chat.

Note types:
- fact: something true about a person's life (events, people, pets, places, dates).
- preference: something a person likes, dislikes or prefers.
- project: an ongoing plan, goal, course or piece of work.
- setup: tools, devices, places or routines a person uses.

Rules:
1. Make notes ONLY from the NEW MESSAGE. The earlier messages are given only to
   understand words like "he", "it" or "that one".
2. Write each note as one short sentence in the third person, using names.
   Never write "I", "me" or "you". Example: "Melanie adopted a puppy named Max."
3. Keep every exact value: numbers, counts, amounts, prices, times, levels, dates,
   names and titles. Write "User added 15 autographed baseballs to their collection",
   never just "User added autographed baseballs". Later questions often ask for
   exactly these values, and updates are found by comparing them.
4. Skip greetings, small talk, thanks, and questions that give no new information.
   If there is nothing worth remembering, return an empty list.
5. "mentions" lists the people, pets, places and things the note is about, 1 to 4
   words each. Include the speaker when the note is about them.
6. Use ONE name for each person or thing, for the whole chat:
   - If it is in NAMES ALREADY USED, copy that name exactly.
   - People known only by their family role: write "<name>'s mother", "<name>'s
     husband", "<name>'s parents" (never "mom", "mother", "her mom", "her husband").
   - Use the singular: "photo", not "photos".
7. Mentions are only people, pets, places, objects, groups, activities and named
   things. Do NOT list dates, years, numbers, feelings or vague words
   ("1993", "last week", "joy", "peace", "others", "something").

Reply with JSON only, no other text, in exactly this shape:
{"notes": [{"type": "fact", "text": "Melanie adopted a puppy named Max.", "mentions": ["Melanie", "Max"]}]}
If there is nothing worth remembering, reply: {"notes": []}"""


class NoteExtractor:
    """Turns conversation turns into typed notes, using the helper model.

    One NoteExtractor is made per run. It keeps simple counters (helper calls,
    unreadable replies) so the test script can print a summary at the end.

    Attributes:
        groq_client (GroqClient): The shared Groq client (harness/groq_client.py).
        verbose (bool): If True, every function prints what it is doing.
        context_turns_before (int): How many earlier turns are shown to the helper
            model with each turn, only to understand "he", "it" and so on.
        max_mentions (int): The most mentions kept for one note.
        number_of_helper_calls (int): Helper-model calls made by this extractor.
        number_of_unreadable_replies (int): Replies that were not valid JSON.
        number_of_dropped_notes (int): Notes thrown away because they were broken
            (unknown type, empty text, or no mentions).

    Example:
        note_extractor = NoteExtractor(groq_client, verbose=True)
        notes = note_extractor.extract_notes_from_turn(turn, previous_turns=[])
    """

    def __init__(
        self,
        groq_client,
        verbose=True,
        context_turns_before=config.NOTE_CONTEXT_TURNS_BEFORE,
        max_mentions=config.NOTE_MAX_MENTIONS,
    ):
        """Get the extractor ready. No model call is made here.

        Args:
            groq_client (GroqClient): The shared Groq client. Every model call goes
                through it, so key switching works as in Phase 1.
            verbose (bool): If True, every function prints what it received and what
                it returned. Default: True.
            context_turns_before (int): How many earlier turns go with each turn.
                Must be 0 or more. Default: config.NOTE_CONTEXT_TURNS_BEFORE (2).
            max_mentions (int): The most mentions kept for one note. Must be 1 or
                more. Default: config.NOTE_MAX_MENTIONS (5).

        Returns:
            None.

        Example:
            groq_client = GroqClient()
            note_extractor = NoteExtractor(groq_client, verbose=False)
        """
        self.groq_client = groq_client
        self.verbose = verbose
        self.context_turns_before = context_turns_before
        self.max_mentions = max_mentions

        # Simple counters for the summary at the end of a run.
        self.number_of_helper_calls = 0
        self.number_of_unreadable_replies = 0
        self.number_of_dropped_notes = 0

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def extract_notes_from_turn(self, turn, previous_turns, known_mentions=None):
        """Make the notes for ONE turn: build the prompt, ask the helper model, read the reply.

        Steps (each one is a private function below):
            1. _build_prompt       - write the message for the helper model
            2. _ask_helper_model   - send it and get the reply text
            3. _parse_reply        - read the JSON in the reply
            4. _clean_note         - check and tidy each note (drop broken ones)
            5. _make_note          - add the pointer, speaker, date and note id

        Args:
            turn (dict): One turn in the common format (data/benchmark_format.py),
                with the keys turn_number, session_number, session_date, speaker, text.
            previous_turns (list of dict): The turns just before it, oldest first.
                Only the last context_turns_before of them are used. Can be [].
            known_mentions (list of str or None): Names already used in earlier
                notes, so the model reuses the same spelling ("Deborah's mother",
                not a new "mom" node). None or [] = no list shown.

        Returns:
            list of dict: The finished notes for this turn (see _make_note for the
                keys). Empty if the turn holds nothing worth remembering.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today (from groq_client).

        Example:
            turn = {"turn_number": 1, "session_number": 0, "session_date": "8 May, 2023",
                    "speaker": "Melanie", "text": "I adopted a puppy. His name is Max."}
            notes = note_extractor.extract_notes_from_turn(turn, previous_turns=[])
            # notes[0]["text"] -> "Melanie adopted a puppy named Max."
        """
        self._print("extract_notes_from_turn", f"turn {turn['turn_number']} ({turn['speaker']}) started")

        # Step 1: write the message for the helper model.
        prompt_text = self._build_prompt(turn, previous_turns, known_mentions)

        # Step 2: ask the helper model.
        reply_text = self._ask_helper_model(prompt_text)

        # Step 3: read the list of raw notes from the reply.
        raw_notes = self._parse_reply(reply_text)

        # Steps 4 and 5: check each note, then add the pointer and other details.
        finished_notes = []
        for raw_note in raw_notes:
            cleaned_note = self._clean_note(raw_note)
            if cleaned_note is None:
                continue

            note_number = len(finished_notes) + 1
            finished_note = self._make_note(cleaned_note, turn, note_number)
            finished_notes.append(finished_note)

        self._print("extract_notes_from_turn", f"turn {turn['turn_number']} finished: {len(finished_notes)} notes")
        return finished_notes

    def extract_notes_from_conversation(self, turns, save_path=None, start_fresh=False):
        """Make the notes for every turn of a conversation, saving after each turn.

        Progress is saved after every turn. If the run stops (for example all Groq
        keys are used up for today), running it again with the same save_path
        continues from the first unfinished turn.

        Args:
            turns (list of dict): Every turn of the conversation, in order, in the
                common format. Must not be empty.
            save_path (str or pathlib.Path or None): The JSON file to save notes in.
                None = do not save (and do not resume).
            start_fresh (bool): If True, ignore any saved file and start again from
                the first turn. Default: False.

        Returns:
            list of dict: Every note of the conversation, in turn order.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today. The notes made
                so far are already saved.

        Example:
            notes = note_extractor.extract_notes_from_conversation(
                turns, save_path="results/graph/notes_sample.json")
        """
        self._print("extract_notes_from_conversation", f"{len(turns)} turns to read")

        # Step 1: load the notes saved earlier, so finished turns are not read again.
        all_notes = []
        finished_turn_numbers = []
        if save_path is not None and not start_fresh:
            all_notes, finished_turn_numbers = self.load_notes(save_path)

        # Step 2: read every turn that is not finished yet, with a progress bar.
        progress_bar = tqdm(turns, desc="Extracting notes", unit="turn")
        for turn_position, turn in enumerate(progress_bar):

            # Skip turns finished in an earlier run.
            if turn["turn_number"] in finished_turn_numbers:
                continue

            # The earlier turns give context for words like "he" or "it".
            previous_turns = turns[:turn_position]

            # The names used so far, so the same thing keeps the same name.
            known_mentions = self._collect_known_mentions(all_notes)

            turn_notes = self.extract_notes_from_turn(turn, previous_turns, known_mentions)
            for note in turn_notes:
                all_notes.append(note)
            finished_turn_numbers.append(turn["turn_number"])

            # Step 3: save after every turn, so nothing is lost if the run stops.
            if save_path is not None:
                self.save_notes(all_notes, finished_turn_numbers, save_path)

            progress_bar.set_postfix(notes=len(all_notes))

        progress_bar.close()
        self._print("extract_notes_from_conversation", f"finished: {len(all_notes)} notes in total")
        return all_notes

    def save_notes(self, notes, finished_turn_numbers, save_path):
        """Save notes and the list of finished turns to a JSON file.

        The folder is made if it does not exist yet.

        Args:
            notes (list of dict): The notes to save.
            finished_turn_numbers (list of int): Turn numbers already read, so a
                later run can skip them.
            save_path (str or pathlib.Path): Where to save the file.

        Returns:
            None. The file is written.

        Example:
            note_extractor.save_notes(notes, [0, 1, 2], "results/graph/notes_sample.json")
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        file_content = {
            "helper_model": config.HELPER_MODEL_NAME,
            "finished_turn_numbers": finished_turn_numbers,
            "notes": notes,
        }
        with open(save_path, "w", encoding="utf-8") as file:
            json.dump(file_content, file, indent=2, ensure_ascii=False)

    def load_notes(self, save_path):
        """Load notes saved earlier by save_notes.

        Args:
            save_path (str or pathlib.Path): The JSON file to read.

        Returns:
            tuple: Two values.
                - notes (list of dict): the saved notes ([] if the file does not exist).
                - finished_turn_numbers (list of int): turns already read ([] if none).

        Example:
            notes, finished_turn_numbers = note_extractor.load_notes("results/graph/notes_sample.json")
        """
        save_path = Path(save_path)

        # Nothing saved yet: start from zero.
        if not save_path.exists():
            self._print("load_notes", f"no saved notes at {config.show_path(save_path)}; starting from the first turn")
            return [], []

        with open(save_path, "r", encoding="utf-8") as file:
            file_content = json.load(file)

        notes = file_content.get("notes", [])
        finished_turn_numbers = file_content.get("finished_turn_numbers", [])
        self._print(
            "load_notes",
            f"loaded {len(notes)} notes; {len(finished_turn_numbers)} turns already done "
            f"(from {config.show_path(save_path)})",
        )
        return notes, finished_turn_numbers

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _collect_known_mentions(self, notes):
        """List the names used in earlier notes, most used first, at most config.NOTE_KNOWN_MENTIONS_SHOWN.

        Args:
            notes (list of dict): The notes made so far.

        Returns:
            list of str: Names, each spelled as it was first used. Can be [].

        Example:
            self._collect_known_mentions(notes)  # -> ["Deborah", "Jolene", "Deborah's mother", ...]
        """
        # Count how often each name is used (ignoring capital letters).
        count_by_key = {}
        first_spelling_by_key = {}
        for note in notes:
            for mention in note["mentions"]:
                mention_key = mention.lower()
                if mention_key not in count_by_key:
                    count_by_key[mention_key] = 0
                    first_spelling_by_key[mention_key] = mention
                count_by_key[mention_key] = count_by_key[mention_key] + 1

        # Most used first.
        sorted_keys = sorted(count_by_key, key=lambda mention_key: count_by_key[mention_key], reverse=True)
        sorted_keys = sorted_keys[:config.NOTE_KNOWN_MENTIONS_SHOWN]

        known_mentions = []
        for mention_key in sorted_keys:
            known_mentions.append(first_spelling_by_key[mention_key])
        return known_mentions

    def _build_prompt(self, turn, previous_turns, known_mentions=None):
        """Write the user message for the helper model: names already used, a few earlier turns, then the new one.

        Args:
            turn (dict): The turn to make notes from (common format).
            previous_turns (list of dict): The turns before it, oldest first. Only the
                last context_turns_before of them are used. Can be [].
            known_mentions (list of str or None): Names already used (see
                _collect_known_mentions). None or [] = the line says "(none yet)".

        Returns:
            str: The message text.

        Example:
            For turn 1 by Melanie, with turn 0 as context, the text looks like:
                NAMES ALREADY USED (copy these exactly for the same person or thing):
                Caroline

                EARLIER MESSAGES (only for understanding "he", "it", ...):
                [turn 0] Caroline: Hey Mel! How have you been?

                NEW MESSAGE (make notes from this one only):
                [turn 1, date: 8 May, 2023] Melanie: I adopted a puppy. His name is Max.
        """
        # Step 1: keep only the last few earlier turns.
        if self.context_turns_before > 0:
            context_turns = previous_turns[-self.context_turns_before:]
        else:
            context_turns = []

        # Step 2: the names already used, so the same thing keeps the same name.
        lines = []
        lines.append("NAMES ALREADY USED (copy these exactly for the same person or thing):")
        if known_mentions is None or len(known_mentions) == 0:
            lines.append("(none yet)")
        else:
            lines.append(", ".join(known_mentions))
        lines.append("")

        # Step 3: write the earlier turns, one per line.
        lines.append('EARLIER MESSAGES (only for understanding "he", "it", ...):')
        if len(context_turns) == 0:
            lines.append("(none)")
        for context_turn in context_turns:
            lines.append(f"[turn {context_turn['turn_number']}] {context_turn['speaker']}: {context_turn['text']}")

        # Step 4: write the new turn, with its date.
        lines.append("")
        lines.append("NEW MESSAGE (make notes from this one only):")
        lines.append(f"[turn {turn['turn_number']}, date: {turn['session_date']}] {turn['speaker']}: {turn['text']}")

        prompt_text = "\n".join(lines)
        self._print("_build_prompt", f"prompt of {len(prompt_text)} characters:\n{self._shorten(prompt_text)}")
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
            reply_text = note_extractor._ask_helper_model(prompt_text)
            # '{"notes": [{"type": "fact", "text": "Melanie adopted ...", ...}]}'
        """
        messages = make_messages(NOTE_EXTRACTION_SYSTEM_PROMPT, prompt_text)
        reply = self.groq_client.ask_helper_model(messages)
        self.number_of_helper_calls = self.number_of_helper_calls + 1

        self._print(
            "_ask_helper_model",
            f"reply received in {reply.seconds_taken:.1f} s "
            f"({reply.prompt_tokens} tokens in, {reply.completion_tokens} tokens out):\n"
            f"{self._shorten(reply.text)}",
        )
        return reply.text

    def _parse_reply(self, reply_text):
        """Read the list of raw notes from the helper model's reply.

        The reply should be JSON like {"notes": [...]}. Models sometimes add extra
        text or ```json fences around it, so only the part from the first "{" to the
        last "}" is read. A reply that still cannot be read counts as unreadable and
        gives no notes (the run carries on).

        Args:
            reply_text (str): The reply text (from _ask_helper_model).

        Returns:
            list of dict: The raw notes, not checked yet. [] if there are none or the
                reply cannot be read.

        Example:
            note_extractor._parse_reply('{"notes": [{"type": "fact", "text": "A", "mentions": ["B"]}]}')
            # -> [{"type": "fact", "text": "A", "mentions": ["B"]}]
        """
        # Step 1: cut out the JSON part, from the first "{" to the last "}".
        start_position = reply_text.find("{")
        end_position = reply_text.rfind("}")
        if start_position == -1 or end_position == -1 or end_position < start_position:
            self.number_of_unreadable_replies = self.number_of_unreadable_replies + 1
            self._print("_parse_reply", "WARNING: no JSON found in the reply; 0 notes")
            return []
        json_text = reply_text[start_position:end_position + 1]

        # Step 2: read the JSON.
        try:
            reply_content = json.loads(json_text)
        except json.JSONDecodeError:
            self.number_of_unreadable_replies = self.number_of_unreadable_replies + 1
            self._print("_parse_reply", "WARNING: the reply is not valid JSON; 0 notes")
            return []

        # Step 3: take the list under "notes".
        raw_notes = []
        if isinstance(reply_content, dict):
            raw_notes = reply_content.get("notes", [])
        if not isinstance(raw_notes, list):
            raw_notes = []

        self._print("_parse_reply", f"{len(raw_notes)} raw notes found")
        return raw_notes

    def _clean_note(self, raw_note):
        """Check one raw note and tidy it; return None if it is broken.

        A note is kept only if:
            - its type is one of config.NOTE_TYPES (fact, preference, project, setup),
            - its text is not empty,
            - it has at least one mention.
        Mentions are trimmed, repeats are removed (ignoring capital letters),
        mentions made only of numbers (years such as "1993") are removed, and at
        most max_mentions are kept.

        Args:
            raw_note (dict): One note as the model wrote it, with the keys type, text
                and mentions. Anything else (for example a plain string) is dropped.

        Returns:
            dict or None: {"note_type": str, "text": str, "mentions": list of str},
                or None if the note is broken.

        Example:
            note_extractor._clean_note({"type": "Fact ", "text": " Mel has a dog. ",
                                        "mentions": ["Mel", "mel", "dog"]})
            # -> {"note_type": "fact", "text": "Mel has a dog.", "mentions": ["Mel", "dog"]}
        """
        # Step 1: the note must be a dictionary.
        if not isinstance(raw_note, dict):
            self.number_of_dropped_notes = self.number_of_dropped_notes + 1
            self._print("_clean_note", f"dropped (not a dictionary): {raw_note}")
            return None

        # Step 2: check the type.
        note_type = str(raw_note.get("type", "")).strip().lower()
        if note_type not in config.NOTE_TYPES:
            self.number_of_dropped_notes = self.number_of_dropped_notes + 1
            self._print("_clean_note", f"dropped (unknown type '{note_type}'): {raw_note}")
            return None

        # Step 3: check the text.
        note_text = str(raw_note.get("text", "")).strip()
        if note_text == "":
            self.number_of_dropped_notes = self.number_of_dropped_notes + 1
            self._print("_clean_note", f"dropped (empty text): {raw_note}")
            return None

        # Step 4: tidy the mentions: trim, remove repeats, keep at most max_mentions.
        raw_mentions = raw_note.get("mentions", [])
        if not isinstance(raw_mentions, list):
            raw_mentions = []

        clean_mentions = []
        seen_lowercase_mentions = []
        for raw_mention in raw_mentions:
            mention = str(raw_mention).strip()
            if mention == "":
                continue

            # A year or other plain number is not a thing (it would become a node).
            if mention.replace(" ", "").isdigit():
                continue
            if mention.lower() in seen_lowercase_mentions:
                continue
            clean_mentions.append(mention)
            seen_lowercase_mentions.append(mention.lower())

        clean_mentions = clean_mentions[:self.max_mentions]

        # Step 5: a note with no mentions cannot join the graph, so it is dropped.
        if len(clean_mentions) == 0:
            self.number_of_dropped_notes = self.number_of_dropped_notes + 1
            self._print("_clean_note", f"dropped (no mentions): {raw_note}")
            return None

        cleaned_note = {
            "note_type": note_type,
            "text": note_text,
            "mentions": clean_mentions,
        }
        self._print("_clean_note", f"kept: {note_type} | {note_text} | mentions: {', '.join(clean_mentions)}")
        return cleaned_note

    def _make_note(self, cleaned_note, turn, note_number):
        """Add the note id, the pointer to the raw turn, the speaker and the date.

        Args:
            cleaned_note (dict): A note from _clean_note.
            turn (dict): The turn the note came from (common format).
            note_number (int): Position of this note inside its turn, counting from 1.

        Returns:
            dict: The finished note, with the keys:
                note_id (str)        - unique name, for example "turn1_note1"
                note_type (str)      - fact, preference, project or setup
                text (str)           - the note sentence
                mentions (list)      - the people, pets, places and things it is about
                speaker (str)        - who said the turn
                turn_number (int)    - the pointer to the raw turn
                session_number (int) - which session the turn is in
                date (str)           - the session date
                status (str)         - "current" (Stage 2 will mark old versions "OLD")

        Example:
            note_extractor._make_note({"note_type": "fact", "text": "Melanie adopted Max.",
                                       "mentions": ["Melanie", "Max"]}, turn, 1)
            # -> {"note_id": "turn1_note1", "note_type": "fact", ..., "turn_number": 1, ...}
        """
        finished_note = {
            "note_id": f"turn{turn['turn_number']}_note{note_number}",
            "note_type": cleaned_note["note_type"],
            "text": cleaned_note["text"],
            "mentions": cleaned_note["mentions"],
            "speaker": turn["speaker"],
            "turn_number": turn["turn_number"],
            "session_number": turn["session_number"],
            "date": turn["session_date"],
            "status": "current",
        }
        self._print("_make_note", f"{finished_note['note_id']} -> pointer to turn {turn['turn_number']}, said by {turn['speaker']}")
        return finished_note

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        tqdm.write is used so the line does not break the progress bar.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.

        Example:
            self._print("_parse_reply", "2 raw notes found")
            # prints:  [NoteExtractor._parse_reply] 2 raw notes found
        """
        if self.verbose:
            tqdm.write(f"[NoteExtractor.{function_name}] {message}")

    def _shorten(self, text):
        """Cut a long text for printing, so the terminal stays readable.

        Args:
            text (str): Any text.

        Returns:
            str: The text, cut to config.GRAPH_PRINT_MAX_CHARACTERS with " ..." added
                if it was longer. Each line is indented by 4 spaces.

        Example:
            self._shorten("a" * 1000)  # -> "    aaaa...a ..." (400 characters)
        """
        if len(text) > config.GRAPH_PRINT_MAX_CHARACTERS:
            text = text[:config.GRAPH_PRINT_MAX_CHARACTERS] + " ..."

        indented_lines = []
        for line in text.split("\n"):
            indented_lines.append("    " + line)
        return "\n".join(indented_lines)
