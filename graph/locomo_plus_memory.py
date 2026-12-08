"""
Phase 3, Stage 5b: the memory of one LoCoMo-Plus sample, made cheaply.

Every LoCoMo-Plus sample is the same base conversation (conv-42, 629 turns) with
one short "cue" session (1 or 2 turns) placed inside it (data/load_locomo_plus.py).
The notes of conv-42 are already made and checked (Stages 1 and 2), so making
everything again for each of the 401 samples would waste about 1,200 helper calls
per sample. Instead:

    1. Notes are made ONLY for the cue turns (about 2 helper calls per sample).
       The 2 turns just before each cue turn are shown for context, and the names
       already used in conv-42's notes are shown so the same things keep the
       same names (the same as Stage 1 does for a whole conversation).
    2. The saved notes of conv-42 are moved to their new turn numbers: every turn
       after the cue moves up by the number of cue turns (1 or 2), and every
       session after the cue moves up by 1. Note ids move too ("turn500_note1"
       becomes "turn502_note1"), and so do the "replaced_by" pointers of OLD notes.
    3. Moved notes + cue notes -> GraphBuilder -> the sample's graph (free).

Example (cue placed at turn 412, 2 cue turns):
    saved note "turn411_note1" stays at turn 411
    saved note "turn412_note1" becomes "turn414_note1" (turn 414)
    new cue notes are "turn412_note1" and "turn413_note1"

Known limit (for the paper): the outdated check (Stage 2) is skipped for the cue
notes, so a cue never marks an older conv-42 note as OLD.

How to use it:

    from graph.locomo_plus_memory import LocomoPlusMemory

    memory = LocomoPlusMemory(groq_client, base_checked_notes, verbose=False)
    cue_notes_by_id = memory.make_all_cue_notes(conversations, save_path)
    notes = memory.build_notes(conversation, cue_notes_by_id[conversation["conversation_id"]])
    graph = GraphBuilder().build_graph(notes)

Public functions (call these from other files):
    make_all_cue_notes(conversations, save_path)
    make_cue_notes(conversation)
    build_notes(conversation, cue_notes)

Private functions (start with "_"): small steps used inside the class.

With verbose=True, every function prints what it received and what it returned.
"""

import copy
import json
from pathlib import Path

from tqdm import tqdm

import config
from graph.note_extractor import NoteExtractor


class LocomoPlusMemory:
    """Makes the notes of LoCoMo-Plus samples from the saved base-conversation notes plus new cue notes.

    Attributes:
        verbose (bool): If True, every function prints what it is doing.
        base_notes (list of dict): The checked notes of the base conversation, at
            their ORIGINAL turn numbers (never changed; copies are moved).
        note_extractor (NoteExtractor): Makes the cue notes (helper model).
        known_mentions (list of str): The names used most in the base notes,
            shown to the helper model so cue notes reuse the same names.

    Example:
        memory = LocomoPlusMemory(groq_client, base_checked_notes)
    """

    def __init__(self, groq_client, base_notes, verbose=False):
        """Get ready. No model call is made here.

        Args:
            groq_client (GroqClient or None): The shared Groq client, used only to
                make cue notes. None is fine when the cue notes are already saved.
            base_notes (list of dict): The checked notes of the base conversation
                (for example results/graph/checked_notes_locomo_conversation1_629turns_
                shared_mentions_helper.json).
            verbose (bool): If True, every function prints what it is doing.
                Default: False.

        Returns:
            None.
        """
        self.verbose = verbose
        self.base_notes = base_notes
        self.note_extractor = NoteExtractor(groq_client, verbose=verbose)

        # The names used most in the base notes (the same list Stage 1 would show).
        self.known_mentions = self.note_extractor._collect_known_mentions(base_notes)

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def make_all_cue_notes(self, conversations, save_path):
        """Make the cue notes of every sample, saving after each one (resumable).

        Samples already in the saved file are skipped, so a stopped run (for
        example all Groq keys used up) continues where it stopped.

        Args:
            conversations (list of dict): LoCoMo-Plus conversations (data/load_locomo_plus.py).
            save_path (pathlib.Path): The JSON file the cue notes are saved in.

        Returns:
            dict: {conversation id: list of cue notes} for every sample done so far
                (also samples done in earlier runs).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today (the samples
                done so far are already saved).

        Example:
            cue_notes_by_id = memory.make_all_cue_notes(dev_conversations, save_path)
        """
        cue_notes_by_id = self.load_cue_notes(save_path)
        self._print("make_all_cue_notes", f"{len(cue_notes_by_id)} samples already saved")

        progress_bar = tqdm(conversations, desc="Cue notes", unit="sample")
        for conversation in progress_bar:
            conversation_id = conversation["conversation_id"]

            # Skip samples finished in an earlier run.
            if conversation_id in cue_notes_by_id:
                continue

            cue_notes = self.make_cue_notes(conversation)
            cue_notes_by_id[conversation_id] = cue_notes

            # Save after every sample, so nothing is lost if the run stops.
            self.save_cue_notes(cue_notes_by_id, save_path)
            progress_bar.set_postfix(helper_calls=self.note_extractor.number_of_helper_calls)

        progress_bar.close()
        return cue_notes_by_id

    def make_cue_notes(self, conversation):
        """Make the notes of one sample's cue turns (one helper call per cue turn).

        Args:
            conversation (dict): One LoCoMo-Plus conversation, with its "stitch" entry.

        Returns:
            list of dict: The cue notes, in the same shape as Stage 1 notes, with
                status "current" (the outdated check is skipped for cue notes).
                Can be empty if the cue holds nothing the model finds worth a note.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.
        """
        turns = conversation["turns"]
        cue_turn_numbers = conversation["stitch"]["cue_turn_numbers"]

        cue_notes = []
        for cue_turn_number in cue_turn_numbers:
            # In the stitched conversation, a turn's position in the list = its turn number.
            cue_turn = turns[cue_turn_number]
            previous_turns = turns[:cue_turn_number]

            # Names from the base notes, plus names from this cue's earlier notes.
            known_mentions = list(self.known_mentions)
            for cue_note in cue_notes:
                for mention in cue_note["mentions"]:
                    if mention not in known_mentions:
                        known_mentions.append(mention)

            turn_notes = self.note_extractor.extract_notes_from_turn(cue_turn, previous_turns, known_mentions)
            for note in turn_notes:
                note["replaced_by"] = None
                note["replaced_reason"] = None
                note["is_cue_note"] = True
                cue_notes.append(note)

        self._print("make_cue_notes", f"{conversation['conversation_id']}: {len(cue_notes)} cue notes")
        return cue_notes

    def build_notes(self, conversation, cue_notes):
        """All notes of one sample: the base notes moved to their new turns, plus the cue notes.

        Args:
            conversation (dict): One LoCoMo-Plus conversation, with its "stitch" entry.
            cue_notes (list of dict): This sample's cue notes (from make_cue_notes).

        Returns:
            list of dict: Every note, sorted by turn number. Ready for GraphBuilder.

        Example:
            notes = memory.build_notes(conversation, cue_notes_by_id["locomo_plus_17"])
        """
        stitch = conversation["stitch"]

        moved_notes = self._move_base_notes(
            stitch["insert_position"],
            stitch["number_of_cue_turns"],
            stitch["cue_session_number"],
        )

        number_of_moved_notes = len(moved_notes)
        all_notes = moved_notes
        for cue_note in cue_notes:
            all_notes.append(copy.deepcopy(cue_note))

        # Sort by turn number (Python's sort keeps the order of notes within a turn).
        all_notes.sort(key=lambda note: note["turn_number"])

        self._print("build_notes", f"{number_of_moved_notes} moved base notes + {len(cue_notes)} cue notes")
        return all_notes

    def save_cue_notes(self, cue_notes_by_id, save_path):
        """Save the cue notes of every sample done so far.

        Args:
            cue_notes_by_id (dict): {conversation id: list of cue notes}.
            save_path (pathlib.Path): Where to save.

        Returns:
            None.
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        file_content = {
            "helper_model": config.HELPER_MODEL_NAME,
            "cue_notes_by_sample": cue_notes_by_id,
        }
        with open(save_path, "w", encoding="utf-8") as file:
            json.dump(file_content, file, indent=2, ensure_ascii=False)

    def load_cue_notes(self, save_path):
        """Load the cue notes saved earlier ({} if nothing is saved yet).

        Args:
            save_path (pathlib.Path): The file written by save_cue_notes.

        Returns:
            dict: {conversation id: list of cue notes}.
        """
        save_path = Path(save_path)
        if not save_path.exists():
            return {}

        with open(save_path, "r", encoding="utf-8") as file:
            file_content = json.load(file)
        return file_content.get("cue_notes_by_sample", {})

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _move_base_notes(self, insert_position, number_of_cue_turns, cue_session_number):
        """Copy the base notes and move every note after the cue to its new turn and session.

        Args:
            insert_position (int): The first cue turn's number. Base turns with this
                number or higher move up by number_of_cue_turns.
            number_of_cue_turns (int): 1 or 2.
            cue_session_number (int): Base sessions with this number or higher move up by 1.

        Returns:
            list of dict: Moved copies of the base notes (the originals are not changed).

        Example:
            insert_position 412, 2 cue turns: "turn500_note1" (turn 500) -> "turn502_note1" (turn 502)
        """
        # Step 1: move every note, and remember each id's new name.
        new_id_by_old_id = {}
        moved_notes = []
        for base_note in self.base_notes:
            moved_note = copy.deepcopy(base_note)

            if base_note["turn_number"] >= insert_position:
                moved_note["turn_number"] = base_note["turn_number"] + number_of_cue_turns
            if base_note["session_number"] >= cue_session_number:
                moved_note["session_number"] = base_note["session_number"] + 1

            moved_note["note_id"] = self._rename_note_id(base_note["note_id"], moved_note["turn_number"])
            new_id_by_old_id[base_note["note_id"]] = moved_note["note_id"]
            moved_notes.append(moved_note)

        # Step 2: OLD notes point to the note that replaced them; move those pointers too.
        for moved_note in moved_notes:
            old_pointer = moved_note.get("replaced_by")
            if old_pointer is not None and old_pointer in new_id_by_old_id:
                moved_note["replaced_by"] = new_id_by_old_id[old_pointer]

        self._print("_move_base_notes", f"{len(moved_notes)} notes copied; turns from {insert_position} moved up by {number_of_cue_turns}")
        return moved_notes

    def _rename_note_id(self, note_id, new_turn_number):
        """Give a note id its new turn number ("turn500_note1" -> "turn502_note1").

        Args:
            note_id (str): The old id, "turn<number>_note<number>".
            new_turn_number (int): The note's new turn number.

        Returns:
            str: The new id. An id in another shape is returned unchanged.
        """
        if not note_id.startswith("turn") or "_" not in note_id:
            return note_id

        rest_of_id = note_id.split("_", 1)[1]
        return f"turn{new_turn_number}_{rest_of_id}"

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"[LocomoPlusMemory.{function_name}] {message}")
