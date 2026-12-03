"""
Test script for the graph memory. Sends a conversation in and prints what every
function does, one step at a time.

Parts (more are added as the stages are built):
    notes  - Stage 1: NoteExtractor (graph/note_extractor.py)

Two checks for each part:
    functions     - calls every function of the class ONE BY ONE on one turn,
                    private ones too, and prints what each one returns.
                    Also checks the reply reader on hand-made broken replies
                    (no model calls).
    conversation  - runs the whole conversation through the class and prints the
                    finished notes, a summary, and the Groq usage.
    both          - first "functions", then "conversation" (default).

Data:
    --source sample  - a small hand-written conversation of 8 turns (default; cheap)
    --source locomo  - the first --turns turns of one LoCoMo development conversation
                       (needs the splits: python -m data.make_splits)

Run it from the project folder, for example:

    python -m graph.test \
        --part notes \
        --source sample

    python -m graph.test \
        --part notes \
        --source locomo \
        --turns 30 \
        --check conversation

Notes are saved in results/graph/. Rerunning the same command continues from the
first unfinished turn; add --fresh to start again.
"""

import argparse
import json

import config
from data.benchmark_format import load_split
from data.benchmark_format import make_turn
from graph.note_extractor import NoteExtractor
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient


# ------------------------------------------------------------------
# A small hand-written conversation (the default test data)
# ------------------------------------------------------------------
# Written in the LoCoMo style: two friends chatting. It has:
#   - small talk with nothing to remember (turns 0 and 2),
#   - one fact per turn (turn 1),
#   - a turn that only makes sense with the turn before it ("He's a golden retriever"),
#   - one turn of each note type: fact, preference, project, setup.
SAMPLE_SESSION_DATE = "8 May, 2023"
SAMPLE_MESSAGES = [
    ("Caroline", "Hey Mel! Long time no see. How have you been?"),
    ("Melanie", "Hi Caroline! Great news: last week I adopted a puppy. His name is Max."),
    ("Caroline", "Aww, that's lovely! What breed is he?"),
    ("Melanie", "He's a golden retriever. We took him camping at the lake with the kids last weekend and he loved it."),
    ("Caroline", "That sounds so fun. I've been busy with my counseling course. I want to work as a school counselor."),
    ("Melanie", "You'd be great at that! Are you still going to the support group on Tuesdays?"),
    ("Caroline", "Yes, every Tuesday, it really helps me. I also bought a MacBook Air for my course notes."),
    ("Melanie", "Nice! These days I prefer painting to screens. Yesterday I painted a sunset at the beach."),
]


def make_sample_turns():
    """Build the hand-written sample conversation as turns in the common format.

    Args:
        None.

    Returns:
        list of dict: 8 turns (see data/benchmark_format.py, make_turn), all in
            session 0, dated SAMPLE_SESSION_DATE.

    Example:
        turns = make_sample_turns()
        # turns[1]["text"] -> "Hi Caroline! Great news: last week I adopted a puppy. ..."
    """
    turns = []
    for turn_number, (speaker, text) in enumerate(SAMPLE_MESSAGES):
        turn = make_turn(
            turn_number=turn_number,
            session_number=0,
            session_id="session_1",
            session_date=SAMPLE_SESSION_DATE,
            speaker=speaker,
            text=text,
        )
        turns.append(turn)
    return turns


def load_turns(arguments):
    """Get the turns to test with: the sample conversation, or the start of a LoCoMo one.

    Args:
        arguments (argparse.Namespace): The terminal settings (see parse_arguments).
            Uses source, turns and conversation_index.

    Returns:
        tuple: Two values.
            - turns (list of dict): the turns, in order (common format).
            - conversation_name (str): a short name used in the saved file name,
              for example "sample" or "locomo_conv-26_first30".

    Raises:
        FileNotFoundError: With --source locomo, if the LoCoMo splits were not made yet.
        SystemExit: If --conversation-index is larger than the number of conversations.

    Example:
        turns, conversation_name = load_turns(arguments)
    """
    if arguments.source == "sample":
        return make_sample_turns(), "sample"

    # LoCoMo: take one development conversation and keep its first turns.
    dev_conversations = load_split("locomo", "dev")
    if arguments.conversation_index >= len(dev_conversations):
        raise SystemExit(
            f"--conversation-index {arguments.conversation_index} is too large: "
            f"the LoCoMo development split has {len(dev_conversations)} conversations "
            f"(use 0 to {len(dev_conversations) - 1})."
        )

    conversation = dev_conversations[arguments.conversation_index]
    turns = conversation["turns"][:arguments.turns]
    conversation_name = f"locomo_{conversation['conversation_id']}_first{len(turns)}"
    return turns, conversation_name


# ------------------------------------------------------------------
# Printing helpers
# ------------------------------------------------------------------
def print_section_title(title):
    """Print a clear section title, so each part of the output is easy to find.

    Args:
        title (str): The title text.

    Returns:
        None.

    Example:
        print_section_title("1. The conversation")
    """
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def print_returned_value(function_name, returned_value):
    """Print what a function returned, as readable JSON.

    Args:
        function_name (str): The function's name, for the label.
        returned_value: Anything that can be written as JSON (dict, list, str, None).

    Returns:
        None.

    Example:
        print_returned_value("_parse_reply", [{"type": "fact"}])
        # prints:  -> _parse_reply returned:
        #          [ { "type": "fact" } ]
    """
    print(f"  -> {function_name} returned:")
    returned_text = json.dumps(returned_value, indent=2, ensure_ascii=False)
    for line in returned_text.split("\n"):
        print(f"     {line}")


def print_conversation(turns):
    """Print every turn of the conversation, one per line.

    Args:
        turns (list of dict): The turns (common format).

    Returns:
        None.

    Example:
        print_conversation(make_sample_turns())
        # [turn 0] Caroline: Hey Mel! Long time no see. How have you been?
    """
    print(f"{len(turns)} turns, first date: {turns[0]['session_date']}")
    print()
    for turn in turns:
        print(f"  [turn {turn['turn_number']}] {turn['speaker']}: {turn['text']}")


def print_notes_table(notes):
    """Print every note as one row: turn, type, text and mentions.

    Args:
        notes (list of dict): Finished notes (see NoteExtractor._make_note).

    Returns:
        None.

    Example:
        print_notes_table(notes)
        #  Turn  Type        Note                                  Mentions
        #     1  fact        Melanie adopted a puppy named Max.    Melanie, Max
    """
    if len(notes) == 0:
        print("  (no notes)")
        return

    print(f"  {'Turn':>4}  {'Type':<10}  {'Note':<55}  Mentions")
    print(f"  {'-' * 4}  {'-' * 10}  {'-' * 55}  {'-' * 20}")
    for note in notes:
        note_text = note["text"]
        if len(note_text) > 55:
            note_text = note_text[:52] + "..."
        mentions_text = ", ".join(note["mentions"])
        print(f"  {note['turn_number']:>4}  {note['note_type']:<10}  {note_text:<55}  {mentions_text}")


def print_notes_summary(note_extractor, notes, turns):
    """Print counts: notes per type, turns with no notes, helper calls and problems.

    Args:
        note_extractor (NoteExtractor): The extractor that made the notes (for its counters).
        notes (list of dict): All finished notes.
        turns (list of dict): All turns of the conversation.

    Returns:
        None.

    Example:
        print_notes_summary(note_extractor, notes, turns)
        # Notes: 7 (fact 3, preference 2, project 1, setup 1)
    """
    # Count the notes of each type.
    count_per_type = {}
    for note_type in config.NOTE_TYPES:
        count_per_type[note_type] = 0
    for note in notes:
        count_per_type[note["note_type"]] = count_per_type[note["note_type"]] + 1

    type_counts_text = []
    for note_type in config.NOTE_TYPES:
        type_counts_text.append(f"{note_type} {count_per_type[note_type]}")

    # Find the turns that gave no note (small talk, or a missed note).
    turn_numbers_with_notes = []
    for note in notes:
        if note["turn_number"] not in turn_numbers_with_notes:
            turn_numbers_with_notes.append(note["turn_number"])

    turn_numbers_without_notes = []
    for turn in turns:
        if turn["turn_number"] not in turn_numbers_with_notes:
            turn_numbers_without_notes.append(turn["turn_number"])

    print(f"  Notes: {len(notes)} ({', '.join(type_counts_text)})")
    print(f"  Turns with no note: {len(turn_numbers_without_notes)} of {len(turns)} -> {turn_numbers_without_notes}")
    print(f"  Helper calls in this run: {note_extractor.number_of_helper_calls}")
    print(f"  Unreadable replies: {note_extractor.number_of_unreadable_replies}")
    print(f"  Dropped broken notes: {note_extractor.number_of_dropped_notes}")


# ------------------------------------------------------------------
# Check 1: every function, one by one
# ------------------------------------------------------------------
def check_note_functions_one_by_one(note_extractor, turns, test_turn_position):
    """Call every NoteExtractor function on ONE turn, one at a time, and print each result.

    Order:
        1. _build_prompt
        2. _ask_helper_model          (1 helper call)
        3. _parse_reply
        4. _clean_note                (for each raw note)
        5. _make_note                 (for each kept note)
        6. _parse_reply and _clean_note on hand-made broken replies (no model calls)
        7. extract_notes_from_turn    (the public function doing steps 1 to 5; 1 helper call)

    Args:
        note_extractor (NoteExtractor): The extractor to test.
        turns (list of dict): The conversation turns.
        test_turn_position (int): Which turn to test (position in the list, from 0).
            Must be smaller than len(turns).

    Returns:
        None. Everything is printed.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        check_note_functions_one_by_one(note_extractor, turns, test_turn_position=3)
    """
    test_turn = turns[test_turn_position]
    previous_turns = turns[:test_turn_position]
    print(f"Test turn: [turn {test_turn['turn_number']}] {test_turn['speaker']}: {test_turn['text']}")

    # Step 1: build the prompt.
    print("\n--- Step 1: _build_prompt(turn, previous_turns)")
    prompt_text = note_extractor._build_prompt(test_turn, previous_turns)

    # Step 2: ask the helper model.
    print("\n--- Step 2: _ask_helper_model(prompt_text)")
    reply_text = note_extractor._ask_helper_model(prompt_text)
    print_returned_value("_ask_helper_model", reply_text)

    # Step 3: read the reply.
    print("\n--- Step 3: _parse_reply(reply_text)")
    raw_notes = note_extractor._parse_reply(reply_text)
    print_returned_value("_parse_reply", raw_notes)

    # Step 4: check each raw note.
    print("\n--- Step 4: _clean_note(raw_note), once per raw note")
    cleaned_notes = []
    for raw_note in raw_notes:
        cleaned_note = note_extractor._clean_note(raw_note)
        print_returned_value("_clean_note", cleaned_note)
        if cleaned_note is not None:
            cleaned_notes.append(cleaned_note)

    # Step 5: add the pointer and other details.
    print("\n--- Step 5: _make_note(cleaned_note, turn, note_number), once per kept note")
    for note_position, cleaned_note in enumerate(cleaned_notes):
        finished_note = note_extractor._make_note(cleaned_note, test_turn, note_position + 1)
        print_returned_value("_make_note", finished_note)

    # Step 6: hand-made broken replies, to check the reply reader without model calls.
    print("\n--- Step 6: _parse_reply and _clean_note on hand-made broken input (no model calls)")
    broken_replies = [
        'Sure! Here are the notes:\n```json\n{"notes": [{"type": "fact", "text": "Mel has a dog.", "mentions": ["Mel"]}]}\n```',
        "I could not find anything.",
        '{"notes": [ {"type": "fact", "text": "missing end" ',
        '{"notes": []}',
    ]
    for broken_reply in broken_replies:
        print(f"\n  input reply: {broken_reply!r}")
        parsed_notes = note_extractor._parse_reply(broken_reply)
        print_returned_value("_parse_reply", parsed_notes)

    broken_notes = [
        {"type": "Fact ", "text": " Mel has a dog. ", "mentions": ["Mel", "mel", " dog "]},
        {"type": "opinion", "text": "Unknown type.", "mentions": ["Mel"]},
        {"type": "fact", "text": "", "mentions": ["Mel"]},
        {"type": "fact", "text": "No mentions.", "mentions": []},
        "just a string",
    ]
    for broken_note in broken_notes:
        print(f"\n  input note: {broken_note!r}")
        cleaned_note = note_extractor._clean_note(broken_note)
        print_returned_value("_clean_note", cleaned_note)

    # Step 7: the public function, which runs steps 1 to 5 by itself.
    print("\n--- Step 7: extract_notes_from_turn(turn, previous_turns)  (public; steps 1-5 together)")
    turn_notes = note_extractor.extract_notes_from_turn(test_turn, previous_turns)
    print_returned_value("extract_notes_from_turn", turn_notes)


# ------------------------------------------------------------------
# Check 2: the whole conversation
# ------------------------------------------------------------------
def check_notes_on_conversation(note_extractor, turns, save_path, start_fresh):
    """Run the whole conversation through NoteExtractor and print the notes and a summary.

    Args:
        note_extractor (NoteExtractor): The extractor to test.
        turns (list of dict): The conversation turns.
        save_path (pathlib.Path): Where the notes are saved (and resumed from).
        start_fresh (bool): If True, ignore saved notes and start from the first turn.

    Returns:
        None. Everything is printed, and the notes are saved to save_path.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (notes so far are saved).

    Example:
        check_notes_on_conversation(note_extractor, turns, save_path, start_fresh=False)
    """
    notes = note_extractor.extract_notes_from_conversation(turns, save_path, start_fresh)

    print()
    print("All notes:")
    print_notes_table(notes)
    print()
    print("Summary:")
    print_notes_summary(note_extractor, notes, turns)
    print(f"  Saved to: {config.show_path(save_path)}")


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the settings given in the terminal. Each one has a default and a help text.

    Args:
        None. Reads the terminal arguments.

    Returns:
        argparse.Namespace: The chosen settings: part, source, turns,
            conversation_index, check, test_turn, fresh and quiet.

    Example:
        python -m graph.test --part notes --source sample --check functions
    """
    parser = argparse.ArgumentParser(
        description="Graph memory test: send a conversation in and print what every function does."
    )
    parser.add_argument(
        "--part",
        choices=["notes"],
        default="notes",
        help="Which part to test. notes = Stage 1 NoteExtractor. (Default: notes)",
    )
    parser.add_argument(
        "--source",
        choices=["sample", "locomo"],
        default=config.GRAPH_TEST_DEFAULT_SOURCE,
        help=f"sample = 8 hand-written turns; locomo = the start of one LoCoMo dev conversation. "
             f"(Default: {config.GRAPH_TEST_DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=config.GRAPH_TEST_DEFAULT_TURNS,
        help=f"How many LoCoMo turns to use (only with --source locomo). (Default: {config.GRAPH_TEST_DEFAULT_TURNS})",
    )
    parser.add_argument(
        "--conversation-index",
        type=int,
        default=0,
        help="Which LoCoMo development conversation to use, counting from 0 (only with --source locomo). (Default: 0)",
    )
    parser.add_argument(
        "--check",
        choices=["functions", "conversation", "both"],
        default="both",
        help="functions = every function one by one on one turn; conversation = the whole "
             "conversation; both = first functions, then conversation. (Default: both)",
    )
    parser.add_argument(
        "--test-turn",
        type=int,
        default=3,
        help="Which turn the 'functions' check uses (position in the list, from 0). "
             "Turn 3 of the sample needs the turn before it to understand 'He'. (Default: 3)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Ignore saved notes and start again from the first turn.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print every function's steps (only the results tables).",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    """Load the turns, make the classes and run the chosen checks.

    Args:
        None. Reads the terminal arguments.

    Returns:
        None.

    Example:
        python -m graph.test --part notes
    """
    arguments = parse_arguments()

    # Step 1: load the conversation.
    print_section_title("1. The conversation")
    turns, conversation_name = load_turns(arguments)
    print_conversation(turns)

    if arguments.test_turn >= len(turns):
        raise SystemExit(f"--test-turn {arguments.test_turn} is too large: there are {len(turns)} turns.")

    # Step 2: make the Groq client and the class being tested.
    print_section_title("2. Getting ready")
    groq_client = GroqClient()
    note_extractor = NoteExtractor(groq_client, verbose=not arguments.quiet)
    save_path = config.GRAPH_RESULTS_FOLDER / f"notes_{conversation_name}.json"
    print(f"Helper model: {config.HELPER_MODEL_NAME}")
    print(f"Earlier turns shown with each turn: {note_extractor.context_turns_before}")
    print(f"Notes file: {config.show_path(save_path)}")

    # Step 3: run the chosen checks. Progress is saved after every turn, so a stop
    # because of used-up keys loses nothing.
    try:
        if arguments.check in ["functions", "both"]:
            print_section_title("3. Every NoteExtractor function, one by one")
            check_note_functions_one_by_one(note_extractor, turns, arguments.test_turn)

        if arguments.check in ["conversation", "both"]:
            print_section_title("4. The whole conversation")
            check_notes_on_conversation(note_extractor, turns, save_path, arguments.fresh)

    except AllKeysUsedUpError as error:
        print()
        print(error)

    # Step 4: Groq usage for this run.
    print_section_title("Groq usage")
    groq_client.print_usage_summary()


if __name__ == "__main__":
    main()
