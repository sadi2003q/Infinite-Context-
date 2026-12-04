"""
Test script for the graph memory, Stages 1 and 2.

    Part 1, note extraction (Stage 1): the chat goes in, NoteExtractor makes notes.
    Part 2, new or old fact (Stage 2): OutdatedNoteChecker compares each note with
            the older notes and marks the ones it replaces as OLD.

Two sources of data:
    --source sample       a small hand-written chat of 8 turns with 2 updates
                          (default; cheap). Runs Part 1 and Part 2 and prints
                          both. Use --part notes or --part outdated for one part.
                          Notes are made fresh every time, so you can edit
                          SAMPLE_SESSIONS below and try your own chat.
    --source longmemeval  the LongMemEval knowledge-update development questions.
                          Uses only the turns the benchmark marks as holding the
                          answer (the old value and the new value). Prints one line
                          per question and the stage result.

Run it from the project folder, for example:

    python -m graph.test \
        --source sample

    python -m graph.test \
        --source sample \
        --part notes

    python -m graph.test \
        --source longmemeval \
        --compare-with shared_mentions

Everything is saved in results/graph/. With --source longmemeval, notes are made
once and reused, so a second run (for example with --compare-with all_notes)
costs only the outdated check; rerunning the same command continues from the
first unfinished question; add --fresh to check every question again.
"""

import argparse
import copy
import json

from tqdm import tqdm

import config
from data.benchmark_format import load_split
from data.benchmark_format import make_turn
from graph.note_extractor import NoteExtractor
from graph.outdated_note_checker import OutdatedNoteChecker
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient


# ------------------------------------------------------------------
# The small hand-written chat (the default test data)
# ------------------------------------------------------------------
# Two sessions, six weeks apart. Two facts change between them:
#   turn 1 "no pets"               -> turn 5 "adopted a puppy"
#   turn 2 "old Windows laptop"    -> turn 6 "replaced it with a MacBook Air"
# Turn 7 adds a detail but changes nothing, so turn 3 must stay current.
SAMPLE_SESSIONS = [
    ("8 May, 2023", [
        ("Caroline", "Hey Mel! Do you have any pets yet?"),
        ("Melanie", "Not yet, I have no pets. The kids keep asking for a dog though."),
        ("Caroline", "I'm studying on my old Windows laptop these days. It's so slow."),
        ("Melanie", "I love painting landscapes on weekends, it calms me down."),
    ]),
    ("20 June, 2023", [
        ("Caroline", "Hi Mel! Any news since last month?"),
        ("Melanie", "Big news: we adopted a puppy! His name is Max."),
        ("Caroline", "So cute! I finally replaced my Windows laptop with a MacBook Air."),
        ("Melanie", "Nice! I also painted a sunset at the beach last weekend."),
    ]),
]

# The replacements we expect, as (turn of the old note, turn of the new note).
EXPECTED_REPLACEMENTS = [(1, 5), (2, 6)]


def make_sample_turns():
    """Build the hand-written chat as turns in the common format.

    Args:
        None.

    Returns:
        list of dict: 8 turns (see data/benchmark_format.py, make_turn) in two
            sessions with different dates.

    Example:
        turns = make_sample_turns()
        # turns[5]["text"] -> "Big news: we adopted a puppy! His name is Max."
    """
    turns = []
    turn_number = 0
    for session_number, (session_date, messages) in enumerate(SAMPLE_SESSIONS):
        for speaker, text in messages:
            turn = make_turn(
                turn_number=turn_number,
                session_number=session_number,
                session_id=f"session_{session_number + 1}",
                session_date=session_date,
                speaker=speaker,
                text=text,
            )
            turns.append(turn)
            turn_number = turn_number + 1
    return turns


# ------------------------------------------------------------------
# Small helpers
# ------------------------------------------------------------------
def load_json_file(file_path, default_value):
    """Read a JSON file, or return a default value if it does not exist yet.

    Args:
        file_path (pathlib.Path): The file to read.
        default_value: What to return if the file does not exist (for example {}).

    Returns:
        The file content, or default_value.

    Example:
        saved_results = load_json_file(results_path, {})
    """
    if not file_path.exists():
        return default_value
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json_file(file_path, content):
    """Write content to a JSON file, making the folder if needed.

    Args:
        file_path (pathlib.Path): Where to write.
        content: Anything that can be written as JSON.

    Returns:
        None.

    Example:
        save_json_file(config.GRAPH_RESULTS_FOLDER / "test.json", {"a": 1})
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(content, file, indent=2, ensure_ascii=False)


def find_replaced_pairs(notes):
    """List every (old note, newer note) pair, using the replaced_by key.

    Args:
        notes (list of dict): Checked notes (from OutdatedNoteChecker.check_all_notes).

    Returns:
        list of tuple: (old_note, new_note) pairs, in the order of the old notes.

    Example:
        pairs = find_replaced_pairs(notes)
        # pairs[0][0]["text"] -> "Melanie has no pets."
        # pairs[0][1]["text"] -> "Melanie adopted a puppy named Max."
    """
    # Look up notes by their id.
    note_by_id = {}
    for note in notes:
        note_by_id[note["note_id"]] = note

    pairs = []
    for note in notes:
        if note["status"] == "OLD":
            new_note = note_by_id[note["replaced_by"]]
            pairs.append((note, new_note))
    return pairs


def shorten(text, length):
    """Cut a text to a given length for printing, adding "..." if it was longer.

    Args:
        text (str): Any text.
        length (int): The most characters to keep. Must be 4 or more.

    Returns:
        str: The text, at most `length` characters long.

    Example:
        shorten("Melanie adopted a puppy named Max.", 20)  # -> "Melanie adopted a..."
    """
    if len(text) <= length:
        return text
    return text[:length - 3] + "..."


def print_pairs(pairs, indent):
    """Print each replaced pair as two lines: the OLD note, then the note that replaced it.

    Args:
        pairs (list of tuple): (old_note, new_note) pairs from find_replaced_pairs.
        indent (str): Spaces put before every line.

    Returns:
        None.

    Example:
        print_pairs(pairs, "  ")
        #   OLD  turn 1: Melanie has no pets.
        #    ->  turn 5: Melanie adopted a puppy named Max.
    """
    for old_note, new_note in pairs:
        print(f"{indent}OLD  turn {old_note['turn_number']}: {shorten(old_note['text'], 90)}")
        print(f"{indent} ->  turn {new_note['turn_number']}: {shorten(new_note['text'], 90)}")


# ------------------------------------------------------------------
# Source 1: the hand-written chat
# ------------------------------------------------------------------
def print_title(title):
    """Print a short title line, so each part of the output is easy to find.

    Args:
        title (str): The title text.

    Returns:
        None.

    Example:
        print_title("Part 1: note extraction")
        # prints a blank line, then:  === Part 1: note extraction ===
    """
    print()
    print(f"=== {title} ===")


def run_note_extraction_part(groq_client, turns, notes_path, verbose):
    """Part 1: print the chat, make notes from it (always fresh) and print them.

    Args:
        groq_client (GroqClient): The shared Groq client.
        turns (list of dict): The chat turns (common format).
        notes_path (pathlib.Path): Where the notes are saved.
        verbose (bool): If True, NoteExtractor prints every step.

    Returns:
        list of dict: The notes, in turn order.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        notes = run_note_extraction_part(groq_client, turns, notes_path, verbose=False)
    """
    print_title("Part 1: note extraction")

    # Step 1: show the chat.
    for turn in turns:
        print(f"  [turn {turn['turn_number']}, {turn['session_date']}] {turn['speaker']}: {turn['text']}")
    print()

    # Step 2: make the notes. Always fresh, so an edited chat gives new notes.
    note_extractor = NoteExtractor(groq_client, verbose=verbose)
    notes = note_extractor.extract_notes_from_conversation(turns, save_path=notes_path, start_fresh=True)

    # Step 3: show the notes.
    print()
    print(f"  {'Turn':>4}  {'Type':<10}  {'Note':<55}  Mentions")
    print(f"  {'-' * 4}  {'-' * 10}  {'-' * 55}  {'-' * 20}")
    for note in notes:
        print(f"  {note['turn_number']:>4}  {note['note_type']:<10}  {shorten(note['text'], 55):<55}  {', '.join(note['mentions'])}")
    print()
    print(f"  Notes: {len(notes)} | helper calls: {note_extractor.number_of_helper_calls}")
    print(f"  Saved: {config.show_path(notes_path)}")
    return notes


def run_outdated_part(groq_client, notes, checked_path, compare_with, verbose):
    """Part 2: check each note against the older notes, mark replaced ones OLD, and print the result.

    Args:
        groq_client (GroqClient): The shared Groq client.
        notes (list of dict): Notes from Part 1 (not changed; a copy is checked).
        checked_path (pathlib.Path): Where the checked notes are saved.
        compare_with (str): "shared_mentions" or "all_notes".
        verbose (bool): If True, OutdatedNoteChecker prints every step.

    Returns:
        None. Everything is printed, and the checked notes are saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        run_outdated_part(groq_client, notes, checked_path, "shared_mentions", verbose=False)
    """
    print_title(f"Part 2: new or old fact? (compare with: {compare_with})")

    # Step 1: check every note, on a copy so the Part 1 notes stay unchanged.
    checker = OutdatedNoteChecker(groq_client, verbose=verbose, compare_with=compare_with)
    checked_notes = checker.check_all_notes(copy.deepcopy(notes))
    save_json_file(checked_path, checked_notes)

    # Step 2: show every note with its status (current or OLD).
    print()
    print(f"  {'Turn':>4}  {'Status':<7}  Note")
    print(f"  {'-' * 4}  {'-' * 7}  {'-' * 60}")
    for note in checked_notes:
        print(f"  {note['turn_number']:>4}  {note['status']:<7}  {note['text']}")

    # Step 3: show each OLD note next to the newer note that replaced it.
    pairs = find_replaced_pairs(checked_notes)
    print()
    if len(pairs) == 0:
        print("  No note was marked OLD.")
    else:
        print("  Replaced notes:")
        print_pairs(pairs, "    ")

    # Step 4: compare with the expected replacements of the sample chat.
    found_pairs = []
    for old_note, new_note in pairs:
        found_pairs.append((old_note["turn_number"], new_note["turn_number"]))

    number_found = 0
    for expected_pair in EXPECTED_REPLACEMENTS:
        if expected_pair in found_pairs:
            number_found = number_found + 1

    number_wrong = 0
    for found_pair in found_pairs:
        if found_pair not in EXPECTED_REPLACEMENTS:
            number_wrong = number_wrong + 1

    print()
    print(f"  Expected replacements found: {number_found} of {len(EXPECTED_REPLACEMENTS)} | wrong OLD marks: {number_wrong}")
    print(
        f"  Helper calls: {checker.number_of_helper_calls} "
        f"({checker.number_of_skipped_notes} of {len(checked_notes)} notes needed no call)"
    )
    print(f"  Saved: {config.show_path(checked_path)}")


def run_sample(groq_client, arguments):
    """Run Part 1 (note extraction) and/or Part 2 (new or old fact) on the hand-written chat.

    With --part outdated, the notes saved by the last Part 1 are used (Part 1 runs
    first if there are none yet).

    Args:
        groq_client (GroqClient): The shared Groq client.
        arguments (argparse.Namespace): The terminal settings (part, compare_with, verbose).

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        run_sample(groq_client, arguments)
    """
    turns = make_sample_turns()
    notes_path = config.GRAPH_RESULTS_FOLDER / "notes_sample_updates.json"
    checked_path = config.GRAPH_RESULTS_FOLDER / f"checked_notes_sample_{arguments.compare_with}.json"
    print(f"Source: sample chat ({len(turns)} turns) | part: {arguments.part}")

    # Part 1: make the notes (or load the saved ones for --part outdated).
    if arguments.part in ["notes", "both"] or not notes_path.exists():
        notes = run_note_extraction_part(groq_client, turns, notes_path, arguments.verbose)
    else:
        notes = load_json_file(notes_path, {})["notes"]
        print(f"Using the saved notes from {config.show_path(notes_path)} ({len(notes)} notes)")

    # Part 2: new or old fact?
    if arguments.part in ["outdated", "both"]:
        run_outdated_part(groq_client, notes, checked_path, arguments.compare_with, arguments.verbose)


# ------------------------------------------------------------------
# Source 2: LongMemEval knowledge-update questions
# ------------------------------------------------------------------
def load_knowledge_update_questions(number_of_questions):
    """Load the knowledge-update development questions of LongMemEval-S.

    Abstention questions (no real answer) are left out.

    Args:
        number_of_questions (int): How many to keep, from the start. 0 = all.

    Returns:
        list of tuple: (conversation, question) pairs, in the common format.

    Raises:
        FileNotFoundError: If the splits were not made yet (python -m data.make_splits).

    Example:
        questions = load_knowledge_update_questions(5)
    """
    print("Loading the LongMemEval-S development split...")
    dev_conversations = load_split("longmemeval_s", "dev")

    selected = []
    for conversation in dev_conversations:
        question = conversation["questions"][0]
        if question["question_type"] != "knowledge-update":
            continue
        if question["is_abstention"]:
            continue
        selected.append((conversation, question))

    if number_of_questions > 0:
        selected = selected[:number_of_questions]
    return selected


def get_evidence_turns(conversation, question):
    """Return the turns the benchmark marks as holding the answer, in order.

    Args:
        conversation (dict): One conversation (common format).
        question (dict): Its question.

    Returns:
        list of dict: The marked turns. Empty if the benchmark marks only whole
            sessions (then the question is skipped).

    Example:
        evidence_turns = get_evidence_turns(conversation, question)
        # usually 2 turns: the old value and the new value
    """
    if question["evidence_source"] != "marked_turns":
        return []

    evidence_turns = []
    for turn_number in sorted(question["evidence_turn_numbers"]):
        evidence_turns.append(conversation["turns"][turn_number])
    return evidence_turns


def make_notes_for_turns(note_extractor, turns):
    """Make the notes for a few turns, one turn at a time (no progress bar).

    Args:
        note_extractor (NoteExtractor): The Stage 1 extractor.
        turns (list of dict): The turns, in order.

    Returns:
        list of dict: All notes, in turn order.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        notes = make_notes_for_turns(note_extractor, evidence_turns)
    """
    all_notes = []
    for position, turn in enumerate(turns):
        previous_turns = turns[:position]
        turn_notes = note_extractor.extract_notes_from_turn(turn, previous_turns)
        for note in turn_notes:
            all_notes.append(note)
    return all_notes


def score_question(checked_notes, evidence_turns):
    """Decide if the question passed: an older note was marked OLD by a note from the newest turn.

    Args:
        checked_notes (list of dict): Notes after OutdatedNoteChecker.
        evidence_turns (list of dict): The marked turns, in order.

    Returns:
        bool: True if at least one note was replaced by a note from the last
            (newest) evidence turn.

    Example:
        passed = score_question(checked_notes, evidence_turns)
    """
    newest_turn_number = evidence_turns[-1]["turn_number"]
    for old_note, new_note in find_replaced_pairs(checked_notes):
        if new_note["turn_number"] == newest_turn_number:
            return True
    return False


def run_longmemeval(groq_client, arguments):
    """Run the outdated check on the LongMemEval knowledge-update questions and print the stage result.

    For each question: make notes from its marked turns (saved and reused), mark
    outdated notes, score it, print one line, and save. Finished questions are
    skipped on a rerun (unless --fresh).

    Args:
        groq_client (GroqClient): The shared Groq client.
        arguments (argparse.Namespace): The terminal settings (questions,
            compare_with, fresh, show_pairs, verbose).

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (progress is saved).

    Example:
        run_longmemeval(groq_client, arguments)
    """
    notes_path = config.GRAPH_RESULTS_FOLDER / "notes_longmemeval_knowledge_update.json"
    results_path = config.GRAPH_RESULTS_FOLDER / f"outdated_longmemeval_{arguments.compare_with}.json"

    questions = load_knowledge_update_questions(arguments.questions)
    print(f"Source: {len(questions)} knowledge-update questions | compare with: {arguments.compare_with}")
    print()

    # Load saved notes (shared by both compare modes) and saved results.
    saved_notes = load_json_file(notes_path, {})
    saved_results = {}
    if not arguments.fresh:
        saved_results = load_json_file(results_path, {})

    note_extractor = NoteExtractor(groq_client, verbose=arguments.verbose)
    checker = OutdatedNoteChecker(groq_client, verbose=arguments.verbose, compare_with=arguments.compare_with)

    progress_bar = tqdm(questions, desc="Questions", unit="question")
    for position, (conversation, question) in enumerate(progress_bar, start=1):
        question_id = question["question_id"]
        label = f"[{position:>2}/{len(questions)}] {question_id:<12}"

        # Skip questions finished in an earlier run.
        if question_id in saved_results:
            continue

        # Questions without at least 2 marked turns cannot show an update.
        evidence_turns = get_evidence_turns(conversation, question)
        if len(evidence_turns) < 2:
            saved_results[question_id] = {"skipped": True}
            save_json_file(results_path, saved_results)
            tqdm.write(f"  {label}  SKIP  (fewer than 2 marked turns)")
            continue

        # Step 1: make the notes, or reuse the saved ones.
        if question_id not in saved_notes:
            saved_notes[question_id] = make_notes_for_turns(note_extractor, evidence_turns)
            save_json_file(notes_path, saved_notes)

        # Step 2: mark outdated notes on a copy, counting the helper calls.
        calls_before = checker.number_of_helper_calls
        checked_notes = checker.check_all_notes(copy.deepcopy(saved_notes[question_id]), show_progress_bar=False)
        check_calls = checker.number_of_helper_calls - calls_before

        # Step 3: score and save.
        passed = score_question(checked_notes, evidence_turns)
        pairs = find_replaced_pairs(checked_notes)
        saved_results[question_id] = {
            "skipped": False,
            "question": question["question"],
            "correct_answer": question["answer"],
            "passed": passed,
            "number_of_evidence_turns": len(evidence_turns),
            "number_of_notes": len(checked_notes),
            "number_of_old_marks": len(pairs),
            "check_helper_calls": check_calls,
            "checked_notes": checked_notes,
        }
        save_json_file(results_path, saved_results)

        # Step 4: one short line per question.
        status_text = "OK  " if passed else "MISS"
        tqdm.write(f"  {label}  {status_text}  {len(checked_notes):>2} notes, {len(pairs)} OLD  | answer: {shorten(question['answer'], 40)}")
        if arguments.show_pairs:
            print_pairs(pairs, "        ")

    progress_bar.close()
    print_longmemeval_result(saved_results, questions, arguments.compare_with, results_path)


def print_longmemeval_result(saved_results, questions, compare_with, results_path):
    """Print the stage result from the saved results (so a resumed run counts everything).

    Args:
        saved_results (dict): Results per question id (from run_longmemeval).
        questions (list of tuple): The (conversation, question) pairs of this run.
        compare_with (str): "shared_mentions" or "all_notes" (only for the title).
        results_path (pathlib.Path): Where the results are saved.

    Returns:
        None.

    Example:
        print_longmemeval_result(saved_results, questions, "shared_mentions", results_path)
    """
    number_checked = 0
    number_passed = 0
    number_skipped = 0
    total_old_marks = 0
    total_check_calls = 0
    total_evidence_turns = 0

    for conversation, question in questions:
        result = saved_results.get(question["question_id"])
        if result is None:
            continue
        if result["skipped"]:
            number_skipped = number_skipped + 1
            continue

        number_checked = number_checked + 1
        if result["passed"]:
            number_passed = number_passed + 1
        total_old_marks = total_old_marks + result["number_of_old_marks"]
        total_check_calls = total_check_calls + result["check_helper_calls"]
        total_evidence_turns = total_evidence_turns + result["number_of_evidence_turns"]

    print()
    if number_checked == 0:
        print("No question checked yet.")
        return

    print(f"Result (compare with: {compare_with})")
    print(f"  Older version marked OLD by the newest note: {number_passed} of {number_checked} ({100 * number_passed / number_checked:.0f}%)")
    print(f"  OLD marks per question: {total_old_marks / number_checked:.1f}")
    print(f"  Outdated-check helper calls per turn: {total_check_calls / total_evidence_turns:.2f}")
    print(f"  Skipped (fewer than 2 marked turns): {number_skipped}")
    print(f"  Saved: {config.show_path(results_path)}")


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the settings given in the terminal. Each one has a default and a help text.

    Args:
        None. Reads the terminal arguments.

    Returns:
        argparse.Namespace: source, part, compare_with, questions, fresh, show_pairs, verbose.

    Example:
        python -m graph.test --source longmemeval --questions 5
    """
    parser = argparse.ArgumentParser(description="Phase 3, Stage 2 test: marking outdated notes.")
    parser.add_argument(
        "--source",
        choices=["sample", "longmemeval"],
        default=config.GRAPH_TEST_DEFAULT_SOURCE,
        help=f"sample = 8 hand-written turns with 2 updates; longmemeval = the knowledge-update "
             f"development questions. (Default: {config.GRAPH_TEST_DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--part",
        choices=["notes", "outdated", "both"],
        default="both",
        help="Only with --source sample. notes = Part 1 (note extraction); outdated = Part 2 "
             "(new or old fact, using the saved notes); both = Part 1 then Part 2. (Default: both)",
    )
    parser.add_argument(
        "--compare-with",
        choices=["shared_mentions", "all_notes"],
        default=config.OUTDATED_COMPARE_WITH,
        help=f"Which older notes a new note is compared with: only notes sharing a mention "
             f"(borrowed idea 2), or all notes. (Default: {config.OUTDATED_COMPARE_WITH})",
    )
    parser.add_argument(
        "--questions",
        type=int,
        default=config.OUTDATED_TEST_DEFAULT_QUESTIONS,
        help=f"How many knowledge-update questions to use (only with --source longmemeval). "
             f"0 = all. (Default: {config.OUTDATED_TEST_DEFAULT_QUESTIONS})",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Check every question again (saved notes are still reused).",
    )
    parser.add_argument(
        "--show-pairs",
        action="store_true",
        help="Under each question, print each OLD note and the note that replaced it.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print what every function receives and returns.",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    """Run the chosen test. A stop because all keys are used up loses no saved progress.

    Args:
        None. Reads the terminal arguments.

    Returns:
        None.

    Example:
        python -m graph.test --source sample
    """
    arguments = parse_arguments()
    groq_client = GroqClient()

    try:
        if arguments.source == "sample":
            run_sample(groq_client, arguments)
        else:
            run_longmemeval(groq_client, arguments)
    except AllKeysUsedUpError as error:
        print()
        print(error)


if __name__ == "__main__":
    main()
