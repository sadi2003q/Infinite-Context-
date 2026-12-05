"""
Test script for the graph memory, Stages 1 to 3.

The full pipeline, one part after the other:
    Part 1, note extraction (Stage 1): the chat goes in, NoteExtractor makes notes.
    Part 2, new or old fact (Stage 2): OutdatedNoteChecker compares each note with
            the older notes and marks the ones it replaces as OLD (with what
            changed), and writes a file for the hand check of the OLD marks.
    Part 3, graph (Stage 3): GraphBuilder turns the checked notes into a weighted
            graph (no model calls) and prints its main numbers.
    Part 4, relation labels (Stage 3, borrowed idea 3): RelationLabeler asks the
            helper model how the two ends of each link are connected
            (Melanie -> owns -> Max), and writes a file for the hand check.
    Part 5, picture (Stage 3): GraphPicture writes an Obsidian-style HTML page of
            the graph; open it in a browser (no model calls).

Three sources of data:
    --source sample       a small hand-written chat of 8 turns with 2 updates
                          (default; cheap). Notes are made fresh every time, so
                          you can edit SAMPLE_SESSIONS below and try your own chat.
    --source locomo       the first --turns turns of one LoCoMo development
                          conversation (--conversation-index). Notes and the
                          outdated check are saved and reused, so a rerun costs
                          nothing; add --fresh to make them again.
    --source longmemeval_conversation
                          the first --turns turns of one LongMemEval-S development
                          conversation (--conversation-index), through the whole
                          pipeline, like --source locomo (saved and reused the same way).
    --source longmemeval  the LongMemEval knowledge-update development questions
                          (the Stage 2 result only; --part is not used).

Which parts to run (--part):
    all       Part 1, then Part 2, then Part 3, then Part 4, then Part 5 (default)
    notes     Part 1 only
    outdated  Part 2 only, on the saved notes
    graph     Part 3 only, on the saved checked notes (no model calls at all,
              so you can try graph settings for free)
    labels    Part 4 only, on the saved graph (labels already made for the
              same notes are reused, so a rerun costs nothing)
    picture   Part 5 only, on the saved graph (with its labels, if made)

Run it from the project folder, for example:

    python -m graph.test \
        --source sample

    python -m graph.test \
        --source locomo \
        --turns 40

    python -m graph.test \
        --source locomo \
        --turns 40 \
        --part graph \
        --link-weight-counts turns

Everything is saved in results/graph/.
"""

import argparse
import copy
import csv
import json

from tqdm import tqdm

import config
from data.benchmark_format import load_split
from data.benchmark_format import make_turn
from graph.graph_builder import GraphBuilder
from graph.graph_picture import GraphPicture
from graph.note_extractor import NoteExtractor
from graph.outdated_note_checker import OutdatedNoteChecker
from graph.relation_labeler import RelationLabeler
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
        #        changed: no pets -> a puppy named Max
    """
    for old_note, new_note in pairs:
        print(f"{indent}OLD  turn {old_note['turn_number']}: {shorten(old_note['text'], 90)}")
        print(f"{indent} ->  turn {new_note['turn_number']}: {shorten(new_note['text'], 90)}")
        if old_note.get("replaced_reason"):
            print(f"{indent}     changed: {shorten(old_note['replaced_reason'], 90)}")


# ------------------------------------------------------------------
# The pipeline: notes -> new or old fact -> graph
# (used by both --source sample and --source locomo)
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


def keep_notes_of_turns(notes, turns):
    """Keep only the notes that come from the given turns.

    The LoCoMo notes file can hold notes from more turns than this run uses
    (for example after an earlier run with a bigger --turns).

    Args:
        notes (list of dict): Notes, each with a "turn_number" key.
        turns (list of dict): The turns of this run.

    Returns:
        list of dict: The notes whose turn is in `turns`, in the same order.

    Example:
        notes = keep_notes_of_turns(notes, turns[:40])
    """
    wanted_turn_numbers = set()
    for turn in turns:
        wanted_turn_numbers.add(turn["turn_number"])

    kept_notes = []
    for note in notes:
        if note["turn_number"] in wanted_turn_numbers:
            kept_notes.append(note)
    return kept_notes


def same_notes(first_notes, second_notes):
    """Check if two note lists hold the same notes (same id and same text), in the same order.

    Used to decide if saved checked notes still belong to the current notes.
    The text is compared too, because new notes for the same turn get the same
    ids ("turn5_note1") even when their text is different.

    Args:
        first_notes (list of dict): Notes with "note_id" and "text" keys.
        second_notes (list of dict): Notes with "note_id" and "text" keys.

    Returns:
        bool: True if the notes match one to one.

    Example:
        same_notes(notes, saved_checked_notes)  # -> True
    """
    first_keys = []
    for note in first_notes:
        first_keys.append((note["note_id"], note["text"]))

    second_keys = []
    for note in second_notes:
        second_keys.append((note["note_id"], note["text"]))

    return first_keys == second_keys


def run_note_extraction_part(groq_client, turns, notes_path, start_fresh, show_tables, verbose):
    """Part 1: make notes from the turns, save them, and print the result.

    Args:
        groq_client (GroqClient): The shared Groq client.
        turns (list of dict): The chat turns (common format).
        notes_path (pathlib.Path): Where the notes are saved.
        start_fresh (bool): True = make every note again; False = reuse the notes
            of turns already done (and continue a stopped run).
        show_tables (bool): True = print the chat and every note (short chats);
            False = print only the summary (long chats).
        verbose (bool): If True, NoteExtractor prints every step.

    Returns:
        list of dict: The notes of these turns, in turn order.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (progress is saved).

    Example:
        notes = run_note_extraction_part(groq_client, turns, notes_path, True, True, False)
    """
    print_title("Part 1: note extraction")

    # Step 1: show the chat (only for short chats).
    if show_tables:
        for turn in turns:
            print(f"  [turn {turn['turn_number']}, {turn['session_date']}] {turn['speaker']}: {turn['text']}")
        print()

    # Step 2: make the notes (saved after every turn, so a stopped run can continue).
    note_extractor = NoteExtractor(groq_client, verbose=verbose)
    all_notes = note_extractor.extract_notes_from_conversation(turns, save_path=notes_path, start_fresh=start_fresh)
    notes = keep_notes_of_turns(all_notes, turns)

    # Step 3: show the notes (only for short chats).
    if show_tables:
        print()
        print(f"  {'Turn':>4}  {'Type':<10}  {'Note':<55}  Mentions")
        print(f"  {'-' * 4}  {'-' * 10}  {'-' * 55}  {'-' * 20}")
        for note in notes:
            print(f"  {note['turn_number']:>4}  {note['note_type']:<10}  {shorten(note['text'], 55):<55}  {', '.join(note['mentions'])}")

    # Step 4: the summary.
    print()
    print(
        f"  Turns: {len(turns)} | notes: {len(notes)} | helper calls now: {note_extractor.number_of_helper_calls} "
        f"| unreadable replies: {note_extractor.number_of_unreadable_replies}"
    )
    print(f"  Saved: {config.show_path(notes_path)}")
    return notes


def write_old_check_file(pairs, check_path):
    """Write a CSV file for the hand check of the OLD marks (wrong OLD marks are the
    main risk of Stage 2).

    One row per OLD note. Open it in a spreadsheet, read both notes, and write
    "yes" (the old note really stopped being true) or "no" (both can still be true)
    in the empty "correct" column.

    Args:
        pairs (list of tuple): (old_note, new_note) pairs from find_replaced_pairs.
        check_path (pathlib.Path): Where to write the CSV file.

    Returns:
        None.

    Example:
        write_old_check_file(pairs, check_path)
    """
    check_path.parent.mkdir(parents=True, exist_ok=True)
    with open(check_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["number", "old_turn", "old_note", "new_turn", "new_note", "what_changed", "correct"])

        for number, (old_note, new_note) in enumerate(pairs, start=1):
            writer.writerow([
                number,
                old_note["turn_number"],
                old_note["text"],
                new_note["turn_number"],
                new_note["text"],
                old_note.get("replaced_reason") or "",
                "",
            ])


def run_outdated_part(groq_client, notes, checked_path, compare_with, check_model, show_tables, verbose, expected_replacements):
    """Part 2: check each note against the older notes, mark replaced ones OLD, save and print.

    Args:
        groq_client (GroqClient): The shared Groq client.
        notes (list of dict): Notes from Part 1 (not changed; a copy is checked).
        checked_path (pathlib.Path): Where the checked notes are saved.
        compare_with (str): "shared_mentions" or "all_notes".
        check_model (str): Which model does the check: "helper", "main" or "judge".
        show_tables (bool): True = print every note with its status (short chats).
        verbose (bool): If True, OutdatedNoteChecker prints every step.
        expected_replacements (list of tuple or None): (old turn, new turn) pairs we
            expect (sample chat only). None = no check.

    Returns:
        list of dict: The checked notes.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        checked_notes = run_outdated_part(groq_client, notes, checked_path, "shared_mentions", "helper", True, False, None)
    """
    print_title(f"Part 2: new or old fact? (compare with: {compare_with} | checking model: {check_model})")

    # Step 1: check every note, on a copy so the Part 1 notes stay unchanged.
    checker = OutdatedNoteChecker(groq_client, verbose=verbose, compare_with=compare_with, check_model=check_model)
    checked_notes = checker.check_all_notes(copy.deepcopy(notes))
    save_json_file(checked_path, checked_notes)

    # The hand-check file sits next to the checked notes: old_check_<same name>.csv
    old_check_path = checked_path.with_name(checked_path.name.replace("checked_notes_", "old_check_").replace(".json", ".csv"))

    # Step 2: show every note with its status (only for short chats).
    if show_tables:
        print()
        print(f"  {'Turn':>4}  {'Status':<7}  Note")
        print(f"  {'-' * 4}  {'-' * 7}  {'-' * 60}")
        for note in checked_notes:
            print(f"  {note['turn_number']:>4}  {note['status']:<7}  {note['text']}")

    # Step 3: show each OLD note next to the newer note that replaced it (at most 10).
    pairs = find_replaced_pairs(checked_notes)
    print()
    if len(pairs) == 0:
        print("  No note was marked OLD.")
    else:
        print("  Replaced notes:")
        print_pairs(pairs[:10], "    ")
        if len(pairs) > 10:
            print(f"    ... and {len(pairs) - 10} more (see the saved file)")

    # Step 4: compare with the expected replacements (sample chat only).
    if expected_replacements is not None:
        print_expected_check(pairs, expected_replacements)

    # Step 5: the hand-check file for the OLD marks.
    write_old_check_file(pairs, old_check_path)

    # Step 6: the summary.
    print()
    print(
        f"  OLD notes: {len(pairs)} of {len(checked_notes)} | model calls: {checker.number_of_model_calls} "
        f"({checker.number_of_skipped_notes} notes needed no call) "
        f"| marks dropped (no clear change): {checker.number_of_dropped_replacements} "
        f"| unreadable replies: {checker.number_of_unreadable_replies}"
    )
    print(f"  Hand check: {config.show_path(old_check_path)} ({len(pairs)} OLD marks; write yes or no in the \"correct\" column)")
    print(f"  Saved: {config.show_path(checked_path)}")
    return checked_notes


def print_expected_check(pairs, expected_replacements):
    """Print how many expected replacements were found, and how many OLD marks were wrong.

    Args:
        pairs (list of tuple): (old_note, new_note) pairs from find_replaced_pairs.
        expected_replacements (list of tuple): (old turn, new turn) pairs we expect.

    Returns:
        None.

    Example:
        print_expected_check(pairs, EXPECTED_REPLACEMENTS)
        #   Expected replacements found: 2 of 2 | wrong OLD marks: 0
    """
    found_pairs = []
    for old_note, new_note in pairs:
        found_pairs.append((old_note["turn_number"], new_note["turn_number"]))

    number_found = 0
    for expected_pair in expected_replacements:
        if expected_pair in found_pairs:
            number_found = number_found + 1

    number_wrong = 0
    for found_pair in found_pairs:
        if found_pair not in expected_replacements:
            number_wrong = number_wrong + 1

    print()
    print(f"  Expected replacements found: {number_found} of {len(expected_replacements)} | wrong OLD marks: {number_wrong}")


def run_graph_part(checked_notes, graph_path, arguments):
    """Part 3: build the weighted graph from the checked notes, save it and print the main numbers.

    No model calls are made, so this part is free.

    Args:
        checked_notes (list of dict): Notes after Part 2.
        graph_path (pathlib.Path): Where the graph is saved.
        arguments (argparse.Namespace): The terminal settings (link_weight_counts,
            half_life_days, old_note_factor, verbose).

    Returns:
        dict: The graph.

    Example:
        graph = run_graph_part(checked_notes, graph_path, arguments)
    """
    print_title("Part 3: graph")

    # Step 1: build and save the graph.
    graph_builder = GraphBuilder(
        verbose=arguments.verbose,
        link_weight_counts=arguments.link_weight_counts,
        fade_half_life_days=arguments.half_life_days,
        old_note_factor=arguments.old_note_factor,
    )
    graph = graph_builder.build_graph(checked_notes)
    graph_builder.save_graph(graph, graph_path)
    summary = graph_builder.summarize_graph(graph)

    # Step 2: the settings and the main numbers (the Stage 3 result).
    print(
        f"  Settings: weight counts {arguments.link_weight_counts} | half-life {arguments.half_life_days} days "
        f"| OLD factor {arguments.old_note_factor} | newest date {graph['reference_date']}"
    )
    print(
        f"  Notes used: {summary['number_of_notes']} ({summary['number_of_old_notes']} OLD) "
        f"| nodes: {summary['number_of_nodes']} | links: {summary['number_of_links']} "
        f"| average weight: {summary['average_weight']:.2f} | nodes without links: {summary['nodes_without_links']}"
    )

    # Step 3: the strongest links.
    print()
    if len(summary["top_links"]) == 0:
        print("  No links (no note mentions two things).")
    else:
        print("  Strongest links:")
        print(f"    {'Weight':>6}  {'Notes':>5}  Link")
        print(f"    {'-' * 6}  {'-' * 5}  {'-' * 40}")
        for link in summary["top_links"]:
            old_text = ""
            if link["only_old_notes"]:
                old_text = "  (OLD notes only)"
            print(f"    {link['weight']:>6.2f}  {link['note_count']:>5}  {link['name_a']} -- {link['name_b']}{old_text}")

    # Step 4: the most connected things.
    print()
    top_node_texts = []
    for node_name, number_of_links in summary["top_nodes"]:
        top_node_texts.append(f"{node_name} ({number_of_links})")
    print(f"  Most connected things (number of links): {', '.join(top_node_texts)}")
    print(f"  Saved: {config.show_path(graph_path)}")
    return graph


def write_label_check_file(graph, check_path):
    """Write a CSV file for the hand check of the labels (the Stage 3 result for idea 3).

    One row per labelled link, strongest first. Open it in a spreadsheet, read
    the notes, and write "yes" or "no" in the empty "correct" column.

    Args:
        graph (dict): The graph, after RelationLabeler.label_graph.
        check_path (pathlib.Path): Where to write the CSV file.

    Returns:
        int: How many rows were written.

    Example:
        number_of_rows = write_label_check_file(graph, check_path)
    """
    # Look up notes by their id, to show each link's notes.
    note_by_id = {}
    for note in graph["notes"]:
        note_by_id[note["note_id"]] = note

    check_path.parent.mkdir(parents=True, exist_ok=True)
    number_of_rows = 0
    with open(check_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["number", "from", "label", "to", "weight", "only_old_notes", "notes", "correct"])

        for link in graph["links"]:
            if link["label"] is None:
                continue

            # The notes of this link, joined into one cell.
            note_texts = []
            for note_id in link["note_ids"]:
                note = note_by_id[note_id]
                status_text = ""
                if note.get("status") == "OLD":
                    status_text = " (OLD)"
                note_texts.append(f"{note['text']}{status_text}")

            number_of_rows = number_of_rows + 1
            from_name = graph["nodes"][link["label_from"]]["name"]
            to_name = graph["nodes"][link["label_to"]]["name"]
            writer.writerow([
                number_of_rows,
                from_name,
                link["label"],
                to_name,
                link["weight"],
                link["only_old_notes"],
                " | ".join(note_texts),
                "",
            ])

    return number_of_rows


def run_labels_part(groq_client, graph, graph_path, labels_path, check_path, arguments):
    """Part 4: label every link (borrowed idea 3), save the graph with its labels, and print the result.

    Args:
        groq_client (GroqClient): The shared Groq client.
        graph (dict): The graph from Part 3 (or the saved graph).
        graph_path (pathlib.Path): Where the labelled graph is saved (same file as Part 3).
        labels_path (pathlib.Path): The label file, so labels can be reused.
        check_path (pathlib.Path): The CSV file for the hand check.
        arguments (argparse.Namespace): The terminal settings (fresh, verbose).

    Returns:
        dict: The labelled graph.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (labels made so far are saved).

    Example:
        graph = run_labels_part(groq_client, graph, graph_path, labels_path, check_path, arguments)
    """
    print_title("Part 4: relation labels")

    # Step 1: label the links (saved labels of unchanged links are reused).
    relation_labeler = RelationLabeler(groq_client, verbose=arguments.verbose)
    graph = relation_labeler.label_graph(graph, labels_path=labels_path, start_fresh=arguments.fresh)

    # Step 2: save the graph again, now with its labels, and write the hand-check file.
    graph_builder = GraphBuilder(verbose=False)
    graph_builder.save_graph(graph, graph_path)
    number_of_rows = write_label_check_file(graph, check_path)

    # Step 3: the summary.
    number_labelled = relation_labeler.number_of_new_labels + relation_labeler.number_of_reused_labels
    print()
    print(
        f"  Links: {len(graph['links'])} | labelled: {number_labelled} "
        f"(new {relation_labeler.number_of_new_labels}, reused {relation_labeler.number_of_reused_labels}) "
        f"| missing: {relation_labeler.number_of_missing_labels} "
        f"| helper calls: {relation_labeler.number_of_helper_calls} "
        f"| unreadable replies: {relation_labeler.number_of_unreadable_replies}"
    )

    # Step 4: the labels of the strongest links.
    print()
    print("  Labels (strongest links first):")
    print(f"    {'Weight':>6}  Label")
    print(f"    {'-' * 6}  {'-' * 50}")
    number_printed = 0
    for link in graph["links"]:
        if number_printed >= config.GRAPH_TEST_TOP_ITEMS:
            break
        if link["label"] is None:
            continue

        from_name = graph["nodes"][link["label_from"]]["name"]
        to_name = graph["nodes"][link["label_to"]]["name"]
        old_text = ""
        if link["only_old_notes"]:
            old_text = "  (OLD notes only)"
        print(f"    {link['weight']:>6.2f}  {from_name} -> {link['label']} -> {to_name}{old_text}")
        number_printed = number_printed + 1

    # Step 5: where everything is.
    print()
    print(f"  Hand check: {config.show_path(check_path)} ({number_of_rows} labels; write yes or no in the \"correct\" column)")
    print(f"  Saved: {config.show_path(graph_path)} and {config.show_path(labels_path)}")
    return graph


def run_picture_part(graph, picture_path, title, arguments):
    """Part 5: write the Obsidian-style HTML picture of the graph and say how to open it.

    No model calls are made, so this part is free.

    Args:
        graph (dict): The graph (labelled or not).
        picture_path (pathlib.Path): Where the .html file is written.
        title (str): The title shown at the top of the page.
        arguments (argparse.Namespace): The terminal settings (verbose).

    Returns:
        None.

    Example:
        run_picture_part(graph, picture_path, "Sample chat", arguments)
    """
    print_title("Part 5: picture")

    graph_picture = GraphPicture(verbose=arguments.verbose)
    graph_picture.make_picture(graph, picture_path, title)

    # Count the labelled links, so you know if the picture will show labels.
    number_of_labelled_links = 0
    for link in graph["links"]:
        if link.get("label") is not None:
            number_of_labelled_links = number_of_labelled_links + 1

    print(
        f"  Drawn: {graph_picture.number_of_drawn_nodes} things, {graph_picture.number_of_drawn_links} links "
        f"({number_of_labelled_links} with labels) | hidden things: {graph_picture.number_of_hidden_nodes}"
    )
    print(f"  Saved: {config.show_path(picture_path)}")
    print("  Open it in your browser (needs internet the first time, to load the drawing library):")
    print(f"    Mac:    open {config.show_path(picture_path)}")
    print(f"    Ubuntu: xdg-open {config.show_path(picture_path)}")


def get_checked_notes(groq_client, notes, checked_path, arguments, expected_replacements, force_new_check):
    """Return the checked notes for Part 3: reuse the saved ones if they still match, else run Part 2.

    Args:
        groq_client (GroqClient): The shared Groq client.
        notes (list of dict): Notes from Part 1.
        checked_path (pathlib.Path): Where the checked notes are saved.
        arguments (argparse.Namespace): The terminal settings.
        expected_replacements (list of tuple or None): Sample chat only.
        force_new_check (bool): True = always run Part 2 again.

    Returns:
        list of dict: The checked notes.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        checked_notes = get_checked_notes(groq_client, notes, checked_path, arguments, None, False)
    """
    saved_checked_notes = load_json_file(checked_path, None)

    # The saved check can be reused only if it was made from exactly these notes.
    can_reuse = saved_checked_notes is not None and same_notes(notes, saved_checked_notes)
    if can_reuse and not force_new_check:
        old_count = len(find_replaced_pairs(saved_checked_notes))
        print()
        print(f"Using the saved checked notes from {config.show_path(checked_path)} ({len(saved_checked_notes)} notes, {old_count} OLD)")
        return saved_checked_notes

    show_tables = arguments.source == "sample"
    return run_outdated_part(
        groq_client, notes, checked_path, arguments.compare_with, arguments.outdated_model, show_tables, arguments.verbose, expected_replacements
    )


def get_notes(groq_client, turns, notes_path, arguments, start_fresh):
    """Return the notes for the turns: make them (Part 1) or load the saved ones.

    Part 1 runs when --part is "all" or "notes", or when no notes are saved yet.

    Args:
        groq_client (GroqClient): The shared Groq client.
        turns (list of dict): The turns of this run.
        notes_path (pathlib.Path): Where the notes are saved.
        arguments (argparse.Namespace): The terminal settings.
        start_fresh (bool): True = make every note again.

    Returns:
        list of dict: The notes of these turns.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        notes = get_notes(groq_client, turns, notes_path, arguments, start_fresh=False)
    """
    show_tables = arguments.source == "sample"

    if arguments.part in ["all", "notes"] or not notes_path.exists():
        return run_note_extraction_part(groq_client, turns, notes_path, start_fresh, show_tables, arguments.verbose)

    saved_notes = load_json_file(notes_path, {}).get("notes", [])
    notes = keep_notes_of_turns(saved_notes, turns)
    print(f"Using the saved notes from {config.show_path(notes_path)} ({len(notes)} notes)")
    return notes


def run_pipeline(groq_client, turns, notes_file_name, results_file_name, arguments, start_fresh_notes, expected_replacements):
    """Run the chosen parts of the pipeline: notes -> new or old fact -> graph.

    Args:
        groq_client (GroqClient): The shared Groq client.
        turns (list of dict): The chat turns (common format).
        notes_file_name (str): Used in the notes file name, for example "sample".
        results_file_name (str): Used in the checked-notes and graph file names,
            for example "locomo_conversation0_40turns".
        arguments (argparse.Namespace): The terminal settings.
        start_fresh_notes (bool): True = make every note again in Part 1.
        expected_replacements (list of tuple or None): Sample chat only.

    Returns:
        None. Everything is printed and saved in results/graph/.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (progress is saved).

    Example:
        run_pipeline(groq_client, turns, "sample", "sample", arguments, True, EXPECTED_REPLACEMENTS)
    """
    notes_path = config.GRAPH_RESULTS_FOLDER / f"notes_{notes_file_name}.json"
    # The checked notes carry the checking model in their name, so the three models
    # can be compared without overwriting each other. The graph, labels and picture
    # always follow the last checked notes used.
    checked_path = config.GRAPH_RESULTS_FOLDER / (
        f"checked_notes_{results_file_name}_{arguments.compare_with}_{arguments.outdated_model}.json"
    )
    graph_path = config.GRAPH_RESULTS_FOLDER / f"graph_{results_file_name}_{arguments.compare_with}.json"
    labels_path = config.GRAPH_RESULTS_FOLDER / f"labels_{results_file_name}_{arguments.compare_with}.json"
    check_path = config.GRAPH_RESULTS_FOLDER / f"label_check_{results_file_name}_{arguments.compare_with}.csv"
    picture_path = config.GRAPH_RESULTS_FOLDER / f"picture_{results_file_name}_{arguments.compare_with}.html"
    picture_title = f"Graph: {results_file_name} ({arguments.compare_with})"

    # Part 4 or Part 5 alone, on the saved graph: no need to load notes or build the graph.
    if arguments.part in ["labels", "picture"] and graph_path.exists():
        graph = GraphBuilder(verbose=arguments.verbose).load_graph(graph_path)
        print(f"Using the saved graph from {config.show_path(graph_path)} ({len(graph['links'])} links)")
        if arguments.part == "labels":
            run_labels_part(groq_client, graph, graph_path, labels_path, check_path, arguments)
        else:
            run_picture_part(graph, picture_path, picture_title, arguments)
        return

    # Part 1: notes.
    notes = get_notes(groq_client, turns, notes_path, arguments, start_fresh_notes)
    if arguments.part == "notes":
        return

    # Part 2: new or old fact. With --part outdated it always runs again.
    if arguments.part == "outdated":
        show_tables = arguments.source == "sample"
        run_outdated_part(
            groq_client, notes, checked_path, arguments.compare_with, arguments.outdated_model, show_tables, arguments.verbose, expected_replacements
        )
        return

    # Part 2 runs again when the notes were just made fresh (sample chat with
    # --part all, or --fresh). Otherwise a saved check of the same notes is
    # reused (no helper calls).
    force_new_check = start_fresh_notes and arguments.part == "all"
    checked_notes = get_checked_notes(groq_client, notes, checked_path, arguments, expected_replacements, force_new_check)

    # Part 3: graph (no model calls).
    graph = run_graph_part(checked_notes, graph_path, arguments)
    if arguments.part == "graph":
        return

    # Part 4: relation labels (with --part all, or --part labels when no graph was saved yet).
    if arguments.part in ["all", "labels"]:
        graph = run_labels_part(groq_client, graph, graph_path, labels_path, check_path, arguments)
    if arguments.part == "labels":
        return

    # Part 5: picture (with --part all, or --part picture when no graph was saved yet).
    run_picture_part(graph, picture_path, picture_title, arguments)


# ------------------------------------------------------------------
# Source 1: the hand-written chat
# ------------------------------------------------------------------
def run_sample(groq_client, arguments):
    """Run the pipeline on the hand-written chat. Notes are always made fresh in Part 1.

    Args:
        groq_client (GroqClient): The shared Groq client.
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        run_sample(groq_client, arguments)
    """
    turns = make_sample_turns()
    print(f"Source: sample chat ({len(turns)} turns) | part: {arguments.part}")
    run_pipeline(groq_client, turns, "sample", "sample", arguments, True, EXPECTED_REPLACEMENTS)


# ------------------------------------------------------------------
# Source 2: one LoCoMo development conversation
# ------------------------------------------------------------------
def run_locomo(groq_client, arguments):
    """Run the pipeline on the first --turns turns of one LoCoMo development conversation.

    Notes and the outdated check are saved and reused, so a rerun of the same
    command makes no helper calls (add --fresh to make them again).

    Args:
        groq_client (GroqClient): The shared Groq client.
        arguments (argparse.Namespace): The terminal settings (conversation_index,
            turns, part, fresh, and the graph settings).

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (progress is saved).
        IndexError: If --conversation-index is larger than the number of conversations.

    Example:
        run_locomo(groq_client, arguments)
    """
    print("Loading the LoCoMo development split...")
    dev_conversations = load_split("locomo", "dev")

    if arguments.conversation_index >= len(dev_conversations):
        raise IndexError(
            f"--conversation-index {arguments.conversation_index} is too large: "
            f"the LoCoMo development split has {len(dev_conversations)} conversations (0 to {len(dev_conversations) - 1})."
        )

    # Pick the conversation and its first turns (0 = every turn).
    conversation = dev_conversations[arguments.conversation_index]
    all_turns = conversation["turns"]
    turns = all_turns
    if arguments.turns > 0:
        turns = all_turns[:arguments.turns]

    print(
        f"Source: LoCoMo {conversation['conversation_id']} (index {arguments.conversation_index}), "
        f"turns {len(turns)} of {len(all_turns)} | part: {arguments.part}"
    )

    # One notes file per conversation (it grows when --turns grows, so earlier
    # turns are never paid for twice). The checked notes and the graph also carry
    # the number of turns in their file names.
    notes_file_name = f"locomo_conversation{arguments.conversation_index}"
    results_file_name = f"locomo_conversation{arguments.conversation_index}_{len(turns)}turns"
    run_pipeline(
        groq_client,
        turns,
        notes_file_name,
        results_file_name,
        arguments,
        arguments.fresh,
        None,
    )


# ------------------------------------------------------------------
# Source 3: one LongMemEval-S development conversation (whole pipeline)
# ------------------------------------------------------------------
def run_longmemeval_conversation(groq_client, arguments):
    """Run the pipeline on the first --turns turns of one LongMemEval-S development conversation.

    Works exactly like run_locomo: notes and the outdated check are saved and
    reused, so a rerun of the same command makes no model calls (add --fresh to
    make them again). The conversation's benchmark question is printed too, so
    you can look for its answer in the graph picture.

    Args:
        groq_client (GroqClient): The shared Groq client.
        arguments (argparse.Namespace): The terminal settings (conversation_index,
            turns, part, fresh, and the other settings).

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (progress is saved).
        IndexError: If --conversation-index is larger than the number of conversations.

    Example:
        run_longmemeval_conversation(groq_client, arguments)
    """
    print("Loading the LongMemEval-S development split...")
    dev_conversations = load_split("longmemeval_s", "dev")

    if arguments.conversation_index >= len(dev_conversations):
        raise IndexError(
            f"--conversation-index {arguments.conversation_index} is too large: the LongMemEval-S "
            f"development split has {len(dev_conversations)} conversations (0 to {len(dev_conversations) - 1})."
        )

    # Pick the conversation and its first turns (0 = every turn).
    conversation = dev_conversations[arguments.conversation_index]
    all_turns = conversation["turns"]
    turns = all_turns
    if arguments.turns > 0:
        turns = all_turns[:arguments.turns]

    print(
        f"Source: LongMemEval-S {conversation['conversation_id']} (index {arguments.conversation_index}), "
        f"turns {len(turns)} of {len(all_turns)} | part: {arguments.part}"
    )

    # Show the benchmark question of this conversation, to look for later in the graph.
    for question in conversation["questions"]:
        print(f"  Question ({question['question_type']}): {shorten(question['question'], 100)}")
        print(f"  Correct answer: {shorten(str(question['answer']), 100)}")

    # Same file naming as LoCoMo.
    notes_file_name = f"longmemeval_conversation{arguments.conversation_index}"
    results_file_name = f"longmemeval_conversation{arguments.conversation_index}_{len(turns)}turns"
    run_pipeline(
        groq_client,
        turns,
        notes_file_name,
        results_file_name,
        arguments,
        arguments.fresh,
        None,
    )


# ------------------------------------------------------------------
# Source 4: LongMemEval knowledge-update questions (Stage 2 result)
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
        known_mentions = note_extractor._collect_known_mentions(all_notes)
        turn_notes = note_extractor.extract_notes_from_turn(turn, previous_turns, known_mentions)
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
    results_path = config.GRAPH_RESULTS_FOLDER / (
        f"outdated_longmemeval_{arguments.compare_with}_{arguments.outdated_model}.json"
    )

    questions = load_knowledge_update_questions(arguments.questions)
    print(
        f"Source: {len(questions)} knowledge-update questions | compare with: {arguments.compare_with} "
        f"| checking model: {arguments.outdated_model}"
    )
    print()

    # Load saved notes (shared by every compare mode and checking model) and saved results.
    # --fresh-notes makes the notes again (for example after the note prompt changed).
    saved_notes = {}
    if not arguments.fresh_notes:
        saved_notes = load_json_file(notes_path, {})
    # New notes need a new check too, so --fresh-notes also starts the results again.
    saved_results = {}
    if not arguments.fresh and not arguments.fresh_notes:
        saved_results = load_json_file(results_path, {})

    note_extractor = NoteExtractor(groq_client, verbose=arguments.verbose)
    checker = OutdatedNoteChecker(
        groq_client,
        verbose=arguments.verbose,
        compare_with=arguments.compare_with,
        check_model=arguments.outdated_model,
    )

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
        calls_before = checker.number_of_model_calls
        checked_notes = checker.check_all_notes(copy.deepcopy(saved_notes[question_id]), show_progress_bar=False)
        check_calls = checker.number_of_model_calls - calls_before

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
    print_longmemeval_result(saved_results, questions, f"{arguments.compare_with}, checking model: {arguments.outdated_model}", results_path)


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
    print(f"  Outdated-check model calls per turn: {total_check_calls / total_evidence_turns:.2f}")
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
        argparse.Namespace: source, part, conversation_index, turns, compare_with,
            link_weight_counts, half_life_days, old_note_factor, questions, fresh,
            show_pairs, verbose.

    Example:
        python -m graph.test --source locomo --turns 40
    """
    parser = argparse.ArgumentParser(description="Phase 3 test: notes -> new or old fact -> graph.")

    # Which data, and which parts.
    parser.add_argument(
        "--source",
        choices=["sample", "locomo", "longmemeval_conversation", "longmemeval"],
        default=config.GRAPH_TEST_DEFAULT_SOURCE,
        help=f"sample = 8 hand-written turns with 2 updates; locomo = the first --turns turns of one "
             f"LoCoMo development conversation; longmemeval_conversation = the same for one "
             f"LongMemEval-S development conversation; longmemeval = the knowledge-update development "
             f"questions (Stage 2 result only). (Default: {config.GRAPH_TEST_DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--part",
        choices=["all", "notes", "outdated", "graph", "labels", "picture"],
        default="all",
        help="all = notes, then new or old fact, then graph, then labels, then picture; notes = "
             "Part 1 only; outdated = Part 2 only (on the saved notes); graph = Part 3 only (on the "
             "saved checked notes, no model calls); labels = Part 4 only (on the saved graph); "
             "picture = Part 5 only (HTML page of the saved graph, no model calls). Not used with "
             "--source longmemeval. (Default: all)",
    )

    # LoCoMo only.
    parser.add_argument(
        "--conversation-index",
        type=int,
        default=config.GRAPH_TEST_LOCOMO_CONVERSATION_INDEX,
        help=f"Only with --source locomo or longmemeval_conversation: which development "
             f"conversation (0 = the first). "
             f"(Default: {config.GRAPH_TEST_LOCOMO_CONVERSATION_INDEX})",
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=config.GRAPH_TEST_LOCOMO_TURNS,
        help=f"Only with --source locomo or longmemeval_conversation: how many of the first turns "
             f"to use. Each turn costs about "
             f"2 helper calls. 0 = every turn. (Default: {config.GRAPH_TEST_LOCOMO_TURNS})",
    )

    # Stage 2 setting.
    parser.add_argument(
        "--compare-with",
        choices=["shared_mentions", "all_notes"],
        default=config.OUTDATED_COMPARE_WITH,
        help=f"Which older notes a new note is compared with: only notes sharing a mention "
             f"(borrowed idea 2), or all notes. (Default: {config.OUTDATED_COMPARE_WITH})",
    )

    parser.add_argument(
        "--outdated-model",
        choices=["helper", "main", "judge"],
        default=config.OUTDATED_CHECK_MODEL,
        help=f"Which model does the outdated check: helper = gpt-oss-20b, main = Qwen 27B (uses the "
             f"main model's daily budget), judge = gpt-oss-120b. Each model saves its own checked "
             f"notes, so they can be compared. (Default: {config.OUTDATED_CHECK_MODEL})",
    )

    # Stage 3 settings (graph).
    parser.add_argument(
        "--link-weight-counts",
        choices=["notes", "turns"],
        default=config.LINK_WEIGHT_COUNTS,
        help=f"notes = every note adds to a link's weight; turns = notes from the same turn add only "
             f"once. (Default: {config.LINK_WEIGHT_COUNTS})",
    )
    parser.add_argument(
        "--half-life-days",
        type=float,
        default=config.LINK_FADE_HALF_LIFE_DAYS,
        help=f"After this many days a note adds only half to its links. 0 = no fading. "
             f"(Default: {config.LINK_FADE_HALF_LIFE_DAYS})",
    )
    parser.add_argument(
        "--old-note-factor",
        type=float,
        default=config.OLD_NOTE_LINK_FACTOR,
        help=f"How much a note marked OLD adds, from 0 to 1. 0 = leave OLD notes out of the graph. "
             f"(Default: {config.OLD_NOTE_LINK_FACTOR})",
    )

    # LongMemEval only.
    parser.add_argument(
        "--questions",
        type=int,
        default=config.OUTDATED_TEST_DEFAULT_QUESTIONS,
        help=f"How many knowledge-update questions to use (only with --source longmemeval). "
             f"0 = all. (Default: {config.OUTDATED_TEST_DEFAULT_QUESTIONS})",
    )
    parser.add_argument(
        "--fresh-notes",
        action="store_true",
        help="Only with --source longmemeval: make the notes again instead of reusing the saved "
             "ones (needed after the note-extraction prompt changes).",
    )
    parser.add_argument(
        "--show-pairs",
        action="store_true",
        help="Only with --source longmemeval: under each question, print each OLD note and the "
             "note that replaced it.",
    )

    # General.
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="locomo: make the notes and the outdated check again (instead of reusing the saved "
             "ones). labels: make every label again. longmemeval: check every question again "
             "(saved notes are still reused).",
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
        elif arguments.source == "locomo":
            run_locomo(groq_client, arguments)
        elif arguments.source == "longmemeval_conversation":
            run_longmemeval_conversation(groq_client, arguments)
        else:
            run_longmemeval(groq_client, arguments)
    except AllKeysUsedUpError as error:
        print()
        print(error)


if __name__ == "__main__":
    main()
