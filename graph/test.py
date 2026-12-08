"""
Test script for the graph memory, Stages 1 to 6.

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
    Part 6, graph search (Stage 4): GraphSearch finds each question's nodes,
            runs Personalized PageRank and picks the best notes; TurnScorer
            chooses the raw turns to open (borrowed idea 1) and adds the
            surrounding-turns window; SearchTrace saves a trace per question.
            Prints the evidence hit rate for every setting (no model calls).
    Part 7, ask (Stage 4 try-out): one question (typed with --question, or a
            benchmark question chosen with --question-index); the search runs, the
            main model answers from what it found (one call), the terminal shows
            the question, the answer and the full context, and an HTML page
            shows the answer's path through the graph.
    Part 8, ladder (Stage 5, extended in Stage 5b): the same questions searched
            many ways - rung 0 reads only the last turns (no search); keyword
            search (BM25 over the notes), graph one step (unweighted, weighted),
            graph PageRank (unweighted, weighted), two keyword hybrids; then the
            meaning-based rungs (embedding model, borrowed idea 4): meaning
            search over the notes, graph with meaning starting nodes, and two
            meaning hybrids (--skip-meaning leaves them out). One table of
            evidence hit rates, with "opened" and "window only" hits apart, and
            checks of whether the evidence can be reached at all (no Groq calls).
    Part 9, answer (Stage 6): every question is searched, answered by the main
            model and judged by the judge model (2 calls per question), for
            --runs runs; accuracy overall, by type, and with or without the
            evidence read. Stops and resumes like the Phase 1 scoring run.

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
    --source locomo_plus  LoCoMo-Plus (Stage 5b): each sample is conv-42 with a short
                          old "cue" placed inside it, and a new "trigger" message
                          that shares few or no words with the cue. Only two parts:
                          --part notes   notes for the cue turns only (about 2
                                         helper calls per sample; the saved conv-42
                                         notes are reused and moved to the new
                                         turn numbers); saved and resumable.
                          --part ladder  does each search read the cue turns?
                                         (no model calls). --split dev or test.
                          --part answer  reply test: the main model replies to
                                         the new message from memory
                                         (--reply-context), the judge says if
                                         the reply uses the cue (2 calls per
                                         sample; resumable, --runs runs).

Which parts to run (--part):
    all       Part 1, then Part 2, then Part 3, then Part 4, then Part 5 (default)
    notes     Part 1 only
    outdated  Part 2 only, on the saved notes
    graph     Part 3 only, on the saved checked notes (no model calls at all,
              so you can try graph settings for free)
    labels    Part 4 only, on the saved graph (labels already made for the
              same notes are reused, so a rerun costs nothing)
    picture   Part 5 only, on the saved graph (with its labels, if made)
    search    Part 6 only, on the saved graph (no model calls). Not part of "all".
    ask       Part 7 only, on the saved graph: answers --question "...", or, without
              it, benchmark question --question-index (0 = the first). Not part of "all".
    ladder    Part 8 only, on the saved graph (no model calls). Not part of "all".
    answer    Part 9 only, on the saved graph (2 model calls per question per run).
              Not part of "all".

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

    python -m graph.test \
        --source locomo \
        --conversation-index 1 \
        --turns 0 \
        --part search

    python -m graph.test \
        --source sample \
        --part ask \
        --turn-choice note_order \
        --window 1

    python -m graph.test \
        --source locomo_plus \
        --part notes

    python -m graph.test \
        --source locomo_plus \
        --part ladder

Everything is saved in results/graph/.
"""

import argparse
import copy
from datetime import datetime
import csv
import json

from tqdm import tqdm

import config
from data.benchmark_format import load_split
from data.benchmark_format import make_question
from data.benchmark_format import make_turn
from graph.graph_builder import GraphBuilder
from graph.graph_picture import GraphPicture
from graph.note_extractor import NoteExtractor
from graph.outdated_note_checker import OutdatedNoteChecker
from graph.relation_labeler import RelationLabeler
from graph.answer_path_picture import AnswerPathPicture
from graph.answer_tester import AnswerTester
from graph.flat_search import FlatSearch
from graph.hybrid_search import SEARCH_KINDS
from graph.hybrid_search import HybridSearch
from graph.hybrid_search import build_search
from graph.locomo_plus_memory import LocomoPlusMemory
from graph.meaning_search import MeaningSearch
from graph.graph_rerank_search import GraphRerankSearch
from graph.meaning_link_search import MeaningLinkSearch
from graph.beam_search import BeamGraphSearch
from graph.reply_tester import JUDGE_PROMPT_CHOICES
from graph.reply_tester import REPLY_CONTEXT_CHOICES
from graph.reply_tester import ReplyTester
from graph.graph_answerer import GraphAnswerer
from graph.graph_search import GraphSearch
from graph.graph_search import NOTE_SCORING_CHOICES
from graph.search_trace import SearchTrace
from graph.turn_scorer import TURN_CHOICE_MODES
from graph.turn_scorer import TurnScorer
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

# Hand-written questions about the sample chat, for Part 6 (search).
# Each one is (question, correct answer, question type, evidence turns).
# Turn numbers count from 0: turn 5 is "Big news: we adopted a puppy! ...".
SAMPLE_QUESTIONS = [
    ("What is the name of Melanie's dog?", "Max", "single fact", [5]),
    ("What laptop does Caroline use now?", "A MacBook Air", "updated fact", [6]),
    ("What laptop did Caroline use before?", "An old Windows laptop", "old fact", [2]),
    ("What does Melanie like to paint?", "Landscapes, and a sunset at the beach", "two turns", [3, 7]),
    ("Did Melanie have any pets in May 2023?", "No", "old fact", [1]),
]


def make_sample_questions():
    """Build the hand-written questions about the sample chat in the common format.

    Args:
        None.

    Returns:
        list of dict: 5 questions (see data/benchmark_format.py, make_question),
            each with its evidence turns.

    Example:
        questions = make_sample_questions()
        # questions[0]["question"]              -> "What is the name of Melanie's dog?"
        # questions[0]["evidence_turn_numbers"] -> [5]
    """
    questions = []
    for question_number, (question_text, answer, question_type, evidence_turns) in enumerate(SAMPLE_QUESTIONS):
        question = make_question(
            question_id=f"sample_q{question_number + 1}",
            question_type=question_type,
            question_text=question_text,
            correct_answer=answer,
            question_date="",
            evidence_turn_numbers=evidence_turns,
            evidence_source="marked_turns",
            is_abstention=False,
        )
        questions.append(question)
    return questions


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


# ------------------------------------------------------------------
# Part 6: graph search (Stage 4, no model calls)
# ------------------------------------------------------------------
def find_speaker_names(turns):
    """List the people who speak in the turns, in the order they first speak.

    Args:
        turns (list of dict): The chat turns (common format).

    Returns:
        list of str: The speakers, for example ["Caroline", "Melanie"].

    Example:
        find_speaker_names(make_sample_turns())  # -> ["Caroline", "Melanie"]
    """
    speaker_names = []
    for turn in turns:
        if turn["speaker"] not in speaker_names:
            speaker_names.append(turn["speaker"])
    return speaker_names


def choose_search_questions(questions, turns, number_of_questions):
    """Keep the questions the search can be scored on: evidence known, and inside the graph's turns.

    Args:
        questions (list of dict): The conversation's questions (common format).
        turns (list of dict): The turns the graph was built from.
        number_of_questions (int): The most questions to keep. 0 = all.

    Returns:
        tuple: (kept_questions, skipped_counts)
            kept_questions (list of dict): the questions to search.
            skipped_counts (dict): how many were left out and why.

    Example:
        kept_questions, skipped_counts = choose_search_questions(conversation["questions"], turns, 0)
    """
    # The turn numbers inside the graph.
    graph_turn_numbers = []
    for turn in turns:
        graph_turn_numbers.append(turn["turn_number"])

    kept_questions = []
    skipped_counts = {"no_evidence": 0, "abstention": 0, "evidence_outside_graph": 0}

    for question in questions:
        # A question whose answer is not in the chat has nothing to find.
        if question["is_abstention"]:
            skipped_counts["abstention"] = skipped_counts["abstention"] + 1
            continue

        # No evidence turns = nothing to check the search against.
        if len(question["evidence_turn_numbers"]) == 0:
            skipped_counts["no_evidence"] = skipped_counts["no_evidence"] + 1
            continue

        # Evidence after the last turn of the graph (graph built with fewer --turns).
        evidence_inside = True
        for evidence_turn in question["evidence_turn_numbers"]:
            if evidence_turn not in graph_turn_numbers:
                evidence_inside = False
        if not evidence_inside:
            skipped_counts["evidence_outside_graph"] = skipped_counts["evidence_outside_graph"] + 1
            continue

        kept_questions.append(question)

    if number_of_questions > 0:
        kept_questions = kept_questions[:number_of_questions]

    return kept_questions, skipped_counts


def check_evidence(question, search_result, turn_choice):
    """Did the search reach the evidence turns? (the Stage 4 measure)

    Args:
        question (dict): The question (needs evidence_turn_numbers).
        search_result (dict): From GraphSearch.search.
        turn_choice (dict): From TurnScorer.choose_turns.

    Returns:
        dict: With the keys
            evidence_turns  - the question's evidence turns
            note_turns_hit  - True if a picked note points to an evidence turn
            any_hit         - True if at least one evidence turn was read
            hit_share       - share of the evidence turns that were read (0 to 1)

    Example:
        check_evidence(question, search_result, turn_choice)
        # -> {"evidence_turns": [12], "note_turns_hit": True, "any_hit": True, "hit_share": 1.0}
    """
    evidence_turns = question["evidence_turn_numbers"]

    # The turns the picked notes point to.
    note_turns = []
    for picked_note in search_result["picked_notes"]:
        note_turns.append(picked_note["turn_number"])

    note_turns_hit = False
    number_read = 0
    for evidence_turn in evidence_turns:
        if evidence_turn in note_turns:
            note_turns_hit = True
        if evidence_turn in turn_choice["read_turns"]:
            number_read = number_read + 1

    evidence_check = {
        "evidence_turns": evidence_turns,
        "note_turns_hit": note_turns_hit,
        "any_hit": number_read > 0,
        "hit_share": number_read / len(evidence_turns),
    }
    return evidence_check


def make_turn_scorer(graph, turns, mode, window_size, arguments):
    """Make one TurnScorer for one setting (mode and window).

    Args:
        graph (dict): The graph (for its notes).
        turns (list of dict): The chat turns.
        mode (str): "note_order" or "turn_scoring".
        window_size (int): 0 or more.
        arguments (argparse.Namespace): The terminal settings (max_opened_turns, verbose).

    Returns:
        TurnScorer: Ready to use.

    Example:
        turn_scorer = make_turn_scorer(graph, turns, "turn_scoring", 1, arguments)
    """
    return TurnScorer(
        graph["notes"],
        turns,
        verbose=arguments.verbose,
        mode=mode,
        max_opened_turns=arguments.max_opened_turns,
        window_size=window_size,
    )


def search_one_free_question(graph_search, graph, turns, speaker_names, arguments):
    """Search one question typed in the terminal (--question) and print its trace.

    Args:
        graph_search (GraphSearch): Ready to use.
        graph (dict): The graph.
        turns (list of dict): The chat turns.
        speaker_names (list of str): The speakers.
        arguments (argparse.Namespace): The terminal settings (question, turn_choice, window).

    Returns:
        None. The trace is printed and saved in results/logs/phase3_stage4_free_questions/.

    Example:
        python -m graph.test --source sample --part search --question "What is Melanie's dog called?"
    """
    question = {
        "question_id": "free_question",
        "question_type": "typed in the terminal",
        "question": arguments.question,
        "answer": "",
    }

    search_result = graph_search.search(arguments.question, speaker_names)
    turn_scorer = make_turn_scorer(graph, turns, arguments.turn_choice, arguments.window, arguments)
    turn_choice = turn_scorer.choose_turns(search_result["picked_notes"])

    search_trace = SearchTrace("phase3_stage4_free_questions", verbose=arguments.verbose)
    text_path, json_path = search_trace.save_trace(question, search_result, turn_choice, None)

    # Show the same text that was saved.
    print()
    with open(text_path, "r", encoding="utf-8") as file:
        for line in file:
            print(f"  {line.rstrip()}")
    print(f"  Saved: {config.show_path(text_path)} (and .json)")


def run_search_part(graph, turns, questions, results_file_name, arguments):
    """Part 6: search the graph for every question and measure the evidence hit rate (Stage 4 result).

    The PageRank search runs ONCE per question. Its picked notes are then given
    to every turn-choosing setting (note_order and turn_scoring, each with
    windows 0, 1, 2 and 5), so all settings are compared on exactly the same
    search. Trace files are saved for the setting chosen with --turn-choice
    and --window. No model calls are made.

    Args:
        graph (dict): The saved graph.
        turns (list of dict): The turns the graph was built from.
        questions (list of dict or None): The conversation's questions (for the
            sample chat, the hand-written SAMPLE_QUESTIONS). None = only --question works.
        results_file_name (str): Used in the run and result file names.
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. The table is printed; results and traces are saved.

    Example:
        run_search_part(graph, turns, conversation["questions"], "locomo_conversation1_419turns", arguments)
    """
    print_title("Part 6: graph search (Personalized PageRank)")

    speaker_names = find_speaker_names(turns)
    graph_search = build_search(graph, arguments.search, note_scoring=arguments.note_scoring, use_link_weights=not arguments.no_link_weights, verbose=arguments.verbose)
    print(
        f"  Graph: {len(graph['nodes'])} nodes, {len(graph['links'])} links, {len(graph['notes'])} notes "
        f"| link weights: {'off' if arguments.no_link_weights else 'on'} "
        f"| note budget: {config.SEARCH_NOTES_TOKEN_BUDGET} tokens | most turns opened: {arguments.max_opened_turns} "
        f"| note scoring: {arguments.note_scoring} | search: {arguments.search}"
    )

    # One typed question: print its trace and stop.
    if arguments.question != "":
        search_one_free_question(graph_search, graph, turns, speaker_names, arguments)
        return

    if questions is None:
        print("  No questions for this source. Add --question \"...\" to search it.")
        return

    # Step 1: the questions that can be scored.
    kept_questions, skipped_counts = choose_search_questions(questions, turns, arguments.questions)
    print(
        f"  Questions: {len(kept_questions)} searched | left out: {skipped_counts['no_evidence']} without evidence, "
        f"{skipped_counts['abstention']} abstention, {skipped_counts['evidence_outside_graph']} with evidence after the graph's last turn"
    )
    if len(kept_questions) == 0:
        print("  Nothing to search. Build the graph with more turns (--turns 0 = every turn).")
        return

    # Step 2: every setting to compare (mode x window).
    settings = []
    for mode in TURN_CHOICE_MODES:
        for window_size in config.SEARCH_WINDOW_SIZES_TO_COMPARE:
            settings.append((mode, window_size))
    if (arguments.turn_choice, arguments.window) not in settings:
        settings.append((arguments.turn_choice, arguments.window))

    turn_scorers = {}
    for mode, window_size in settings:
        turn_scorers[(mode, window_size)] = make_turn_scorer(graph, turns, mode, window_size, arguments)

    # Trace files for the chosen setting only.
    weights_text = "unweighted" if arguments.no_link_weights else "weighted"
    run_name = (
        f"phase3_stage4_{results_file_name}_{arguments.search}_{weights_text}_{arguments.note_scoring}_"
        f"{arguments.turn_choice}_window{arguments.window}"
    )
    search_trace = SearchTrace(run_name, verbose=arguments.verbose)

    # Step 3: search every question once; try every setting on the same picked notes.
    rows_per_setting = {}
    for setting in settings:
        rows_per_setting[setting] = []

    number_of_fallbacks = 0
    for question in tqdm(kept_questions, desc="  Searching", unit="question"):
        search_result = graph_search.search(question["question"], speaker_names)
        if search_result["used_fallback"]:
            number_of_fallbacks = number_of_fallbacks + 1

        for setting in settings:
            turn_choice = turn_scorers[setting].choose_turns(search_result["picked_notes"])
            evidence_check = check_evidence(question, search_result, turn_choice)

            rows_per_setting[setting].append({
                "question_id": question["question_id"],
                "question_type": question["question_type"],
                "note_turns_hit": evidence_check["note_turns_hit"],
                "any_hit": evidence_check["any_hit"],
                "hit_share": evidence_check["hit_share"],
                "opened_turns": len(turn_choice["opened_turns"]),
                "read_turns": len(turn_choice["read_turns"]),
                "read_tokens": turn_choice["read_tokens"],
            })

            if setting == (arguments.turn_choice, arguments.window):
                search_trace.save_trace(question, search_result, turn_choice, evidence_check)

    # Step 4: the comparison table (the Stage 4 result).
    print()
    print(f"  No node matched the question (fallback to the speakers): {number_of_fallbacks} of {len(kept_questions)}")
    print()
    print(f"    {'Turn choice':<13} {'Window':>6} {'Note hit':>9} {'Read hit':>9} {'Share':>7} {'Opened':>7} {'Read':>6} {'Tokens':>7}")
    print(f"    {'-' * 13} {'-' * 6} {'-' * 9} {'-' * 9} {'-' * 7} {'-' * 7} {'-' * 6} {'-' * 7}")

    table_rows = []
    for setting in settings:
        mode, window_size = setting
        averages = average_search_rows(rows_per_setting[setting])
        averages["turn_choice"] = mode
        averages["window"] = window_size
        table_rows.append(averages)

        chosen_mark = ""
        if setting == (arguments.turn_choice, arguments.window):
            chosen_mark = "  <- traces"
        print(
            f"    {mode:<13} {window_size:>6} {averages['note_hit_rate'] * 100:>8.1f}% {averages['read_hit_rate'] * 100:>8.1f}% "
            f"{averages['average_hit_share'] * 100:>6.1f}% {averages['average_opened_turns']:>7.1f} "
            f"{averages['average_read_turns']:>6.1f} {averages['average_read_tokens']:>7.0f}{chosen_mark}"
        )

    print()
    print("    Note hit  = a picked note points to an evidence turn")
    print("    Read hit  = at least one evidence turn was read;  Share = share of evidence turns read")
    print("    Opened / Read / Tokens = average turns opened, turns read with the window, and their size")

    # Step 5: the chosen setting, by question type.
    print_search_by_type(rows_per_setting[(arguments.turn_choice, arguments.window)], arguments)

    # Step 6: save everything.
    results_path = config.GRAPH_RESULTS_FOLDER / f"search_{results_file_name}_{arguments.search}_{weights_text}_{arguments.note_scoring}.json"
    save_json_file(results_path, {
        "settings": {
            "link_weights": not arguments.no_link_weights,
            "note_scoring": arguments.note_scoring,
            "search": arguments.search,
            "damping": config.SEARCH_PAGERANK_DAMPING,
            "notes_token_budget": config.SEARCH_NOTES_TOKEN_BUDGET,
            "minimum_match_share": config.SEARCH_MINIMUM_MATCH_SHARE,
            "max_opened_turns": arguments.max_opened_turns,
        },
        "number_of_questions": len(kept_questions),
        "skipped_counts": skipped_counts,
        "number_of_fallbacks": number_of_fallbacks,
        "table": table_rows,
    })
    print()
    print(f"  Saved: {config.show_path(results_path)}")
    print(f"  Traces: {config.show_path(search_trace.run_folder)}/")


def average_search_rows(rows):
    """Average the per-question search results of one setting.

    Args:
        rows (list of dict): One row per question (see run_search_part). Not empty.

    Returns:
        dict: note_hit_rate, read_hit_rate, average_hit_share, average_opened_turns,
            average_read_turns, average_read_tokens, number_of_questions.

    Example:
        average_search_rows(rows)["read_hit_rate"]  # -> 0.62
    """
    totals = {
        "note_turns_hit": 0.0,
        "any_hit": 0.0,
        "hit_share": 0.0,
        "opened_turns": 0.0,
        "read_turns": 0.0,
        "read_tokens": 0.0,
    }
    for row in rows:
        for key in totals:
            totals[key] = totals[key] + float(row[key])

    number_of_rows = len(rows)
    averages = {
        "number_of_questions": number_of_rows,
        "note_hit_rate": totals["note_turns_hit"] / number_of_rows,
        "read_hit_rate": totals["any_hit"] / number_of_rows,
        "average_hit_share": totals["hit_share"] / number_of_rows,
        "average_opened_turns": totals["opened_turns"] / number_of_rows,
        "average_read_turns": totals["read_turns"] / number_of_rows,
        "average_read_tokens": totals["read_tokens"] / number_of_rows,
    }
    return averages


def print_search_by_type(rows, arguments):
    """Print the chosen setting's hit rates for each question type.

    Args:
        rows (list of dict): One row per question for the chosen setting.
        arguments (argparse.Namespace): The terminal settings (turn_choice, window).

    Returns:
        None.

    Example:
        print_search_by_type(rows_per_setting[("turn_scoring", 0)], arguments)
    """
    # Group the rows by question type.
    rows_by_type = {}
    for row in rows:
        question_type = str(row["question_type"])
        if question_type not in rows_by_type:
            rows_by_type[question_type] = []
        rows_by_type[question_type].append(row)

    print()
    print(f"  By question type ({arguments.turn_choice}, window {arguments.window}):")
    print(f"    {'Type':<28} {'Questions':>9} {'Note hit':>9} {'Read hit':>9} {'Share':>7}")
    print(f"    {'-' * 28} {'-' * 9} {'-' * 9} {'-' * 9} {'-' * 7}")
    for question_type in sorted(rows_by_type):
        averages = average_search_rows(rows_by_type[question_type])
        print(
            f"    {shorten(question_type, 28):<28} {averages['number_of_questions']:>9} "
            f"{averages['note_hit_rate'] * 100:>8.1f}% {averages['read_hit_rate'] * 100:>8.1f}% "
            f"{averages['average_hit_share'] * 100:>6.1f}%"
        )



# ------------------------------------------------------------------
# Part 7: ask a question (Stage 4 try-out, one model call per question)
# ------------------------------------------------------------------
def print_answer_block(answer_result, question, evidence_check):
    """Print the question, the answer and the full context sent to the model.

    For a benchmark question, the correct answer and whether the search reached
    the evidence turns are printed too.

    Args:
        answer_result (dict): From GraphAnswerer.answer.
        question (dict): The question (common format). For a typed question,
            "answer" is "" and there are no evidence turns.
        evidence_check (dict or None): From check_evidence, or None for a typed question.

    Returns:
        None.

    Example:
        print_answer_block(answer_result, question, evidence_check)
        # Question: What is the name of Melanie's dog?
        # Answer:   Max.
        # Correct:  Max   (benchmark answer)
        # Evidence: turns [5] | found by a note: True | read: True
        # (three empty lines)
        # Context:
        # ----- System prompt -----
        # ...
    """
    print()
    print(f"Question: {answer_result['question']}")
    print(f"Answer:   {answer_result['answer']}")

    # Only benchmark questions have a correct answer and evidence turns.
    if question.get("answer", "") != "":
        print(f"Correct:  {question['answer']}   (benchmark answer)")
    if evidence_check is not None:
        print(
            f"Evidence: turns {evidence_check['evidence_turns']} | found by a note: {evidence_check['note_turns_hit']} "
            f"| read: {evidence_check['any_hit']}"
        )

    print()
    print()
    print()
    print("Context:")
    print("----- System prompt -----")
    print(answer_result["system_text"])
    print()
    print("----- What the search found (sent as the user message) -----")
    print(answer_result["user_text"])
    print("-" * 60)
    print(
        f"{answer_result['model_name']} | {answer_result['prompt_tokens']} tokens in, "
        f"{answer_result['completion_tokens']} out | {answer_result['seconds_taken']:.1f} s"
    )


def choose_ask_question(questions, arguments):
    """Choose the question for Part 7: the typed one (--question), or a benchmark question (--question-index).

    Args:
        questions (list of dict or None): The source's questions (common format).
        arguments (argparse.Namespace): The terminal settings (question, question_index).

    Returns:
        dict: The question in the common format. A typed question gets the id
            "typed_question", type "typed in the terminal", answer "" and no
            evidence turns.

    Raises:
        ValueError: If no question was typed and the source has no questions.
        IndexError: If --question-index is larger than the number of questions.

    Example:
        question = choose_ask_question(conversation["questions"], arguments)
        # question["question"] -> the first benchmark question (index 0)
    """
    # A question typed in the terminal.
    if arguments.question != "":
        return {
            "question_id": "typed_question",
            "question_type": "typed in the terminal",
            "question": arguments.question,
            "answer": "",
            "evidence_turn_numbers": [],
        }

    # Otherwise, one benchmark question.
    if questions is None or len(questions) == 0:
        raise ValueError("This source has no benchmark questions; give one with --question \"...\".")

    if arguments.question_index < 0 or arguments.question_index >= len(questions):
        raise IndexError(
            f"--question-index {arguments.question_index} is too large: this source has "
            f"{len(questions)} questions (0 to {len(questions) - 1})."
        )

    return questions[arguments.question_index]


def run_ask_part(groq_client, graph, turns, questions, results_file_name, arguments):
    """Part 7: answer ONE question from the graph memory, show the context and draw the answer path.

    With --question "...", that question is answered. Without it, the benchmark
    question number --question-index is answered (0 = the first), and its correct
    answer and evidence turns are shown next to the model's answer.

    Steps:
        1. choose_ask_question  - the typed or the benchmark question
        2. GraphSearch.search, then TurnScorer.choose_turns (no model calls)
        3. GraphAnswerer.answer (one model call)
        4. print the answer block; save the trace, the answer and the picture

    Args:
        groq_client (GroqClient): The shared Groq client.
        graph (dict): The saved graph.
        turns (list of dict): The turns the graph was built from.
        questions (list of dict or None): The source's questions.
        results_file_name (str): Used in the file names.
        arguments (argparse.Namespace): The terminal settings (question,
            question_index, turn_choice, window, max_opened_turns,
            no_link_weights, answer_model, verbose).

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today.

    Example:
        run_ask_part(groq_client, graph, turns, conversation["questions"], "locomo_conversation1_419turns", arguments)
    """
    print_title("Part 7: ask the graph memory")
    print(
        f"  Graph: {len(graph['nodes'])} nodes, {len(graph['links'])} links, {len(graph['notes'])} notes "
        f"| search: {arguments.search} | turns: {arguments.turn_choice}, window {arguments.window} | note scoring: {arguments.note_scoring} "
        f"| answer model: {arguments.answer_model}"
    )

    # Step 1: which question.
    question = choose_ask_question(questions, arguments)
    if question["question_id"] != "typed_question":
        print(f"  Benchmark question {arguments.question_index} of {len(questions)} ({question['question_type']})")

    # Step 2: search the graph and choose the turns (no model calls).
    graph_search = build_search(graph, arguments.search, note_scoring=arguments.note_scoring, use_link_weights=not arguments.no_link_weights, verbose=arguments.verbose)
    turn_scorer = make_turn_scorer(graph, turns, arguments.turn_choice, arguments.window, arguments)
    search_result = graph_search.search(question["question"], find_speaker_names(turns))
    turn_choice = turn_scorer.choose_turns(search_result["picked_notes"])

    # Did the search reach the evidence? (benchmark questions only)
    evidence_check = None
    if len(question.get("evidence_turn_numbers", [])) > 0:
        evidence_check = check_evidence(question, search_result, turn_choice)

    # Step 3: answer from what was found (one model call).
    graph_answerer = GraphAnswerer(groq_client, verbose=arguments.verbose, answer_model=arguments.answer_model)
    answer_result = graph_answerer.answer(question["question"], search_result, turn_choice, turns)

    # Step 4: print, then save the trace, the answer and the answer-path picture.
    print_answer_block(answer_result, question, evidence_check)

    time_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_id = f"{time_stamp}_{question['question_id']}"

    search_trace = SearchTrace(f"phase3_stage4_answers_{results_file_name}", verbose=arguments.verbose)
    trace_question = dict(question)
    trace_question["question_id"] = file_id
    text_path, json_path = search_trace.save_trace(trace_question, search_result, turn_choice, evidence_check)

    answer_path = search_trace.run_folder / f"{file_id}_answer.json"
    save_json_file(answer_path, {"question": question, "answer_result": answer_result, "evidence_check": evidence_check})

    picture_path = config.GRAPH_RESULTS_FOLDER / f"answer_path_{results_file_name}_{file_id}.html"
    answer_path_picture = AnswerPathPicture(verbose=arguments.verbose)
    answer_path_picture.make_answer_picture(graph, search_result, turn_choice, answer_result, turns, picture_path)

    print(f"Trace:   {config.show_path(text_path)} (and .json, and {answer_path.name})")
    print(f"Picture: {config.show_path(picture_path)}")
    print(f"  Mac:    open {config.show_path(picture_path)}")
    print(f"  Ubuntu: xdg-open {config.show_path(picture_path)}")


# ------------------------------------------------------------------
# Part 8: the search comparison ladder (Stage 5, no model calls)
# ------------------------------------------------------------------
def make_ladder_searches(graph, arguments, groq_client=None):
    """Make the searches of the ladder, simplest first.

    Rungs 1 to 7 are the Stage 5 ladder (word-based). Rungs 8 to 11 are the
    Stage 5b meaning-based searches (embedding model, borrowed idea 4). Rungs 12
    to 14 merge the meaning search with a graph: 12 = the name graph re-ranks the
    meaning search's best notes (design 1); 13 = a walk over notes linked by
    meaning (design 2); 14 = the same walk with shared-topic links too. Rungs 8
    to 14 are left out with --skip-meaning. Every graph rung uses the same note scoring
    (--note-scoring), so the only differences between rungs are the ones named.

    Args:
        graph (dict): The graph.
        arguments (argparse.Namespace): The terminal settings (note_scoring,
            skip_meaning, verbose).

    Returns:
        list of tuple: (rung name, search object). Each search object has a
            search(question_text, speaker_names) function.

    Example:
        ladder_searches = make_ladder_searches(graph, arguments)
        # ladder_searches[0][0] -> "1 keyword search (BM25)"
    """
    ladder_searches = [
        ("1 keyword search (BM25)", FlatSearch(graph, verbose=arguments.verbose)),
        ("2 graph, unweighted, one step", GraphSearch(
            graph, verbose=arguments.verbose, use_link_weights=False, note_scoring=arguments.note_scoring, spread="one_step")),
        ("3 graph, weighted, one step", GraphSearch(
            graph, verbose=arguments.verbose, use_link_weights=True, note_scoring=arguments.note_scoring, spread="one_step")),
        ("4 graph, unweighted, PageRank", GraphSearch(
            graph, verbose=arguments.verbose, use_link_weights=False, note_scoring=arguments.note_scoring, spread="pagerank")),
        ("5 graph, weighted, PageRank", GraphSearch(
            graph, verbose=arguments.verbose, use_link_weights=True, note_scoring=arguments.note_scoring, spread="pagerank")),
        ("6 hybrid: keyword seeds graph", HybridSearch(
            graph, "hybrid_seeded", verbose=arguments.verbose, note_scoring=arguments.note_scoring)),
        ("7 hybrid: seeds + merged lists", HybridSearch(
            graph, "hybrid_merged", verbose=arguments.verbose, note_scoring=arguments.note_scoring)),
    ]

    # Rungs 8 to 14: meaning-based (needs sentence-transformers).
    if not arguments.skip_meaning:
        ladder_searches.append(("8 meaning search (no graph)", MeaningSearch(graph, verbose=arguments.verbose)))
        ladder_searches.append(("9 graph, words + meaning start", GraphSearch(
            graph, verbose=arguments.verbose, use_link_weights=True, note_scoring=arguments.note_scoring,
            spread="pagerank", start_nodes_by="words_and_meaning")))
        ladder_searches.append(("10 hybrid: meaning seeds graph", HybridSearch(
            graph, "meaning_seeded", verbose=arguments.verbose, note_scoring=arguments.note_scoring)))
        ladder_searches.append(("11 hybrid: meaning seeds + merged", HybridSearch(
            graph, "meaning_merged", verbose=arguments.verbose, note_scoring=arguments.note_scoring)))

        # Rungs 12 to 14: meaning search merged with a graph (Stage 5b merge designs).
        ladder_searches.append(("12 meaning + name-graph re-rank", GraphRerankSearch(
            graph, verbose=arguments.verbose)))
        ladder_searches.append(("13 meaning + meaning-link walk", MeaningLinkSearch(
            graph, verbose=arguments.verbose, use_name_links=False)))
        ladder_searches.append(("14 meaning + meaning/name walk", MeaningLinkSearch(
            graph, verbose=arguments.verbose, use_name_links=True)))

    # Rung 15 (only with --beam-rung): LLM-guided beam over the note graph
    # (Think-on-Graph style). Costs config.BEAM_STEPS model calls per question.
    if arguments.beam_rung:
        ladder_searches.append((f"15 beam over note graph ({arguments.beam_model})", BeamGraphSearch(
            graph, groq_client, model=arguments.beam_model, verbose=arguments.verbose)))

    return ladder_searches


def time_gap_group(time_gap_days):
    """Put a time gap (days between the evidence and the question) into one of three groups.

    Used only when a question has the key "time_gap_days" (for example LoCoMo-Plus).

    Args:
        time_gap_days (int): Days between the evidence and the question.

    Returns:
        str: "0-30 days", "31-90 days" or "91+ days".

    Example:
        time_gap_group(60)  # -> "31-90 days"
    """
    if time_gap_days <= 30:
        return "0-30 days"
    if time_gap_days <= 90:
        return "31-90 days"
    return "91+ days"


def choose_recent_turns(turns, number_of_turns):
    """The "no search" reference rung: read only the last turns of the conversation.

    This is what a plain chat model with a short memory sees. If the evidence
    is among these turns, any method finds it for free.

    Args:
        turns (list of dict): The conversation's turns.
        number_of_turns (int): How many of the last turns are read.

    Returns:
        dict: The keys TurnScorer.choose_turns gives that the ladder uses:
            opened_turns (empty: nothing is opened by a search), read_turns, read_tokens.

    Example:
        choose_recent_turns(turns, 55)["read_turns"]  # -> [574, 575, ..., 628]
    """
    recent_turns = turns[-number_of_turns:]

    read_turns = []
    read_tokens = 0
    for turn in recent_turns:
        read_turns.append(turn["turn_number"])
        # Same estimate as TurnScorer: about 4 characters per token.
        read_tokens = read_tokens + len(str(turn["text"])) // 4 + 1

    return {"opened_turns": [], "read_turns": read_turns, "read_tokens": read_tokens}


def make_ladder_row(question, search_result, turn_choice):
    """One ladder row: what one search found for one question.

    Besides the Stage 5 measures, it splits a read hit into two kinds:
        opened_hit      - an evidence turn was itself OPENED (the search really
                          pointed at it)
        window_only_hit - the evidence was read only because it sits next to an
                          opened turn (luck of the surrounding-turns window)

    Args:
        question (dict): The question (needs question_id, question_type,
            evidence_turn_numbers; time_gap_days is used if present).
        search_result (dict): From any search (needs picked_notes).
        turn_choice (dict): From TurnScorer.choose_turns or choose_recent_turns.

    Returns:
        dict: The row.

    Example:
        row = make_ladder_row(question, search_result, turn_choice)
        # row["any_hit"] -> True, row["opened_hit"] -> False, row["window_only_hit"] -> True
    """
    evidence_check = check_evidence(question, search_result, turn_choice)

    # Was an evidence turn itself opened?
    opened_hit = False
    for evidence_turn in question["evidence_turn_numbers"]:
        if evidence_turn in turn_choice["opened_turns"]:
            opened_hit = True

    window_only_hit = evidence_check["any_hit"] and not opened_hit

    row = {
        "question_id": question["question_id"],
        "question_type": question["question_type"],
        "note_turns_hit": evidence_check["note_turns_hit"],
        "opened_hit": opened_hit,
        "any_hit": evidence_check["any_hit"],
        "window_only_hit": window_only_hit,
        "hit_share": evidence_check["hit_share"],
        "opened_turns": len(turn_choice["opened_turns"]),
        "read_turns": len(turn_choice["read_turns"]),
        "read_tokens": turn_choice["read_tokens"],
    }

    # Group by time gap only when the data gives one.
    if "time_gap_days" in question:
        row["time_gap_group"] = time_gap_group(question["time_gap_days"])
    return row


def average_ladder_rows(rows):
    """Average the ladder rows of one rung: the Stage 5 measures plus opened and window-only hits.

    Args:
        rows (list of dict): Rows from make_ladder_row. Not empty.

    Returns:
        dict: The keys of average_search_rows, plus opened_hit_rate and window_only_hit_rate.
    """
    averages = average_search_rows(rows)

    opened_hits = 0
    window_only_hits = 0
    for row in rows:
        if row["opened_hit"]:
            opened_hits = opened_hits + 1
        if row["window_only_hit"]:
            window_only_hits = window_only_hits + 1

    averages["opened_hit_rate"] = opened_hits / len(rows)
    averages["window_only_hit_rate"] = window_only_hits / len(rows)
    return averages


def describe_question_reach(question, graph, word_search, speaker_names):
    """Why can (or can't) a search reach the evidence? Three yes/no checks, the same for every rung.

        question_matches_topic  - a node other than a speaker has all its words in
                                  the question (so word-based graph search has a
                                  real way in, not only the speakers)
        evidence_has_notes      - the evidence turns made at least one note (a note
                                  search can only find evidence that has notes)
        evidence_has_topic      - an evidence note mentions something other than
                                  the speakers (so the graph has a topic node to
                                  walk to, not only the speakers' nodes)

    Args:
        question (dict): The question (needs question, evidence_turn_numbers).
        graph (dict): The graph (nodes, notes).
        word_search (GraphSearch): A word-based GraphSearch on this graph (its
            word matching is reused).
        speaker_names (list of str): The speakers.

    Returns:
        dict: question_id and the three checks (bool).

    Example:
        describe_question_reach(question, graph, GraphSearch(graph), ["Joanna", "Nate"])
        # -> {"question_id": "...", "question_matches_topic": False, "evidence_has_notes": True, "evidence_has_topic": False}
    """
    # The speakers' node keys (small letters, single spaces, as in GraphBuilder).
    speaker_node_keys = []
    for speaker_name in speaker_names:
        speaker_node_keys.append(" ".join(str(speaker_name).split()).lower())

    # Check 1: does the question's wording match a node that is not a speaker?
    question_matches_topic = False
    word_start_nodes = word_search._find_start_nodes(question["question"])
    for node_key in word_start_nodes:
        if node_key not in speaker_node_keys:
            question_matches_topic = True

    # Checks 2 and 3: the notes made from the evidence turns.
    evidence_has_notes = False
    evidence_has_topic = False
    for note in graph["notes"]:
        if note["turn_number"] not in question["evidence_turn_numbers"]:
            continue
        evidence_has_notes = True
        for mention in note["mentions"]:
            mention_key = " ".join(str(mention).split()).lower()
            if mention_key not in speaker_node_keys:
                evidence_has_topic = True

    return {
        "question_id": question["question_id"],
        "question_matches_topic": question_matches_topic,
        "evidence_has_notes": evidence_has_notes,
        "evidence_has_topic": evidence_has_topic,
    }


def print_reach_summary(reach_rows):
    """Print the share of questions passing each reach check (see describe_question_reach).

    Args:
        reach_rows (list of dict): One row per question. Not empty.

    Returns:
        dict: {check name: share from 0 to 1}, for saving.
    """
    check_names = ["question_matches_topic", "evidence_has_notes", "evidence_has_topic"]
    check_texts = {
        "question_matches_topic": "question's words match a topic node (not only the speakers)",
        "evidence_has_notes": "evidence turns made at least one note",
        "evidence_has_topic": "evidence notes mention a topic (not only the speakers)",
    }

    reach_summary = {}
    print()
    print("  Can the evidence be reached? (same for every rung)")
    for check_name in check_names:
        number_passing = 0
        for reach_row in reach_rows:
            if reach_row[check_name]:
                number_passing = number_passing + 1
        share = number_passing / len(reach_rows)
        reach_summary[check_name] = share
        print(f"    {share * 100:>5.1f}%  {check_texts[check_name]}")
    return reach_summary


def print_ladder_group_table(rows_per_rung, rung_names, group_key, title):
    """Print the read hit of every rung for each group (question type or time gap).

    Args:
        rows_per_rung (dict): {rung name: list of rows}.
        rung_names (list of str): The rungs, in table order.
        group_key (str): A row key, for example "question_type" or "time_gap_group".
        title (str): The line printed above the table.

    Returns:
        dict: {group: {rung name: read hit rate}}, for saving.
    """
    groups = []
    for row in rows_per_rung[rung_names[0]]:
        group = str(row[group_key])
        if group not in groups:
            groups.append(group)
    groups.sort()

    print()
    print(f"  {title} (columns = rung numbers above):")
    header = f"    {'Group':<20} {'Questions':>9}"
    for rung_name in rung_names:
        rung_number = rung_name.split(" ")[0]
        header = header + f" {rung_number:>6}"
    print(header)
    print(f"    {'-' * 20} {'-' * 9}" + f" {'-' * 6}" * len(rung_names))

    table = {}
    for group in groups:
        table[group] = {}
        line = ""
        number_of_questions = 0
        for rung_name in rung_names:
            group_rows = []
            for row in rows_per_rung[rung_name]:
                if str(row[group_key]) == group:
                    group_rows.append(row)
            number_of_questions = len(group_rows)
            read_hit_rate = average_search_rows(group_rows)["read_hit_rate"]
            table[group][rung_name] = read_hit_rate
            line = line + f" {read_hit_rate * 100:>5.1f}%"
        print(f"    {shorten(group, 20):<20} {number_of_questions:>9}" + line)
    return table


def run_ladder_on_graphs(graphs_with_questions, number_of_graphs, results_file_name, arguments, groq_client=None):
    """The search ladder on any data: every rung, every question; one table of hit rates (no Groq calls).

    Works for one graph with many questions (a LoCoMo conversation) and for many
    graphs with one question each (LoCoMo-Plus samples) in the same way.

    Rung 0 reads only the last turns (no search), as a reference. The turn
    choice and window are the same for every rung (--turn-choice, --window),
    so only the search changes.

    Args:
        graphs_with_questions (iterable of tuple): (graph, turns, questions) per graph.
            Can be a list or a generator (graphs made one at a time, to save memory).
        number_of_graphs (int): How many tuples there are (for the progress bar).
        results_file_name (str): Used in the result file name.
        arguments (argparse.Namespace): The terminal settings.
        groq_client (GroqClient or None): Needed only for the beam rung (--beam-rung).

    Returns:
        None. The tables are printed and saved.
    """
    recent_turn_count = arguments.max_opened_turns * (2 * arguments.window + 1)
    recent_rung_name = f"0 last {recent_turn_count} turns (no search)"
    print(
        f"  Settings: graph note scoring {arguments.note_scoring} | turns {arguments.turn_choice}, window {arguments.window}, "
        f"{arguments.max_opened_turns} opened | note budget {config.SEARCH_NOTES_TOKEN_BUDGET} tokens "
        f"| meaning rungs: {'off' if arguments.skip_meaning else config.EMBEDDING_MODEL_NAME}"
    )

    rows_per_rung = {recent_rung_name: []}
    rung_names = [recent_rung_name]
    reach_rows = []

    # Step 1: every graph, every question, every rung.
    show_graph_bar = number_of_graphs > 1
    for graph, turns, questions in tqdm(graphs_with_questions, total=number_of_graphs, desc="  Graphs", unit="graph", disable=not show_graph_bar):
        speaker_names = find_speaker_names(turns)
        turn_scorer = make_turn_scorer(graph, turns, arguments.turn_choice, arguments.window, arguments)
        ladder_searches = make_ladder_searches(graph, arguments, groq_client)
        word_search = GraphSearch(graph, note_scoring=arguments.note_scoring)

        for rung_name, search_object in ladder_searches:
            if rung_name not in rows_per_rung:
                rows_per_rung[rung_name] = []
                rung_names.append(rung_name)

        show_question_bar = len(questions) > 1
        for question in tqdm(questions, desc="  Questions", unit="question", disable=not show_question_bar):
            reach_rows.append(describe_question_reach(question, graph, word_search, speaker_names))

            # Rung 0: no search, only the last turns.
            recent_choice = choose_recent_turns(turns, recent_turn_count)
            rows_per_rung[recent_rung_name].append(make_ladder_row(question, {"picked_notes": []}, recent_choice))

            # Rungs 1 and up: the searches.
            for rung_name, search_object in ladder_searches:
                search_result = search_object.search(question["question"], speaker_names)
                turn_choice = turn_scorer.choose_turns(search_result["picked_notes"])
                rows_per_rung[rung_name].append(make_ladder_row(question, search_result, turn_choice))

    if len(reach_rows) == 0:
        print("  No questions to search.")
        return

    # Step 2: why the evidence can or cannot be reached.
    reach_summary = print_reach_summary(reach_rows)

    # Step 3: the main table.
    #   Note hit    - a picked note comes from an evidence turn
    #   Opened hit  - an evidence turn itself was opened
    #   Read hit    - an evidence turn was read (opened, or inside the window)
    #   Window only - read ONLY thanks to the window (Read hit - Opened hit)
    print()
    print(f"  Questions: {len(reach_rows)}")
    print(f"    {'Search':<34} {'Note hit':>9} {'Opened':>8} {'Read hit':>9} {'Window':>8} {'Read':>6} {'Tokens':>7}")
    print(f"    {'-' * 34} {'-' * 9} {'-' * 8} {'-' * 9} {'-' * 8} {'-' * 6} {'-' * 7}")
    table_rows = []
    for rung_name in rung_names:
        averages = average_ladder_rows(rows_per_rung[rung_name])
        averages["search"] = rung_name
        table_rows.append(averages)
        print(
            f"    {rung_name:<34} {averages['note_hit_rate'] * 100:>8.1f}% {averages['opened_hit_rate'] * 100:>7.1f}% "
            f"{averages['read_hit_rate'] * 100:>8.1f}% {averages['window_only_hit_rate'] * 100:>7.1f}% "
            f"{averages['average_read_turns']:>6.1f} {averages['average_read_tokens']:>7.0f}"
        )
    print("    (Opened = the search pointed at the evidence turn; Window = read only because it sits next to an opened turn)")

    # Step 4: by question type, and by time gap if the data gives one.
    by_type_table = print_ladder_group_table(rows_per_rung, rung_names, "question_type", "Read hit by question type")
    by_gap_table = None
    if "time_gap_group" in rows_per_rung[recent_rung_name][0]:
        by_gap_table = print_ladder_group_table(rows_per_rung, rung_names, "time_gap_group", "Read hit by time gap")

    # Step 5: save the tables and every row (for checks by hand).
    # The file name carries the settings that change the result, so runs do not overwrite each other.
    # Example: ladder_locomo_plus_dev_lift_note_order_window0_opened25_all-MiniLM-L6-v2.json
    if arguments.skip_meaning:
        embedding_short_name = "no-meaning"
    else:
        embedding_short_name = config.EMBEDDING_MODEL_NAME.split("/")[-1]
    beam_text = ""
    if arguments.beam_rung:
        beam_text = f"_beam-{arguments.beam_model}"
    results_path = config.GRAPH_RESULTS_FOLDER / (
        f"ladder_{results_file_name}_{arguments.note_scoring}_{arguments.turn_choice}_window{arguments.window}"
        f"_opened{arguments.max_opened_turns}_{embedding_short_name}{beam_text}.json"
    )
    save_json_file(results_path, {
        "settings": {
            "note_scoring": arguments.note_scoring,
            "turn_choice": arguments.turn_choice,
            "window": arguments.window,
            "max_opened_turns": arguments.max_opened_turns,
            "notes_token_budget": config.SEARCH_NOTES_TOKEN_BUDGET,
            "recent_turns_read": recent_turn_count,
            "embedding_model": None if arguments.skip_meaning else config.EMBEDDING_MODEL_NAME,
            "meaning_start_nodes": config.MEANING_START_NODES,
            "meaning_start_minimum_similarity": config.MEANING_START_MINIMUM_SIMILARITY,
        },
        "number_of_questions": len(reach_rows),
        "reach_summary": reach_summary,
        "table": table_rows,
        "read_hit_by_type": by_type_table,
        "read_hit_by_time_gap": by_gap_table,
        "reach_rows": reach_rows,
        "rows": rows_per_rung,
    })
    print()
    print(f"  Saved: {config.show_path(results_path)}")


def run_ladder_part(graph, turns, questions, results_file_name, arguments, groq_client=None):
    """Part 8: the search ladder on one saved graph (Stage 5 result, with the Stage 5b rungs and checks).

    Args:
        graph (dict): The saved graph.
        turns (list of dict): The turns the graph was built from.
        questions (list of dict or None): The source's questions.
        results_file_name (str): Used in the result file name.
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. The tables are printed and saved.

    Example:
        run_ladder_part(graph, turns, conversation["questions"], "locomo_conversation1_629turns", arguments)
    """
    print_title("Part 8: search comparison ladder (Stage 5)")
    print(f"  Graph: {len(graph['nodes'])} nodes, {len(graph['links'])} links, {len(graph['notes'])} notes")

    if questions is None:
        print("  No questions for this source.")
        return

    # The questions that can be scored (evidence known, inside the graph's turns).
    kept_questions, skipped_counts = choose_search_questions(questions, turns, arguments.questions)
    print(f"  Questions: {len(kept_questions)} searched")
    if len(kept_questions) == 0:
        return

    run_ladder_on_graphs([(graph, turns, kept_questions)], 1, results_file_name, arguments, groq_client)


# ------------------------------------------------------------------
# Part 9: the answer test (Stage 6, 2 model calls per question per run)
# ------------------------------------------------------------------
def run_answer_part(groq_client, graph, turns, questions, results_file_name, arguments):
    """Part 9: answer and judge every question, --runs times, and print the accuracy (Stage 6 result).

    Each run is saved in its own file and can be stopped and resumed. The
    final table shows every run and their average.

    Args:
        groq_client (GroqClient): The shared Groq client.
        graph (dict): The saved graph.
        turns (list of dict): The turns the graph was built from.
        questions (list of dict or None): The source's questions.
        results_file_name (str): Used in the result file names.
        arguments (argparse.Namespace): The terminal settings (note_scoring,
            turn_choice, window, max_opened_turns, no_link_weights, answer_model,
            runs, questions, fresh, verbose).

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (finished
            questions are saved; rerun the same command to continue).

    Example:
        run_answer_part(groq_client, graph, turns, conversation["questions"], "locomo_conversation1_629turns", arguments)
    """
    print_title("Part 9: answer test (Stage 6)")

    if questions is None or len(questions) == 0:
        print("  No questions for this source.")
        return

    # Step 1: which questions (0 = all).
    test_questions = questions
    if arguments.questions > 0:
        test_questions = questions[:arguments.questions]

    settings = {
        "search": arguments.search,
        "note_scoring": arguments.note_scoring,
        "turn_choice": arguments.turn_choice,
        "window": arguments.window,
        "max_opened_turns": arguments.max_opened_turns,
        "use_link_weights": not arguments.no_link_weights,
        "answer_model": arguments.answer_model,
    }
    print(
        f"  Graph: {len(graph['nodes'])} nodes, {len(graph['links'])} links, {len(graph['notes'])} notes "
        f"| questions: {len(test_questions)} | runs: {arguments.runs}"
    )
    print(
        f"  Settings: search {settings['search']} | note scoring {settings['note_scoring']} | turns {settings['turn_choice']}, window {settings['window']} "
        f"| answer model {settings['answer_model']} | judge {config.JUDGE_MODEL_NAME}"
    )

    answer_tester = AnswerTester(groq_client, graph, turns, settings, verbose=arguments.verbose)
    settings_text = (
        f"{settings['search']}_{settings['note_scoring']}_{settings['turn_choice']}_"
        f"window{settings['window']}_{settings['answer_model']}"
    )

    # Step 2: each run (saved and resumable).
    summaries = []
    for run_number in range(1, arguments.runs + 1):
        results_path = config.GRAPH_RESULTS_FOLDER / f"answers_{results_file_name}_{settings_text}_run{run_number}.json"
        print()
        print(f"  Run {run_number} of {arguments.runs} -> {config.show_path(results_path)}")

        if arguments.fresh and results_path.exists():
            results_path.unlink()
            print("  (--fresh: the saved answers of this run were deleted)")

        records = answer_tester.answer_all(test_questions, results_path)
        summary = answer_tester.summarize(records)
        summaries.append(summary)
        print(f"  Run {run_number}: accuracy {summary['accuracy'] * 100:.1f}% on {summary['number_of_questions']} questions")

    # Step 3: the result table.
    print_answer_summary(summaries)

    summary_path = config.GRAPH_RESULTS_FOLDER / f"answers_{results_file_name}_{settings_text}_summary.json"
    save_json_file(summary_path, {"settings": settings, "runs": summaries})
    print()
    print(f"  Saved: {config.show_path(summary_path)}")
    groq_client.print_usage_summary()


def print_answer_summary(summaries):
    """Print the Stage 6 result: accuracy per run and on average, by type, and by evidence.

    Args:
        summaries (list of dict): One summary per run (from AnswerTester.summarize).

    Returns:
        None.

    Example:
        print_answer_summary(summaries)
    """
    number_of_runs = len(summaries)

    def average_of(values):
        """Average of a list of numbers (0 if empty)."""
        if len(values) == 0:
            return 0.0
        return sum(values) / len(values)

    print()
    print("  Result (accuracy judged by the judge model):")
    run_headers = ""
    for run_number in range(1, number_of_runs + 1):
        run_headers = run_headers + f" {'Run ' + str(run_number):>8}"
    print(f"    {'':<28} {'Questions':>9}{run_headers} {'Average':>8}")
    print(f"    {'-' * 28} {'-' * 9}" + f" {'-' * 8}" * (number_of_runs + 1))

    # Overall.
    accuracies = []
    line = ""
    for summary in summaries:
        accuracies.append(summary["accuracy"])
        line = line + f" {summary['accuracy'] * 100:>7.1f}%"
    print(f"    {'All questions':<28} {summaries[0]['number_of_questions']:>9}{line} {average_of(accuracies) * 100:>7.1f}%")

    # By type.
    for question_type in summaries[0]["by_type"]:
        accuracies = []
        line = ""
        for summary in summaries:
            type_accuracy = summary["by_type"].get(question_type, {"accuracy": 0.0})["accuracy"]
            accuracies.append(type_accuracy)
            line = line + f" {type_accuracy * 100:>7.1f}%"
        number_of_questions = summaries[0]["by_type"][question_type]["questions"]
        print(f"    {shorten('  ' + question_type, 28):<28} {number_of_questions:>9}{line} {average_of(accuracies) * 100:>7.1f}%")

    # With and without the evidence read.
    for key, label in [("with_evidence_read", "Evidence turn was read"), ("without_evidence_read", "Evidence turn not read")]:
        accuracies = []
        line = ""
        for summary in summaries:
            accuracies.append(summary[key]["accuracy"])
            line = line + f" {summary[key]['accuracy'] * 100:>7.1f}%"
        print(f"    {label:<28} {summaries[0][key]['questions']:>9}{line} {average_of(accuracies) * 100:>7.1f}%")

    # Size and time, averaged over the runs.
    tokens_per_run = []
    seconds_per_run = []
    unclear = 0
    for summary in summaries:
        tokens_per_run.append(summary["average_input_tokens"])
        seconds_per_run.append(summary["average_seconds"])
        unclear = unclear + summary["unclear_verdicts"]
    average_tokens = average_of(tokens_per_run)
    average_seconds = average_of(seconds_per_run)
    print()
    print(f"    Answer input: about {average_tokens:.0f} tokens per question | {average_seconds:.1f} s per question | unclear judge replies: {unclear}")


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


def run_pipeline(groq_client, turns, notes_file_name, results_file_name, arguments, start_fresh_notes, expected_replacements, questions=None):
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
        questions (list of dict or None): The questions, used only by Part 6
            (search). Default: None.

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

    # Parts 6 to 9 (search, ask, ladder, answer) work only on a saved graph.
    if arguments.part in ["search", "ask", "ladder", "answer"]:
        if not graph_path.exists():
            print(f"No saved graph at {config.show_path(graph_path)}.")
            print("Build it first with the same --source, --conversation-index and --turns, and --part graph.")
            return
        graph = GraphBuilder(verbose=arguments.verbose).load_graph(graph_path)
        print(f"Using the saved graph from {config.show_path(graph_path)}")
        if arguments.part == "search":
            run_search_part(graph, turns, questions, results_file_name, arguments)
        elif arguments.part == "ask":
            run_ask_part(groq_client, graph, turns, questions, results_file_name, arguments)
        elif arguments.part == "ladder":
            run_ladder_part(graph, turns, questions, results_file_name, arguments, groq_client)
        else:
            run_answer_part(groq_client, graph, turns, questions, results_file_name, arguments)
        return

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
    run_pipeline(groq_client, turns, "sample", "sample", arguments, True, EXPECTED_REPLACEMENTS, make_sample_questions())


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
        conversation["questions"],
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
        conversation["questions"],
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
# Source 5: LoCoMo-Plus (Stage 5b) - old cue, new trigger with no shared words
# ------------------------------------------------------------------
def find_base_checked_notes_path(base_conversation_id, arguments):
    """Find the saved checked notes of the LoCoMo-Plus base conversation (conv-42).

    The file name follows run_locomo: the conversation's index in the LoCoMo
    development split and its number of turns.

    Args:
        base_conversation_id (str): For example "conv-42".
        arguments (argparse.Namespace): The terminal settings (compare_with, outdated_model).

    Returns:
        tuple: (path of the checked notes, the base conversation's index in the
            LoCoMo development split).

    Raises:
        ValueError: If the base conversation is not in the LoCoMo development split.

    Example:
        find_base_checked_notes_path("conv-42", arguments)
        # -> (results/graph/checked_notes_locomo_conversation1_629turns_shared_mentions_helper.json, 1)
    """
    dev_conversations = load_split("locomo", "dev")

    for conversation_index, conversation in enumerate(dev_conversations):
        if conversation["conversation_id"] != base_conversation_id:
            continue

        number_of_turns = len(conversation["turns"])
        results_file_name = f"locomo_conversation{conversation_index}_{number_of_turns}turns"
        checked_path = config.GRAPH_RESULTS_FOLDER / (
            f"checked_notes_{results_file_name}_{arguments.compare_with}_{arguments.outdated_model}.json"
        )
        return checked_path, conversation_index

    raise ValueError(f"{base_conversation_id} is not in the LoCoMo development split.")


def make_locomo_plus_graphs(conversations, memory, cue_notes_by_id, arguments):
    """Make each LoCoMo-Plus sample's graph, one at a time, for the ladder.

    This is a "generator": each time the ladder asks for the next sample, the
    sample's graph is built and handed over (with "yield"), so the 200 graphs
    never sit in memory together.

    Args:
        conversations (list of dict): The samples whose cue notes are made.
        memory (LocomoPlusMemory): Builds each sample's notes.
        cue_notes_by_id (dict): {sample id: cue notes}.
        arguments (argparse.Namespace): The graph settings (link_weight_counts,
            half_life_days, old_note_factor).

    Yields:
        tuple: (graph, turns, questions) for one sample.
    """
    graph_builder = GraphBuilder(
        verbose=False,
        link_weight_counts=arguments.link_weight_counts,
        fade_half_life_days=arguments.half_life_days,
        old_note_factor=arguments.old_note_factor,
    )

    for conversation in conversations:
        cue_notes = cue_notes_by_id[conversation["conversation_id"]]
        notes = memory.build_notes(conversation, cue_notes)
        graph = graph_builder.build_graph(notes)
        yield graph, conversation["turns"], conversation["questions"]


def run_locomo_plus_ladder_part(conversations, memory, cue_notes_by_id, arguments, groq_client=None):
    """The ladder on LoCoMo-Plus: does each search reach the old cue? (no Groq calls)

    Each sample has its own graph (base notes moved + its cue notes); the
    ladder itself is the same one every source uses (run_ladder_on_graphs).

    Args:
        conversations (list of dict): The LoCoMo-Plus samples of the split.
        memory (LocomoPlusMemory): Builds each sample's notes.
        cue_notes_by_id (dict): {sample id: cue notes} (from --part notes).
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. The tables are printed and saved.
    """
    print_title("Stage 5b ladder: does the search reach the old cue? (LoCoMo-Plus)")

    # Only samples whose cue notes are made.
    ready_conversations = []
    for conversation in conversations:
        if conversation["conversation_id"] in cue_notes_by_id:
            ready_conversations.append(conversation)
    number_missing = len(conversations) - len(ready_conversations)
    print(f"  Samples: {len(ready_conversations)} ready | {number_missing} without cue notes (run --part notes first)")
    if len(ready_conversations) == 0:
        return

    graphs_with_questions = make_locomo_plus_graphs(ready_conversations, memory, cue_notes_by_id, arguments)
    run_ladder_on_graphs(graphs_with_questions, len(ready_conversations), f"locomo_plus_{arguments.split}", arguments, groq_client)


def make_locomo_plus_reply_items(conversations, memory, cue_notes_by_id, arguments):
    """Make (question, graph, turns) for each LoCoMo-Plus sample, one at a time, for the reply test.

    A "generator" (see make_locomo_plus_graphs): each sample's graph is built
    only when the reply test asks for it.

    Args:
        conversations (list of dict): The samples whose cue notes are made.
        memory (LocomoPlusMemory): Builds each sample's notes.
        cue_notes_by_id (dict): {sample id: cue notes}.
        arguments (argparse.Namespace): The graph settings.

    Yields:
        tuple: (question, graph, turns) for one sample.
    """
    for graph, turns, questions in make_locomo_plus_graphs(conversations, memory, cue_notes_by_id, arguments):
        for question in questions:
            yield question, graph, turns


def print_reply_summary(summaries, reply_context):
    """Print the reply test result: "used" rate per run and on average, by stage and by type.

    Args:
        summaries (list of dict): One summary per run (from ReplyTester.summarize).
        reply_context (str): Which memory the replying model got.

    Returns:
        None.
    """
    def average_of(values):
        """Average of a list of numbers (0 if empty)."""
        if len(values) == 0:
            return 0.0
        return sum(values) / len(values)

    print()
    print(f"  Result (memory given to the replying model: {reply_context})")
    print(f"    {'Run':<8} {'Questions':>9} {'Found':>7} {'Opened':>7} {'Picked':>7} {'Used':>7} {'Used if opened':>15} {'Used if not':>12}")
    print(f"    {'-' * 8} {'-' * 9} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 7} {'-' * 15} {'-' * 12}")

    for run_number, summary in enumerate(summaries, start=1):
        opened_part = summary["used_when_opened"]
        not_opened_part = summary["used_when_not_opened"]
        print(
            f"    {'run ' + str(run_number):<8} {summary['number_of_questions']:>9} {summary['found_rate'] * 100:>6.1f}% "
            f"{summary['opened_rate'] * 100:>6.1f}% {summary.get('picked_rate', 0.0) * 100:>6.1f}% {summary['used_rate'] * 100:>6.1f}% "
            f"{opened_part['used_rate'] * 100:>6.1f}% (n={opened_part['questions']:<3}) "
            f"{not_opened_part['used_rate'] * 100:>5.1f}% (n={not_opened_part['questions']})"
        )

    used_rates = []
    for summary in summaries:
        used_rates.append(summary["used_rate"])
    print(f"    Average 'used' over {len(summaries)} run(s): {average_of(used_rates) * 100:.1f}%")

    # By relation (question) type, last run.
    print()
    print("  Used by question type (last run):")
    for question_type, type_part in summaries[-1]["by_type"].items():
        print(f"    {question_type:<14} {type_part['used_rate'] * 100:>6.1f}%  ({type_part['questions']} questions)")
    if summaries[-1]["unclear_verdicts"] > 0:
        print(f"  Unclear judge verdicts (last run): {summaries[-1]['unclear_verdicts']}")


def run_locomo_plus_reply_part(groq_client, conversations, memory, cue_notes_by_id, arguments):
    """Reply test on LoCoMo-Plus: reply to each trigger from memory, judge whether the cue is used (2 calls per sample).

    Args:
        groq_client (GroqClient): The shared Groq client.
        conversations (list of dict): The samples of the split.
        memory (LocomoPlusMemory): Builds each sample's notes.
        cue_notes_by_id (dict): {sample id: cue notes}.
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. Everything is printed and saved.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (finished
            samples are saved; rerun the same command to continue).
    """
    print_title("Stage 6b: reply test - does the reply use the old cue? (LoCoMo-Plus)")

    ready_conversations = []
    for conversation in conversations:
        if conversation["conversation_id"] in cue_notes_by_id:
            ready_conversations.append(conversation)
    if len(ready_conversations) == 0:
        print("  No samples with cue notes (run --part notes first).")
        return

    settings = {
        "reply_context": arguments.reply_context,
        "search": arguments.search,
        "note_scoring": arguments.note_scoring,
        "turn_choice": arguments.turn_choice,
        "window": arguments.window,
        "max_opened_turns": arguments.max_opened_turns,
        "use_link_weights": not arguments.no_link_weights,
        "answer_model": arguments.answer_model,
        "embedding_model": config.EMBEDDING_MODEL_NAME,
    }
    # Added only when switched on, so files made before this option still match their settings.
    if arguments.search == "beam":
        settings["beam_model"] = arguments.beam_model
    if arguments.recall_step:
        settings["recall_step"] = True
    if arguments.rerank_step:
        settings["rerank_step"] = True
        # Added only when not the default, so earlier files still match their settings.
        if arguments.rerank_model != "helper":
            settings["rerank_model"] = arguments.rerank_model
    print(
        f"  Samples: {len(ready_conversations)} | runs: {arguments.runs} | memory: {settings['reply_context']} "
        f"| search {settings['search']}, {settings['max_opened_turns']} opened, window {settings['window']} "
        f"| reply model {settings['answer_model']} | judge {config.JUDGE_MODEL_NAME} "
        f"| re-rank step: {arguments.rerank_model if arguments.rerank_step else 'off'} | recall step: {'on' if arguments.recall_step else 'off'}"
    )

    # The file name carries the settings that change the result.
    if settings["reply_context"] == "search":
        settings_text = (
            f"search-{settings['search']}_opened{settings['max_opened_turns']}_window{settings['window']}_"
            f"{config.EMBEDDING_MODEL_NAME.split('/')[-1]}_{settings['answer_model']}"
        )
    else:
        settings_text = f"{settings['reply_context']}_opened{settings['max_opened_turns']}_window{settings['window']}_{settings['answer_model']}"

    reply_tester = ReplyTester(groq_client, settings, verbose=arguments.verbose, judge_prompt=arguments.judge_prompt)
    print(f"  Judge prompt: {arguments.judge_prompt}")

    # Loose-judge files keep their first names; strict-judge files add "_judge-strict".
    # A strict run reuses the replies of the loose run with the same settings (judge only).
    if settings["reply_context"] == "search" and arguments.search == "beam":
        settings_text = settings_text + f"-{arguments.beam_model}"
    if arguments.rerank_step:
        settings_text = settings_text + "_rerank"
        if arguments.rerank_model != "helper":
            settings_text = settings_text + f"-{arguments.rerank_model}"
    if arguments.recall_step:
        settings_text = settings_text + "_recall"

    judge_text = ""
    if arguments.judge_prompt == "strict":
        judge_text = "_judge-strict"

    summaries = []
    for run_number in range(1, arguments.runs + 1):
        results_path = config.GRAPH_RESULTS_FOLDER / f"replies_locomo_plus_{arguments.split}_{settings_text}{judge_text}_run{run_number}.json"
        loose_results_path = config.GRAPH_RESULTS_FOLDER / f"replies_locomo_plus_{arguments.split}_{settings_text}_run{run_number}.json"
        print()
        print(f"  Run {run_number} of {arguments.runs} -> {config.show_path(results_path)}")

        if arguments.fresh and results_path.exists():
            results_path.unlink()
            print("  (--fresh: the saved replies of this run were deleted)")

        reuse_replies_path = None
        if arguments.judge_prompt == "strict" and not arguments.fresh:
            reuse_replies_path = loose_results_path

        items = make_locomo_plus_reply_items(ready_conversations, memory, cue_notes_by_id, arguments)
        records = reply_tester.run_all(items, results_path, reuse_replies_path)
        summary = reply_tester.summarize(records)
        summaries.append(summary)
        print(f"  Run {run_number}: used {summary['used_rate'] * 100:.1f}% of {summary['number_of_questions']} samples")

    print_reply_summary(summaries, settings["reply_context"])

    summary_path = config.GRAPH_RESULTS_FOLDER / f"replies_locomo_plus_{arguments.split}_{settings_text}{judge_text}_summary.json"
    save_json_file(summary_path, {"settings": settings, "judge_prompt": arguments.judge_prompt, "runs": summaries})
    print()
    print(f"  Saved: {config.show_path(summary_path)}")
    groq_client.print_usage_summary()


def run_locomo_plus(groq_client, arguments):
    """LoCoMo-Plus (Stage 5b): make the cue notes (--part notes) or run the ladder (--part ladder).

    Needs: the LoCoMo-Plus split (python -m data.load_locomo_plus) and the saved
    checked notes of the base conversation (conv-42, all 629 turns).

    Args:
        groq_client (GroqClient): The shared Groq client (used only by --part notes).
        arguments (argparse.Namespace): The terminal settings (part, split,
            questions, and the graph and search settings).

    Returns:
        None. Everything is printed and saved in results/graph/.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (cue notes made
            so far are saved; rerun the same command to continue).
    """
    if arguments.part not in ["notes", "ladder", "answer"]:
        print("With --source locomo_plus, use --part notes (cue notes, about 2 helper calls per sample), "
              "--part ladder (free) or --part answer (reply test, 2 calls per sample).")
        return

    # Step 1: the samples.
    print(f"Loading the LoCoMo-Plus {arguments.split} split...")
    conversations = load_split("locomo_plus", arguments.split)
    if arguments.questions > 0:
        conversations = conversations[:arguments.questions]
    base_conversation_id = conversations[0]["stitch"]["base_conversation_id"]

    # Step 2: the saved checked notes of the base conversation.
    base_notes_path, base_index = find_base_checked_notes_path(base_conversation_id, arguments)
    if not base_notes_path.exists():
        print(f"No saved checked notes at {config.show_path(base_notes_path)}.")
        print(f"Make them first:  python -m graph.test --source locomo --conversation-index {base_index} --turns 0 --part graph")
        return
    base_notes = load_json_file(base_notes_path, [])
    print(
        f"Source: LoCoMo-Plus {arguments.split} ({len(conversations)} samples) in {base_conversation_id} "
        f"| base notes: {len(base_notes)} from {config.show_path(base_notes_path)} | part: {arguments.part}"
    )

    memory = LocomoPlusMemory(groq_client, base_notes, verbose=arguments.verbose)
    cue_notes_path = config.GRAPH_RESULTS_FOLDER / f"notes_locomo_plus_{arguments.split}_cues.json"

    # Step 3a: cue notes (about 1 helper call per cue turn; saved after every sample).
    if arguments.part == "notes":
        print_title("Stage 5b: cue notes (LoCoMo-Plus)")
        cue_notes_by_id = memory.make_all_cue_notes(conversations, cue_notes_path)

        number_of_notes = 0
        samples_without_notes = 0
        for conversation in conversations:
            cue_notes = cue_notes_by_id.get(conversation["conversation_id"], [])
            number_of_notes = number_of_notes + len(cue_notes)
            if len(cue_notes) == 0:
                samples_without_notes = samples_without_notes + 1

        print()
        print(
            f"  Samples: {len(conversations)} | cue notes: {number_of_notes} | samples whose cue made no notes: "
            f"{samples_without_notes} | helper calls now: {memory.note_extractor.number_of_helper_calls}"
        )
        print(f"  Saved: {config.show_path(cue_notes_path)}")

        # Two examples, to check the notes by eye.
        for conversation in conversations[:2]:
            question = conversation["questions"][0]
            print()
            print(f"  {conversation['conversation_id']} ({question['question_type']}, {question['time_gap']})")
            for cue_line in question["cue_text"].split("\n"):
                print(f"    cue     {cue_line}")
            for cue_note in cue_notes_by_id.get(conversation["conversation_id"], []):
                print(f"    note    {cue_note['text']}  [{', '.join(cue_note['mentions'])}]")
            print(f"    trigger {question['trigger_speaker']}: {question['question']}")
        groq_client.print_usage_summary()
        return

    # Step 3b: the ladder (no model calls), or step 3c: the reply test (2 calls per sample).
    cue_notes_by_id = memory.load_cue_notes(cue_notes_path)
    if arguments.part == "ladder":
        run_locomo_plus_ladder_part(conversations, memory, cue_notes_by_id, arguments, groq_client)
    else:
        run_locomo_plus_reply_part(groq_client, conversations, memory, cue_notes_by_id, arguments)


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
            show_pairs, verbose, and the search settings turn_choice, window,
            max_opened_turns, no_link_weights, search, note_scoring, question, question_index, answer_model, runs.

    Example:
        python -m graph.test --source locomo --turns 40
    """
    parser = argparse.ArgumentParser(description="Phase 3 test: notes -> new or old fact -> graph.")

    # Which data, and which parts.
    parser.add_argument(
        "--source",
        choices=["sample", "locomo", "longmemeval_conversation", "longmemeval", "locomo_plus"],
        default=config.GRAPH_TEST_DEFAULT_SOURCE,
        help=f"sample = 8 hand-written turns with 2 updates; locomo = the first --turns turns of one "
             f"LoCoMo development conversation; longmemeval_conversation = the same for one "
             f"LongMemEval-S development conversation; longmemeval = the knowledge-update development "
             f"questions (Stage 2 result only); locomo_plus = LoCoMo-Plus samples placed in conv-42 "
             f"(Stage 5b; only --part notes and --part ladder). (Default: {config.GRAPH_TEST_DEFAULT_SOURCE})",
    )
    parser.add_argument(
        "--part",
        choices=["all", "notes", "outdated", "graph", "labels", "picture", "search", "ask", "ladder", "answer"],
        default="all",
        help="all = notes, then new or old fact, then graph, then labels, then picture; notes = "
             "Part 1 only; outdated = Part 2 only (on the saved notes); graph = Part 3 only (on the "
             "saved checked notes, no model calls); labels = Part 4 only (on the saved graph); "
             "picture = Part 5 only (HTML page of the saved graph, no model calls); search = Part 6 only "
             "(Stage 4 graph search on the saved graph, no model calls); ask = Part 7 only (type a "
             "question, get the answer, the context and an answer-path picture); ladder = Part 8 only "
             "(Stage 5: every search compared, no model calls); answer = Part 9 only (Stage 6: answer "
             "and judge every question). Not used with "
             "--source longmemeval. (Default: all)",
    )

    # LoCoMo-Plus only.
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default=config.DEFAULT_SPLIT,
        help=f"Only with --source locomo_plus: which split (the test split is for Phase 7). "
             f"(Default: {config.DEFAULT_SPLIT})",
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
        help=f"How many questions to use: knowledge-update questions with --source longmemeval, "
             f"or questions searched with --part search. "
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

    # Stage 4 settings (search, --part search).
    parser.add_argument(
        "--turn-choice",
        choices=TURN_CHOICE_MODES,
        default=config.SEARCH_TURN_CHOICE_MODE,
        help=f"How raw turns are opened after the search: note_order = the turns of the best notes; "
             f"turn_scoring = borrowed idea 1 (share of the turn's notes picked x log of its note "
             f"count). Every mode is compared in the table; this one gets the trace files. "
             f"(Default: {config.SEARCH_TURN_CHOICE_MODE})",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=config.SEARCH_WINDOW_SIZE,
        help=f"Surrounding-turns window for the trace files: turns read before and after each opened "
             f"turn. Windows {config.SEARCH_WINDOW_SIZES_TO_COMPARE} are always compared in the table. "
             f"(Default: {config.SEARCH_WINDOW_SIZE})",
    )
    parser.add_argument(
        "--max-opened-turns",
        type=int,
        default=config.SEARCH_MAX_OPENED_TURNS,
        help=f"The most raw turns opened per question, before the window. "
             f"(Default: {config.SEARCH_MAX_OPENED_TURNS})",
    )
    parser.add_argument(
        "--search",
        choices=SEARCH_KINDS,
        default=config.SEARCH_KIND,
        help=f"Which search finds the notes (--part search, ask, answer): graph = question words -> "
             f"PageRank; keyword = BM25 over the notes; hybrid_seeded = keyword search's best notes give "
             f"extra starting nodes to the graph; hybrid_merged = hybrid_seeded merged with keyword search "
             f"by rank; meaning = meaning-based search over the notes (embeddings); graph_meaning = graph "
             f"search starting from nodes found by words and by meaning; meaning_seeded / meaning_merged = "
             f"the two hybrids with meaning search instead of keyword search; graph_rerank = the name graph "
             f"re-ranks the meaning search's best notes; meaning_links = a walk over notes linked by meaning; "
             f"meaning_and_name_links = the same walk with shared-topic links too; beam = LLM-guided beam over "
             f"the note graph (Think-on-Graph style, model calls). (Default: {config.SEARCH_KIND})",
    )
    parser.add_argument(
        "--note-scoring",
        choices=NOTE_SCORING_CHOICES,
        default=config.SEARCH_NOTE_SCORING,
        help=f"How notes are scored after PageRank: sum = add the node scores (first version); "
             f"skip_speakers = the speakers' nodes add nothing; lift = each node's score divided by its "
             f"usual score, so always-busy nodes stop winning. (Default: {config.SEARCH_NOTE_SCORING})",
    )
    parser.add_argument(
        "--reply-context",
        choices=REPLY_CONTEXT_CHOICES,
        default="search",
        help="Only with --source locomo_plus --part answer: what memory the replying model sees. "
             "search = the memory search (--search, --max-opened-turns, --window); recent = only the "
             "last turns of the chat (a plain chat model); evidence = the cue turns themselves (perfect "
             "memory, the upper limit); none = no memory (the lower limit). (Default: search)",
    )
    parser.add_argument(
        "--recall-step",
        action="store_true",
        help="Only with --source locomo_plus --part answer: before replying, the helper model writes "
             "at most two lines on what from the memory connects to the new message; they are added "
             "to the reply prompt (one more helper call per sample).",
    )
    parser.add_argument(
        "--rerank-step",
        action="store_true",
        help=f"Only with --source locomo_plus --part answer: after the search, the helper model picks "
             f"the opened turns that connect to the new message (at most {config.RERANK_STEP_TOP_TURNS}); "
             f"they are shown first, and the recall step sees only them (one more helper call per sample).",
    )
    parser.add_argument(
        "--beam-rung",
        action="store_true",
        help=f"Only with --part ladder: add rung 15, the LLM-guided beam over the note graph "
             f"(Think-on-Graph style; {config.BEAM_STEPS} model calls per question).",
    )
    parser.add_argument(
        "--beam-model",
        choices=["helper", "main"],
        default=config.BEAM_MODEL,
        help=f"Which model chooses the beam (--beam-rung, or --search beam). helper = gpt-oss-20b; "
             f"main = Qwen 27B. (Default: {config.BEAM_MODEL})",
    )
    parser.add_argument(
        "--rerank-model",
        choices=["helper", "main"],
        default="helper",
        help="Only with --rerank-step: which model picks the connected turns. helper = gpt-oss-20b; "
             "main = Qwen 27B (uses the main model's daily budget). (Default: helper)",
    )
    parser.add_argument(
        "--show-key-messages",
        action="store_true",
        help="Print every API key switch and wait (hidden by default to keep the output short).",
    )
    parser.add_argument(
        "--judge-prompt",
        choices=JUDGE_PROMPT_CHOICES,
        default=config.REPLY_JUDGE_PROMPT,
        help=f"Only with --source locomo_plus --part answer: strict = yes only if the reply uses a "
             f"specific detail of the old cue; loose = the LoCoMo-Plus rule (judged 57% of no-memory "
             f"replies as 'used'). A strict run reuses the replies of the loose run with the same "
             f"settings and only judges again. (Default: {config.REPLY_JUDGE_PROMPT})",
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default=config.EMBEDDING_MODEL_NAME,
        help=f"The embedding model for every meaning-based search (any sentence-transformers model "
             f"name, for example BAAI/bge-base-en-v1.5). Downloaded once on first use. "
             f"(Default: {config.EMBEDDING_MODEL_NAME})",
    )
    parser.add_argument(
        "--skip-meaning",
        action="store_true",
        help="Only with --part ladder: leave out the meaning-based rungs 8 to 14 (for a machine "
             "without sentence-transformers, or a quick run).",
    )
    parser.add_argument(
        "--no-link-weights",
        action="store_true",
        help="Search with every link counting the same (the unweighted graph, for comparison).",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="",
        help='A question you type, for example --question "What is Melanie\'s dog called?". '
             "With --part search: search only this question and print its trace. With --part ask: "
             "answer this question. Not given: --part ask answers benchmark question --question-index.",
    )
    parser.add_argument(
        "--question-index",
        type=int,
        default=0,
        help="Only with --part ask and no --question: which benchmark question of the source to answer "
             "(0 = the first). (Default: 0)",
    )

    parser.add_argument(
        "--answer-model",
        choices=["main", "helper"],
        default=config.MEMORY_ANSWER_MODEL,
        help=f"Only with --part ask: which model answers. main = Qwen 27B, helper = gpt-oss-20b. "
             f"(Default: {config.MEMORY_ANSWER_MODEL})",
    )

    parser.add_argument(
        "--runs",
        type=int,
        default=config.ANSWER_TEST_RUNS,
        help=f"Only with --part answer: how many runs (the plan asks for 3). (Default: {config.ANSWER_TEST_RUNS})",
    )

    # General.
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="locomo: make the notes and the outdated check again (instead of reusing the saved "
             "ones). labels: make every label again. longmemeval: check every question again "
             "(saved notes are still reused). answer: start every run again (saved answers are deleted).",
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

    # The embedding model chosen in the terminal is used by every meaning-based search.
    config.EMBEDDING_MODEL_NAME = arguments.embedding_model

    # Key switches and waits are printed only when asked for (shorter output).
    groq_client = GroqClient(show_messages=arguments.show_key_messages)

    try:
        if arguments.source == "sample":
            run_sample(groq_client, arguments)
        elif arguments.source == "locomo":
            run_locomo(groq_client, arguments)
        elif arguments.source == "longmemeval_conversation":
            run_longmemeval_conversation(groq_client, arguments)
        elif arguments.source == "locomo_plus":
            run_locomo_plus(groq_client, arguments)
        else:
            run_longmemeval(groq_client, arguments)
    except AllKeysUsedUpError as error:
        print()
        print(error)


if __name__ == "__main__":
    main()
