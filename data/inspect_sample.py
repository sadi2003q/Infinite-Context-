"""
Shows what the conversion code does to ONE small sample.

It takes one sample in the ORIGINAL benchmark structure, passes it through the
same conversion code that make_splits.py uses, and prints:
    1. the original sample (raw benchmark format)
    2. the converted sample (our common format)
    3. a table of what changed: where every turn went, and how every question's
       evidence and type were turned into our format

Two kinds of sample:
- hand-written (default): a tiny made-up sample, written by hand in exactly the
  same structure as the real benchmark. Easy to read.
- real (--real): one real example from the downloaded file, cut down to a few
  sessions and turns so it fits on the screen. The structure is not changed.

Run from the project folder:

    python -m data.inspect_sample --benchmark locomo
    python -m data.inspect_sample --benchmark longmemeval_s
    python -m data.inspect_sample --benchmark locomo --real --index 2
    python -m data.inspect_sample --benchmark longmemeval_s --real --save

--save also writes the original and converted sample to results/ so you can
open them in your editor and read the full text.
"""

import argparse
import json

import config
from data.load_locomo import CATEGORY_NAMES
from data.load_locomo import build_turns as build_locomo_turns
from data.load_locomo import convert_one_sample as convert_locomo_sample
from data.load_locomo import read_raw_file as read_locomo_raw_file
from data.load_locomo import split_evidence_ids
from data.load_longmemeval import convert_one_example as convert_longmemeval_example
from data.load_longmemeval import read_raw_file as read_longmemeval_raw_file


# ------------------------------------------------------------------
# Hand-written samples (same structure as the real benchmark files)
# ------------------------------------------------------------------
def make_hand_written_longmemeval_sample():
    """A tiny LongMemEval-S example: 2 sessions, 4 messages, 1 question."""
    sample = {
        "question_id": "sample_q1",
        "question_type": "single-session-user",
        "question": "What breed is my dog?",
        "answer": "A golden retriever",
        "question_date": "2023/05/30 (Tue) 23:40",
        "haystack_session_ids": ["session_a", "session_b"],
        "haystack_dates": ["2023/05/20 (Sat) 10:00", "2023/05/25 (Thu) 18:30"],
        "haystack_sessions": [
            [
                {"role": "user", "content": "Can you suggest a short hike near the city?"},
                {"role": "assistant", "content": "Sure! The river trail is about 5 km and mostly flat."},
            ],
            [
                {"role": "user", "content": "My golden retriever Max keeps pulling on the leash.", "has_answer": True},
                {"role": "assistant", "content": "A front-clip harness and short training sessions can help."},
            ],
        ],
        "answer_session_ids": ["session_b"],
    }
    return sample


def make_hand_written_locomo_sample():
    """A tiny LoCoMo sample: 2 sessions, 5 turns, 3 questions.

    It shows three special cases on purpose:
    - a turn with a shared image (blip_caption)
    - an evidence entry that holds two ids at once ("D1:2; D2:1")
    - an adversarial question (category 5), which is skipped by default
    """
    sample = {
        "sample_id": "sample-conv",
        "conversation": {
            "speaker_a": "Caroline",
            "speaker_b": "Melanie",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Caroline", "dia_id": "D1:1", "text": "Hey Mel! How was your week?"},
                {
                    "speaker": "Melanie",
                    "dia_id": "D1:2",
                    "text": "Busy! I painted a sunrise last weekend.",
                    "img_url": ["https://example.com/sunrise.jpg"],
                    "blip_caption": "a painting of a sunrise over a lake",
                },
                {"speaker": "Caroline", "dia_id": "D1:3", "text": "Lovely! I went to a support group yesterday."},
            ],
            "session_2_date_time": "7:10 pm on 20 May, 2023",
            "session_2": [
                {"speaker": "Caroline", "dia_id": "D2:1", "text": "I am planning to start a painting class too."},
                {"speaker": "Melanie", "dia_id": "D2:2", "text": "That is great, you will love it!"},
            ],
        },
        "qa": [
            {
                "question": "When did Caroline go to the support group?",
                "answer": "7 May 2023",
                "evidence": ["D1:3"],
                "category": 2,
            },
            {
                "question": "What did Melanie paint, and what is Caroline planning?",
                "answer": "A sunrise; a painting class",
                "evidence": ["D1:2; D2:1"],
                "category": 1,
            },
            {
                "question": "What is Melanie's dog called?",
                "adversarial_answer": "Max",
                "evidence": [],
                "category": 5,
            },
        ],
    }
    return sample


# ------------------------------------------------------------------
# Cutting a real sample down (structure stays the same)
# ------------------------------------------------------------------
def cut_down_longmemeval_example(raw_example, max_messages_per_session):
    """Keep the answer sessions plus one other session, each cut to a few messages.

    Messages marked "has_answer" are always kept, so the evidence is never lost.
    """
    answer_session_ids = set(raw_example.get("answer_session_ids", []))
    all_session_ids = raw_example["haystack_session_ids"]

    # Choose which sessions to keep: every answer session, plus the first other one.
    kept_positions = []
    added_other_session = False
    for position, session_id in enumerate(all_session_ids):
        if session_id in answer_session_ids:
            kept_positions.append(position)
        elif not added_other_session:
            kept_positions.append(position)
            added_other_session = True

    # Build the cut-down example with the same keys as the original.
    cut_example = dict(raw_example)
    cut_example["haystack_session_ids"] = []
    cut_example["haystack_dates"] = []
    cut_example["haystack_sessions"] = []

    for position in kept_positions:
        original_messages = raw_example["haystack_sessions"][position]

        kept_messages = []
        for message_index, message in enumerate(original_messages):
            is_early_message = message_index < max_messages_per_session
            is_answer_message = message.get("has_answer") is True
            if is_early_message or is_answer_message:
                kept_messages.append(message)

        cut_example["haystack_session_ids"].append(raw_example["haystack_session_ids"][position])
        cut_example["haystack_dates"].append(raw_example["haystack_dates"][position])
        cut_example["haystack_sessions"].append(kept_messages)

    return cut_example


def cut_down_locomo_sample(raw_sample, max_sessions, max_turns_per_session, max_questions):
    """Keep the first few sessions and turns, and only questions whose evidence is kept.

    One adversarial question (category 5) is also kept, if there is one,
    so you can see that it gets skipped.
    """
    raw_conversation = raw_sample["conversation"]

    # Keep the speaker names.
    cut_conversation = {
        "speaker_a": raw_conversation.get("speaker_a", ""),
        "speaker_b": raw_conversation.get("speaker_b", ""),
    }

    # Keep the first few sessions, each cut to its first few turns.
    kept_dia_ids = set()
    session_number = 1
    kept_session_count = 0
    while kept_session_count < max_sessions:
        session_key = f"session_{session_number}"
        if session_key not in raw_conversation:
            break

        date_key = f"session_{session_number}_date_time"
        kept_turns = raw_conversation[session_key][:max_turns_per_session]

        cut_conversation[date_key] = raw_conversation.get(date_key, "")
        cut_conversation[session_key] = kept_turns
        for turn in kept_turns:
            kept_dia_ids.add(turn.get("dia_id", ""))

        kept_session_count = kept_session_count + 1
        session_number = session_number + 1

    # Keep questions whose evidence is fully inside the kept turns.
    kept_questions = []
    kept_one_adversarial = False
    for raw_qa in raw_sample["qa"]:
        if raw_qa.get("category") == 5:
            if not kept_one_adversarial:
                kept_questions.append(raw_qa)
                kept_one_adversarial = True
            continue

        if len(kept_questions) >= max_questions:
            continue

        evidence_ids = split_evidence_ids(raw_qa.get("evidence", []))
        if len(evidence_ids) == 0:
            continue

        all_evidence_kept = True
        for evidence_id in evidence_ids:
            if evidence_id not in kept_dia_ids:
                all_evidence_kept = False
        if all_evidence_kept:
            kept_questions.append(raw_qa)

    cut_sample = {
        "sample_id": raw_sample["sample_id"],
        "conversation": cut_conversation,
        "qa": kept_questions,
    }
    return cut_sample


# ------------------------------------------------------------------
# Printing
# ------------------------------------------------------------------
def shorten(text, maximum_length):
    """Cut long text and add '...' so it fits on one line."""
    text = str(text).replace("\n", " ")
    if len(text) <= maximum_length:
        return text
    return text[:maximum_length] + "..."


def make_display_copy(value, maximum_text_length):
    """Return a copy of a sample where every long text is shortened (only for printing).

    The sample is made of dictionaries and lists inside each other, so this
    function calls itself for every item inside them.
    """
    if isinstance(value, dict):
        display_dictionary = {}
        for key in value:
            display_dictionary[key] = make_display_copy(value[key], maximum_text_length)
        return display_dictionary

    if isinstance(value, list):
        display_list = []
        for item in value:
            display_list.append(make_display_copy(item, maximum_text_length))
        return display_list

    if isinstance(value, str):
        return shorten(value, maximum_text_length)

    return value


def print_section_title(title):
    """Print a clear section title."""
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def print_as_json(sample, maximum_text_length):
    """Print a sample as indented JSON, with long texts shortened."""
    display_copy = make_display_copy(sample, maximum_text_length)
    print(json.dumps(display_copy, indent=2, ensure_ascii=False))


# ------------------------------------------------------------------
# "What changed" tables
# ------------------------------------------------------------------
def print_longmemeval_changes(raw_example, conversation, maximum_text_length):
    """Show where every LongMemEval message went, and how the question was converted."""
    print()
    print("Turns: original place  ->  new turn number")
    print(f"  {'Original place':<28} {'New turn':>8}  {'Speaker':<10} {'Text changed?':<14} Text")
    print(f"  {'-' * 28} {'-' * 8}  {'-' * 10} {'-' * 14} {'-' * 30}")

    # Count messages inside each session, to know each turn's original position.
    message_index_in_session = {}
    for turn in conversation["turns"]:
        session_number = turn["session_number"]
        if session_number not in message_index_in_session:
            message_index_in_session[session_number] = 0
        message_index = message_index_in_session[session_number]
        message_index_in_session[session_number] = message_index + 1

        original_message = raw_example["haystack_sessions"][session_number][message_index]
        original_place = f"{turn['session_id']}, message {message_index}"
        text_changed = "no" if original_message["content"] == turn["text"] else "YES"

        print(
            f"  {original_place:<28} {turn['turn_number']:>8}  {turn['speaker']:<10} "
            f"{text_changed:<14} {shorten(turn['text'], maximum_text_length)}"
        )

    question = conversation["questions"][0]
    print()
    print("Question:")
    print(f"  Type             : {raw_example['question_type']}  ->  {question['question_type']} (unchanged)")
    print(f"  Abstention?      : question id ends with '_abs'?  ->  {question['is_abstention']}")
    print(f"  Evidence         : messages marked has_answer  ->  turns {question['evidence_turn_numbers']}")
    print(f"  Evidence found by: {question['evidence_source']}")


def print_locomo_changes(raw_sample, conversation, maximum_text_length):
    """Show where every LoCoMo turn went, and how every question was converted."""
    _, dia_id_to_turn_number, _ = build_locomo_turns(raw_sample["conversation"])

    # Reverse the dictionary: turn number -> dia_id.
    turn_number_to_dia_id = {}
    for dia_id in dia_id_to_turn_number:
        turn_number_to_dia_id[dia_id_to_turn_number[dia_id]] = dia_id

    # Find the original turn of every dia_id.
    original_turn_by_dia_id = {}
    for key in raw_sample["conversation"]:
        value = raw_sample["conversation"][key]
        if isinstance(value, list):
            for raw_turn in value:
                original_turn_by_dia_id[raw_turn.get("dia_id", "")] = raw_turn

    print()
    print("Turns: original dia_id  ->  new turn number")
    print(f"  {'dia_id':<8} {'New turn':>8}  {'Speaker':<10} {'Text changed?':<22} Text")
    print(f"  {'-' * 8} {'-' * 8}  {'-' * 10} {'-' * 22} {'-' * 30}")
    for turn in conversation["turns"]:
        dia_id = turn_number_to_dia_id.get(turn["turn_number"], "?")
        original_turn = original_turn_by_dia_id.get(dia_id, {})
        original_text = original_turn.get("text", "")
        if original_text == turn["text"]:
            text_changed = "no"
        elif original_turn.get("blip_caption"):
            text_changed = "YES (image caption)"
        else:
            text_changed = "YES (spaces trimmed)"

        print(
            f"  {dia_id:<8} {turn['turn_number']:>8}  {turn['speaker']:<10} "
            f"{text_changed:<22} {shorten(turn['text'], maximum_text_length)}"
        )

    # Match converted questions back to the original ones by their position (q0, q1, ...).
    converted_by_id = {}
    for question in conversation["questions"]:
        converted_by_id[question["question_id"]] = question

    print()
    print("Questions:")
    for question_index, raw_qa in enumerate(raw_sample["qa"]):
        question_id = f"{raw_sample['sample_id']}_q{question_index}"
        category_number = raw_qa.get("category")
        category_name = CATEGORY_NAMES.get(category_number, "?")

        print(f"  {question_id}: {shorten(raw_qa['question'], maximum_text_length)}")
        if question_id not in converted_by_id:
            print(f"    category {category_number} ({category_name})  ->  SKIPPED (adversarial)")
            continue

        converted_question = converted_by_id[question_id]
        print(f"    Type    : category {category_number}  ->  {converted_question['question_type']}")
        print(f"    Answer  : {shorten(raw_qa.get('answer', ''), maximum_text_length)}")
        print(f"    Evidence: {raw_qa.get('evidence', [])}  ->  turns {converted_question['evidence_turn_numbers']}")


# ------------------------------------------------------------------
# Main steps
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments."""
    parser = argparse.ArgumentParser(
        description="Show one sample before and after conversion to the common format."
    )
    parser.add_argument(
        "--benchmark",
        choices=config.BENCHMARK_NAMES,
        default="locomo",
        help="Which benchmark the sample comes from (default: locomo).",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="Use a real example from the downloaded file (cut down) instead of the hand-written one.",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Which real example to use, counting from 0 (only with --real; default: 0).",
    )
    parser.add_argument(
        "--max-turns-per-session",
        type=int,
        default=4,
        help="With --real: how many turns to keep from each session (default: 4).",
    )
    parser.add_argument(
        "--max-text-length",
        type=int,
        default=90,
        help="Long texts are shortened to this many characters on screen (default: 90).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Also save the original and converted sample as JSON files in results/.",
    )
    return parser.parse_args()


def get_original_sample(arguments):
    """Return the original sample: hand-written, or a cut-down real one."""
    if arguments.benchmark == "longmemeval_s":
        if not arguments.real:
            return make_hand_written_longmemeval_sample()
        raw_examples = read_longmemeval_raw_file(config.LONGMEMEVAL_S_RAW_FILE)
        return cut_down_longmemeval_example(raw_examples[arguments.index], arguments.max_turns_per_session)

    if not arguments.real:
        return make_hand_written_locomo_sample()
    raw_samples = read_locomo_raw_file(config.LOCOMO_RAW_FILE)
    return cut_down_locomo_sample(
        raw_samples[arguments.index],
        max_sessions=2,
        max_turns_per_session=arguments.max_turns_per_session,
        max_questions=3,
    )


def convert_sample(benchmark_name, original_sample):
    """Pass the sample through the same conversion code that make_splits.py uses."""
    if benchmark_name == "longmemeval_s":
        return convert_longmemeval_example(original_sample)

    problem_counts = {"skipped_adversarial_questions": 0, "unknown_evidence_ids": 0}
    return convert_locomo_sample(original_sample, config.LOCOMO_SKIP_ADVERSARIAL, problem_counts)


def save_sample_files(benchmark_name, original_sample, converted_conversation):
    """Save both versions in results/, so they can be read in full in an editor."""
    config.RESULTS_FOLDER.mkdir(parents=True, exist_ok=True)

    original_path = config.RESULTS_FOLDER / f"sample_{benchmark_name}_original.json"
    converted_path = config.RESULTS_FOLDER / f"sample_{benchmark_name}_converted.json"

    with open(original_path, "w", encoding="utf-8") as output_file:
        json.dump(original_sample, output_file, indent=2, ensure_ascii=False)
    with open(converted_path, "w", encoding="utf-8") as output_file:
        json.dump(converted_conversation, output_file, indent=2, ensure_ascii=False)

    print()
    print("Saved:")
    print(f"  {config.show_path(original_path)}")
    print(f"  {config.show_path(converted_path)}")


def main():
    """Build one sample, convert it, and print both versions plus what changed."""
    arguments = parse_arguments()

    if arguments.real:
        source_text = f"real example {arguments.index} (cut down)"
    else:
        source_text = "hand-written sample"

    print("=" * 70)
    print(f"Inspect one sample | benchmark {arguments.benchmark} | {source_text}")
    print("=" * 70)

    # Step 1: get the original sample.
    original_sample = get_original_sample(arguments)

    # Step 2: convert it with the real conversion code.
    converted_conversation = convert_sample(arguments.benchmark, original_sample)

    # Step 3: print both versions.
    print_section_title("1. ORIGINAL  (raw benchmark format)")
    print_as_json(original_sample, arguments.max_text_length)

    print_section_title("2. CONVERTED  (our common format)")
    print_as_json(converted_conversation, arguments.max_text_length)

    # Step 4: print what changed.
    print_section_title("3. WHAT CHANGED")
    if arguments.benchmark == "longmemeval_s":
        print_longmemeval_changes(original_sample, converted_conversation, arguments.max_text_length)
    else:
        print_locomo_changes(original_sample, converted_conversation, arguments.max_text_length)

    # Step 5: save the files if asked.
    if arguments.save:
        save_sample_files(arguments.benchmark, original_sample, converted_conversation)


if __name__ == "__main__":
    main()
