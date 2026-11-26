"""
Turns the raw LoCoMo file into the common format (see benchmark_format.py).

About LoCoMo:
- 10 long conversations between two people, each with many sessions
  and about 200 questions.
- Raw fields we use:
    sample_id
    conversation: speaker_a, speaker_b, session_1, session_1_date_time, session_2, ...
        each turn: speaker, dia_id (for example "D1:3" = session 1, turn 3), text,
                   and sometimes blip_caption (a short description of a shared image)
    qa: question, answer, evidence (a list of dia_id values), category (a number)
- Category numbers, as most papers read them:
    1 = multi-hop, 2 = temporal, 3 = open-domain, 4 = single-hop, 5 = adversarial
- Category 5 (adversarial) questions have no real answer in the conversation.
  Most papers leave them out, so by default we skip them (see config.py).
- LoCoMo questions have no date, so we use the date of the last session.
"""

import json

from tqdm import tqdm

import config
from data.benchmark_format import make_conversation
from data.benchmark_format import make_question
from data.benchmark_format import make_turn


BENCHMARK_NAME = "locomo"

# Readable names for LoCoMo's category numbers.
CATEGORY_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}

ADVERSARIAL_CATEGORY_NUMBER = 5


def read_raw_file(raw_file_path):
    """Read the raw LoCoMo JSON file (a list of 10 conversations)."""
    print(f"Reading {config.show_path(raw_file_path)} ...")
    with open(raw_file_path, "r", encoding="utf-8") as raw_file:
        raw_samples = json.load(raw_file)
    return raw_samples


def find_session_numbers(raw_conversation):
    """Find every session number in a conversation, in order: [1, 2, 3, ...].

    Session keys look like "session_1". Keys like "session_1_date_time" are skipped.
    """
    session_numbers = []
    for key in raw_conversation:
        if not key.startswith("session_"):
            continue

        number_part = key[len("session_"):]
        if number_part.isdigit():
            session_numbers.append(int(number_part))

    session_numbers.sort()
    return session_numbers


def build_turn_text(raw_turn):
    """Get the text of one turn. If an image was shared, add its description."""
    text = raw_turn.get("text", "")

    image_caption = raw_turn.get("blip_caption")
    if image_caption:
        text = f"{text} [shares an image: {image_caption}]"

    return text.strip()


def build_turns(raw_conversation):
    """Turn every session into numbered turns.

    Returns three things:
    - the list of turns
    - a dictionary: dia_id (for example "D1:3") -> turn number
    - the date of the last session (used as the question date)
    """
    all_turns = []
    dia_id_to_turn_number = {}
    last_session_date = ""

    next_turn_number = 0
    session_numbers = find_session_numbers(raw_conversation)

    for session_position, session_number in enumerate(session_numbers):
        session_key = f"session_{session_number}"
        date_key = f"session_{session_number}_date_time"

        session_turns = raw_conversation[session_key]
        session_date = raw_conversation.get(date_key, "")

        # Some sessions are empty; skip them.
        if not session_turns:
            continue

        last_session_date = session_date

        for raw_turn in session_turns:
            turn = make_turn(
                turn_number=next_turn_number,
                session_number=session_position,
                session_id=session_key,
                session_date=session_date,
                speaker=raw_turn.get("speaker", ""),
                text=build_turn_text(raw_turn),
            )
            all_turns.append(turn)

            # Remember which turn number belongs to which dia_id.
            dia_id = raw_turn.get("dia_id", "")
            dia_id_to_turn_number[dia_id] = next_turn_number

            next_turn_number = next_turn_number + 1

    return all_turns, dia_id_to_turn_number, last_session_date


def split_evidence_ids(raw_evidence_list):
    """Clean the evidence list.

    A few evidence entries hold more than one id, like "D1:3; D2:4".
    This splits them into separate, clean ids: ["D1:3", "D2:4"].
    """
    clean_ids = []
    for evidence_entry in raw_evidence_list:
        entry_text = str(evidence_entry)
        entry_text = entry_text.replace(",", ";")
        pieces = entry_text.split(";")

        for piece in pieces:
            piece = piece.strip()
            if piece != "":
                clean_ids.append(piece)
    return clean_ids


def convert_one_sample(raw_sample, skip_adversarial, problem_counts):
    """Convert one raw LoCoMo sample into one conversation with many questions.

    problem_counts is a dictionary that this function adds to, so we can
    report skipped questions and unknown evidence ids at the end.
    """
    sample_id = raw_sample["sample_id"]
    raw_conversation = raw_sample["conversation"]

    all_turns, dia_id_to_turn_number, last_session_date = build_turns(raw_conversation)

    questions = []
    for question_index, raw_qa in enumerate(raw_sample["qa"]):
        category_number = raw_qa.get("category")

        # Skip adversarial questions if asked to.
        if skip_adversarial and category_number == ADVERSARIAL_CATEGORY_NUMBER:
            problem_counts["skipped_adversarial_questions"] += 1
            continue

        # Turn evidence ids ("D1:3") into turn numbers.
        evidence_turn_numbers = []
        for evidence_id in split_evidence_ids(raw_qa.get("evidence", [])):
            if evidence_id in dia_id_to_turn_number:
                evidence_turn_numbers.append(dia_id_to_turn_number[evidence_id])
            else:
                problem_counts["unknown_evidence_ids"] += 1

        if len(evidence_turn_numbers) > 0:
            evidence_source = "marked_turns"
        else:
            evidence_source = "none"

        question_type = CATEGORY_NAMES.get(category_number, f"category_{category_number}")
        is_abstention = category_number == ADVERSARIAL_CATEGORY_NUMBER

        # Answers can be numbers (for example 2022), so we always store text.
        correct_answer = str(raw_qa.get("answer", ""))

        question = make_question(
            question_id=f"{sample_id}_q{question_index}",
            question_type=question_type,
            question_text=raw_qa["question"],
            correct_answer=correct_answer,
            question_date=last_session_date,
            evidence_turn_numbers=evidence_turn_numbers,
            evidence_source=evidence_source,
            is_abstention=is_abstention,
        )
        questions.append(question)

    conversation = make_conversation(
        benchmark_name=BENCHMARK_NAME,
        conversation_id=sample_id,
        turns=all_turns,
        questions=questions,
    )
    return conversation


def load_locomo(raw_file_path=config.LOCOMO_RAW_FILE, skip_adversarial=config.LOCOMO_SKIP_ADVERSARIAL):
    """Read the raw file and return all conversations in the common format."""
    raw_samples = read_raw_file(raw_file_path)

    problem_counts = {
        "skipped_adversarial_questions": 0,
        "unknown_evidence_ids": 0,
    }

    conversations = []
    for raw_sample in tqdm(raw_samples, desc="Converting LoCoMo", unit="conversation"):
        conversation = convert_one_sample(raw_sample, skip_adversarial, problem_counts)
        conversations.append(conversation)

    print(f"  Skipped adversarial questions: {problem_counts['skipped_adversarial_questions']}")
    print(f"  Evidence ids not found in the conversation: {problem_counts['unknown_evidence_ids']}")

    return conversations
