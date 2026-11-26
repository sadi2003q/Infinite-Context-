"""
Turns the raw LongMemEval-S file into the common format (see benchmark_format.py).

About LongMemEval-S:
- 500 questions. Each question has its OWN chat history (about 40 sessions,
  about 115,000 tokens), so here one conversation = one question.
- We use the cleaned version (September 2025) released by the authors.
- Raw fields we use:
    question_id, question_type, question, answer, question_date,
    haystack_session_ids, haystack_dates, haystack_sessions, answer_session_ids
- Each message in a session has "role" (user or assistant) and "content".
  Messages that hold the answer are marked with "has_answer": true.
- Question ids that end in "_abs" are abstention questions (no answer exists).
"""

import json

from tqdm import tqdm

import config
from data.benchmark_format import make_conversation
from data.benchmark_format import make_question
from data.benchmark_format import make_turn


BENCHMARK_NAME = "longmemeval_s"


def read_raw_file(raw_file_path):
    """Read the raw LongMemEval-S JSON file (a list of examples)."""
    print(f"Reading {config.show_path(raw_file_path)} (about 264 MB, this takes a few seconds) ...")
    with open(raw_file_path, "r", encoding="utf-8") as raw_file:
        raw_examples = json.load(raw_file)
    return raw_examples


def build_turns(raw_example):
    """Turn every message of every session into a numbered turn.

    Returns two things:
    - the list of turns
    - the turn numbers of messages marked "has_answer"
    """
    all_turns = []
    marked_turn_numbers = []

    session_list = raw_example["haystack_sessions"]
    session_id_list = raw_example["haystack_session_ids"]
    session_date_list = raw_example["haystack_dates"]

    # Turn numbers count across the whole conversation: 0, 1, 2, ...
    next_turn_number = 0

    for session_number in range(len(session_list)):
        session_messages = session_list[session_number]
        session_id = session_id_list[session_number]
        session_date = session_date_list[session_number]

        for message in session_messages:
            turn = make_turn(
                turn_number=next_turn_number,
                session_number=session_number,
                session_id=session_id,
                session_date=session_date,
                speaker=message["role"],
                text=message["content"],
            )
            all_turns.append(turn)

            # Remember the turns that the benchmark marks as holding the answer.
            if message.get("has_answer") is True:
                marked_turn_numbers.append(next_turn_number)

            next_turn_number = next_turn_number + 1

    return all_turns, marked_turn_numbers


def find_answer_session_turns(all_turns, answer_session_ids):
    """Return the turn numbers of every turn inside the answer sessions.

    Used only when no single message is marked "has_answer".
    """
    answer_session_id_set = set(answer_session_ids)
    turn_numbers = []
    for turn in all_turns:
        if turn["session_id"] in answer_session_id_set:
            turn_numbers.append(turn["turn_number"])
    return turn_numbers


def convert_one_example(raw_example):
    """Convert one raw LongMemEval-S example into one conversation."""
    all_turns, marked_turn_numbers = build_turns(raw_example)

    # Decide which turns count as evidence.
    # Best case: the exact messages are marked. Otherwise: the whole answer sessions.
    if len(marked_turn_numbers) > 0:
        evidence_turn_numbers = marked_turn_numbers
        evidence_source = "marked_turns"
    else:
        answer_session_ids = raw_example.get("answer_session_ids", [])
        evidence_turn_numbers = find_answer_session_turns(all_turns, answer_session_ids)
        if len(evidence_turn_numbers) > 0:
            evidence_source = "whole_answer_sessions"
        else:
            evidence_source = "none"

    question_id = raw_example["question_id"]
    is_abstention = question_id.endswith("_abs")

    question = make_question(
        question_id=question_id,
        question_type=raw_example["question_type"],
        question_text=raw_example["question"],
        correct_answer=str(raw_example["answer"]),
        question_date=raw_example.get("question_date", ""),
        evidence_turn_numbers=evidence_turn_numbers,
        evidence_source=evidence_source,
        is_abstention=is_abstention,
    )

    # One question per conversation, so the question id is also the conversation id.
    conversation = make_conversation(
        benchmark_name=BENCHMARK_NAME,
        conversation_id=question_id,
        turns=all_turns,
        questions=[question],
    )
    return conversation


def load_longmemeval_s(raw_file_path=config.LONGMEMEVAL_S_RAW_FILE):
    """Read the raw file and return all conversations in the common format."""
    raw_examples = read_raw_file(raw_file_path)

    conversations = []
    for raw_example in tqdm(raw_examples, desc="Converting LongMemEval-S", unit="conversation"):
        conversation = convert_one_example(raw_example)
        conversations.append(conversation)

    # Count how the evidence turns were found, so we know how exact they are.
    evidence_source_counts = {}
    for conversation in conversations:
        source = conversation["questions"][0]["evidence_source"]
        if source not in evidence_source_counts:
            evidence_source_counts[source] = 0
        evidence_source_counts[source] = evidence_source_counts[source] + 1

    print("  Evidence turns found by:")
    for source_name in sorted(evidence_source_counts):
        print(f"    {source_name:<24} {evidence_source_counts[source_name]:>5} questions")

    return conversations
