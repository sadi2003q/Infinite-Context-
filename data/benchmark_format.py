"""
The common format that every benchmark is turned into.

Each benchmark stores its data in its own way. To keep the rest of the project
simple, every benchmark is turned into the SAME shape: a list of conversations.

One conversation looks like this:

    {
        "benchmark": "locomo",
        "conversation_id": "conv-26",
        "turns": [
            {"turn_number": 0, "session_number": 0, "session_id": "session_1",
             "session_date": "1:56 pm on 8 May, 2023",
             "speaker": "Caroline", "text": "Hey Mel! Good to see you!"},
            ...
        ],
        "questions": [
            {"question_id": "conv-26_q0", "question_type": "temporal",
             "question": "When did Caroline go to the support group?",
             "answer": "7 May 2023", "question_date": "...",
             "evidence_turn_numbers": [2], "evidence_source": "marked_turns",
             "is_abstention": false},
            ...
        ]
    }

- A turn is one message by one speaker.
- A session is one sitting of chat (one day, for example). A conversation has many sessions.
- Evidence turn numbers say which turns hold the answer. They are used for the
  evidence hit rate (is the right turn in the top 10 search results?).
- An abstention question has no answer in the conversation. The right reply is
  "I don't know" / "this was never mentioned".

Files are saved as JSON Lines: one conversation per line. This is easy to read
one line at a time, even when the file is very large.
"""

import json

import config


# ------------------------------------------------------------------
# Building the pieces of the common format
# ------------------------------------------------------------------
def make_turn(turn_number, session_number, session_id, session_date, speaker, text):
    """Build one conversation turn in the common format."""
    turn = {
        "turn_number": turn_number,
        "session_number": session_number,
        "session_id": session_id,
        "session_date": session_date,
        "speaker": speaker,
        "text": text,
    }
    return turn


def make_question(
    question_id,
    question_type,
    question_text,
    correct_answer,
    question_date,
    evidence_turn_numbers,
    evidence_source,
    is_abstention,
):
    """Build one question in the common format."""
    question = {
        "question_id": question_id,
        "question_type": question_type,
        "question": question_text,
        "answer": correct_answer,
        "question_date": question_date,
        "evidence_turn_numbers": evidence_turn_numbers,
        "evidence_source": evidence_source,
        "is_abstention": is_abstention,
    }
    return question


def make_conversation(benchmark_name, conversation_id, turns, questions):
    """Build one conversation (its turns and its questions) in the common format."""
    conversation = {
        "benchmark": benchmark_name,
        "conversation_id": conversation_id,
        "turns": turns,
        "questions": questions,
    }
    return conversation


# ------------------------------------------------------------------
# File names
# ------------------------------------------------------------------
def get_processed_file_path(benchmark_name, split_name):
    """Path of the converted file for one benchmark and one split.

    Example: data/locomo_dev.jsonl
    """
    file_name = f"{benchmark_name}_{split_name}.jsonl"
    return config.DATA_FOLDER / file_name


def get_split_ids_file_path(benchmark_name):
    """Path of the small file that lists which conversations are dev and which are test.

    Example: data/locomo_split_ids.json
    This file is small and IS committed to GitHub, so every machine
    (Mac, Ubuntu server, Kaggle) uses exactly the same split.
    """
    file_name = f"{benchmark_name}_split_ids.json"
    return config.DATA_FOLDER / file_name


# ------------------------------------------------------------------
# Saving and loading
# ------------------------------------------------------------------
def save_conversations(conversations, file_path):
    """Save a list of conversations as JSON Lines (one conversation per line)."""
    with open(file_path, "w", encoding="utf-8") as output_file:
        for conversation in conversations:
            line = json.dumps(conversation, ensure_ascii=False)
            output_file.write(line + "\n")


def load_conversations(file_path):
    """Load a list of conversations from a JSON Lines file."""
    conversations = []
    with open(file_path, "r", encoding="utf-8") as input_file:
        for line in input_file:

            # Skip empty lines (for example, a newline at the very end).
            line = line.strip()
            if line == "":
                continue

            conversation = json.loads(line)
            conversations.append(conversation)
    return conversations


def load_split(benchmark_name, split_name):
    """Load the development or test split of one benchmark.

    This is the function that experiment scripts use. Example:
        dev_conversations = load_split("locomo", "dev")
    """
    file_path = get_processed_file_path(benchmark_name, split_name)

    # Give a clear message if the split was not made yet.
    if not file_path.exists():
        raise FileNotFoundError(
            f"{config.show_path(file_path)} does not exist yet. "
            f"Run:  python -m data.make_splits --benchmarks {benchmark_name}"
        )

    return load_conversations(file_path)


# ------------------------------------------------------------------
# Small counting helpers
# ------------------------------------------------------------------
def count_questions(conversations):
    """Count all questions across a list of conversations."""
    total_questions = 0
    for conversation in conversations:
        total_questions = total_questions + len(conversation["questions"])
    return total_questions


def count_questions_per_type(conversations):
    """Count questions per question type. Returns a dictionary: type -> count."""
    counts_per_type = {}
    for conversation in conversations:
        for question in conversation["questions"]:
            question_type = question["question_type"]
            if question_type not in counts_per_type:
                counts_per_type[question_type] = 0
            counts_per_type[question_type] = counts_per_type[question_type] + 1
    return counts_per_type
