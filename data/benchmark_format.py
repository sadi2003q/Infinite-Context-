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
    """Build one conversation turn in the common format.

    A turn is one message written by one speaker.

    Args:
        turn_number (int): Position of the turn in the whole conversation,
            counting from 0. Must be unique inside a conversation and in order
            (0, 1, 2, ...).
        session_number (int): Position of the session this turn belongs to,
            counting from 0. A session is one sitting of chat, for example one day.
        session_id (str): The session's name in the original benchmark
            (for example "session_1" in LoCoMo).
        session_date (str): The session's date, written exactly as the benchmark
            writes it (for example "1:56 pm on 8 May, 2023"). Can be "" if unknown.
        speaker (str): Who wrote the turn ("user" or "assistant" in LongMemEval,
            a person's name in LoCoMo).
        text (str): The words of the turn. Can be "" but should not be.

    Returns:
        dict: A turn with the keys turn_number, session_number, session_id,
            session_date, speaker and text.

    Example:
        make_turn(0, 0, "session_1", "8 May, 2023", "Caroline", "Hey Mel!")
    """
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
    """Build one question in the common format.

    Args:
        question_id (str): A unique name for the question (for example
            "conv-26_q0"). Must be unique inside a benchmark.
        question_type (str): The kind of question (for example "temporal" or
            "single-session-user"). Used to count results per type.
        question_text (str): The question itself. Must not be empty.
        correct_answer (str): The right answer, always stored as text
            (numbers such as 2022 become "2022"). Can be "" only for abstention
            questions.
        question_date (str): When the question is asked, as the benchmark writes
            it. Can be "" if unknown.
        evidence_turn_numbers (list of int): Turn numbers that hold the answer.
            Every number must point to a real turn of the same conversation.
            Empty if the benchmark gives no evidence.
        evidence_source (str): How the evidence turns were found. One of:
            "marked_turns" (the benchmark marks the exact turns),
            "whole_answer_sessions" (only whole sessions are known, so every turn
            in them counts), or "none" (no evidence known).
        is_abstention (bool): True if the answer is not in the conversation,
            so the right reply is "I don't know".

    Returns:
        dict: A question with the keys question_id, question_type, question,
            answer, question_date, evidence_turn_numbers, evidence_source and
            is_abstention.
    """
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
    """Build one conversation (its turns and its questions) in the common format.

    Args:
        benchmark_name (str): Which benchmark it comes from ("longmemeval_s" or
            "locomo").
        conversation_id (str): A unique name for the conversation inside the
            benchmark. Used to make and reuse the development/test split.
        turns (list of dict): Every turn, built with make_turn, in order.
        questions (list of dict): Every question about this conversation, built
            with make_question. Can hold one question (LongMemEval) or many (LoCoMo).

    Returns:
        dict: A conversation with the keys benchmark, conversation_id, turns and
            questions.
    """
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
    """Return the path of the converted file for one benchmark and one split.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".
        split_name (str): "dev" (development) or "test".

    Returns:
        pathlib.Path: The file path inside data/. The file may not exist yet.

    Example:
        get_processed_file_path("locomo", "dev") gives data/locomo_dev.jsonl
    """
    file_name = f"{benchmark_name}_{split_name}.jsonl"
    return config.DATA_FOLDER / file_name


def get_split_ids_file_path(benchmark_name):
    """Return the path of the small file that lists which conversations are dev and which are test.

    This file is small and IS committed to GitHub, so every machine uses exactly
    the same split.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".

    Returns:
        pathlib.Path: The file path inside data/. The file may not exist yet.

    Example:
        get_split_ids_file_path("locomo") gives data/locomo_split_ids.json
    """
    file_name = f"{benchmark_name}_split_ids.json"
    return config.DATA_FOLDER / file_name


# ------------------------------------------------------------------
# Saving and loading
# ------------------------------------------------------------------
def save_conversations(conversations, file_path):
    """Save a list of conversations as JSON Lines (one conversation per line).

    An existing file with the same name is replaced.

    Args:
        conversations (list of dict): Conversations in the common format.
        file_path (str or pathlib.Path): Where to save. The folder must exist.

    Returns:
        None. The file is written to disk.
    """
    with open(file_path, "w", encoding="utf-8") as output_file:
        for conversation in conversations:
            line = json.dumps(conversation, ensure_ascii=False)
            output_file.write(line + "\n")


def load_conversations(file_path):
    """Load a list of conversations from a JSON Lines file.

    Empty lines are skipped.

    Args:
        file_path (str or pathlib.Path): A file saved by save_conversations.

    Returns:
        list of dict: The conversations, in the same order as in the file.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If a line is not valid JSON (for example, a file
            that was cut off while saving).
    """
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

    This is the function experiment scripts use to get their data.

    Args:
        benchmark_name (str): "longmemeval_s" or "locomo".
        split_name (str): "dev" (development) or "test". The test split should
            not be used before Phase 7.

    Returns:
        list of dict: The conversations of that split, in the common format.

    Raises:
        FileNotFoundError: If the split file was not made yet. The message says
            which command to run (python -m data.make_splits).

    Example:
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
    """Count all questions across a list of conversations.

    Args:
        conversations (list of dict): Conversations in the common format.

    Returns:
        int: The total number of questions (0 if the list is empty).
    """
    total_questions = 0
    for conversation in conversations:
        total_questions = total_questions + len(conversation["questions"])
    return total_questions


def count_questions_per_type(conversations):
    """Count questions per question type.

    Args:
        conversations (list of dict): Conversations in the common format.

    Returns:
        dict: Question type (str) mapped to how many questions have that type
            (int). Types with no questions are not included.

    Example:
        {"temporal": 9, "multi_hop": 12}
    """
    counts_per_type = {}
    for conversation in conversations:
        for question in conversation["questions"]:
            question_type = question["question_type"]
            if question_type not in counts_per_type:
                counts_per_type[question_type] = 0
            counts_per_type[question_type] = counts_per_type[question_type] + 1
    return counts_per_type
