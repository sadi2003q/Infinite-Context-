"""
LongMemEval-S benchmark: download, format, split, return.

LongMemEval-S (cleaned version, September 2025) has 500 questions. Each question
has its OWN chat history between a "user" and an "assistant": about 40 sessions,
about 500 lines and about 115,000 tokens. So here one conversation = one question.

Question ids that end in "_abs" are abstention questions: the answer is NOT in
the chat, and the right reply is "I don't know".

How to use it:

    from data.longmemeval.longmemeval import load_longmemeval

    conversations = load_longmemeval("dev")      # downloads and formats the first time
    conversation = conversations[0]
    conversation["turns"][0]      ->  {"turn_number": 0, "session_number": 0,
                                       "session_date": "2023/05/20 (Sat) 02:21",
                                       "speaker": "user", "text": "..."}
    conversation["questions"][0]  ->  {"question_id": "...", "question_type": "temporal-reasoning",
                                       "question": "...", "answer": "...", "question_date": "...",
                                       "is_abstention": False, "evidence_turn_numbers": [...]}

Files (all in data/longmemeval/):
    raw_longmemeval_s_cleaned.json      the downloaded file, about 264 MB (not committed)
    longmemeval_s_split_ids.json        150 development / 350 test questions (committed,
                                        the same split as the main project)
    longmemeval_s_dev.jsonl, ..._test   the formatted chats (not committed; made again if missing)

To prepare it and look at one chat:

    python -m data.longmemeval.longmemeval
"""

import json
import random

from tqdm import tqdm

import config
from data.download import download_file


# ------------------------------------------------------------------
# The one function other files use
# ------------------------------------------------------------------
def load_longmemeval(split_name):
    """Return the formatted LongMemEval-S chats of one split (downloads and formats them the first time).

    Args:
        split_name (str): "dev" (150 questions) or "test" (350 questions).

    Returns:
        list of dict: Conversations, each with "conversation_id", "turns" and "questions"
            (one question per chat).

    Example:
        conversations = load_longmemeval("dev")
        len(conversations)  ->  150
    """
    formatted_file = config.LONGMEMEVAL_FOLDER / f"longmemeval_s_{split_name}.jsonl"

    # Formatted before: just read it.
    if not formatted_file.exists():
        prepare_longmemeval()

    conversations = []
    with open(formatted_file, "r", encoding="utf-8") as input_file:
        for line in input_file:
            line = line.strip()
            if line != "":
                conversations.append(json.loads(line))
    return conversations


# ------------------------------------------------------------------
# Download, format, split (runs once)
# ------------------------------------------------------------------
def prepare_longmemeval():
    """Download the raw file if missing, format every chat, split, and save both splits.

    Returns:
        None. Writes longmemeval_s_dev.jsonl and longmemeval_s_test.jsonl.
    """
    # Step 1: the raw file (about 264 MB).
    if not config.LONGMEMEVAL_S_RAW_FILE.exists():
        download_file(config.LONGMEMEVAL_S_DOWNLOAD_URL, config.LONGMEMEVAL_S_RAW_FILE, "longmemeval_s")

    print(f"[longmemeval] reading {config.show_path(config.LONGMEMEVAL_S_RAW_FILE)} (a few seconds) ...")
    with open(config.LONGMEMEVAL_S_RAW_FILE, "r", encoding="utf-8") as raw_file:
        raw_examples = json.load(raw_file)

    # Step 2: format every chat.
    conversations = []
    for raw_example in tqdm(raw_examples, desc="[longmemeval] formatting", unit="chat"):
        conversations.append(format_one_chat(raw_example))

    # Step 3: split into development and test, and save both.
    split_ids = get_or_make_split_ids(conversations)
    for split_name in ["dev", "test"]:
        wanted_ids = set(split_ids[split_name])
        output_path = config.LONGMEMEVAL_FOLDER / f"longmemeval_s_{split_name}.jsonl"
        saved_count = 0
        with open(output_path, "w", encoding="utf-8") as output_file:
            for conversation in conversations:
                if conversation["conversation_id"] in wanted_ids:
                    output_file.write(json.dumps(conversation, ensure_ascii=False) + "\n")
                    saved_count = saved_count + 1
        print(f"[longmemeval] {split_name}: {saved_count} chats -> {config.show_path(output_path)}")


def format_one_chat(raw_example):
    """Turn one raw LongMemEval-S example into the formatted shape.

    Args:
        raw_example (dict): One raw example (keys question_id, question_type, question,
            answer, question_date, haystack_sessions, haystack_dates).

    Returns:
        dict: {"conversation_id", "turns", "questions"}. The conversation id is the question id.

    Example:
        format_one_chat(raw_example)["questions"][0]["question_type"]  ->  "multi-session"
    """
    turns = []
    evidence_turn_numbers = []

    sessions = raw_example["haystack_sessions"]
    session_dates = raw_example["haystack_dates"]
    for session_number in range(len(sessions)):
        for message in sessions[session_number]:
            # Lines marked "has_answer" hold the answer (kept for later checks).
            if message.get("has_answer") is True:
                evidence_turn_numbers.append(len(turns))

            turns.append({
                "turn_number": len(turns),
                "session_number": session_number,
                "session_date": session_dates[session_number],
                "speaker": message["role"],
                "text": message["content"],
            })

    question_id = raw_example["question_id"]
    question = {
        "question_id": question_id,
        "question_type": raw_example["question_type"],
        "question": raw_example["question"],
        "answer": str(raw_example["answer"]),
        "question_date": raw_example.get("question_date", ""),
        "is_abstention": question_id.endswith("_abs"),
        "evidence_turn_numbers": evidence_turn_numbers,
    }
    return {"conversation_id": question_id, "turns": turns, "questions": [question]}


def get_or_make_split_ids(conversations):
    """Load longmemeval_s_split_ids.json, or make a split with the same mix of question types and save it.

    Args:
        conversations (list of dict): Every formatted chat.

    Returns:
        dict: With "dev" and "test" lists of conversation ids.
    """
    split_file_path = config.LONGMEMEVAL_FOLDER / "longmemeval_s_split_ids.json"
    if split_file_path.exists():
        with open(split_file_path, "r", encoding="utf-8") as split_file:
            return json.load(split_file)

    # Group the ids by question type, then send the same share of each type to development.
    ids_per_type = {}
    for conversation in conversations:
        question_type = conversation["questions"][0]["question_type"]
        if question_type not in ids_per_type:
            ids_per_type[question_type] = []
        ids_per_type[question_type].append(conversation["conversation_id"])

    random_generator = random.Random(config.RANDOM_SEED)
    split_ids = {"dev": [], "test": []}
    for question_type in sorted(ids_per_type):
        ids_of_this_type = sorted(ids_per_type[question_type])
        random_generator.shuffle(ids_of_this_type)
        dev_count = round(len(ids_of_this_type) * config.LONGMEMEVAL_DEV_SHARE)
        split_ids["dev"].extend(ids_of_this_type[:dev_count])
        split_ids["test"].extend(ids_of_this_type[dev_count:])

    with open(split_file_path, "w", encoding="utf-8") as split_file:
        json.dump(split_ids, split_file, indent=2)
    print(f"[longmemeval] new split saved: {config.show_path(split_file_path)}")
    return split_ids


# ------------------------------------------------------------------
# Prepare and show one chat
# ------------------------------------------------------------------
if __name__ == "__main__":
    development_chats = load_longmemeval("dev")
    print(f"development chats: {len(development_chats)}")
    conversation = development_chats[0]
    question = conversation["questions"][0]
    print("-" * 60)
    print(f"{conversation['conversation_id']} | {len(conversation['turns'])} lines | {question['question_type']}")
    print(f"  question: {question['question']}")
    print(f"  answer  : {question['answer']}")
