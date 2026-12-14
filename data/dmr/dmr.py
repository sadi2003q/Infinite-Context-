"""
DMR (Deep Memory Retrieval) benchmark: download, format, split, return.

DMR comes from the MemGPT paper (Packer et al., 2023): 500 chats between two
people, "Speaker 1" and "Speaker 2". Each chat has 5 sessions (sittings of chat,
about 63 lines in total) and ONE question about an earlier session:

    Question: "What was the artist you mentioned you could get into?"
    Answer:   "Taylor Swift!"

How to use it:

    from data.dmr.dmr import load_dmr

    conversations = load_dmr("dev")          # downloads and formats the first time
    conversation = conversations[0]
    conversation["turns"][0]      ->  {"turn_number": 0, "session_number": 0,
                                       "session_date": "session 1",
                                       "speaker": "Speaker 1", "text": "Hi! How are you doing tonight?"}
    conversation["questions"][0]  ->  {"question_id": "dmr_000_q0", "question": "...", "answer": "Taylor Swift!", ...}

Files (all in data/dmr/):
    raw_dmr_msc_self_instruct.jsonl   the downloaded file (not committed)
    dmr_split_ids.json                which chats are development (100) and test (400)
    dmr_dev.jsonl, dmr_test.jsonl     the formatted chats (not committed; made again if missing)

To prepare it and look at two chats:

    python -m data.dmr.dmr
"""

import json
import random

import config
from data.download import download_file


# ------------------------------------------------------------------
# The one function other files use
# ------------------------------------------------------------------
def load_dmr(split_name):
    """Return the formatted DMR chats of one split (downloads and formats them the first time).

    Args:
        split_name (str): "dev" (100 chats) or "test" (400 chats).

    Returns:
        list of dict: Conversations, each with "conversation_id", "turns" and "questions"
            (one question per chat).

    Example:
        conversations = load_dmr("dev")
        len(conversations)  ->  100
    """
    formatted_file = config.DMR_FOLDER / f"dmr_{split_name}.jsonl"

    # Formatted before: just read it.
    if not formatted_file.exists():
        prepare_dmr()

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
def prepare_dmr():
    """Download the raw file if missing, format every chat, split, and save both splits.

    Returns:
        None. Writes dmr_dev.jsonl, dmr_test.jsonl (and dmr_split_ids.json if missing).
    """
    # Step 1: the raw file.
    if not config.DMR_RAW_FILE.exists():
        download_file(config.DMR_DOWNLOAD_URL, config.DMR_RAW_FILE, "dmr")

    raw_examples = []
    with open(config.DMR_RAW_FILE, "r", encoding="utf-8") as raw_file:
        for line in raw_file:
            line = line.strip()
            if line != "":
                raw_examples.append(json.loads(line))
    print(f"[dmr] {len(raw_examples)} raw chats read")

    # Step 2: format every chat.
    question_key, answer_key = find_question_key(raw_examples)
    conversations = []
    for example_index in range(len(raw_examples)):
        conversations.append(format_one_chat(raw_examples[example_index], example_index, question_key, answer_key))

    # Step 3: split into development and test, and save both.
    split_ids = get_or_make_split_ids(conversations)
    for split_name in ["dev", "test"]:
        wanted_ids = set(split_ids[split_name])
        output_path = config.DMR_FOLDER / f"dmr_{split_name}.jsonl"
        saved_count = 0
        with open(output_path, "w", encoding="utf-8") as output_file:
            for conversation in conversations:
                if conversation["conversation_id"] in wanted_ids:
                    output_file.write(json.dumps(conversation, ensure_ascii=False) + "\n")
                    saved_count = saved_count + 1
        print(f"[dmr] {split_name}: {saved_count} chats -> {config.show_path(output_path)}")


def find_question_key(raw_examples):
    """Decide which self_instruct field ("A" or "B") is the question: the one ending with "?" more often.

    Args:
        raw_examples (list of dict): Raw chats, each with a "self_instruct" dict.

    Returns:
        tuple of str: (question_key, answer_key). For DMR this is ("B", "A").

    Example:
        find_question_key([{"self_instruct": {"A": "Max", "B": "Remember my dog's name?"}}])  ->  ("B", "A")
    """
    count_a = 0
    count_b = 0
    for raw_example in raw_examples:
        self_instruct = raw_example.get("self_instruct", {})
        if str(self_instruct.get("A", "")).strip().endswith("?"):
            count_a = count_a + 1
        if str(self_instruct.get("B", "")).strip().endswith("?"):
            count_b = count_b + 1

    if count_b > count_a:
        return "B", "A"
    return "A", "B"


def format_one_chat(raw_example, example_index, question_key, answer_key):
    """Turn one raw DMR chat into the formatted shape (earlier sessions first, then the newest).

    Args:
        raw_example (dict): One raw chat (keys previous_dialogs, dialog, self_instruct).
        example_index (int): Its position in the raw file, from 0 (gives the id "dmr_000").
        question_key (str): "A" or "B".
        answer_key (str): The other one.

    Returns:
        dict: {"conversation_id", "turns", "questions"}.

    Example:
        format_one_chat(raw_examples[0], 0, "B", "A")["conversation_id"]  ->  "dmr_000"
    """
    conversation_id = f"dmr_{example_index:03d}"

    # The sessions in time order: the earlier ones, then the newest one.
    raw_sessions = list(raw_example.get("previous_dialogs", []))
    newest_dialog = raw_example.get("dialog", [])
    if len(newest_dialog) > 0:
        raw_sessions.append({"dialog": newest_dialog})

    # One turn per message, numbered across the whole chat.
    turns = []
    for session_number in range(len(raw_sessions)):
        raw_session = raw_sessions[session_number]
        messages = raw_session.get("dialog", [])

        for position_in_session in range(len(messages)):
            message = messages[position_in_session]
            text = str(message.get("text", "")).strip()
            if text == "":
                continue

            # A message without a speaker id: speakers take turns, Speaker 1 first.
            speaker = str(message.get("id", "")).strip()
            if speaker == "":
                if position_in_session % 2 == 0:
                    speaker = "Speaker 1"
                else:
                    speaker = "Speaker 2"

            turns.append({
                "turn_number": len(turns),
                "session_number": session_number,
                "session_date": f"session {session_number + 1}",
                "speaker": speaker,
                "text": text,
            })

    self_instruct = raw_example.get("self_instruct", {})
    question = {
        "question_id": f"{conversation_id}_q0",
        "question_type": "dmr",
        "question": str(self_instruct.get(question_key, "")).strip(),
        "answer": str(self_instruct.get(answer_key, "")).strip(),
        "question_date": "",
        "is_abstention": False,
    }
    return {"conversation_id": conversation_id, "turns": turns, "questions": [question]}


def get_or_make_split_ids(conversations):
    """Load data/dmr/dmr_split_ids.json, or make it (100 development chats, fixed seed) and save it.

    Args:
        conversations (list of dict): Every formatted chat.

    Returns:
        dict: {"dev": [ids], "test": [ids]}.
    """
    split_file_path = config.DMR_FOLDER / "dmr_split_ids.json"
    if split_file_path.exists():
        with open(split_file_path, "r", encoding="utf-8") as split_file:
            return json.load(split_file)

    # Sort, shuffle with the fixed seed, and take the first 100 for development.
    all_ids = []
    for conversation in conversations:
        all_ids.append(conversation["conversation_id"])
    all_ids.sort()
    random.Random(config.RANDOM_SEED).shuffle(all_ids)

    dev_count = config.DMR_DEV_CONVERSATION_COUNT
    split_ids = {"dev": sorted(all_ids[:dev_count]), "test": sorted(all_ids[dev_count:])}
    with open(split_file_path, "w", encoding="utf-8") as split_file:
        json.dump(split_ids, split_file, indent=1)
    print(f"[dmr] new split saved: {config.show_path(split_file_path)}")
    return split_ids


# ------------------------------------------------------------------
# Prepare and show two chats
# ------------------------------------------------------------------
if __name__ == "__main__":
    development_chats = load_dmr("dev")
    print(f"development chats: {len(development_chats)}")
    for conversation in development_chats[:2]:
        question = conversation["questions"][0]
        print("-" * 60)
        print(f"{conversation['conversation_id']} | {len(conversation['turns'])} lines")
        print(f"  first line: {conversation['turns'][0]['speaker']}: {conversation['turns'][0]['text']}")
        print(f"  question  : {question['question']}")
        print(f"  answer    : {question['answer']}")
