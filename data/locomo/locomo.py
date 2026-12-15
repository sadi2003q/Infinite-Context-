"""
LoCoMo benchmark: download, format, split, return.

LoCoMo has 10 long chats between two people (for example Caroline and Melanie).
Each chat has many sessions (about 600 lines in total) and about 200 questions:

    Question: "When did Caroline go to the LGBTQ support group?"
    Answer:   "7 May 2023"

Question types (LoCoMo's category numbers):
    1 = multi_hop, 2 = temporal, 3 = open_domain, 4 = single_hop,
    5 = adversarial (no answer in the chat; left out, see config.LOCOMO_SKIP_ADVERSARIAL)

How to use it:

    from data.locomo.locomo import load_locomo

    conversations = load_locomo("dev")        # downloads and formats the first time
    conversation = conversations[0]
    conversation["turns"][0]      ->  {"turn_number": 0, "session_number": 0,
                                       "session_date": "1:56 pm on 8 May, 2023",
                                       "speaker": "Caroline", "text": "Hey Mel! ..."}
    conversation["questions"][0]  ->  {"question_id": "conv-42_q0", "question_type": "temporal",
                                       "question": "...", "answer": "...", ...}

Files (all in data/locomo/):
    raw_locomo10.json               the downloaded file (not committed)
    locomo_split_ids.json           development (3 chats) and test (7 chats), committed;
                                    the same split as the main project
    locomo_dev.jsonl, ..._test      the formatted chats (not committed; made again if missing)

To prepare it and look at one chat:

    python -m data.locomo.locomo
"""

import json

import config
from data.download import download_file


# Readable names for LoCoMo's category numbers.
CATEGORY_NAMES = {
    1: "multi_hop",
    2: "temporal",
    3: "open_domain",
    4: "single_hop",
    5: "adversarial",
}


# ------------------------------------------------------------------
# The one function other files use
# ------------------------------------------------------------------
def load_locomo(split_name):
    """Return the formatted LoCoMo chats of one split (downloads and formats them the first time).

    Args:
        split_name (str): "dev" (3 chats) or "test" (7 chats).

    Returns:
        list of dict: Conversations, each with "conversation_id", "turns" and "questions".

    Example:
        conversations = load_locomo("dev")
        len(conversations)  ->  3
    """
    formatted_file = config.LOCOMO_FOLDER / f"locomo_{split_name}.jsonl"

    # Formatted before: just read it.
    if not formatted_file.exists():
        prepare_locomo()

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
def prepare_locomo():
    """Download the raw file if missing, format every chat, split, and save both splits.

    Returns:
        None. Writes locomo_dev.jsonl and locomo_test.jsonl.
    """
    # Step 1: the raw file.
    if not config.LOCOMO_RAW_FILE.exists():
        download_file(config.LOCOMO_DOWNLOAD_URL, config.LOCOMO_RAW_FILE, "locomo")

    with open(config.LOCOMO_RAW_FILE, "r", encoding="utf-8") as raw_file:
        raw_samples = json.load(raw_file)
    print(f"[locomo] {len(raw_samples)} raw chats read")

    # Step 2: format every chat.
    conversations = []
    for raw_sample in raw_samples:
        conversations.append(format_one_chat(raw_sample))

    # Step 3: split into development and test (saved split), and save both.
    with open(config.LOCOMO_FOLDER / "locomo_split_ids.json", "r", encoding="utf-8") as split_file:
        split_ids = json.load(split_file)

    for split_name in ["dev", "test"]:
        wanted_ids = set(split_ids[split_name])
        output_path = config.LOCOMO_FOLDER / f"locomo_{split_name}.jsonl"
        saved_count = 0
        with open(output_path, "w", encoding="utf-8") as output_file:
            for conversation in conversations:
                if conversation["conversation_id"] in wanted_ids:
                    output_file.write(json.dumps(conversation, ensure_ascii=False) + "\n")
                    saved_count = saved_count + 1
        print(f"[locomo] {split_name}: {saved_count} chats -> {config.show_path(output_path)}")


def format_one_chat(raw_sample):
    """Turn one raw LoCoMo chat into the formatted shape.

    Args:
        raw_sample (dict): One raw chat with "sample_id", "conversation" and "qa".

    Returns:
        dict: {"conversation_id", "turns", "questions"}.

    Example:
        format_one_chat(raw_samples[0])["conversation_id"]  ->  "conv-26"
    """
    raw_conversation = raw_sample["conversation"]

    # Step 1: find the session numbers ("session_1", "session_2", ...; not "session_1_date_time").
    session_numbers = []
    for key in raw_conversation:
        if key.startswith("session_") and key[len("session_"):].isdigit():
            session_numbers.append(int(key[len("session_"):]))
    session_numbers.sort()

    # Step 2: one turn per message, numbered across the whole chat.
    turns = []
    turn_number_of_dia_id = {}     # LoCoMo names a line like "D1:3" (session 1, line 3)
    last_session_date = ""
    for session_position in range(len(session_numbers)):
        session_number = session_numbers[session_position]
        session_lines = raw_conversation[f"session_{session_number}"]
        session_date = raw_conversation.get(f"session_{session_number}_date_time", "")
        if len(session_lines) == 0:
            continue
        last_session_date = session_date

        for raw_line in session_lines:
            # A shared picture is described in "blip_caption"; keep it with the text.
            text = raw_line.get("text", "")
            if raw_line.get("blip_caption"):
                text = f"{text} [shares an image: {raw_line['blip_caption']}]"

            turn_number_of_dia_id[raw_line.get("dia_id", "")] = len(turns)
            turns.append({
                "turn_number": len(turns),
                "session_number": session_position,
                "session_date": session_date,
                "speaker": raw_line.get("speaker", ""),
                "text": text.strip(),
            })

    # Step 3: the questions (adversarial ones left out).
    questions = []
    for question_position in range(len(raw_sample["qa"])):
        raw_question = raw_sample["qa"][question_position]
        category_number = raw_question.get("category")
        if config.LOCOMO_SKIP_ADVERSARIAL and category_number == 5:
            continue

        # The lines that hold the answer ("D1:3" -> turn number); some entries hold two names.
        evidence_turn_numbers = []
        for evidence_entry in raw_question.get("evidence", []):
            for dia_id in str(evidence_entry).replace(",", ";").split(";"):
                dia_id = dia_id.strip()
                if dia_id in turn_number_of_dia_id:
                    evidence_turn_numbers.append(turn_number_of_dia_id[dia_id])

        questions.append({
            "question_id": f"{raw_sample['sample_id']}_q{question_position}",
            "question_type": CATEGORY_NAMES.get(category_number, f"category_{category_number}"),
            "question": raw_question["question"],
            "answer": str(raw_question.get("answer", "")),
            "question_date": last_session_date,
            "is_abstention": category_number == 5,
            "evidence_turn_numbers": evidence_turn_numbers,
        })

    return {"conversation_id": raw_sample["sample_id"], "turns": turns, "questions": questions}


# ------------------------------------------------------------------
# Prepare and show one chat
# ------------------------------------------------------------------
if __name__ == "__main__":
    development_chats = load_locomo("dev")
    print(f"development chats: {len(development_chats)}")
    conversation = development_chats[0]
    question = conversation["questions"][0]
    print("-" * 60)
    print(f"{conversation['conversation_id']} | {len(conversation['turns'])} lines | {len(conversation['questions'])} questions")
    print(f"  first line: {conversation['turns'][0]['speaker']}: {conversation['turns'][0]['text']}")
    print(f"  question  : {question['question']}  ({question['question_type']})")
    print(f"  answer    : {question['answer']}")
