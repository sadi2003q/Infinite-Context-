"""
Downloads the DMR benchmark and turns it into the project's common format.

DMR = Deep Memory Retrieval, from the MemGPT paper (Packer et al., 2023).
It has 500 chats between two people, "Speaker 1" and "Speaker 2". Each chat
has up to 5 sessions (sittings of chat) and ONE question that tests memory
of an earlier session, for example:

    Question: "Do you remember what my favourite band was?"
    Answer:   "Coldplay"

Raw file: one JSON object per line (JSON Lines), with these keys:
    previous_dialogs : the earlier sessions, oldest first; each has a "dialog" list
    dialog           : the newest session
    self_instruct    : {"A": ..., "B": ...}, the question and its answer
    (and others we do not need: personas, summaries, metadata)

What this script makes (in data/):
    dmr_split_ids.json  - which chats are development and which are test
                          (small, committed to GitHub, so every machine uses the same split)
    dmr_dev.jsonl       - development chats in the common format
    dmr_test.jsonl      - test chats in the common format

Run from the project folder:

    python -m data.load_dmr
    python -m data.load_dmr --force-download      (download the raw file again)

Afterwards, experiment scripts read it with:
    load_split("dmr", "dev")
"""

import argparse
import json
import random

import config
from data.benchmark_format import get_processed_file_path
from data.benchmark_format import get_split_ids_file_path
from data.benchmark_format import make_conversation
from data.benchmark_format import make_question
from data.benchmark_format import make_turn
from data.benchmark_format import save_conversations
from data.download import download_file


BENCHMARK_NAME = "dmr"

# Every DMR question gets this type (used by the judge and the result tables).
DMR_QUESTION_TYPE = "dmr"

# How many converted chats are printed at the end, so you can check them by eye.
NUMBER_OF_SAMPLES_TO_SHOW = 2


# ------------------------------------------------------------------
# Reading the raw file
# ------------------------------------------------------------------
def download_raw_file_if_needed(force_download):
    """Download the raw DMR file into data/, unless it is already there.

    Args:
        force_download (bool): If True, download again even if the file exists.

    Returns:
        None. The file is saved at config.DMR_RAW_FILE.

    Raises:
        requests.HTTPError or requests.ConnectionError: If the download fails.

    Example:
        download_raw_file_if_needed(force_download=False)
        # prints "Already downloaded: data/raw_dmr_msc_self_instruct.jsonl" the second time
    """
    config.DATA_FOLDER.mkdir(parents=True, exist_ok=True)

    if config.DMR_RAW_FILE.exists() and not force_download:
        print(f"Already downloaded: {config.show_path(config.DMR_RAW_FILE)}")
        return

    download_file(config.DMR_DOWNLOAD_URL, config.DMR_RAW_FILE, "dmr")
    print(f"Saved: {config.show_path(config.DMR_RAW_FILE)}")


def read_raw_examples(raw_file_path):
    """Read every line of the raw DMR file.

    Args:
        raw_file_path (pathlib.Path): The downloaded JSON Lines file.

    Returns:
        list of dict: One raw example per chat (500 for the full file).

    Raises:
        FileNotFoundError: If the file was not downloaded.
        json.JSONDecodeError: If a line is broken (for example a cut-off download).

    Example:
        raw_examples = read_raw_examples(config.DMR_RAW_FILE)
        len(raw_examples)  ->  500
    """
    raw_examples = []
    with open(raw_file_path, "r", encoding="utf-8") as raw_file:
        for line in raw_file:
            line = line.strip()
            if line == "":
                continue
            raw_examples.append(json.loads(line))
    return raw_examples


def find_question_key(raw_examples):
    """Decide which of the two self_instruct fields ("A" or "B") is the question.

    The MemGPT prompt writes the question as "A" and the answer as "B". To be
    safe, this counts which field ends with "?" more often, and uses that one.

    Args:
        raw_examples (list of dict): Raw examples, each with a self_instruct dict.

    Returns:
        tuple of str: (question_key, answer_key), for example ("A", "B").

    Example:
        find_question_key([{"self_instruct": {"A": "Do you remember my dog?", "B": "Max"}}])
        ->  ("A", "B")
    """
    count_a = 0
    count_b = 0
    for raw_example in raw_examples:
        self_instruct = raw_example.get("self_instruct", {})
        if str(self_instruct.get("A", "")).strip().endswith("?"):
            count_a = count_a + 1
        if str(self_instruct.get("B", "")).strip().endswith("?"):
            count_b = count_b + 1

    print(f"Lines ending with '?': field A = {count_a}, field B = {count_b}")
    if count_b > count_a:
        return "B", "A"
    return "A", "B"


# ------------------------------------------------------------------
# Converting one chat
# ------------------------------------------------------------------
def read_speaker(message, position_in_session):
    """Return the speaker name of one message.

    Messages with an "id" (for example "Speaker 1") keep it. Messages without
    one alternate: the first message is Speaker 1, the second Speaker 2, and so on.

    Args:
        message (dict): One raw message, with "text" and maybe "id".
        position_in_session (int): The message's position in its session, from 0.

    Returns:
        str: The speaker's name.

    Example:
        read_speaker({"text": "Hi!"}, 0)               ->  "Speaker 1"
        read_speaker({"text": "Hello"}, 1)             ->  "Speaker 2"
        read_speaker({"id": "Speaker 2", "text": ""}, 0)  ->  "Speaker 2"
    """
    speaker = str(message.get("id", "")).strip()
    if speaker != "":
        return speaker

    if position_in_session % 2 == 0:
        return "Speaker 1"
    return "Speaker 2"


def describe_session_time(raw_session, session_number):
    """Write a short time label for one session, from the fields DMR gives.

    DMR has no calendar dates. Earlier sessions may say how long after the
    previous session they happened (time_num and time_unit). If they do not,
    the label is only the session number.

    Args:
        raw_session (dict): One raw session (an entry of previous_dialogs).
        session_number (int): The session's position, from 0.

    Returns:
        str: For example "session 3 (2 days after the previous session)" or "session 1".

    Example:
        describe_session_time({"time_num": 2, "time_unit": "days"}, 2)
        ->  "session 3 (2 days after the previous session)"
    """
    label = f"session {session_number + 1}"
    time_number = raw_session.get("time_num")
    time_unit = raw_session.get("time_unit")
    if time_number is not None and time_unit:
        label = f"{label} ({time_number} {time_unit} after the previous session)"
    return label


def convert_one_example(raw_example, example_index, question_key, answer_key):
    """Convert one raw DMR chat into one conversation in the common format.

    The earlier sessions come first (oldest first), then the newest session.

    Args:
        raw_example (dict): One raw example (see the top of this file).
        example_index (int): Its position in the raw file, from 0. Used for the id.
        question_key (str): "A" or "B" (from find_question_key).
        answer_key (str): The other one.

    Returns:
        dict: One conversation with all turns and exactly one question.
            Its id is "dmr_000", "dmr_001", ...

    Example:
        conversation = convert_one_example(raw_examples[0], 0, "A", "B")
        conversation["conversation_id"]  ->  "dmr_000"
    """
    conversation_id = f"dmr_{example_index:03d}"

    # Step 1: list the sessions in time order (earlier ones, then the newest).
    raw_sessions = list(raw_example.get("previous_dialogs", []))
    newest_dialog = raw_example.get("dialog", [])
    if len(newest_dialog) > 0:
        raw_sessions.append({"dialog": newest_dialog})

    # Step 2: one turn per message, numbered across the whole chat.
    all_turns = []
    next_turn_number = 0
    for session_number in range(len(raw_sessions)):
        raw_session = raw_sessions[session_number]
        session_label = describe_session_time(raw_session, session_number)
        messages = raw_session.get("dialog", [])

        for position_in_session in range(len(messages)):
            message = messages[position_in_session]
            text = str(message.get("text", "")).strip()
            if text == "":
                continue

            turn = make_turn(
                turn_number=next_turn_number,
                session_number=session_number,
                session_id=f"{conversation_id}_s{session_number + 1}",
                session_date=session_label,
                speaker=read_speaker(message, position_in_session),
                text=text,
            )
            all_turns.append(turn)
            next_turn_number = next_turn_number + 1

    # Step 3: the one question (DMR marks no evidence turns).
    self_instruct = raw_example.get("self_instruct", {})
    question = make_question(
        question_id=f"{conversation_id}_q0",
        question_type=DMR_QUESTION_TYPE,
        question_text=str(self_instruct.get(question_key, "")).strip(),
        correct_answer=str(self_instruct.get(answer_key, "")).strip(),
        question_date="",
        evidence_turn_numbers=[],
        evidence_source="none",
        is_abstention=False,
    )

    conversation = make_conversation(
        benchmark_name=BENCHMARK_NAME,
        conversation_id=conversation_id,
        turns=all_turns,
        questions=[question],
    )
    return conversation


# ------------------------------------------------------------------
# Development / test split
# ------------------------------------------------------------------
def get_or_make_split_ids(conversation_ids, dev_count, random_seed):
    """Load the saved split, or make a new one and save it.

    Args:
        conversation_ids (list of str): Every chat id, in file order.
        dev_count (int): How many chats go to development (1 to len(conversation_ids)).
        random_seed (int): Seed for the shuffle, so the split is the same every time.

    Returns:
        dict: {"dev": [ids...], "test": [ids...]}.

    Example:
        split_ids = get_or_make_split_ids(["dmr_000", "dmr_001", "dmr_002"], 1, 42)
        len(split_ids["dev"])  ->  1
    """
    split_file_path = get_split_ids_file_path(BENCHMARK_NAME)

    # Reuse the saved split, so every machine uses the same one.
    if split_file_path.exists():
        with open(split_file_path, "r", encoding="utf-8") as split_file:
            split_ids = json.load(split_file)
        print(f"Using the saved split: {config.show_path(split_file_path)}")
        return split_ids

    # Make a new split: sort, shuffle with the seed, take the first dev_count.
    shuffled_ids = sorted(conversation_ids)
    random_generator = random.Random(random_seed)
    random_generator.shuffle(shuffled_ids)

    dev_ids = sorted(shuffled_ids[:dev_count])
    test_ids = sorted(shuffled_ids[dev_count:])
    split_ids = {"dev": dev_ids, "test": test_ids}

    with open(split_file_path, "w", encoding="utf-8") as split_file:
        json.dump(split_ids, split_file, indent=1)
    print(f"Made a new split and saved it: {config.show_path(split_file_path)}")
    return split_ids


def show_samples(conversations, number_of_samples):
    """Print a few converted chats, so you can check them by eye.

    Args:
        conversations (list of dict): Converted chats.
        number_of_samples (int): How many to print (0 or more).

    Returns:
        None.
    """
    for conversation in conversations[:number_of_samples]:
        question = conversation["questions"][0]
        turns = conversation["turns"]
        session_count = len(set(turn["session_number"] for turn in turns))

        print("-" * 60)
        print(f"{conversation['conversation_id']} | {len(turns)} turns | {session_count} sessions")
        print(f"  first turn : {turns[0]['speaker']}: {turns[0]['text'][:80]}")
        print(f"  question   : {question['question']}")
        print(f"  answer     : {question['answer']}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments.

    Returns:
        argparse.Namespace: force_download (bool) and dev_count (int).
    """
    parser = argparse.ArgumentParser(description="Download DMR and make its development/test split.")
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Download the raw file again, even if it exists.",
    )
    parser.add_argument(
        "--dev-count",
        type=int,
        default=config.DMR_DEV_CONVERSATION_COUNT,
        help=f"Chats in the development split (only used when no split is saved yet). "
        f"Default: {config.DMR_DEV_CONVERSATION_COUNT}.",
    )
    return parser.parse_args()


def main():
    """Download DMR, convert every chat, split it, save both parts, print a check.

    Returns:
        None.
    """
    arguments = parse_arguments()

    print("=" * 60)
    print("DMR (Deep Memory Retrieval) | download, convert, split")
    print("=" * 60)

    # Step 1: get the raw file.
    download_raw_file_if_needed(arguments.force_download)
    raw_examples = read_raw_examples(config.DMR_RAW_FILE)
    print(f"Raw chats read: {len(raw_examples)}")

    # Step 2: convert every chat.
    question_key, answer_key = find_question_key(raw_examples)
    print(f"Question field: {question_key} | answer field: {answer_key}")

    conversations = []
    for example_index in range(len(raw_examples)):
        conversation = convert_one_example(raw_examples[example_index], example_index, question_key, answer_key)
        conversations.append(conversation)

    # Step 3: split into development and test.
    all_ids = [conversation["conversation_id"] for conversation in conversations]
    split_ids = get_or_make_split_ids(all_ids, arguments.dev_count, config.RANDOM_SEED)

    for split_name in ["dev", "test"]:
        wanted_ids = set(split_ids[split_name])
        split_conversations = []
        for conversation in conversations:
            if conversation["conversation_id"] in wanted_ids:
                split_conversations.append(conversation)

        file_path = get_processed_file_path(BENCHMARK_NAME, split_name)
        save_conversations(split_conversations, file_path)

        turn_counts = [len(conversation["turns"]) for conversation in split_conversations]
        average_turns = sum(turn_counts) / max(1, len(turn_counts))
        print(f"{split_name:<5} {len(split_conversations):>4} chats | {average_turns:5.1f} turns on average | {config.show_path(file_path)}")

    # Step 4: show a few chats.
    show_samples(conversations, NUMBER_OF_SAMPLES_TO_SHOW)
    print("-" * 60)
    print("Done. Next: python -m experiments.step1_triplet_rag --benchmark dmr --questions 20 --budget 300")


if __name__ == "__main__":
    main()
