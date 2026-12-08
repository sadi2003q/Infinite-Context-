"""
Turns LoCoMo-Plus into the common format (see benchmark_format.py) and makes its
development/test split.

About LoCoMo-Plus (Li et al., ACL 2026, github.com/xjtuleeyf/Locomo-Plus):
- 401 samples. Each one tests whether a new message is linked to an old one that
  shares few or no words with it.
- Raw fields we use:
    cue_dialogue   1 or 2 lines said in the past, "A: ..." and (usually) "B: ..."
    trigger_query  1 line said later, "A: ..."
    time_gap       how long after the cue the trigger comes ("two weeks later")
    relation_type  how the trigger depends on the cue: causal, state, goal, value
- Example:
    cue      A: After learning to say 'no', I've felt a lot less stressed overall.
             B: That's a great skill to develop; protecting your time is important.
    trigger  A: I ended up volunteering for that project, and now I'm totally overwhelmed.
    A good reply to the trigger remembers the cue ("you were saying no more often...").
- There is no reference answer. A judge checks whether the reply is linked to the cue.

How one sample becomes one conversation (the same rule as their data/build_conv.py):
1. Take the base LoCoMo conversation (config.LOCOMO_PLUS_BASE_CONVERSATION_ID, conv-42).
2. The trigger is said 7 days after the last session (the "query date").
3. The cue is said "time gap" days before the trigger (weeks x 7, months x 30,
   years x 365 days). A gap with no number ("several months") counts as 0 days, as
   in their code, so that cue lands right before the trigger.
4. "A" becomes the conversation's first speaker, "B" the second.
5. The cue becomes a new session, placed at its true time between the old sessions.
   Every later turn moves up by the number of cue turns (1 or 2).
6. The question is the trigger; its evidence turns are the cue turns.

Each conversation also gets a "stitch" entry, so the saved notes of the base
conversation can be moved to the new turn numbers (graph/locomo_plus_memory.py):
    {"base_conversation_id": "conv-42", "insert_position": 412,
     "number_of_cue_turns": 2, "cue_session_number": 17,
     "cue_turn_numbers": [412, 413], "cue_date": "...", "time_gap_days": 60}

The split is made per relation type (like LongMemEval-S per question type), so
development and test have the same mix. 200 development samples, 201 test.

Run from the project folder (after the LoCoMo split exists and LoCoMo-Plus is downloaded):

    python -m data.download_benchmarks --benchmarks locomo_plus
    python -m data.load_locomo_plus

What it saves:
    data/locomo_plus_split_ids.json   which samples are dev and test (small, committed)
    data/locomo_plus_dev.jsonl        dev samples in the common format (not committed)
    data/locomo_plus_test.jsonl       test samples in the common format (not committed)
"""

import argparse
import copy
import json
import random
import re
from datetime import datetime
from datetime import timedelta

from tqdm import tqdm

import config
from data.benchmark_format import count_questions_per_type
from data.benchmark_format import get_processed_file_path
from data.benchmark_format import get_split_ids_file_path
from data.benchmark_format import load_split
from data.benchmark_format import make_conversation
from data.benchmark_format import make_question
from data.benchmark_format import make_turn
from data.benchmark_format import save_conversations


BENCHMARK_NAME = "locomo_plus"

# How LoCoMo writes a session date, for example "1:56 pm on 8 May, 2023".
LOCOMO_DATE_FORMAT = "%I:%M %p on %d %B, %Y"

# Number words used in the time gaps ("two months later").
NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "a": 1, "an": 1,
}

# The session id given to the inserted cue session.
CUE_SESSION_ID = "locomo_plus_cue"


# ------------------------------------------------------------------
# Terminal arguments
# ------------------------------------------------------------------
def parse_arguments():
    """Read the terminal arguments of this script.

    Args:
        None. The arguments come from the terminal command.

    Returns:
        argparse.Namespace: The chosen settings.
            - base_conversation (str): the LoCoMo conversation the samples are
              placed into. Default: config.LOCOMO_PLUS_BASE_CONVERSATION_ID.
            - dev_share (float): share of each relation type that goes to dev.
              Default: config.LOCOMO_PLUS_DEV_SHARE.
            - seed (int): random seed for the split. Default: config.RANDOM_SEED.
            - remake_split (bool): ignore the saved split and make a new one.
            - show (int): how many dev samples to print as a check. Default: 2.
    """
    parser = argparse.ArgumentParser(
        description="Convert LoCoMo-Plus to the common format and split it into dev and test."
    )
    parser.add_argument(
        "--base-conversation",
        default=config.LOCOMO_PLUS_BASE_CONVERSATION_ID,
        help=f"The LoCoMo development conversation every cue and trigger is placed into "
             f"(default: {config.LOCOMO_PLUS_BASE_CONVERSATION_ID}).",
    )
    parser.add_argument(
        "--dev-share",
        type=float,
        default=config.LOCOMO_PLUS_DEV_SHARE,
        help=f"Share of each relation type that goes to dev (default: {config.LOCOMO_PLUS_DEV_SHARE}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help=f"Random seed for the split (default: {config.RANDOM_SEED}).",
    )
    parser.add_argument(
        "--remake-split",
        action="store_true",
        help="Ignore the saved split file and make a new split. Use with care: "
             "results made with the old split can no longer be compared.",
    )
    parser.add_argument(
        "--show",
        type=int,
        default=2,
        help="How many dev samples to print as a check (default: 2).",
    )
    return parser.parse_args()


# ------------------------------------------------------------------
# Reading the raw file and the base conversation
# ------------------------------------------------------------------
def read_raw_file(raw_file_path):
    """Read the raw LoCoMo-Plus JSON file.

    Args:
        raw_file_path (pathlib.Path): By default data/raw_locomo_plus.json.

    Returns:
        list of dict: The 401 raw samples, exactly as the benchmark stores them.

    Raises:
        FileNotFoundError: If the file was not downloaded yet (the message says how).
    """
    if not raw_file_path.exists():
        raise FileNotFoundError(
            f"{config.show_path(raw_file_path)} does not exist yet. Run:  "
            f"python -m data.download_benchmarks --benchmarks locomo_plus"
        )

    print(f"Reading {config.show_path(raw_file_path)} ...")
    with open(raw_file_path, "r", encoding="utf-8") as raw_file:
        raw_samples = json.load(raw_file)
    return raw_samples


def load_base_conversation(base_conversation_id):
    """Find the base LoCoMo conversation in the LoCoMo development split.

    Args:
        base_conversation_id (str): For example "conv-42".

    Returns:
        dict: The conversation in the common format.

    Raises:
        ValueError: If the conversation is not in the LoCoMo development split.
    """
    dev_conversations = load_split("locomo", "dev")

    for conversation in dev_conversations:
        if conversation["conversation_id"] == base_conversation_id:
            return conversation

    raise ValueError(
        f"{base_conversation_id} is not in the LoCoMo development split. "
        f"Choose one of the development conversations (see data/locomo_split_ids.json)."
    )


# ------------------------------------------------------------------
# Dates and time gaps
# ------------------------------------------------------------------
def parse_locomo_date(date_text):
    """Read a LoCoMo session date.

    Args:
        date_text (str): For example "1:56 pm on 8 May, 2023".

    Returns:
        datetime: The date and time.

    Raises:
        ValueError: If the text is not in LoCoMo's date format.
    """
    return datetime.strptime(date_text.strip(), LOCOMO_DATE_FORMAT)


def write_locomo_date(date_value):
    """Write a date the way LoCoMo does, so the graph code can read it.

    Args:
        date_value (datetime): Any date and time.

    Returns:
        str: For example "7:31 pm on 21 January, 2022".
    """
    hour = date_value.hour % 12
    if hour == 0:
        hour = 12

    if date_value.hour < 12:
        am_or_pm = "am"
    else:
        am_or_pm = "pm"

    month_name = date_value.strftime("%B")
    return f"{hour}:{date_value.minute:02d} {am_or_pm} on {date_value.day} {month_name}, {date_value.year}"


def time_gap_to_days(time_gap_text):
    """Turn a time gap such as "two months later" into a number of days.

    Same rule as LoCoMo-Plus: weeks x 7, months x 30, years x 365. Words like
    "about" or "around" are ignored. A gap with no number ("several months")
    gives 0 days, exactly as in their code.

    Args:
        time_gap_text (str): For example "about six weeks later".

    Returns:
        int: Days, 0 or more.

    Example:
        time_gap_to_days("about six weeks later")  # -> 42
        time_gap_to_days("a year after")           # -> 365
        time_gap_to_days("several months later")   # -> 0
    """
    lowered_text = time_gap_text.lower().strip()

    # Find "<number> <unit>", for example "six weeks".
    match = re.search(
        r"\b(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|a|an)\b\s*"
        r"(week|weeks|month|months|year|years)\b",
        lowered_text,
    )
    if match is None:
        return 0

    number_text = match.group(1)
    unit_text = match.group(2)

    if number_text.isdigit():
        count = int(number_text)
    else:
        count = NUMBER_WORDS.get(number_text, 0)

    if unit_text.startswith("week"):
        return count * 7
    if unit_text.startswith("month"):
        return count * 30
    return count * 365


# ------------------------------------------------------------------
# Reading the cue and the trigger
# ------------------------------------------------------------------
def parse_dialogue_lines(dialogue_text, speaker_a, speaker_b):
    """Read "A: ..." / "B: ..." lines and put in the real speaker names.

    Args:
        dialogue_text (str): For example "A: Hi!\\nB: Hello."
        speaker_a (str): The name used for "A" (the base conversation's first speaker).
        speaker_b (str): The name used for "B".

    Returns:
        list of tuple: (speaker name, text) per line. Lines that start with
            neither "A:" nor "B:" are skipped.

    Example:
        parse_dialogue_lines("A: Hi!\\nB: Hello.", "Joanna", "Nate")
        # -> [("Joanna", "Hi!"), ("Nate", "Hello.")]
    """
    lines = []
    for raw_line in dialogue_text.split("\n"):
        line = raw_line.strip()

        if line.startswith("A:"):
            lines.append((speaker_a, line[2:].strip()))
        elif line.startswith("B:"):
            lines.append((speaker_b, line[2:].strip()))

    return lines


# ------------------------------------------------------------------
# Building one conversation
# ------------------------------------------------------------------
def find_session_dates(base_turns):
    """List the base conversation's sessions in order, with their dates.

    Args:
        base_turns (list of dict): The base conversation's turns (common format).

    Returns:
        list of tuple: (session_number, date as datetime) per session, in order.
    """
    session_dates = []
    seen_session_numbers = []

    for turn in base_turns:
        session_number = turn["session_number"]
        if session_number in seen_session_numbers:
            continue

        seen_session_numbers.append(session_number)
        session_dates.append((session_number, parse_locomo_date(turn["session_date"])))

    return session_dates


def find_cue_session_number(session_dates, cue_date):
    """Find where the cue session goes: after every session on or before the cue date.

    Args:
        session_dates (list of tuple): From find_session_dates.
        cue_date (datetime): When the cue is said.

    Returns:
        int: The cue session's new session number: the number of the first session
            AFTER the cue date (that session and every later one move up by one).
            If the cue comes after every session, the last session's number + 1.

    Example:
        sessions 0, 1, 2 on 1 Jan, 1 Feb, 1 Mar and a cue on 15 Feb -> 2
        (the cue goes between February and March; March becomes session 3)
    """
    for session_number, session_date in session_dates:
        if session_date > cue_date:
            return session_number

    last_session_number = session_dates[-1][0]
    return last_session_number + 1


def build_one_conversation(sample_index, raw_sample, base_conversation):
    """Place one LoCoMo-Plus sample into the base conversation.

    Args:
        sample_index (int): The sample's position in the raw file (0 to 400).
            Used in the ids ("locomo_plus_17").
        raw_sample (dict): One raw sample (cue_dialogue, trigger_query, time_gap,
            relation_type).
        base_conversation (dict): The base LoCoMo conversation (common format).

    Returns:
        dict: One conversation in the common format, with one question (the
            trigger) and an extra "stitch" entry (see the top of this file).
    """
    base_turns = base_conversation["turns"]

    # Step 1: the two speakers ("A" is the first speaker, "B" the second).
    speaker_names = []
    for turn in base_turns:
        if turn["speaker"] not in speaker_names:
            speaker_names.append(turn["speaker"])
    speaker_a = speaker_names[0]
    speaker_b = speaker_names[1]

    # Step 2: the dates (trigger 7 days after the last session; cue "time gap" earlier).
    session_dates = find_session_dates(base_turns)
    last_session_date = session_dates[-1][1]
    query_date = last_session_date + timedelta(days=config.LOCOMO_PLUS_DAYS_AFTER_LAST_SESSION)
    time_gap_days = time_gap_to_days(raw_sample["time_gap"])
    cue_date = query_date - timedelta(days=time_gap_days)

    # Step 3: where the cue session goes.
    cue_session_number = find_cue_session_number(session_dates, cue_date)

    # The cue's first turn number = the number of base turns in the sessions before it.
    insert_position = 0
    for turn in base_turns:
        if turn["session_number"] < cue_session_number:
            insert_position = insert_position + 1

    # Step 4: the cue lines and the trigger line, with real names.
    cue_lines = parse_dialogue_lines(raw_sample["cue_dialogue"], speaker_a, speaker_b)
    trigger_lines = parse_dialogue_lines(raw_sample["trigger_query"], speaker_a, speaker_b)
    trigger_speaker, trigger_text = trigger_lines[0]
    number_of_cue_turns = len(cue_lines)

    # Step 5: build the new list of turns (base turns before, cue, base turns after).
    cue_date_text = write_locomo_date(cue_date)
    new_turns = []
    cue_turn_numbers = []

    for turn in base_turns:
        if turn["session_number"] < cue_session_number:
            new_turns.append(copy.deepcopy(turn))

    for cue_line_position, (speaker, text) in enumerate(cue_lines):
        cue_turn_number = insert_position + cue_line_position
        cue_turn = make_turn(
            turn_number=cue_turn_number,
            session_number=cue_session_number,
            session_id=CUE_SESSION_ID,
            session_date=cue_date_text,
            speaker=speaker,
            text=text,
        )
        new_turns.append(cue_turn)
        cue_turn_numbers.append(cue_turn_number)

    for turn in base_turns:
        if turn["session_number"] >= cue_session_number:
            moved_turn = copy.deepcopy(turn)
            moved_turn["turn_number"] = turn["turn_number"] + number_of_cue_turns
            moved_turn["session_number"] = turn["session_number"] + 1
            new_turns.append(moved_turn)

    # Step 6: the question = the trigger; evidence = the cue turns.
    sample_id = f"{BENCHMARK_NAME}_{sample_index}"
    question = make_question(
        question_id=sample_id,
        question_type=raw_sample["relation_type"],
        question_text=trigger_text,
        correct_answer="",
        question_date=write_locomo_date(query_date),
        evidence_turn_numbers=cue_turn_numbers,
        evidence_source="marked_turns",
        is_abstention=False,
    )

    # Extra keys used by the search ladder and the answer test.
    cue_text_lines = []
    for speaker, text in cue_lines:
        cue_text_lines.append(f"{speaker}: {text}")
    question["trigger_speaker"] = trigger_speaker
    question["cue_text"] = "\n".join(cue_text_lines)
    question["time_gap"] = raw_sample["time_gap"]
    question["time_gap_days"] = time_gap_days

    conversation = make_conversation(
        benchmark_name=BENCHMARK_NAME,
        conversation_id=sample_id,
        turns=new_turns,
        questions=[question],
    )
    conversation["stitch"] = {
        "base_conversation_id": base_conversation["conversation_id"],
        "insert_position": insert_position,
        "number_of_cue_turns": number_of_cue_turns,
        "cue_session_number": cue_session_number,
        "cue_turn_numbers": cue_turn_numbers,
        "cue_date": cue_date_text,
        "query_date": write_locomo_date(query_date),
        "time_gap_days": time_gap_days,
    }
    return conversation


def load_locomo_plus(base_conversation_id=config.LOCOMO_PLUS_BASE_CONVERSATION_ID):
    """Read LoCoMo-Plus and return every sample as one conversation in the common format.

    Args:
        base_conversation_id (str): The LoCoMo development conversation the samples
            are placed into. Default: config.LOCOMO_PLUS_BASE_CONVERSATION_ID.

    Returns:
        list of dict: 401 conversations, in the raw file's order.

    Raises:
        FileNotFoundError: If LoCoMo-Plus or the LoCoMo split is missing.
    """
    raw_samples = read_raw_file(config.LOCOMO_PLUS_RAW_FILE)
    base_conversation = load_base_conversation(base_conversation_id)
    print(f"  Base conversation: {base_conversation_id} ({len(base_conversation['turns'])} turns)")

    conversations = []
    for sample_index, raw_sample in enumerate(tqdm(raw_samples, desc="Converting LoCoMo-Plus", unit="sample")):
        conversation = build_one_conversation(sample_index, raw_sample, base_conversation)
        conversations.append(conversation)

    return conversations


# ------------------------------------------------------------------
# The split
# ------------------------------------------------------------------
def split_by_relation_type(conversations, dev_share, random_seed):
    """Split so dev and test have the same mix of relation types.

    For each relation type, the ids are sorted, shuffled with the fixed seed,
    and the first part goes to dev.

    Args:
        conversations (list of dict): LoCoMo-Plus conversations (one question each).
        dev_share (float): Share of each type that goes to dev, between 0 and 1.
        random_seed (int): Seed for the shuffle.

    Returns:
        tuple: Two lists of conversation ids (str): dev_ids and test_ids.
    """
    random_generator = random.Random(random_seed)

    ids_per_type = {}
    for conversation in conversations:
        relation_type = conversation["questions"][0]["question_type"]
        if relation_type not in ids_per_type:
            ids_per_type[relation_type] = []
        ids_per_type[relation_type].append(conversation["conversation_id"])

    dev_ids = []
    test_ids = []
    for relation_type in sorted(ids_per_type):
        ids_of_this_type = sorted(ids_per_type[relation_type])
        random_generator.shuffle(ids_of_this_type)

        dev_count = round(len(ids_of_this_type) * dev_share)
        dev_ids.extend(ids_of_this_type[:dev_count])
        test_ids.extend(ids_of_this_type[dev_count:])

    return dev_ids, test_ids


def get_or_make_split(conversations, arguments):
    """Reuse the saved split if there is one; otherwise make it and save it.

    Args:
        conversations (list of dict): Every LoCoMo-Plus conversation.
        arguments (argparse.Namespace): remake_split, dev_share, seed, base_conversation.

    Returns:
        tuple: dev_ids and test_ids (lists of str).
    """
    split_ids_path = get_split_ids_file_path(BENCHMARK_NAME)

    if split_ids_path.exists() and not arguments.remake_split:
        print(f"  Using the saved split: {config.show_path(split_ids_path)}")
        with open(split_ids_path, "r", encoding="utf-8") as split_file:
            saved_split = json.load(split_file)
        return saved_split["dev"], saved_split["test"]

    dev_ids, test_ids = split_by_relation_type(conversations, arguments.dev_share, arguments.seed)

    split_to_save = {
        "benchmark": BENCHMARK_NAME,
        "seed": arguments.seed,
        "settings": {
            "dev_share": arguments.dev_share,
            "base_conversation_id": arguments.base_conversation,
        },
        "dev": dev_ids,
        "test": test_ids,
    }
    with open(split_ids_path, "w", encoding="utf-8") as split_file:
        json.dump(split_to_save, split_file, indent=2)

    print(f"  Made a new split and saved it: {config.show_path(split_ids_path)}")
    return dev_ids, test_ids


def pick_conversations(conversations, wanted_ids):
    """Return the conversations whose ids are in a list, in the order of that list.

    Args:
        conversations (list of dict): Every conversation.
        wanted_ids (list of str): The ids to pick.

    Returns:
        list of dict: The picked conversations.

    Raises:
        ValueError: If an id is not in the data (the raw file changed).
    """
    conversation_by_id = {}
    for conversation in conversations:
        conversation_by_id[conversation["conversation_id"]] = conversation

    picked = []
    for conversation_id in wanted_ids:
        if conversation_id not in conversation_by_id:
            raise ValueError(f"{conversation_id} from the saved split is not in the data. The raw file may have changed.")
        picked.append(conversation_by_id[conversation_id])
    return picked


# ------------------------------------------------------------------
# Printing a check
# ------------------------------------------------------------------
def print_sample(conversation):
    """Print one sample: the cue in its place (with a turn before and after) and the trigger.

    Args:
        conversation (dict): One LoCoMo-Plus conversation.

    Returns:
        None.
    """
    question = conversation["questions"][0]
    stitch = conversation["stitch"]
    turns = conversation["turns"]

    print()
    print(f"  {conversation['conversation_id']} | {question['question_type']} | {question['time_gap']} ({stitch['time_gap_days']} days)")
    print(f"  Cue session {stitch['cue_session_number']} on {stitch['cue_date']}, turns {stitch['cue_turn_numbers']}")

    first_shown = max(0, stitch["insert_position"] - 1)
    last_shown = min(len(turns) - 1, stitch["insert_position"] + stitch["number_of_cue_turns"])
    for turn in turns[first_shown:last_shown + 1]:
        marker = "   "
        if turn["turn_number"] in stitch["cue_turn_numbers"]:
            marker = "CUE"
        print(f"    {marker} [turn {turn['turn_number']}, {turn['session_date']}] {turn['speaker']}: {turn['text'][:90]}")

    print(f"    TRIGGER [{question['question_date']}] {question['trigger_speaker']}: {question['question']}")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    """Convert LoCoMo-Plus, make (or reuse) the split, save both parts and print a check."""
    arguments = parse_arguments()

    print("=" * 60)
    print(f"LoCoMo-Plus -> common format | base conversation: {arguments.base_conversation}")
    print("=" * 60)

    # Step 1: convert every sample.
    conversations = load_locomo_plus(arguments.base_conversation)

    # Step 2: the split.
    dev_ids, test_ids = get_or_make_split(conversations, arguments)
    dev_conversations = pick_conversations(conversations, dev_ids)
    test_conversations = pick_conversations(conversations, test_ids)

    # Step 3: save both parts.
    dev_path = get_processed_file_path(BENCHMARK_NAME, "dev")
    test_path = get_processed_file_path(BENCHMARK_NAME, "test")
    save_conversations(dev_conversations, dev_path)
    save_conversations(test_conversations, test_path)

    # Step 4: counts per relation type.
    dev_counts = count_questions_per_type(dev_conversations)
    test_counts = count_questions_per_type(test_conversations)
    print()
    print(f"  {'Relation type':<14} {'Dev':>5} {'Test':>5}")
    print(f"  {'-' * 14} {'-' * 5} {'-' * 5}")
    for relation_type in sorted(dev_counts):
        print(f"  {relation_type:<14} {dev_counts[relation_type]:>5} {test_counts.get(relation_type, 0):>5}")
    print(f"  {'total':<14} {len(dev_conversations):>5} {len(test_conversations):>5}")

    # Step 5: where the cues landed, and samples whose cue comes after every old session.
    cues_after_last_session = 0
    single_line_cues = 0
    for conversation in dev_conversations:
        stitch = conversation["stitch"]
        if stitch["insert_position"] + stitch["number_of_cue_turns"] == len(conversation["turns"]):
            cues_after_last_session = cues_after_last_session + 1
        if stitch["number_of_cue_turns"] == 1:
            single_line_cues = single_line_cues + 1
    print()
    print(f"  Dev samples whose cue comes after every old session (right before the trigger): {cues_after_last_session}")
    print(f"  Dev samples with a one-line cue (no reply from the other speaker): {single_line_cues}")

    # Step 6: a few samples, to check by eye.
    for conversation in dev_conversations[:arguments.show]:
        print_sample(conversation)

    print()
    print(f"  Saved: {config.show_path(dev_path)} and {config.show_path(test_path)}")


if __name__ == "__main__":
    main()
