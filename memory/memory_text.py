"""
Writes the memory text the answer model reads, within a token budget.

Both searches (graph and plain) use these same functions, so the only
difference between them is WHICH lines they pick, never how the lines are
written or counted. That keeps the comparison fair.

What a memory looks like:

    Facts found:
    - karim | allergic to | peanuts
    - user | plans to cook | chicken satay with peanut sauce

    Original chat lines (oldest first):
    [session 1 | turn 4] user: He is allergic to peanuts.
    [session 1 | turn 5] user: I was thinking of cooking chicken satay with peanut sauce.

The "Facts found" part appears only for the graph search, and only when
config.MEMORY_SHOW_TRIPLETS is True.

How to use it:

    from memory.memory_text import estimate_tokens, format_turn, write_memory_text
"""

import config


def estimate_tokens(text):
    """Estimate how many tokens a text uses, without a model.

    Uses config.CHARACTERS_PER_TOKEN_ESTIMATE characters per token, rounded up.

    Args:
        text (str): Any text.

    Returns:
        int: The estimated tokens (0 for empty text).

    Example:
        estimate_tokens("karim allergic to peanuts")  ->  9   (25 characters / 3, rounded up)
    """
    characters_per_token = config.CHARACTERS_PER_TOKEN_ESTIMATE
    return (len(text) + characters_per_token - 1) // characters_per_token


def format_triplet(triplet):
    """Write one triplet as one memory line.

    Args:
        triplet (dict): With "subject", "relation" and "object".

    Returns:
        str: For example "- karim | allergic to | peanuts".

    Example:
        format_triplet({"subject": "karim", "relation": "allergic to", "object": "peanuts"})
        ->  "- karim | allergic to | peanuts"
    """
    return f"- {triplet['subject']} | {triplet['relation']} | {triplet['object']}"


def format_turn(turn):
    """Write one chat line with its date and turn number.

    The text is cut to config.MEMORY_LINE_MAX_CHARACTERS, so one very long line
    cannot fill the whole budget.

    Args:
        turn (dict): A turn in the common format.

    Returns:
        str: For example "[2023/05/20 (Sat) 02:21 | turn 4] user: He is allergic to peanuts."

    Example:
        format_turn({"turn_number": 4, "session_number": 0, "session_date": "session 1",
                     "speaker": "user", "text": "He is allergic to peanuts."})
        ->  "[session 1 | turn 4] user: He is allergic to peanuts."
    """
    text = turn["text"]
    if len(text) > config.MEMORY_LINE_MAX_CHARACTERS:
        text = text[: config.MEMORY_LINE_MAX_CHARACTERS] + " ...(cut)"

    date_label = turn.get("session_date", "")
    if date_label == "":
        date_label = f"session {turn['session_number'] + 1}"

    return f"[{date_label} | turn {turn['turn_number']}] {turn['speaker']}: {text}"


def write_memory_text(triplets, turns):
    """Write the full memory: the triplets (if shown), then the chat lines oldest first.

    Args:
        triplets (list of dict): Triplets to list (may be empty; plain search gives none).
        turns (list of dict): Chat lines to include, in any order.

    Returns:
        str: The memory text.

    Example:
        write_memory_text([], [turn_4, turn_5])
        ->  "Original chat lines (oldest first):\\n[session 1 | turn 4] user: ..."
    """
    lines = []

    if config.MEMORY_SHOW_TRIPLETS and len(triplets) > 0:
        lines.append("Facts found:")
        for triplet in triplets:
            lines.append(format_triplet(triplet))
        lines.append("")

    sorted_turns = sorted(turns, key=get_turn_number)
    lines.append("Original chat lines (oldest first):")
    for turn in sorted_turns:
        lines.append(format_turn(turn))

    return "\n".join(lines)


def get_turn_number(turn):
    """Return a turn's number (used for sorting turns oldest first).

    Args:
        turn (dict): A turn.

    Returns:
        int: Its turn number.

    Example:
        get_turn_number({"turn_number": 4})  ->  4
    """
    return turn["turn_number"]
