"""
Writes the context text the answer model reads, in the same shape as the notebook.

Graph search context (one "Fact" + its "Source" line per triplet, like graph_rag):

    Fact: karim allergic to peanuts
    Source: [session 1 | turn 4] user: He is allergic to peanuts.
    Fact: user plans to cook chicken satay with peanut sauce
    Source: [session 1 | turn 5] user: I was thinking of cooking chicken satay with peanut sauce.

Plain search context (the chosen lines in time order, like plain_rag):

    [session 1 | turn 2] user: My friend Karim is coming for dinner on Friday.
    [session 1 | turn 9] user: Actually, dinner moved to Saturday.

Each source line also shows its date and turn number, so the answer model can
"trust the later one" when two lines disagree.

How to use it:

    from memory.memory_text import write_fact_context, write_line_context, estimate_tokens
"""

import config


def estimate_tokens(text):
    """Estimate how many tokens a text uses, without a model (only to report context size).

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
    """Write one triplet as "subject relation object", the notebook's fact text.

    Args:
        triplet (dict): With "subject", "relation" and "object".

    Returns:
        str: For example "karim allergic to peanuts".

    Example:
        format_triplet({"subject": "karim", "relation": "allergic to", "object": "peanuts"})
        ->  "karim allergic to peanuts"
    """
    return f"{triplet['subject']} {triplet['relation']} {triplet['object']}"


def format_turn(turn):
    """Write one chat line with its date and turn number.

    The text is cut to config.MEMORY_LINE_MAX_CHARACTERS, so one very long line
    (for example a long assistant answer in LongMemEval) cannot fill the request.

    Args:
        turn (dict): A turn in the common format.

    Returns:
        str: For example "[session 1 | turn 4] user: He is allergic to peanuts."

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


def write_fact_context(triplets, turn_by_number):
    """Write the graph search context: "Fact: ..." then "Source: ..." for every triplet.

    Args:
        triplets (list of dict): The triplets of the region, in order.
        turn_by_number (dict): {turn_number: turn}, to find each triplet's source line.

    Returns:
        str: The context text ("" if there are no triplets).

    Example:
        write_fact_context([karim_triplet], turn_by_number)
        ->  "Fact: karim allergic to peanuts\\nSource: [session 1 | turn 4] user: He is allergic to peanuts."
    """
    lines = []
    for triplet in triplets:
        source_turn = turn_by_number[triplet["turn_number"]]
        lines.append(f"Fact: {format_triplet(triplet)}")
        lines.append(f"Source: {format_turn(source_turn)}")
    return "\n".join(lines)


def write_line_context(turns):
    """Write the plain search context: the chosen chat lines, oldest first.

    Args:
        turns (list of dict): The chosen lines, in any order.

    Returns:
        str: One line per turn, sorted by turn number.

    Example:
        write_line_context([turn_9, turn_2])
        ->  "[session 1 | turn 2] user: My friend Karim ...\\n[session 1 | turn 9] user: Actually, ..."
    """
    sorted_turns = sorted(turns, key=get_turn_number)

    lines = []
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
