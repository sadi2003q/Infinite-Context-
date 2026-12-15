"""
Graph RAG, part 1: the triplet maker (the notebook's Triplet / TripletList cells and the extraction loop).

Every chat line becomes facts called triplets: (subject, relation, object).

    line: "User: He is allergic to peanuts."   (previous line: "My friend Karim is coming ...")
    triplets: Karim | allergic to | peanuts

Exactly like the notebook:
    - Triplet and TripletList describe the answer format (pydantic).
    - LangChain's structured output makes the model answer in that format.
    - ONE call per line; the 3 previous lines are shown only to understand he/she/it.

The only differences from the notebook:
    - The model is a Groq model, and the call goes through harness/groq_client.py
      (ask_with_format), so API keys switch by themselves on limits.
    - The triplets of each chat are saved in results/triplets/<model>/<chat id>.json
      after every line. A rerun (or a stopped run) makes no call twice.

How to use it:

    from graphrag.triplet_maker import make_triplets

    facts, unreadable_lines = make_triplets(groq_client, conversation_lines, "dmr_000")
    facts[0]  ->  {"subject": "Karim", "relation": "allergic to", "object": "peanuts", "line": 4}
"""

import json

from pydantic import BaseModel
from pydantic import Field
from tqdm import tqdm

import config


# ------------------------------------------------------------------
# The answer format (the notebook's cell)
# ------------------------------------------------------------------
class Triplet(BaseModel):
    """One fact: who or what it is about, the relation, and the other thing."""

    subject: str = Field(description="Who or what the fact is about")
    relation: str = Field(description="Short relation such as allergic to")
    object: str = Field(description="The other thing in the fact")


class TripletList(BaseModel):
    """All facts of one line (the list may be empty)."""

    triplet_list: list[Triplet] = Field(description="List of triplets, may be empty as well")


# ------------------------------------------------------------------
# The prompt (the notebook's prompt; speakers named by their label)
# ------------------------------------------------------------------
PROMPT_TEMPLATE = """
Extract facts from the CURRENT line only.
Use the PREVIOUS lines only to understand words like he, she, it.
Call each speaker by the name written before the colon (for example "User" or "Speaker 1"); replace I, me, my with that name.
Greetings, questions and suggestions give an empty list.

previous : {previous}
current: {line}
"""


# ------------------------------------------------------------------
# The extraction loop (the notebook's cell, one call per line)
# ------------------------------------------------------------------
def make_triplets(groq_client, conversation_lines, conversation_id, model_choice=config.TRIPLET_MODEL):
    """Extract the triplets of every line of one chat (saved triplets are reused).

    Args:
        groq_client (GroqClient): The shared client (key switching is inside it).
        conversation_lines (list of str): The chat, one string per line, for example
            ["[session 1] User: Hi, I am Rahim ...", ...] (like the notebook's `conversation`).
        conversation_id (str): The chat's id, used as the save file name.
        model_choice (str): "helper" (HELPER_MODEL_NAME) or "main" (MAIN_MODEL_NAME).

    Returns:
        tuple: (facts, unreadable_lines)
            - facts (list of dict): subject, relation, object and line (the line number)
            - unreadable_lines (int): lines whose model reply did not fit the format

    Raises:
        AllKeysUsedUpError: If every key is used up. Lines done so far are saved,
            so the next run continues from the next line.

    Example:
        facts, unreadable_lines = make_triplets(groq_client, lines, "toy")
        facts[0]  ->  {"subject": "User", "relation": "is", "object": "Rahim", "line": 0}
    """
    # The model and its settings.
    if model_choice == "main":
        model_name = config.MAIN_MODEL_NAME
        temperature = config.MAIN_MODEL_TEMPERATURE
        extra_settings = config.MAIN_MODEL_EXTRA_SETTINGS
    else:
        model_name = config.HELPER_MODEL_NAME
        temperature = config.HELPER_MODEL_TEMPERATURE
        extra_settings = config.HELPER_MODEL_EXTRA_SETTINGS

    # Start from the saved file (if any): the facts so far and how many lines are done.
    save_path = config.TRIPLETS_FOLDER / model_name.replace("/", "__") / f"{conversation_id}.json"
    saved = load_saved_triplets(save_path)
    facts = saved["facts"]
    unreadable_lines = saved["unreadable_lines"]
    first_line_to_do = saved["lines_done"]

    progress_bar = tqdm(
        total=len(conversation_lines),
        initial=first_line_to_do,
        desc=f"  triplets {conversation_id}",
        unit="line",
        leave=False,
        disable=(first_line_to_do >= len(conversation_lines)),
    )

    for i in range(first_line_to_do, len(conversation_lines)):
        line = conversation_lines[i]
        previous = "\n".join(conversation_lines[max(0, i - config.TRIPLET_PREVIOUS_LINES):i])
        prompt = PROMPT_TEMPLATE.format(previous=previous, line=line)

        # extractor.invoke(prompt), through the Groq client.
        result = groq_client.ask_with_format(
            prompt_text=prompt,
            output_format=TripletList,
            model_name=model_name,
            role="triplets",
            temperature=temperature,
            extra_settings=extra_settings,
            output_method=config.TRIPLET_OUTPUT_METHOD,
            max_output_tokens=config.TRIPLET_MAX_OUTPUT_TOKENS,
        )

        # A reply that did not fit the format gives no facts for this line.
        if result is None:
            unreadable_lines = unreadable_lines + 1
        else:
            for t in result.triplet_list:
                facts.append({
                    "subject": t.subject,
                    "relation": t.relation,
                    "object": t.object,
                    "line": i,
                })

        # Save after every line, so a stopped run continues from the next line.
        save_triplets(save_path, facts, unreadable_lines, lines_done=i + 1)
        progress_bar.update(1)

    progress_bar.close()
    return facts, unreadable_lines


def load_saved_triplets(save_path):
    """Load a chat's saved triplets, or an empty start if there is no file yet.

    Args:
        save_path (pathlib.Path): The chat's save file.

    Returns:
        dict: "facts" (list), "unreadable_lines" (int), "lines_done" (int).
    """
    if not save_path.exists():
        return {"facts": [], "unreadable_lines": 0, "lines_done": 0}

    with open(save_path, "r", encoding="utf-8") as save_file:
        return json.load(save_file)


def save_triplets(save_path, facts, unreadable_lines, lines_done):
    """Save a chat's triplets so far (the file is replaced each time).

    Args:
        save_path (pathlib.Path): The chat's save file.
        facts (list of dict): The facts so far.
        unreadable_lines (int): Lines with a reply that did not fit the format.
        lines_done (int): How many lines are done.

    Returns:
        None.
    """
    save_path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"lines_done": lines_done, "unreadable_lines": unreadable_lines, "facts": facts}
    with open(save_path, "w", encoding="utf-8") as save_file:
        json.dump(saved, save_file, ensure_ascii=False, indent=1)
