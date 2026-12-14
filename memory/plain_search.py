"""
Step 1c: plain search (plain RAG), the baseline, exactly like the notebook's plain_rag.

No triplets and no graph: every chat line is compared with the question by
meaning, and the k closest lines (config.PLAIN_SEARCH_LINES) are the context,
written oldest first.

    Question: "Where do I study?"
    closest lines: turn 0 (0.71), turn 7 (0.38), ...
    context:
        [session 1 | turn 0] user: Hi, I am Rahim and I study CSE at North South University.
        [session 1 | turn 7] user: I live in Bashundhara.

Check this step by itself (no Groq calls):

    python -m memory.plain_search
    python -m memory.plain_search --question "Where do I live?"

Public functions: plain_search(question_text)
"""

import argparse
import time

import numpy

import config
from memory.embedder import embed_texts
from memory.memory_text import estimate_tokens
from memory.memory_text import format_turn
from memory.memory_text import write_line_context


class PlainSearch:
    """Finds the k chat lines closest in meaning to a question (no graph).

    Attributes:
        turns (list of dict): The chat's turns (common format).
        turn_vectors (numpy.ndarray): One meaning vector per turn (the notebook's line_vectors).

    Example:
        plain_search = PlainSearch(conversation)
        found = plain_search.plain_search("Where do I study?")
    """

    def __init__(self, conversation):
        """Make the meaning vector of every chat line.

        Args:
            conversation (dict): A conversation in the common format.

        Example:
            PlainSearch(conversation)
        """
        self.turns = conversation["turns"]

        turn_texts = []
        for turn in self.turns:
            turn_texts.append(f"{turn['speaker']}: {turn['text']}")
        self.turn_vectors = embed_texts(turn_texts)

    def plain_search(self, question_text):
        """Take the k closest chat lines as the context.

        Args:
            question_text (str): The question.

        Returns:
            dict: Same keys as TripletGraph.graph_search:
                memory_text, context_facts (always []), source_lines, turn_numbers,
                triplet_count (always 0), memory_tokens, search_seconds, trace ({"closest": ["turn 0 (0.71)", ...]}).

        Example:
            found = plain_search.plain_search("Where do I study?")
            found["turn_numbers"]  ->  [0, 2, 7, 9]
        """
        start_time = time.time()
        if len(self.turns) == 0:
            return {"memory_text": "", "context_facts": [], "source_lines": [], "turn_numbers": [],
                    "triplet_count": 0, "memory_tokens": 0,
                    "search_seconds": 0.0, "trace": {"closest": []}}

        # How close every line is to the question; keep the k closest.
        question_vector = embed_texts([question_text])[0]
        similarities = self.turn_vectors @ question_vector

        chosen_turns = []
        closest_labels = []
        for position in numpy.argsort(-similarities)[: config.PLAIN_SEARCH_LINES]:
            turn = self.turns[int(position)]
            chosen_turns.append(turn)
            closest_labels.append(f"turn {turn['turn_number']} ({similarities[int(position)]:.2f})")

        # The context: the chosen lines, oldest first.
        memory_text = write_line_context(chosen_turns)

        turn_numbers = []
        for turn in chosen_turns:
            turn_numbers.append(turn["turn_number"])
        turn_numbers.sort()

        # Saved for contexts.txt: plain search has no facts; its sources are the chosen lines.
        turn_by_number = {}
        for turn in chosen_turns:
            turn_by_number[turn["turn_number"]] = turn
        source_lines = []
        for turn_number in turn_numbers:
            source_lines.append(format_turn(turn_by_number[turn_number]))

        return {
            "memory_text": memory_text,
            "context_facts": [],
            "source_lines": source_lines,
            "turn_numbers": turn_numbers,
            "triplet_count": 0,
            "memory_tokens": estimate_tokens(memory_text),
            "search_seconds": time.time() - start_time,
            "trace": {"closest": closest_labels},
        }


# ------------------------------------------------------------------
# Check this step by itself
# ------------------------------------------------------------------
def main():
    """Run the plain search on one chat (no Groq calls) and print the lines it picks.

    Returns:
        None.
    """
    from memory.triplet_extractor import load_one_conversation

    parser = argparse.ArgumentParser(description="Step 1c check: plain search on one chat.")
    parser.add_argument("--benchmark", choices=["toy", "dmr", "longmemeval_s"], default="toy",
                        help="Which chat to use. Default: toy.")
    parser.add_argument("--split", choices=["dev", "test"], default=config.DEFAULT_SPLIT,
                        help=f"Split of the benchmark. Default: {config.DEFAULT_SPLIT}.")
    parser.add_argument("--conversation-index", type=int, default=0, help="Which chat, from 0. Default: 0.")
    parser.add_argument("--question", default="", help="Your own question (default: the chat's own questions).")
    parser.add_argument("--k", type=int, default=config.PLAIN_SEARCH_LINES,
                        help=f"How many closest lines. Default: {config.PLAIN_SEARCH_LINES}.")
    arguments = parser.parse_args()

    config.PLAIN_SEARCH_LINES = arguments.k
    conversation = load_one_conversation(arguments.benchmark, arguments.split, arguments.conversation_index)
    plain_search = PlainSearch(conversation)

    print("=" * 70)
    print(f"Step 1c check | plain search on {conversation['conversation_id']} | k {arguments.k}")
    print("=" * 70)

    questions_to_search = []
    if arguments.question != "":
        questions_to_search.append((arguments.question, []))
    else:
        for question in conversation["questions"]:
            questions_to_search.append((question["question"], question.get("evidence_turn_numbers", [])))

    for question_text, evidence_turn_numbers in questions_to_search:
        found = plain_search.plain_search(question_text)
        print("-" * 70)
        print(f"Q: {question_text}")
        print(f"  closest lines: {', '.join(found['trace']['closest'])}")
        if len(evidence_turn_numbers) > 0:
            missing = sorted(set(evidence_turn_numbers) - set(found["turn_numbers"]))
            if len(missing) == 0:
                print(f"  evidence {evidence_turn_numbers}: ALL found")
            else:
                print(f"  evidence {evidence_turn_numbers}: MISSING {missing}")
        print(found["memory_text"])


if __name__ == "__main__":
    main()
