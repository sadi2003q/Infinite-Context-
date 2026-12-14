"""
Step 1c: plain search (plain RAG), the baseline the graph search must beat.

No triplets and no graph: every chat line is compared with the question by
meaning, and the closest lines go into memory until the token budget is full.

    Question: "Where do I study?"
    closest lines: [turn 0] user: Hi, I am Rahim and I study CSE at North South University.  (0.71)
                   [turn 7] user: I live in Bashundhara.                                     (0.38)

It uses the same embedding model, the same budget and the same memory format
as the graph search (memory/memory_text.py), so a difference in results comes
only from WHICH lines each search picks.

Check this step by itself:

    python -m memory.plain_search
    python -m memory.plain_search --question "Where do I live?"

Public functions: plain_search(question_text, budget_tokens)
"""

import argparse
import time

import numpy

import config
from memory.embedder import embed_texts
from memory.memory_text import estimate_tokens
from memory.memory_text import format_turn
from memory.memory_text import write_memory_text


class PlainSearch:
    """Finds the chat lines closest in meaning to a question (no graph).

    Attributes:
        turns (list of dict): The chat's turns (common format).
        turn_vectors (numpy.ndarray): One meaning vector per turn.

    Example:
        plain_search = PlainSearch(conversation)
        found = plain_search.plain_search("Where do I study?", budget_tokens=300)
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

    def plain_search(self, question_text, budget_tokens=config.MEMORY_BUDGET_TOKENS):
        """Put the closest chat lines into memory until the budget is full.

        Args:
            question_text (str): The question.
            budget_tokens (int): The most tokens the memory may use.
                Default: config.MEMORY_BUDGET_TOKENS.

        Returns:
            dict: Same keys as TripletGraph.graph_search:
                memory_text, turn_numbers, triplet_count (always 0), memory_tokens,
                search_seconds, trace ({"closest": ["turn 0 (0.71)", ...]}).

        Example:
            found = plain_search.plain_search("Where do I study?", 300)
            found["turn_numbers"]  ->  [0, 7]
        """
        start_time = time.time()
        if len(self.turns) == 0:
            return {"memory_text": "", "turn_numbers": [], "triplet_count": 0, "memory_tokens": 0,
                    "search_seconds": 0.0, "trace": {"closest": []}}

        # How close every line is to the question, closest first.
        question_vector = embed_texts([question_text])[0]
        similarities = self.turn_vectors @ question_vector
        ranked_positions = numpy.argsort(-similarities)

        # Add the closest lines while they fit (the header also costs tokens).
        chosen_turns = []
        closest_labels = []
        used_tokens = estimate_tokens("Original chat lines (oldest first):\n")
        for position in ranked_positions:
            turn = self.turns[int(position)]
            cost = estimate_tokens(format_turn(turn)) + 1
            if used_tokens + cost > budget_tokens:
                continue
            chosen_turns.append(turn)
            closest_labels.append(f"turn {turn['turn_number']} ({similarities[int(position)]:.2f})")
            used_tokens = used_tokens + cost

        memory_text = write_memory_text([], chosen_turns)
        turn_numbers = []
        for turn in chosen_turns:
            turn_numbers.append(turn["turn_number"])
        turn_numbers.sort()
        return {
            "memory_text": memory_text,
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
    parser.add_argument("--budget", type=int, default=300, help="Memory size in tokens. Default: 300.")
    arguments = parser.parse_args()

    conversation = load_one_conversation(arguments.benchmark, arguments.split, arguments.conversation_index)
    plain_search = PlainSearch(conversation)

    print("=" * 70)
    print(f"Step 1c check | plain search on {conversation['conversation_id']} | budget {arguments.budget} tokens")
    print("=" * 70)

    questions_to_search = []
    if arguments.question != "":
        questions_to_search.append((arguments.question, []))
    else:
        for question in conversation["questions"]:
            questions_to_search.append((question["question"], question.get("evidence_turn_numbers", [])))

    for question_text, evidence_turn_numbers in questions_to_search:
        found = plain_search.plain_search(question_text, arguments.budget)
        print("-" * 70)
        print(f"Q: {question_text}")
        print(f"  closest lines: {', '.join(found['trace']['closest'][:10])}")
        if len(evidence_turn_numbers) > 0:
            missing = sorted(set(evidence_turn_numbers) - set(found["turn_numbers"]))
            if len(missing) == 0:
                print(f"  evidence {evidence_turn_numbers}: ALL found")
            else:
                print(f"  evidence {evidence_turn_numbers}: MISSING {missing}")
        print(found["memory_text"])


if __name__ == "__main__":
    main()
