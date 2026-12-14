"""
Step 1b: the knowledge graph of one chat, and the graph search (the notebook's method).

Input: one conversation and its triplets (from memory/triplet_extractor.py).

The knowledge graph (like the notebook's networkx MultiDiGraph):
    Every triplet ("karim", "allergic to", "peanuts") is one link from the node
    "karim" to the node "peanuts", labelled "allergic to".

The graph search, exactly the notebook's three steps:
    1. search_fact: the k triplets closest to the question by meaning
       (k = config.GRAPH_START_TRIPLETS).
    2. expend: from their nodes, walk `radius` steps (config.GRAPH_RADIUS) and
       add EVERY link going in or out of each reached node. This is the
       "region" around the start triplets. Speaker nodes are skipped, like
       frontier.discard("user") in the notebook (in DMR the speakers are
       "speaker 1" and "speaker 2", in LongMemEval "user" and "assistant").
       If the region has more than max_fact triplets (config.GRAPH_MAX_TRIPLETS),
       only the ones closest to the question are kept.
    3. graph_rag context: for every triplet, "Fact: ..." and "Source: <its chat line>".

Every search also returns its TRACE (the start triplets and the triplets added
by the walk), so a wrong answer can be traced back to the step that went wrong.

Check this step by itself (prints the graph size and each toy question's region):

    python -m memory.triplet_graph
    python -m memory.triplet_graph --question "Is my dinner plan safe for my guest?"

Public functions: graph_search(question_text), get_stats()
Private functions (start with "_"): small steps used inside the class.
"""

import argparse
import time

import networkx
import numpy
from tqdm import tqdm

import config
from memory.embedder import embed_texts
from memory.memory_text import estimate_tokens
from memory.memory_text import format_triplet
from memory.memory_text import format_turn
from memory.memory_text import write_fact_context


class TripletGraph:
    """The knowledge graph of one chat, searched like the notebook (k, radius, max_fact).

    Attributes:
        turns (list of dict): The chat's turns (common format).
        turn_by_number (dict): {turn_number: turn}.
        triplets (list of dict): subject, relation, object, turn_number.
        graph (networkx.MultiDiGraph): Nodes = names; one link per triplet,
            with "relation" and "triplet_index" stored on the link.
        speaker_nodes (set of str): The speakers' names; the walk skips them.
        triplet_vectors (numpy.ndarray): One meaning vector per triplet.
        build_seconds (float): Time to build the graph and the vectors.
        verbose (bool): Print every step.

    Example:
        triplet_graph = TripletGraph(conversation, triplets)
        found = triplet_graph.graph_search("When is the dinner?")
    """

    def __init__(self, conversation, triplets, verbose=False):
        """Build the graph and the meaning vectors of the triplets.

        Args:
            conversation (dict): A conversation in the common format.
            triplets (list of dict): From TripletExtractor.extract_from_conversation.
                May be empty (then the search finds nothing).
            verbose (bool): Print every step. Default: False.

        Example:
            TripletGraph(conversation, triplets, verbose=True)
        """
        start_time = time.time()
        self.verbose = verbose
        self.turns = conversation["turns"]
        self.triplets = triplets

        self.turn_by_number = {}
        for turn in self.turns:
            self.turn_by_number[turn["turn_number"]] = turn

        # The graph: one link per triplet (the notebook's g.add_edge loop).
        self.graph = networkx.MultiDiGraph()
        for triplet_index in range(len(self.triplets)):
            triplet = self.triplets[triplet_index]
            self.graph.add_edge(
                triplet["subject"],
                triplet["object"],
                relation=triplet["relation"],
                triplet_index=triplet_index,
            )

        # The speakers (the notebook's "user"): the walk never goes through them.
        self.speaker_nodes = set()
        for turn in self.turns:
            self.speaker_nodes.add(turn["speaker"].lower().strip())

        # The meaning vector of every triplet (the notebook's fact_vector).
        triplet_texts = []
        for triplet in self.triplets:
            triplet_texts.append(format_triplet(triplet))
        self.triplet_vectors = embed_texts(triplet_texts)

        self.build_seconds = time.time() - start_time
        self._print("__init__", f"{len(self.triplets)} triplets, {self.graph.number_of_nodes()} nodes")

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def graph_search(self, question_text):
        """Find the context for one question: start triplets, then the region around them.

        Args:
            question_text (str): The question.

        Returns:
            dict:
                - memory_text (str): the context the answer model reads ("Fact:" + "Source:" lines)
                - context_facts (list of str): the triplets found, for example "karim allergic to peanuts"
                - source_lines (list of str): the original chat lines behind them, oldest first
                - turn_numbers (list of int): the chat lines inside, in order
                - triplet_count (int): triplets inside
                - memory_tokens (int): estimated size of memory_text (only reported)
                - search_seconds (float)
                - trace (dict): "start" and "walked" = the triplets each step added

        Example:
            found = triplet_graph.graph_search("Is my dinner plan safe for my guest?")
            found["trace"]["walked"]  ->  ["karim allergic to peanuts (0.41, via karim, turn 4)"]
        """
        start_time = time.time()
        if len(self.triplets) == 0:
            return self._make_result([], start_time, {"start": [], "walked": []})

        # Step 1 (search_fact): how close every triplet is to the question; take the k closest.
        question_vector = embed_texts([question_text])[0]
        similarities = self.triplet_vectors @ question_vector
        start_indices = []
        for position in numpy.argsort(-similarities)[: config.GRAPH_START_TRIPLETS]:
            start_indices.append(int(position))

        # Step 2 (expend): the region around the start triplets.
        region_indices, reached_from_node = self._expand(start_indices)

        # Step 3 (max_fact): a region that is too big keeps only the closest triplets.
        if len(region_indices) > config.GRAPH_MAX_TRIPLETS:
            region_indices.sort(key=lambda index: float(similarities[index]), reverse=True)
            region_indices = region_indices[: config.GRAPH_MAX_TRIPLETS]

        # The trace: which step added each kept triplet.
        trace = {"start": [], "walked": []}
        start_set = set(start_indices)
        for triplet_index in region_indices:
            label = f"{format_triplet(self.triplets[triplet_index])} ({similarities[triplet_index]:.2f}"
            if triplet_index in start_set:
                label = label + f", turn {self.triplets[triplet_index]['turn_number']})"
                trace["start"].append(label)
            else:
                label = label + f", via {reached_from_node[triplet_index]}, turn {self.triplets[triplet_index]['turn_number']})"
                trace["walked"].append(label)

        return self._make_result(region_indices, start_time, trace)

    def get_stats(self):
        """Return the size of this graph (for the scaling table).

        Returns:
            dict: turns, triplets, nodes, links, build_seconds.

        Example:
            triplet_graph.get_stats()
            ->  {"turns": 10, "triplets": 9, "nodes": 9, "links": 9, "build_seconds": 0.4}
        """
        return {
            "turns": len(self.turns),
            "triplets": len(self.triplets),
            "nodes": self.graph.number_of_nodes(),
            "links": self.graph.number_of_edges(),
            "build_seconds": round(self.build_seconds, 2),
        }

    # ==================================================================
    # PRIVATE FUNCTIONS
    # ==================================================================
    def _expand(self, start_indices):
        """The notebook's expend: walk `radius` steps and add every link of each reached node.

        Args:
            start_indices (list of int): The start triplets (from search_fact).

        Returns:
            tuple: (region_indices, reached_from_node)
                - region_indices (list of int): start triplets first, then the
                  walked triplets in the order they were found (no repeats)
                - reached_from_node (dict): {walked triplet: the node it was reached from}

        Example:
            start: (karim, coming for, dinner)
            radius 1, walk from "karim" and "dinner"
            -> adds (karim, allergic to, peanuts), (karim, loves, spicy food), (dinner, moved to, saturday)
        """
        # The region starts with the start triplets ("subgraph = list(found)").
        region_indices = list(start_indices)
        in_region = set(start_indices)
        reached_from_node = {}

        # The first frontier: the start triplets' nodes, without the speakers.
        frontier_nodes = set()
        for triplet_index in start_indices:
            frontier_nodes.add(self.triplets[triplet_index]["subject"])
            frontier_nodes.add(self.triplets[triplet_index]["object"])
        frontier_nodes = frontier_nodes - self.speaker_nodes

        visited_nodes = set()
        for step_number in range(config.GRAPH_RADIUS):
            next_nodes = set()

            for node in sorted(frontier_nodes):
                visited_nodes.add(node)

                # Every link coming into or going out of this node.
                incoming_links = list(self.graph.in_edges(node, data=True))
                outgoing_links = list(self.graph.out_edges(node, data=True))
                all_links = incoming_links + outgoing_links

                for subject_node, object_node, link_data in all_links:
                    triplet_index = link_data["triplet_index"]
                    if triplet_index in in_region:
                        continue
                    region_indices.append(triplet_index)
                    in_region.add(triplet_index)
                    reached_from_node[triplet_index] = node
                    next_nodes.add(subject_node)
                    next_nodes.add(object_node)

            # The next frontier: new nodes only, without the speakers.
            next_nodes = next_nodes - self.speaker_nodes
            frontier_nodes = next_nodes - visited_nodes

        self._print("_expand", f"{len(start_indices)} start triplets -> region of {len(region_indices)} triplets")
        return region_indices, reached_from_node

    def _make_result(self, region_indices, start_time, trace):
        """Write the context of the region and put everything into one dictionary.

        Args:
            region_indices (list of int): The triplets in the region, in order.
            start_time (float): When the search started (time.time()).
            trace (dict): Which step added which triplet ("start", "walked").

        Returns:
            dict: See graph_search.
        """
        region_triplets = []
        turn_number_set = set()
        for triplet_index in region_indices:
            triplet = self.triplets[triplet_index]
            region_triplets.append(triplet)
            turn_number_set.add(triplet["turn_number"])

        memory_text = write_fact_context(region_triplets, self.turn_by_number)

        # Saved for contexts.txt: the facts found, and the original lines behind them (oldest first).
        context_facts = []
        for triplet in region_triplets:
            context_facts.append(format_triplet(triplet))
        source_lines = []
        for turn_number in sorted(turn_number_set):
            source_lines.append(format_turn(self.turn_by_number[turn_number]))

        return {
            "memory_text": memory_text,
            "context_facts": context_facts,
            "source_lines": source_lines,
            "turn_numbers": sorted(turn_number_set),
            "triplet_count": len(region_triplets),
            "memory_tokens": estimate_tokens(memory_text),
            "search_seconds": time.time() - start_time,
            "trace": trace,
        }

    def _print(self, function_name, message):
        """Print one line about a step, only when verbose is on.

        Args:
            function_name (str): Shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"  [{function_name}] {message}")


# ------------------------------------------------------------------
# Check this step by itself
# ------------------------------------------------------------------
def print_search(question_text, found, evidence_turn_numbers):
    """Print one search's region (start and walked triplets) and whether the evidence was found.

    Args:
        question_text (str): The question.
        found (dict): From graph_search.
        evidence_turn_numbers (list of int): Lines that hold the answer (may be empty).

    Returns:
        None.
    """
    print("-" * 70)
    print(f"Q: {question_text}")
    for step_name in ["start", "walked"]:
        print(f"  {step_name} ({len(found['trace'][step_name])}):")
        for label in found["trace"][step_name]:
            print(f"      {label}")

    print(f"  lines in context: {found['turn_numbers']} | about {found['memory_tokens']} tokens")
    if len(evidence_turn_numbers) > 0:
        missing = sorted(set(evidence_turn_numbers) - set(found["turn_numbers"]))
        if len(missing) == 0:
            print(f"  evidence {evidence_turn_numbers}: ALL found")
        else:
            print(f"  evidence {evidence_turn_numbers}: MISSING {missing}")


def main():
    """Build the graph of one chat (triplets from the cache or Groq) and print each question's region.

    Returns:
        None.
    """
    from harness.groq_client import GroqClient
    from memory.triplet_extractor import TripletExtractor
    from memory.triplet_extractor import load_one_conversation

    parser = argparse.ArgumentParser(description="Step 1b check: build the graph of one chat and show each region.")
    parser.add_argument("--benchmark", choices=["toy", "dmr", "longmemeval_s"], default="toy",
                        help="Which chat to use. Default: toy.")
    parser.add_argument("--split", choices=["dev", "test"], default=config.DEFAULT_SPLIT,
                        help=f"Split of the benchmark. Default: {config.DEFAULT_SPLIT}.")
    parser.add_argument("--conversation-index", type=int, default=0, help="Which chat, from 0. Default: 0.")
    parser.add_argument("--question", default="", help="Your own question (default: the chat's own questions).")
    parser.add_argument("--k", type=int, default=config.GRAPH_START_TRIPLETS,
                        help=f"Start triplets. Default: {config.GRAPH_START_TRIPLETS}.")
    parser.add_argument("--radius", type=int, default=config.GRAPH_RADIUS,
                        help=f"Graph steps to walk. Default: {config.GRAPH_RADIUS}.")
    parser.add_argument("--max-fact", type=int, default=config.GRAPH_MAX_TRIPLETS,
                        help=f"Most triplets in the region. Default: {config.GRAPH_MAX_TRIPLETS}.")
    parser.add_argument("--show-memory", action="store_true", help="Also print the context text.")
    parser.add_argument("--verbose", action="store_true", help="Print every step.")
    arguments = parser.parse_args()

    config.GRAPH_START_TRIPLETS = arguments.k
    config.GRAPH_RADIUS = arguments.radius
    config.GRAPH_MAX_TRIPLETS = arguments.max_fact

    conversation = load_one_conversation(arguments.benchmark, arguments.split, arguments.conversation_index)
    triplets = TripletExtractor(GroqClient(show_messages=False)).extract_from_conversation(conversation)
    triplet_graph = TripletGraph(conversation, triplets, verbose=arguments.verbose)

    print("=" * 70)
    print(f"Step 1b check | graph of {conversation['conversation_id']} | k {arguments.k} | "
          f"radius {arguments.radius} | max_fact {arguments.max_fact}")
    stats = triplet_graph.get_stats()
    print(f"turns {stats['turns']} | triplets {stats['triplets']} | nodes {stats['nodes']} | links {stats['links']}")
    print("=" * 70)

    # The questions to search: your own, or the chat's own (with their evidence lines).
    questions_to_search = []
    if arguments.question != "":
        questions_to_search.append((arguments.question, []))
    else:
        for question in conversation["questions"]:
            questions_to_search.append((question["question"], question.get("evidence_turn_numbers", [])))

    for question_text, evidence_turn_numbers in questions_to_search:
        found = triplet_graph.graph_search(question_text)
        print_search(question_text, found, evidence_turn_numbers)
        if arguments.show_memory:
            print(found["memory_text"])


if __name__ == "__main__":
    main()
