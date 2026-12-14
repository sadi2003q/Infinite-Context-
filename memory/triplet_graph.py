"""
Step 1b: the knowledge graph of one chat, and the graph search.

Input: one conversation and its triplets (from memory/triplet_extractor.py).

The knowledge graph:
    Every triplet ("karim", "allergic to", "peanuts") is one link from the node
    "karim" to the node "peanuts", labelled "allergic to". Two triplets that
    share a node are neighbours:

        user  --plans to cook-->  chicken satay with peanut sauce
        karim --allergic to-->    peanuts
        karim --coming for-->     dinner

The graph search (the notebook's method, made scalable), in four steps:
    1. Start: the triplets closest to the question by meaning
       (config.GRAPH_START_TRIPLETS).
    2. Walk: from the start triplets' nodes, add neighbour triplets, at most
       config.GRAPH_TRIPLETS_PER_NODE per node (closest to the question first),
       for config.GRAPH_WALK_STEPS steps. "Hub" nodes such as "user" are never
       walked through, because they link almost everything.
    3. Fill: if the budget is not full yet, add the next closest triplets.
    4. Memory: the triplets plus the ORIGINAL chat lines they came from, within
       the token budget. (Triplets are the index; the original lines are the content.)

Every search also returns its TRACE (which triplets started it, which were
reached by walking, which filled the rest), so a wrong answer can be traced
back to the step that went wrong.

What changed from the notebook, for scaling:
- "f not in subgraph" searched a list every time (slow for big graphs); sets are used.
- A popular node could add hundreds of triplets; now each node adds a few.
- Only "user" was skipped; now every speaker and every very connected node is a hub.
- Similarities to all triplets are one matrix product.
- The memory always fits the token budget and is sorted oldest first, with dates.

Check this step by itself (prints the graph size and each toy question's search path):

    python -m memory.triplet_graph
    python -m memory.triplet_graph --question "Is my dinner plan safe for my guest?"

Public functions: graph_search(question_text, budget_tokens), get_stats()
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
from memory.memory_text import write_memory_text


class TripletGraph:
    """The knowledge graph of one chat, searched by meaning and by walking links.

    Attributes:
        turns (list of dict): The chat's turns (common format).
        turn_by_number (dict): {turn_number: turn}.
        triplets (list of dict): subject, relation, object, turn_number.
        graph (networkx.MultiDiGraph): Nodes = names; one link per triplet.
        triplet_indices_by_node (dict): {node: list of triplet positions touching it}.
        hub_nodes (set of str): Nodes the walk never passes through.
        triplet_vectors (numpy.ndarray): One meaning vector per triplet.
        build_seconds (float): Time to build the graph and the vectors.
        verbose (bool): Print every step.

    Example:
        triplet_graph = TripletGraph(conversation, triplets)
        found = triplet_graph.graph_search("When is the dinner?", budget_tokens=300)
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

        self.graph = self._build_graph()
        self.triplet_indices_by_node = self._list_triplets_per_node()
        self.hub_nodes = self._find_hub_nodes()

        triplet_texts = []
        for triplet in self.triplets:
            triplet_texts.append(self._triplet_text(triplet))
        self.triplet_vectors = embed_texts(triplet_texts)

        self.build_seconds = time.time() - start_time
        self._print("__init__", f"{len(self.triplets)} triplets, {self.graph.number_of_nodes()} nodes, "
                                f"hubs: {sorted(self.hub_nodes)}")

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def graph_search(self, question_text, budget_tokens=config.MEMORY_BUDGET_TOKENS):
        """Find the memory for one question: start by meaning, walk the graph, fill the budget.

        Args:
            question_text (str): The question.
            budget_tokens (int): The most tokens the memory may use (100 or more makes sense).
                Default: config.MEMORY_BUDGET_TOKENS.

        Returns:
            dict: The found memory and how it was found:
                - memory_text (str): what the answer model reads
                - turn_numbers (list of int): chat lines inside, in order
                - triplet_count (int): triplets inside
                - memory_tokens (int): estimated tokens of memory_text
                - search_seconds (float)
                - trace (dict): "start", "walked", "fill" = lists of triplet texts
                  that were put into memory by each step, with similarity scores

        Example:
            found = triplet_graph.graph_search("Is my dinner plan safe for my guest?", 300)
            found["turn_numbers"]  ->  [2, 4, 5]
            found["trace"]["walked"]  ->  ["karim | allergic to | peanuts (0.41, via karim)"]
        """
        start_time = time.time()
        empty_trace = {"start": [], "walked": [], "fill": []}
        if len(self.triplets) == 0:
            return self._make_result("", [], 0, start_time, empty_trace)

        # Step 1: how close every triplet is to the question, by meaning.
        question_vector = embed_texts([question_text])[0]
        similarities = self.triplet_vectors @ question_vector
        ranked_indices = []
        for position in numpy.argsort(-similarities):
            ranked_indices.append(int(position))

        # Step 2: the start triplets (closest first).
        start_indices = ranked_indices[: config.GRAPH_START_TRIPLETS]

        # Step 3: walk the graph from the start triplets' nodes.
        walked_indices, reached_from_node = self._walk_graph(start_indices, similarities)

        # Step 4: the fill list (the next closest triplets).
        fill_indices = ranked_indices[: config.GRAPH_FILL_CANDIDATES]

        # Step 5: one ordered list without repeats, each triplet labelled with its step.
        ordered_indices = []
        step_by_index = {}
        for step_name, indices in [("start", start_indices), ("walked", walked_indices), ("fill", fill_indices)]:
            for triplet_index in indices:
                if triplet_index not in step_by_index:
                    step_by_index[triplet_index] = step_name
                    ordered_indices.append(triplet_index)

        # Step 6: pack the triplets and their original lines into the budget.
        chosen_indices, chosen_turn_numbers = self._pack(ordered_indices, budget_tokens)

        chosen_triplets = []
        for triplet_index in chosen_indices:
            chosen_triplets.append(self.triplets[triplet_index])
        chosen_turns = []
        for turn_number in chosen_turn_numbers:
            chosen_turns.append(self.turn_by_number[turn_number])
        memory_text = write_memory_text(chosen_triplets, chosen_turns)

        # Step 7: the trace: which step put each chosen triplet into memory.
        trace = {"start": [], "walked": [], "fill": []}
        for triplet_index in chosen_indices:
            step_name = step_by_index[triplet_index]
            label = f"{format_triplet(self.triplets[triplet_index])[2:]} ({similarities[triplet_index]:.2f}"
            if step_name == "walked":
                label = label + f", via {reached_from_node[triplet_index]}"
            label = label + f", turn {self.triplets[triplet_index]['turn_number']})"
            trace[step_name].append(label)

        return self._make_result(memory_text, sorted(chosen_turn_numbers), len(chosen_indices), start_time, trace)

    def get_stats(self):
        """Return the size of this memory (for the scaling table).

        Returns:
            dict: turns, triplets, nodes, links, hubs, build_seconds.

        Example:
            triplet_graph.get_stats()
            ->  {"turns": 10, "triplets": 9, "nodes": 9, "links": 9, "hubs": 2, "build_seconds": 0.4}
        """
        return {
            "turns": len(self.turns),
            "triplets": len(self.triplets),
            "nodes": self.graph.number_of_nodes(),
            "links": self.graph.number_of_edges(),
            "hubs": len(self.hub_nodes),
            "build_seconds": round(self.build_seconds, 2),
        }

    # ==================================================================
    # PRIVATE FUNCTIONS
    # ==================================================================
    def _build_graph(self):
        """Make the knowledge graph: one link per triplet, from subject to object.

        Returns:
            networkx.MultiDiGraph: "Multi" because two nodes can share several
                links (karim -> dinner: "coming for", "invited to").
        """
        graph = networkx.MultiDiGraph()
        for triplet_index in range(len(self.triplets)):
            triplet = self.triplets[triplet_index]
            graph.add_edge(
                triplet["subject"],
                triplet["object"],
                relation=triplet["relation"],
                triplet_index=triplet_index,
                turn_number=triplet["turn_number"],
            )
        return graph

    def _list_triplets_per_node(self):
        """List, for every node, the triplets that touch it (as subject or object).

        Looking up a node here is instant, even in a very big graph.

        Returns:
            dict: {node name: list of triplet positions}.

        Example:
            self.triplet_indices_by_node["karim"]  ->  [2, 4, 8]
        """
        triplet_indices_by_node = {}
        for triplet_index in range(len(self.triplets)):
            triplet = self.triplets[triplet_index]
            for node in [triplet["subject"], triplet["object"]]:
                if node not in triplet_indices_by_node:
                    triplet_indices_by_node[node] = []
                triplet_indices_by_node[node].append(triplet_index)
        return triplet_indices_by_node

    def _find_hub_nodes(self):
        """Find the nodes the walk must not pass through.

        A hub is a speaker (user, assistant, Speaker 1, ...) or a node with more
        than config.GRAPH_HUB_MIN_TRIPLETS triplets.

        Returns:
            set of str: The hub node names.
        """
        hub_nodes = set()
        for turn in self.turns:
            hub_nodes.add(turn["speaker"].lower().strip())

        for node, triplet_indices in self.triplet_indices_by_node.items():
            if len(triplet_indices) > config.GRAPH_HUB_MIN_TRIPLETS:
                hub_nodes.add(node)
        return hub_nodes

    def _walk_graph(self, start_indices, similarities):
        """Collect the neighbour triplets of the start triplets' nodes.

        Each step adds, from every node reached last (the "frontier"), at most
        config.GRAPH_TRIPLETS_PER_NODE new triplets, closest to the question first.

        Args:
            start_indices (list of int): The start triplets.
            similarities (numpy.ndarray): Every triplet's similarity to the question.

        Returns:
            tuple: (walked_indices, reached_from_node)
                - walked_indices (list of int): added triplets, closest first
                  (start triplets not included)
                - reached_from_node (dict): {triplet position: the node it was reached from}

        Example:
            start: (karim, coming for, dinner)
            walk from "karim" -> adds (karim, allergic to, peanuts), (karim, loves, spicy food)
        """
        chosen = set(start_indices)

        # The first frontier: the start triplets' nodes, without hubs.
        frontier_nodes = set()
        for triplet_index in start_indices:
            frontier_nodes.add(self.triplets[triplet_index]["subject"])
            frontier_nodes.add(self.triplets[triplet_index]["object"])
        frontier_nodes = frontier_nodes - self.hub_nodes

        visited_nodes = set()
        walked_indices = []
        reached_from_node = {}

        for step_number in range(config.GRAPH_WALK_STEPS):
            next_frontier_nodes = set()

            for node in sorted(frontier_nodes):
                visited_nodes.add(node)

                # This node's triplets that are not chosen yet, closest to the question first.
                new_indices = []
                for triplet_index in self.triplet_indices_by_node.get(node, []):
                    if triplet_index not in chosen:
                        new_indices.append(triplet_index)
                new_indices.sort(key=lambda index: float(similarities[index]), reverse=True)

                # Add only the closest few from this node.
                for triplet_index in new_indices[: config.GRAPH_TRIPLETS_PER_NODE]:
                    chosen.add(triplet_index)
                    walked_indices.append(triplet_index)
                    reached_from_node[triplet_index] = node
                    next_frontier_nodes.add(self.triplets[triplet_index]["subject"])
                    next_frontier_nodes.add(self.triplets[triplet_index]["object"])

            frontier_nodes = next_frontier_nodes - visited_nodes - self.hub_nodes

        walked_indices.sort(key=lambda index: float(similarities[index]), reverse=True)
        self._print("_walk_graph", f"{len(start_indices)} start triplets -> {len(walked_indices)} walked triplets")
        return walked_indices, reached_from_node

    def _pack(self, ordered_indices, budget_tokens):
        """Add triplets (and their original lines) in order while they fit the budget.

        A triplet whose line is already inside costs only its own short line.
        Items that do not fit are skipped; smaller later items may still fit.

        Args:
            ordered_indices (list of int): Triplets, most wanted first.
            budget_tokens (int): The most tokens the memory may use.

        Returns:
            tuple: (chosen triplet positions, chosen turn numbers), both in the order added.
        """
        chosen_indices = []
        chosen_turn_numbers = []
        chosen_turn_set = set()

        # The two headers ("Facts found:", "Original chat lines ...") also cost tokens.
        used_tokens = estimate_tokens("Facts found:\n\nOriginal chat lines (oldest first):\n")

        for triplet_index in ordered_indices:
            triplet = self.triplets[triplet_index]

            # Cost: the triplet's line (if shown) + its chat line (if not inside yet).
            cost = 0
            if config.MEMORY_SHOW_TRIPLETS:
                cost = cost + estimate_tokens(format_triplet(triplet)) + 1
            turn_is_new = triplet["turn_number"] not in chosen_turn_set
            if turn_is_new:
                cost = cost + estimate_tokens(format_turn(self.turn_by_number[triplet["turn_number"]])) + 1

            if used_tokens + cost > budget_tokens:
                continue

            chosen_indices.append(triplet_index)
            if turn_is_new:
                chosen_turn_numbers.append(triplet["turn_number"])
                chosen_turn_set.add(triplet["turn_number"])
            used_tokens = used_tokens + cost

        return chosen_indices, chosen_turn_numbers

    def _triplet_text(self, triplet):
        """The text of a triplet used for meaning search: "subject relation object".

        Args:
            triplet (dict): A triplet.

        Returns:
            str: For example "karim allergic to peanuts".
        """
        return f"{triplet['subject']} {triplet['relation']} {triplet['object']}"

    def _make_result(self, memory_text, turn_numbers, triplet_count, start_time, trace):
        """Put one search's result into a dictionary (see graph_search).

        Args:
            memory_text (str): The memory.
            turn_numbers (list of int): Chat lines inside.
            triplet_count (int): Triplets inside.
            start_time (float): When the search started (time.time()).
            trace (dict): Which step put which triplet in.

        Returns:
            dict: See graph_search.
        """
        return {
            "memory_text": memory_text,
            "turn_numbers": turn_numbers,
            "triplet_count": triplet_count,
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
    """Print one search's path (start, walked, fill) and whether the evidence was found.

    Args:
        question_text (str): The question.
        found (dict): From graph_search.
        evidence_turn_numbers (list of int): Lines that hold the answer (may be empty).

    Returns:
        None.
    """
    print("-" * 70)
    print(f"Q: {question_text}")
    for step_name in ["start", "walked", "fill"]:
        print(f"  {step_name} ({len(found['trace'][step_name])}):")
        for label in found["trace"][step_name]:
            print(f"      {label}")

    print(f"  lines in memory: {found['turn_numbers']} | {found['memory_tokens']} tokens")
    if len(evidence_turn_numbers) > 0:
        missing = sorted(set(evidence_turn_numbers) - set(found["turn_numbers"]))
        if len(missing) == 0:
            print(f"  evidence {evidence_turn_numbers}: ALL found")
        else:
            print(f"  evidence {evidence_turn_numbers}: MISSING {missing}")


def main():
    """Build the graph of one chat (triplets from the cache or Groq) and print each question's search path.

    Returns:
        None.
    """
    from harness.groq_client import GroqClient
    from memory.triplet_extractor import TripletExtractor
    from memory.triplet_extractor import load_one_conversation

    parser = argparse.ArgumentParser(description="Step 1b check: build the graph of one chat and show search paths.")
    parser.add_argument("--benchmark", choices=["toy", "dmr", "longmemeval_s"], default="toy",
                        help="Which chat to use. Default: toy.")
    parser.add_argument("--split", choices=["dev", "test"], default=config.DEFAULT_SPLIT,
                        help=f"Split of the benchmark. Default: {config.DEFAULT_SPLIT}.")
    parser.add_argument("--conversation-index", type=int, default=0, help="Which chat, from 0. Default: 0.")
    parser.add_argument("--question", default="", help="Your own question (default: the chat's own questions).")
    parser.add_argument("--budget", type=int, default=300, help="Memory size in tokens. Default: 300.")
    parser.add_argument("--show-memory", action="store_true", help="Also print the memory text.")
    parser.add_argument("--verbose", action="store_true", help="Print every step.")
    arguments = parser.parse_args()

    conversation = load_one_conversation(arguments.benchmark, arguments.split, arguments.conversation_index)
    triplets = TripletExtractor(GroqClient(show_messages=False)).extract_from_conversation(conversation)
    triplet_graph = TripletGraph(conversation, triplets, verbose=arguments.verbose)

    print("=" * 70)
    print(f"Step 1b check | graph of {conversation['conversation_id']} | budget {arguments.budget} tokens")
    stats = triplet_graph.get_stats()
    print(f"turns {stats['turns']} | triplets {stats['triplets']} | nodes {stats['nodes']} | links {stats['links']} "
          f"| hubs {sorted(triplet_graph.hub_nodes)[:10]}")
    print("=" * 70)

    # The questions to search: your own, or the chat's own (with their evidence lines).
    questions_to_search = []
    if arguments.question != "":
        questions_to_search.append((arguments.question, []))
    else:
        for question in conversation["questions"]:
            questions_to_search.append((question["question"], question.get("evidence_turn_numbers", [])))

    for question_text, evidence_turn_numbers in questions_to_search:
        found = triplet_graph.graph_search(question_text, arguments.budget)
        print_search(question_text, found, evidence_turn_numbers)
        if arguments.show_memory:
            print(found["memory_text"])


if __name__ == "__main__":
    main()
