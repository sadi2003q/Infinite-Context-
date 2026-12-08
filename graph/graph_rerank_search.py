"""
Phase 3, Stage 5b, merge design 1: the name graph re-ranks the meaning search's results.

The problem it targets: on LoCoMo-Plus the meaning search PICKS the cue note
often (43.5%) but OPENS its turn much less (19%), because look-alike notes
rank above it. Only the first few turns are opened, so the order matters.

How one search works:

    1. The meaning search (meaning_search.py) ranks every note by meaning
       similarity to the question. The best config.RERANK_CANDIDATE_NOTES
       notes are the candidates.
    2. The candidates' topic nodes (not the speakers) become the starting nodes
       of a Personalized PageRank on the NAME graph. Each starting weight is the
       best similarity of a candidate that mentions the node, so nodes shared by
       several good candidates get more score.
    3. Each node's score is turned into lift (score / usual score), as in
       graph_search.py, so busy nodes do not win every time.
    4. A candidate's graph score = the highest lift among its topic nodes
       (0 if it mentions only the speakers).
    5. final score = similarity + config.RERANK_GRAPH_WEIGHT x (graph score / best graph score)
       Candidates are sorted by final score; the other notes follow in meaning order.

Example:
    Question: "I panic whenever I wake up before sunrise."
    Candidate A: "Joanna wakes up early to write." (similarity 0.44, lonely)
    Candidate B: "Nate bought two alarm clocks after his alarm failed before an exam."
                 (similarity 0.40; "alarm clocks" and "exam" are also in other candidates)
    B gets the bigger graph bonus and moves above A.

The result has the same shape as GraphSearch.search, so TurnScorer, the trace,
the answer step and the ladder all work unchanged.

How to use it:

    from graph.graph_rerank_search import GraphRerankSearch

    rerank_search = GraphRerankSearch(graph)
    search_result = rerank_search.search("I panic before sunrise.", ["Joanna", "Nate"])

Public functions (call these from other files):
    search(question_text, speaker_names)

Private functions (start with "_"): small steps used inside the class.
"""

from tqdm import tqdm

import config
from graph.graph_search import GraphSearch
from graph.meaning_search import MeaningSearch


class GraphRerankSearch:
    """Meaning search proposes, the name graph re-ranks (merge design 1).

    Attributes:
        graph (dict): The graph from GraphBuilder.
        verbose (bool): If True, every function prints what it is doing.
        candidate_notes (int): How many of the meaning search's best notes are re-ranked.
        graph_weight (float): How much the graph bonus counts (see the top of this file).
        notes_token_budget (int): About how many tokens of notes are kept.
        meaning_search (MeaningSearch): Ranks the notes by meaning.
        graph_search (GraphSearch): Its PageRank and lift steps are reused.

    Example:
        rerank_search = GraphRerankSearch(graph)
    """

    def __init__(
        self,
        graph,
        verbose=False,
        use_link_weights=True,
        candidate_notes=config.RERANK_CANDIDATE_NOTES,
        graph_weight=config.RERANK_GRAPH_WEIGHT,
        notes_token_budget=config.SEARCH_NOTES_TOKEN_BUDGET,
    ):
        """Get the meaning search and the graph search ready.

        Args:
            graph (dict): The graph (nodes, links, notes).
            verbose (bool): Default: False.
            use_link_weights (bool): For the name graph's PageRank. Default: True.
            candidate_notes (int): At least 1. Default: config.RERANK_CANDIDATE_NOTES.
            graph_weight (float): 0 or more (0 = plain meaning search).
                Default: config.RERANK_GRAPH_WEIGHT.
            notes_token_budget (int): More than 0. Default: config.SEARCH_NOTES_TOKEN_BUDGET.

        Returns:
            None.

        Raises:
            ValueError: If a number is outside its allowed range.
        """
        if candidate_notes < 1:
            raise ValueError(f"candidate_notes must be at least 1, not {candidate_notes}")
        if graph_weight < 0:
            raise ValueError(f"graph_weight must be 0 or more, not {graph_weight}")

        self.graph = graph
        self.verbose = verbose
        self.candidate_notes = candidate_notes
        self.graph_weight = graph_weight
        self.notes_token_budget = notes_token_budget

        self.meaning_search = MeaningSearch(graph, verbose=verbose, notes_token_budget=notes_token_budget)
        self.graph_search = GraphSearch(
            graph,
            verbose=verbose,
            use_link_weights=use_link_weights,
            note_scoring="lift",
            notes_token_budget=notes_token_budget,
        )

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def search(self, question_text, speaker_names=None):
        """Meaning search, then the name graph re-ranks the best candidates.

        Args:
            question_text (str): The question (or new message).
            speaker_names (list of str or None): The speakers; their nodes are
                never starting nodes and never give a bonus.

        Returns:
            dict: The same keys as GraphSearch.search (note_scoring is
                "graph_rerank"; start_nodes are the candidates' topic nodes).
        """
        self._print("search", f"received question: {question_text}")

        # Step 1: every note by meaning; the best ones are the candidates.
        ranked_notes = self.meaning_search.rank_all_notes(question_text)
        candidates = ranked_notes[:self.candidate_notes]
        other_notes = ranked_notes[self.candidate_notes:]

        speaker_node_keys = self.graph_search._find_speaker_node_keys(speaker_names)

        # Step 2: the candidates' topic nodes start the walk.
        start_nodes = self._collect_start_nodes(candidates, speaker_node_keys)

        # Steps 3 and 4: lift of every node, then each candidate's graph score.
        lift_scores = {}
        if len(start_nodes) > 0:
            node_scores = self.graph_search._run_pagerank(start_nodes)
            lift_scores = self.graph_search._compute_lift(node_scores)

        graph_scores = []
        for candidate in candidates:
            graph_scores.append(self._note_graph_score(candidate, lift_scores, speaker_node_keys))

        # Step 5: final score = similarity + weight x (graph score / best graph score).
        best_graph_score = 0.0
        for graph_score in graph_scores:
            if graph_score > best_graph_score:
                best_graph_score = graph_score

        reranked_candidates = []
        for candidate, graph_score in zip(candidates, graph_scores):
            reranked_candidate = dict(candidate)
            reranked_candidate["meaning_score"] = candidate["score"]
            graph_bonus = 0.0
            if best_graph_score > 0:
                graph_bonus = self.graph_weight * graph_score / best_graph_score
            reranked_candidate["graph_bonus"] = graph_bonus
            reranked_candidate["score"] = candidate["score"] + graph_bonus
            reranked_candidates.append(reranked_candidate)

        reranked_candidates.sort(key=lambda note: (note["score"], note["turn_number"]), reverse=True)

        # The re-ranked candidates first, then every other note in meaning order.
        all_ranked_notes = reranked_candidates + other_notes
        picked_notes, picked_tokens = self.meaning_search._pick_notes_within_budget(all_ranked_notes)

        # The best nodes, for the trace file.
        sorted_node_keys = sorted(lift_scores, key=lambda node_key: lift_scores[node_key], reverse=True)
        top_nodes = []
        for node_key in sorted_node_keys[:config.SEARCH_TRACE_TOP_NODES]:
            top_nodes.append((node_key, lift_scores[node_key]))

        search_result = {
            "question": question_text,
            "note_scoring": "graph_rerank",
            "spread": "pagerank",
            "skipped_node_keys": speaker_node_keys,
            "start_nodes": start_nodes,
            "used_fallback": False,
            "top_nodes": top_nodes,
            "path_node_scores": {},
            "picked_notes": picked_notes,
            "picked_tokens": picked_tokens,
        }
        self._print("search", f"{len(start_nodes)} start nodes; {len(picked_notes)} notes kept")
        return search_result

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _collect_start_nodes(self, candidates, speaker_node_keys):
        """The candidates' topic nodes, each weighted by the best similarity of a candidate mentioning it.

        Args:
            candidates (list of dict): The best notes by meaning (with "score").
            speaker_node_keys (list of str): Nodes never used.

        Returns:
            dict: {node key: starting weight}. Can be empty (only speakers mentioned).
        """
        start_nodes = {}
        for candidate in candidates:
            # A negative similarity would break PageRank; treat it as a tiny weight.
            weight = max(candidate["score"], 0.0001)

            for mention in candidate["mentions"]:
                node_key = " ".join(str(mention).split()).lower()
                if node_key not in self.graph["nodes"]:
                    continue
                if node_key in speaker_node_keys:
                    continue
                if node_key not in start_nodes or start_nodes[node_key] < weight:
                    start_nodes[node_key] = weight

        self._print("_collect_start_nodes", f"start nodes: {list(start_nodes.keys())[:10]}")
        return start_nodes

    def _note_graph_score(self, note, lift_scores, speaker_node_keys):
        """A note's graph score: the highest lift among its topic nodes (0 if only speakers).

        Args:
            note (dict): One candidate note.
            lift_scores (dict): {node key: lift}.
            speaker_node_keys (list of str): Nodes that give no score.

        Returns:
            float: 0 or more.
        """
        best_lift = 0.0
        for mention in note["mentions"]:
            node_key = " ".join(str(mention).split()).lower()
            if node_key in speaker_node_keys:
                continue
            node_lift = lift_scores.get(node_key, 0.0)
            if node_lift > best_lift:
                best_lift = node_lift
        return best_lift

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[GraphRerankSearch.{function_name}] {message}")
