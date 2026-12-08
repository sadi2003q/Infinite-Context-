"""
Phase 3, Stage 5: hybrid search - keyword search and graph search working together.

The Stage 5 ladder showed that keyword search (BM25 over the notes) finds the
evidence far more often than the graph search alone (77% against 53% on LoCoMo
development conversation 1). The graph search only "sees" the question's words
that are also node names; keyword search uses every word of every note.

The hybrid lets each do what it is good at. No model calls.

    "hybrid_seeded"
        1. Keyword search ranks the notes.
        2. The nodes mentioned in its best few notes (HYBRID_SEED_NOTES) become
           EXTRA starting nodes for the graph search, next to the question's
           own nodes (weight HYBRID_SEED_NODE_WEIGHT instead of 1.0).
        3. The graph search runs from all those starting nodes.
        Keyword search finds the way in; the graph walks to related notes that
        share no word with the question. (The idea behind HippoRAG.)
        Example: "Where does Nadia's guitar teacher live now?"
            keyword search's best note: "Mr. Karim is Nadia's guitar teacher."
            -> extra starting node: mr. karim
            -> the graph reaches "Mr. Karim moved to Chittagong." (no shared words)

    "hybrid_merged"
        hybrid_seeded, then its notes and the keyword search's notes are merged
        into ONE list. Each note gets 1 / (60 + its rank) from every list it is
        in, added up ("reciprocal rank fusion"), so a note high in both lists
        comes first. Then the best notes are kept until the budget is full.

    "meaning_seeded" and "meaning_merged" (Stage 5b)
        The same two, but the MEANING-based search (meaning_search.py,
        embeddings) finds the way in instead of keyword search. This is for
        new messages that share no words with the old context:
            new message: "I panic whenever I wake up before sunrise."
            meaning search's best note: "Nate bought two alarm clocks after
            his phone alarm failed on the morning of an exam."
            -> extra starting nodes: nate, alarm clocks

The result has the same shape as GraphSearch.search, so TurnScorer, the trace,
the answer step and the answer-path picture all work unchanged.

How to use it:

    from graph.hybrid_search import build_search

    search_object = build_search(graph, "hybrid_merged", note_scoring="lift")
    search_result = search_object.search("What are Joanna's hobbies?", ["Joanna", "Nate"])

Public functions (call these from other files):
    build_search(graph, search_kind, ...)   - makes any of the four searches
    HybridSearch.search(question_text, speaker_names)

Private functions (start with "_"): small steps used inside the class.

With verbose=True, every function prints what it received and what it returned.
"""

from tqdm import tqdm

import config
from graph.beam_search import BeamGraphSearch
from graph.flat_search import FlatSearch
from graph.graph_search import GraphSearch
from graph.graph_rerank_search import GraphRerankSearch
from graph.meaning_link_search import MeaningLinkSearch
from graph.meaning_search import MeaningSearch


# Every kind of search that build_search can make.
SEARCH_KINDS = [
    "graph", "keyword", "hybrid_seeded", "hybrid_merged",
    "meaning", "graph_meaning", "meaning_seeded", "meaning_merged",
    "graph_rerank", "meaning_links", "meaning_and_name_links",
    "beam",
]

# The hybrid modes: keyword search finds the way in ("hybrid_...") or the
# meaning-based search does ("meaning_...").
HYBRID_MODES = ["hybrid_seeded", "hybrid_merged", "meaning_seeded", "meaning_merged"]

# The hybrid modes that merge the two lists at the end.
MERGED_MODES = ["hybrid_merged", "meaning_merged"]


def build_search(
    graph,
    search_kind,
    note_scoring=config.SEARCH_NOTE_SCORING,
    use_link_weights=True,
    verbose=False,
    groq_client=None,
    beam_model=config.BEAM_MODEL,
):
    """Make one search object of the chosen kind (all have the same search() function).

    Args:
        graph (dict): The saved graph.
        search_kind (str): One of SEARCH_KINDS ("graph", "keyword",
            "hybrid_seeded", "hybrid_merged", "meaning", "graph_meaning",
            "meaning_seeded", "meaning_merged", "graph_rerank", "meaning_links",
            "meaning_and_name_links"; see config.SEARCH_KIND).
        note_scoring (str): For the graph part: "sum", "skip_speakers" or "lift".
            Default: config.SEARCH_NOTE_SCORING.
        use_link_weights (bool): For the graph part. Default: True.
        verbose (bool): If True, the search prints what every function does.
        groq_client (GroqClient or None): Needed only by "beam" (its choices are model calls).
        beam_model (str): For "beam": "helper" or "main". Default: config.BEAM_MODEL.

    Returns:
        GraphSearch, FlatSearch, MeaningSearch, GraphRerankSearch,
        MeaningLinkSearch or HybridSearch: Ready to call
            search(question_text, speaker_names).

    Raises:
        ValueError: If search_kind is unknown.

    Example:
        search_object = build_search(graph, "keyword")
        search_result = search_object.search("What are Joanna's hobbies?")
    """
    if search_kind == "graph":
        return GraphSearch(graph, verbose=verbose, use_link_weights=use_link_weights, note_scoring=note_scoring)

    if search_kind == "keyword":
        return FlatSearch(graph, verbose=verbose)

    if search_kind == "meaning":
        return MeaningSearch(graph, verbose=verbose)

    if search_kind == "graph_meaning":
        return GraphSearch(
            graph,
            verbose=verbose,
            use_link_weights=use_link_weights,
            note_scoring=note_scoring,
            start_nodes_by="words_and_meaning",
        )

    if search_kind == "beam":
        return BeamGraphSearch(graph, groq_client, model=beam_model, verbose=verbose)

    if search_kind == "graph_rerank":
        return GraphRerankSearch(graph, verbose=verbose, use_link_weights=use_link_weights)

    if search_kind == "meaning_links":
        return MeaningLinkSearch(graph, verbose=verbose, use_name_links=False)

    if search_kind == "meaning_and_name_links":
        return MeaningLinkSearch(graph, verbose=verbose, use_name_links=True)

    if search_kind in HYBRID_MODES:
        return HybridSearch(graph, search_kind, verbose=verbose, use_link_weights=use_link_weights, note_scoring=note_scoring)

    raise ValueError(f"search_kind must be one of {SEARCH_KINDS}, not '{search_kind}'")


class HybridSearch:
    """Keyword search gives the graph search extra starting nodes; optionally the two lists are merged.

    Attributes:
        graph (dict): The saved graph.
        mode (str): One of HYBRID_MODES.
        verbose (bool): If True, every function prints what it received and returned.
        seed_search (FlatSearch or MeaningSearch): The search that finds the way in
            (keyword search for "hybrid_..." modes, meaning search for "meaning_..." modes).
        graph_search (GraphSearch): The graph search.
        seed_notes (int): How many of keyword search's best notes give starting nodes.
        seed_node_weight (float): The starting weight of those nodes.
        merge_constant (int): The constant in 1 / (constant + rank).
        notes_token_budget (int): About how many tokens of notes are kept.

    Example:
        hybrid_search = HybridSearch(graph, "hybrid_merged")
    """

    def __init__(
        self,
        graph,
        mode,
        verbose=False,
        use_link_weights=True,
        note_scoring=config.SEARCH_NOTE_SCORING,
        seed_notes=config.HYBRID_SEED_NOTES,
        seed_node_weight=config.HYBRID_SEED_NODE_WEIGHT,
        merge_constant=config.HYBRID_MERGE_CONSTANT,
        notes_token_budget=config.SEARCH_NOTES_TOKEN_BUDGET,
    ):
        """Get both searches ready.

        Args:
            graph (dict): The saved graph.
            mode (str): One of HYBRID_MODES ("hybrid_seeded", "hybrid_merged",
                "meaning_seeded", "meaning_merged").
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            use_link_weights (bool): For the graph search. Default: True.
            note_scoring (str): For the graph search. Default: config.SEARCH_NOTE_SCORING.
            seed_notes (int): At least 1. Default: config.HYBRID_SEED_NOTES.
            seed_node_weight (float): More than 0, at most 1.
                Default: config.HYBRID_SEED_NODE_WEIGHT.
            merge_constant (int): At least 1. Default: config.HYBRID_MERGE_CONSTANT.
            notes_token_budget (int): More than 0. Default: config.SEARCH_NOTES_TOKEN_BUDGET.

        Returns:
            None.

        Raises:
            ValueError: If mode is unknown or a number is outside its range.

        Example:
            hybrid_search = HybridSearch(graph, "hybrid_seeded", seed_notes=3)
        """
        if mode not in HYBRID_MODES:
            raise ValueError(f"mode must be one of {HYBRID_MODES}, not '{mode}'")
        if seed_notes < 1:
            raise ValueError(f"seed_notes must be at least 1, not {seed_notes}")
        if seed_node_weight <= 0 or seed_node_weight > 1:
            raise ValueError(f"seed_node_weight must be more than 0 and at most 1, not {seed_node_weight}")
        if merge_constant < 1:
            raise ValueError(f"merge_constant must be at least 1, not {merge_constant}")
        if notes_token_budget <= 0:
            raise ValueError(f"notes_token_budget must be more than 0, not {notes_token_budget}")

        self.graph = graph
        self.mode = mode
        self.verbose = verbose
        self.seed_notes = seed_notes
        self.seed_node_weight = seed_node_weight
        self.merge_constant = merge_constant
        self.notes_token_budget = notes_token_budget

        # The search that finds the way in: keyword search or meaning search.
        if mode.startswith("meaning"):
            self.seed_search = MeaningSearch(graph, verbose=verbose, notes_token_budget=notes_token_budget)
        else:
            self.seed_search = FlatSearch(graph, verbose=verbose, notes_token_budget=notes_token_budget)
        self.graph_search = GraphSearch(
            graph,
            verbose=verbose,
            use_link_weights=use_link_weights,
            note_scoring=note_scoring,
            notes_token_budget=notes_token_budget,
        )

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def search(self, question_text, speaker_names=None):
        """Run the hybrid search for one question.

        Steps (each one is a private function below):
            1. keyword search ranks the notes
            2. _collect_seed_nodes   - the nodes of its best few notes
            3. graph search from the question's nodes + those nodes
            4. (hybrid_merged only) _merge_lists, then _pick_notes_within_budget

        Args:
            question_text (str): The question.
            speaker_names (list of str or None): The speakers (for the graph
                search's fallback and note scoring).

        Returns:
            dict: The same keys as GraphSearch.search, with note_scoring set to
                the hybrid mode and an extra key "seed_node_keys" (the extra
                starting nodes from keyword search).

        Example:
            search_result = hybrid_search.search("Where does Nadia's guitar teacher live now?", ["Nadia", "Rahim"])
            # search_result["seed_node_keys"] -> ["mr. karim", "nadia", "guitar"]
        """
        self._print("search", f"received question: {question_text}")

        # Step 1: the seed search (keyword search, or meaning search).
        keyword_result = self.seed_search.search(question_text, speaker_names)

        # Step 2: the nodes of its best notes become extra starting nodes.
        seed_nodes = self._collect_seed_nodes(keyword_result["picked_notes"])

        # Step 3: graph search from the question's nodes plus the seed nodes.
        graph_result = self.graph_search.search(question_text, speaker_names, extra_start_nodes=seed_nodes)

        # Seeded modes: the graph search's notes are the result.
        if self.mode not in MERGED_MODES:
            search_result = dict(graph_result)
            search_result["note_scoring"] = f"{self.mode} ({graph_result['note_scoring']})"
            search_result["seed_node_keys"] = list(seed_nodes.keys())
            self._print("search", f"{len(seed_nodes)} seed nodes; {len(search_result['picked_notes'])} notes kept")
            return search_result

        # Step 4 (merged modes): one list from both, by rank.
        merged_notes = self._merge_lists(keyword_result["picked_notes"], graph_result["picked_notes"])
        picked_notes, picked_tokens = self._pick_notes_within_budget(merged_notes)

        search_result = dict(graph_result)
        search_result["note_scoring"] = f"{self.mode} ({graph_result['note_scoring']})"
        search_result["seed_node_keys"] = list(seed_nodes.keys())
        search_result["picked_notes"] = picked_notes
        search_result["picked_tokens"] = picked_tokens
        self._print("search", f"{len(seed_nodes)} seed nodes; {len(picked_notes)} notes kept after merging")
        return search_result

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _collect_seed_nodes(self, keyword_notes):
        """Collect the nodes mentioned in keyword search's best few notes.

        Args:
            keyword_notes (list of dict): Keyword search's notes, best first.

        Returns:
            dict: {node key: seed_node_weight} for every node of the best
                seed_notes notes that exists in the graph.

        Example:
            self._collect_seed_nodes(keyword_notes)  # -> {"mr. karim": 0.5, "guitar": 0.5}
        """
        seed_nodes = {}
        for keyword_note in keyword_notes[:self.seed_notes]:
            for mention in keyword_note["mentions"]:
                node_key = " ".join(str(mention).split()).lower()
                if node_key in self.graph["nodes"]:
                    seed_nodes[node_key] = self.seed_node_weight

        self._print("_collect_seed_nodes", f"seed nodes: {list(seed_nodes.keys())}")
        return seed_nodes

    def _merge_lists(self, first_notes, second_notes):
        """Merge two ranked note lists into one ("reciprocal rank fusion").

        Each note gets 1 / (merge_constant + rank) from every list it is in;
        the amounts are added. A note high in both lists comes first.
            Example (constant 60): a note ranked 1st in one list and 3rd in the
            other gets 1/61 + 1/63 = 0.0323; a note ranked 1st in only one list
            gets 1/61 = 0.0164.

        Args:
            first_notes (list of dict): One list, best first.
            second_notes (list of dict): The other list, best first.

        Returns:
            list of dict: Every note from either list, once, best first; each a
                copy with "score" set to its merged score.

        Example:
            merged_notes = self._merge_lists(keyword_notes, graph_notes)
        """
        merged_scores = {}
        notes_by_id = {}

        for note_list in [first_notes, second_notes]:
            for position, note in enumerate(note_list):
                rank = position + 1
                note_id = note["note_id"]
                if note_id not in merged_scores:
                    merged_scores[note_id] = 0.0
                    notes_by_id[note_id] = note
                merged_scores[note_id] = merged_scores[note_id] + 1.0 / (self.merge_constant + rank)

        merged_notes = []
        for note_id in merged_scores:
            merged_note = dict(notes_by_id[note_id])
            merged_note["score"] = merged_scores[note_id]
            merged_notes.append(merged_note)

        # Best first. Equal scores: the newer turn first.
        merged_notes.sort(key=lambda merged_note: (merged_note["score"], merged_note["turn_number"]), reverse=True)

        self._print("_merge_lists", f"{len(first_notes)} + {len(second_notes)} notes -> {len(merged_notes)} different notes")
        return merged_notes

    def _pick_notes_within_budget(self, scored_notes):
        """Keep the best notes, one by one, until the note budget is full (same rule as GraphSearch).

        Args:
            scored_notes (list of dict): Notes with a "score", best first.

        Returns:
            tuple: (picked_notes, picked_tokens), as in GraphSearch.

        Example:
            picked_notes, picked_tokens = self._pick_notes_within_budget(merged_notes)
        """
        picked_notes = []
        picked_tokens = 0

        for scored_note in scored_notes:
            note_tokens = len(str(scored_note["text"])) // 4 + 1
            if picked_tokens + note_tokens > self.notes_token_budget:
                break

            picked_note = dict(scored_note)
            picked_note["rank"] = len(picked_notes) + 1
            picked_notes.append(picked_note)
            picked_tokens = picked_tokens + note_tokens

        self._print("_pick_notes_within_budget", f"kept {len(picked_notes)} of {len(scored_notes)} notes ({picked_tokens} tokens)")
        return picked_notes, picked_tokens

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.

        Example:
            self._print("search", "received question: ...")
            # prints:  [HybridSearch.search] received question: ...
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[HybridSearch.{function_name}] {message}")
