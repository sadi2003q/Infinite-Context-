"""
Phase 3, Stage 5b, merge design 2: a graph of notes linked by meaning.

The problem it targets: on LoCoMo-Plus the meaning search does not even PICK
the cue note in about half of the samples, because the new message and the
cue are not similar enough DIRECTLY. Often they are connected through a note
in between:

    new message   "I panic whenever I wake up before sunrise."
       similar to  "Nate's phone alarm failed on the morning of his exam."
       similar to  "Nate bought two separate alarm clocks."   <- the cue

The name graph (graph_builder.py) cannot follow this: its links are shared
names, and the cue may mention only the speaker. So this search builds a
second kind of graph:

    - every NOTE is a dot,
    - each note is linked to its config.MEANING_LINKS_PER_NOTE most similar
      notes (similarity at least config.MEANING_LINK_MINIMUM_SIMILARITY),
      using the embedding model only (no Groq calls); the link weight is the
      similarity,
    - optional ("meaning_and_name_links"): two notes are also linked when they
      mention the same topic node (weight config.NAME_LINK_WEIGHT); nodes that
      appear in too many notes (the speakers) make no links,
    - links never fade with time (old context stays reachable).

How one search works:

    1. The meaning search ranks every note by similarity to the question.
    2. Its best config.MEANING_LINK_SEED_NOTES notes are the starting dots,
       weighted by their similarity.
    3. Personalized PageRank walks the note graph from them. With damping
       config.MEANING_LINK_DAMPING (0.5) the walker mostly takes one or two steps.
    4. final score = similarity + config.MEANING_LINK_WALK_WEIGHT x (walk score / best walk score)
       Notes are sorted by final score and kept until the note budget is full.

The result has the same shape as GraphSearch.search, so TurnScorer, the trace,
the answer step and the ladder all work unchanged.

How to use it:

    from graph.meaning_link_search import MeaningLinkSearch

    link_search = MeaningLinkSearch(graph, use_name_links=False)
    search_result = link_search.search("I panic before sunrise.", ["Joanna", "Nate"])

Public functions (call these from other files):
    search(question_text, speaker_names)

Private functions (start with "_"): small steps used inside the class.
"""

import networkx
import numpy
from tqdm import tqdm

import config
from graph.meaning_search import MeaningSearch


class MeaningLinkSearch:
    """Meaning search, then a short walk over notes linked by meaning (merge design 2).

    Attributes:
        graph (dict): The graph from GraphBuilder (its notes and nodes are used).
        verbose (bool): If True, every function prints what it is doing.
        use_name_links (bool): True = also link notes that share a topic node.
        seed_notes (int): How many of the meaning search's best notes start the walk.
        damping (float): Chance the walker takes another step.
        walk_weight (float): How much the walk bonus counts.
        meaning_search (MeaningSearch): Ranks the notes by meaning (and holds their vectors).
        note_graph (networkx.Graph): One dot per note id; weighted links.

    Example:
        link_search = MeaningLinkSearch(graph, use_name_links=True)
    """

    def __init__(
        self,
        graph,
        verbose=False,
        use_name_links=False,
        links_per_note=config.MEANING_LINKS_PER_NOTE,
        minimum_similarity=config.MEANING_LINK_MINIMUM_SIMILARITY,
        seed_notes=config.MEANING_LINK_SEED_NOTES,
        damping=config.MEANING_LINK_DAMPING,
        walk_weight=config.MEANING_LINK_WALK_WEIGHT,
        notes_token_budget=config.SEARCH_NOTES_TOKEN_BUDGET,
    ):
        """Get ready: rank-ready meaning search, then build the note graph once.

        Args:
            graph (dict): The graph (notes, nodes).
            verbose (bool): Default: False.
            use_name_links (bool): Also link notes sharing a topic node. Default: False.
            links_per_note (int): At least 1. Default: config.MEANING_LINKS_PER_NOTE.
            minimum_similarity (float): Default: config.MEANING_LINK_MINIMUM_SIMILARITY.
            seed_notes (int): At least 1. Default: config.MEANING_LINK_SEED_NOTES.
            damping (float): Between 0 and 1 (not equal to either).
                Default: config.MEANING_LINK_DAMPING.
            walk_weight (float): 0 or more. Default: config.MEANING_LINK_WALK_WEIGHT.
            notes_token_budget (int): More than 0. Default: config.SEARCH_NOTES_TOKEN_BUDGET.

        Returns:
            None.

        Raises:
            ValueError: If a number is outside its allowed range.
        """
        if links_per_note < 1:
            raise ValueError(f"links_per_note must be at least 1, not {links_per_note}")
        if seed_notes < 1:
            raise ValueError(f"seed_notes must be at least 1, not {seed_notes}")
        if damping <= 0 or damping >= 1:
            raise ValueError(f"damping must be between 0 and 1 (not equal to either), not {damping}")
        if walk_weight < 0:
            raise ValueError(f"walk_weight must be 0 or more, not {walk_weight}")

        self.graph = graph
        self.verbose = verbose
        self.use_name_links = use_name_links
        self.links_per_note = links_per_note
        self.minimum_similarity = minimum_similarity
        self.seed_notes = seed_notes
        self.damping = damping
        self.walk_weight = walk_weight

        self.meaning_search = MeaningSearch(graph, verbose=verbose, notes_token_budget=notes_token_budget)

        # The note graph: meaning links, and name links if asked for.
        self.note_graph = networkx.Graph()
        for note in graph["notes"]:
            self.note_graph.add_node(note["note_id"])
        self._add_meaning_links()
        if use_name_links:
            self._add_name_links()

        self._print(
            "__init__",
            f"note graph: {self.note_graph.number_of_nodes()} notes, {self.note_graph.number_of_edges()} links "
            f"(name links {'on' if use_name_links else 'off'})",
        )

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def search(self, question_text, speaker_names=None):
        """Meaning search, then a short walk over the note graph from its best notes.

        Args:
            question_text (str): The question (or new message).
            speaker_names (list of str or None): Not used (kept so this function
                can be called exactly like GraphSearch.search).

        Returns:
            dict: The same keys as GraphSearch.search (note_scoring is
                "meaning_links" or "meaning_and_name_links"; start_nodes are the
                starting note ids).
        """
        self._print("search", f"received question: {question_text}")

        # Step 1: every note by meaning.
        ranked_notes = self.meaning_search.rank_all_notes(question_text)

        # Step 2: the best notes start the walk, weighted by similarity.
        start_notes = {}
        for ranked_note in ranked_notes[:self.seed_notes]:
            start_notes[ranked_note["note_id"]] = max(ranked_note["score"], 0.0001)

        # Step 3: the walk (Personalized PageRank over the note graph).
        walk_scores = self._walk(start_notes)

        best_walk_score = 0.0
        for note_id in walk_scores:
            if walk_scores[note_id] > best_walk_score:
                best_walk_score = walk_scores[note_id]

        # Step 4: final score = similarity + weight x (walk score / best walk score).
        rescored_notes = []
        for ranked_note in ranked_notes:
            rescored_note = dict(ranked_note)
            rescored_note["meaning_score"] = ranked_note["score"]
            walk_bonus = 0.0
            if best_walk_score > 0:
                walk_bonus = self.walk_weight * walk_scores.get(ranked_note["note_id"], 0.0) / best_walk_score
            rescored_note["walk_bonus"] = walk_bonus
            rescored_note["score"] = ranked_note["score"] + walk_bonus
            rescored_notes.append(rescored_note)

        rescored_notes.sort(key=lambda note: (note["score"], note["turn_number"]), reverse=True)
        picked_notes, picked_tokens = self.meaning_search._pick_notes_within_budget(rescored_notes)

        scoring_name = "meaning_links"
        if self.use_name_links:
            scoring_name = "meaning_and_name_links"

        search_result = {
            "question": question_text,
            "note_scoring": scoring_name,
            "spread": "pagerank",
            "skipped_node_keys": [],
            "start_nodes": start_notes,
            "used_fallback": False,
            "top_nodes": [],
            "path_node_scores": {},
            "picked_notes": picked_notes,
            "picked_tokens": picked_tokens,
        }
        self._print("search", f"{len(start_notes)} start notes; {len(picked_notes)} notes kept")
        return search_result

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _add_meaning_links(self):
        """Link each note to its most similar notes in meaning (weight = similarity).

        All similarities are worked out at once: the note vectors are stacked
        into one table (one row per note), and the table times its own
        transpose gives every pair's similarity (because every vector has length 1).

        Returns:
            None. Links are added to self.note_graph.
        """
        notes = self.graph["notes"]
        if len(notes) < 2:
            return

        # One row per note; similarity_table[i][j] = similarity of note i and note j.
        vector_table = numpy.array(self.meaning_search.note_vectors)
        similarity_table = vector_table @ vector_table.T

        for note_position in range(len(notes)):
            similarity_row = similarity_table[note_position]

            # The other notes, most similar first.
            positions_most_similar_first = numpy.argsort(-similarity_row)

            links_added = 0
            for other_position in positions_most_similar_first:
                if other_position == note_position:
                    continue

                similarity = float(similarity_row[other_position])
                if similarity < self.minimum_similarity:
                    break

                self._add_link(notes[note_position]["note_id"], notes[other_position]["note_id"], similarity)
                links_added = links_added + 1
                if links_added >= self.links_per_note:
                    break

    def _add_name_links(self):
        """Link notes that mention the same topic node (weight config.NAME_LINK_WEIGHT).

        Nodes mentioned in more than config.NAME_LINK_MAX_NOTES_PER_NODE notes
        (the speakers, very common words) make no links.

        Returns:
            None. Links are added to self.note_graph.
        """
        for node_key in self.graph["nodes"]:
            node_note_ids = self.graph["nodes"][node_key]["note_ids"]

            # Too common to mean anything (for example the speakers).
            if len(node_note_ids) > config.NAME_LINK_MAX_NOTES_PER_NODE:
                continue

            for first_position in range(len(node_note_ids)):
                for second_position in range(first_position + 1, len(node_note_ids)):
                    first_note_id = node_note_ids[first_position]
                    second_note_id = node_note_ids[second_position]
                    if first_note_id == second_note_id:
                        continue
                    self._add_link(first_note_id, second_note_id, config.NAME_LINK_WEIGHT)

    def _add_link(self, first_note_id, second_note_id, weight):
        """Add a link between two notes, keeping the higher weight if it already exists.

        Args:
            first_note_id (str): One note.
            second_note_id (str): The other note.
            weight (float): The link weight.

        Returns:
            None.
        """
        # Notes left out of the graph (for example OLD notes switched off) are skipped.
        if first_note_id not in self.note_graph or second_note_id not in self.note_graph:
            return

        if self.note_graph.has_edge(first_note_id, second_note_id):
            old_weight = self.note_graph[first_note_id][second_note_id]["weight"]
            if old_weight >= weight:
                return

        self.note_graph.add_edge(first_note_id, second_note_id, weight=weight)

    def _walk(self, start_notes):
        """Personalized PageRank over the note graph from the starting notes.

        Args:
            start_notes (dict): {note id: starting weight}.

        Returns:
            dict: {note id: walk score}. Empty if there is nothing to walk.
        """
        if self.note_graph.number_of_nodes() == 0 or len(start_notes) == 0:
            return {}

        jump_back_weights = {}
        for note_id in self.note_graph.nodes:
            jump_back_weights[note_id] = start_notes.get(note_id, 0.0)

        walk_scores = networkx.pagerank(
            self.note_graph,
            alpha=self.damping,
            personalization=jump_back_weights,
            weight="weight",
        )
        return walk_scores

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
        tqdm.write(f"[MeaningLinkSearch.{function_name}] {message}")
