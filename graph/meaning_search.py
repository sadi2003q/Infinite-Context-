"""
Phase 3, Stage 5b: meaning-based search over the notes (no graph).

The fair "no graph" baseline for questions that share no words with their
evidence. Keyword search (flat_search.py) needs shared words; this search uses
the embedding model (text_embedder.py) instead:

    1. The question is turned into a meaning vector.
    2. Every note's text is turned into a meaning vector (from the cache after
       the first time).
    3. Notes are ranked by similarity to the question, best first, and kept
       until the note budget is full (the same budget as the other searches).

Example:
    Question: "I'm totally overwhelmed by that project I volunteered for."
    Best note: "Nate learned to say no and feels less stressed." (similarity 0.42)
    Keyword search finds nothing here: no shared word.

The result has the same shape as GraphSearch.search, so TurnScorer, the trace,
the answer step and the ladder all work unchanged.

How to use it:

    from graph.meaning_search import MeaningSearch

    meaning_search = MeaningSearch(graph)
    search_result = meaning_search.search("I'm totally overwhelmed by that project.")

Public functions (call these from other files):
    search(question_text, speaker_names)
    rank_all_notes(question_text)

Private functions (start with "_"): small steps used inside the class.
"""

from tqdm import tqdm

import config
from graph.text_embedder import get_text_embedder


class MeaningSearch:
    """Ranks every note by meaning similarity to the question (no graph, no word matching).

    Attributes:
        graph (dict): The graph from GraphBuilder (only its "notes" are used).
        verbose (bool): If True, every function prints what it is doing.
        notes_token_budget (int): About how many tokens of notes are kept.
        text_embedder (TextEmbedder): The shared embedding model and cache.
        note_vectors (list of numpy.ndarray): One vector per note, in graph["notes"] order.

    Example:
        meaning_search = MeaningSearch(graph)
    """

    def __init__(self, graph, verbose=False, notes_token_budget=config.SEARCH_NOTES_TOKEN_BUDGET):
        """Get ready: turn every note's text into a vector once (from the cache when possible).

        Args:
            graph (dict): The graph (needs "notes").
            verbose (bool): Default: False.
            notes_token_budget (int): More than 0. Default: config.SEARCH_NOTES_TOKEN_BUDGET
                (the same budget as the other searches, so the comparison is fair).

        Returns:
            None.

        Raises:
            ValueError: If notes_token_budget is 0 or less.
        """
        if notes_token_budget <= 0:
            raise ValueError(f"notes_token_budget must be more than 0, not {notes_token_budget}")

        self.graph = graph
        self.verbose = verbose
        self.notes_token_budget = notes_token_budget
        self.text_embedder = get_text_embedder()

        # Every note's text -> vector (in the same order as graph["notes"]).
        note_texts = []
        for note in graph["notes"]:
            note_texts.append(note["text"])
        self.note_vectors = self.text_embedder.embed_texts(note_texts)

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def search(self, question_text, speaker_names=None):
        """Rank the notes by meaning similarity and keep the best within the budget.

        Args:
            question_text (str): The question (or new message).
            speaker_names (list of str or None): Not used (kept so this function
                can be called exactly like GraphSearch.search).

        Returns:
            dict: The same keys as GraphSearch.search. There are no starting
                nodes or node scores, so start_nodes, top_nodes and
                path_node_scores are empty, and note_scoring is "meaning".

        Example:
            search_result = meaning_search.search("I'm overwhelmed by a project.")
        """
        self._print("search", f"received question: {question_text}")

        ranked_notes = self.rank_all_notes(question_text)
        picked_notes, picked_tokens = self._pick_notes_within_budget(ranked_notes)

        search_result = {
            "question": question_text,
            "note_scoring": "meaning",
            "spread": "none",
            "skipped_node_keys": [],
            "start_nodes": {},
            "used_fallback": False,
            "top_nodes": [],
            "path_node_scores": {},
            "picked_notes": picked_notes,
            "picked_tokens": picked_tokens,
        }
        self._print("search", f"{len(picked_notes)} notes kept")
        return search_result

    def rank_all_notes(self, question_text):
        """Every note with its similarity to the question as "score", best first.

        Used by search() and by the meaning hybrids (hybrid_search.py).

        Args:
            question_text (str): The question.

        Returns:
            list of dict: Copies of every note with an added "score", best first.
                Equal scores: the newer turn first (the same rule as the other searches).
        """
        question_vector = self.text_embedder.embed_text(question_text)

        scored_notes = []
        for note, note_vector in zip(self.graph["notes"], self.note_vectors):
            scored_note = dict(note)
            scored_note["score"] = self.text_embedder.similarity(question_vector, note_vector)
            scored_notes.append(scored_note)

        scored_notes.sort(key=lambda scored_note: (scored_note["score"], scored_note["turn_number"]), reverse=True)
        return scored_notes

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _pick_notes_within_budget(self, scored_notes):
        """Keep the best notes, one by one, until the note budget is full (same rule as GraphSearch).

        Args:
            scored_notes (list of dict): Notes with a "score", best first.

        Returns:
            tuple: (picked_notes, picked_tokens), as in GraphSearch.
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
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[MeaningSearch.{function_name}] {message}")
