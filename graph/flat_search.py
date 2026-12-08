"""
Phase 3, Stage 5: flat keyword search over the notes (the first rung of the comparison ladder).

This is the simple search the graph search must beat. It does not use the
graph at all: it compares the question's words with each note's words and
ranks the notes by BM25, the standard keyword-search score. No model calls.

BM25 in plain words, for one note:
    for every question word that appears in the note:
        + how rare the word is in all notes (rare words count more)
          x how often it appears in this note (with diminishing returns)
          x a small correction so long notes do not win just by being long
    The note's score is the sum over the question's words.
    Example: question "Where does Nadia's guitar teacher live?"
        "Mr. Karim is Nadia's guitar teacher."  matches nadia, guitar, teacher -> high
        "Mr. Karim moved to Chittagong."        matches nothing                -> 0
    (This is exactly the kind of note the graph search can still reach.)

The words are cleaned with the same rules as the graph search (clean_words in
graph_search.py), so the comparison is fair.

The result has the same shape as GraphSearch.search, so TurnScorer, the trace
and the evidence check work the same way for both.

How to use it:

    from graph.flat_search import FlatSearch

    flat_search = FlatSearch(graph)
    search_result = flat_search.search("What are Joanna's hobbies?")

Public functions (call these from other files):
    search(question_text, speaker_names)

Private functions (start with "_"): small steps used inside the class.

With verbose=True, every function prints what it received and what it returned.
"""

import math

from tqdm import tqdm

import config
from graph.graph_search import clean_words


# The two usual BM25 settings:
#   BM25_WORD_REPEAT_LIMIT ("k1") - how fast extra repeats of a word stop adding
#   BM25_LENGTH_CORRECTION ("b")  - how much long notes are held back (0 = not at all, 1 = fully)
BM25_WORD_REPEAT_LIMIT = 1.5
BM25_LENGTH_CORRECTION = 0.75


class FlatSearch:
    """Keyword search over the notes with BM25 (no graph, no model).

    Attributes:
        graph (dict): The graph (only its notes are used).
        verbose (bool): If True, every function prints what it received and returned.
        notes_token_budget (int): About how many tokens of notes are kept.
        note_words (dict): {note id: list of cleaned words, repeats kept}.
        word_rarity (dict): {word: how rare it is among the notes (BM25 "idf")}.
        average_note_length (float): Average number of cleaned words per note.

    Example:
        flat_search = FlatSearch(graph)
        search_result = flat_search.search("What are Joanna's hobbies?")
    """

    def __init__(self, graph, verbose=False, notes_token_budget=config.SEARCH_NOTES_TOKEN_BUDGET):
        """Get the search ready: clean every note's words once and count how rare each word is.

        Args:
            graph (dict): The graph from GraphBuilder (needs "notes").
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            notes_token_budget (int): About how many tokens of notes to keep, more
                than 0. Default: config.SEARCH_NOTES_TOKEN_BUDGET (the same budget
                as the graph search, so the comparison is fair).

        Returns:
            None.

        Raises:
            ValueError: If notes_token_budget is 0 or less.

        Example:
            flat_search = FlatSearch(graph, verbose=True)
        """
        if notes_token_budget <= 0:
            raise ValueError(f"notes_token_budget must be more than 0, not {notes_token_budget}")

        self.graph = graph
        self.verbose = verbose
        self.notes_token_budget = notes_token_budget

        # The cleaned words of every note (repeats kept, because BM25 counts them).
        self.note_words = {}
        total_length = 0
        for note in graph["notes"]:
            words = clean_words(note["text"], keep_repeats=True)
            self.note_words[note["note_id"]] = words
            total_length = total_length + len(words)

        self.average_note_length = 0.0
        if len(graph["notes"]) > 0:
            self.average_note_length = total_length / len(graph["notes"])

        self.word_rarity = self._count_word_rarity()

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def search(self, question_text, speaker_names=None):
        """Rank the notes by BM25 against the question and keep the best within the budget.

        Args:
            question_text (str): The question.
            speaker_names (list of str or None): Not used (kept so this function
                can be called exactly like GraphSearch.search).

        Returns:
            dict: The same keys as GraphSearch.search. There are no starting
                nodes or node scores, so start_nodes, top_nodes and
                path_node_scores are empty, and note_scoring is "bm25".

        Example:
            search_result = flat_search.search("What are Joanna's hobbies?")
            # search_result["picked_notes"][0]["text"] -> "Joanna's hobbies include writing ..."
        """
        self._print("search", f"received question: {question_text}")

        question_words = clean_words(question_text)

        # Score every note; keep only notes that share at least one word.
        scored_notes = []
        for note in self.graph["notes"]:
            note_score = self._bm25_score(question_words, self.note_words[note["note_id"]])
            if note_score <= 0:
                continue
            scored_note = dict(note)
            scored_note["score"] = note_score
            scored_notes.append(scored_note)

        # Best first. Equal scores: the newer turn first (same rule as the graph search).
        scored_notes.sort(key=lambda scored_note: (scored_note["score"], scored_note["turn_number"]), reverse=True)

        picked_notes, picked_tokens = self._pick_notes_within_budget(scored_notes)

        search_result = {
            "question": question_text,
            "note_scoring": "bm25",
            "spread": "none",
            "skipped_node_keys": [],
            "start_nodes": {},
            "used_fallback": False,
            "top_nodes": [],
            "path_node_scores": {},
            "picked_notes": picked_notes,
            "picked_tokens": picked_tokens,
        }
        self._print("search", f"question words {question_words} -> {len(picked_notes)} notes kept")
        return search_result

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _count_word_rarity(self):
        """Count how rare each word is among the notes (BM25's "inverse document frequency").

        rarity = log(1 + (number of notes - notes with the word + 0.5) / (notes with the word + 0.5))
        A word in almost every note (a speaker's name) gets a rarity close to 0.

        Args:
            None. Uses self.note_words.

        Returns:
            dict: {word: rarity}.

        Example:
            self._count_word_rarity()["joanna"]  # -> 0.3 (in most notes)
            self._count_word_rarity()["hobby"]   # -> 5.4 (in few notes)
        """
        # In how many notes each word appears (once per note).
        notes_per_word = {}
        for note_id in self.note_words:
            seen_in_this_note = []
            for word in self.note_words[note_id]:
                if word in seen_in_this_note:
                    continue
                seen_in_this_note.append(word)
                if word not in notes_per_word:
                    notes_per_word[word] = 0
                notes_per_word[word] = notes_per_word[word] + 1

        number_of_notes = len(self.note_words)
        word_rarity = {}
        for word in notes_per_word:
            notes_with_word = notes_per_word[word]
            word_rarity[word] = math.log(1 + (number_of_notes - notes_with_word + 0.5) / (notes_with_word + 0.5))

        self._print("_count_word_rarity", f"{len(word_rarity)} different words in {number_of_notes} notes")
        return word_rarity

    def _bm25_score(self, question_words, note_word_list):
        """Score one note against the question with BM25.

        Args:
            question_words (list of str): The question's cleaned words (no repeats).
            note_word_list (list of str): The note's cleaned words (repeats kept).

        Returns:
            float: The BM25 score (0 if no question word is in the note).

        Example:
            self._bm25_score(["joanna", "hobby"], ["joanna", "hobby", "writ"])  # -> 5.9
        """
        if len(note_word_list) == 0 or self.average_note_length == 0:
            return 0.0

        # How often each word appears in this note.
        word_counts = {}
        for word in note_word_list:
            if word not in word_counts:
                word_counts[word] = 0
            word_counts[word] = word_counts[word] + 1

        length_ratio = len(note_word_list) / self.average_note_length

        note_score = 0.0
        for question_word in question_words:
            if question_word not in word_counts:
                continue

            count = word_counts[question_word]
            rarity = self.word_rarity.get(question_word, 0.0)

            # Diminishing returns for repeats, held back for long notes.
            top_part = count * (BM25_WORD_REPEAT_LIMIT + 1)
            bottom_part = count + BM25_WORD_REPEAT_LIMIT * (1 - BM25_LENGTH_CORRECTION + BM25_LENGTH_CORRECTION * length_ratio)
            note_score = note_score + rarity * top_part / bottom_part

        return note_score

    def _pick_notes_within_budget(self, scored_notes):
        """Keep the best notes, one by one, until the note budget is full (same rule as GraphSearch).

        Args:
            scored_notes (list of dict): Notes with a "score", best first.

        Returns:
            tuple: (picked_notes, picked_tokens), as in GraphSearch.

        Example:
            picked_notes, picked_tokens = self._pick_notes_within_budget(scored_notes)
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
            # prints:  [FlatSearch.search] received question: ...
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[FlatSearch.{function_name}] {message}")
