"""
Phase 3, Stage 4: choosing which raw turns to open after the graph search.

No model calls are made here.

Every note points to the raw turn it came from. After GraphSearch picks the
best notes, this class decides which of those raw turns are opened (read word
for word), in one of two ways:

    "note_order" (without borrowed idea 1)
        Go through the picked notes from the best down and open their turns,
        until max_opened_turns turns are open.

    "turn_scoring" (borrowed idea 1, from AriGraph)
        Give every turn a score:
            score = (picked notes of the turn / all notes of the turn)
                    x log(all notes of the turn)
        The first part is the share of the turn's notes that were picked.
        The second part is a small bonus for turns that hold more notes; it
        grows slowly, and a turn with only one note gets log(1) = 0.
        Example:
            turn 120 has 5 notes, 4 picked -> 4/5 x log(5) = 0.8 x 1.61 = 1.29 (opened)
            turn 300 has 1 note,  1 picked -> 1/1 x log(1) = 0              (skipped)
        Only turns with a score above 0 are opened, best first, up to
        max_opened_turns.

Then the surrounding-turns window: for every opened turn, the window_size turns
before it and after it are read too. This recovers small details and the
meaning of words like "it" or "that one".
    Example: turn 512 is opened with window_size 2 -> turns 510 to 514 are read.

How to use it:

    from graph.turn_scorer import TurnScorer

    turn_scorer = TurnScorer(graph["notes"], turns, mode="turn_scoring", window_size=1)
    turn_choice = turn_scorer.choose_turns(search_result["picked_notes"])
    print(turn_choice["opened_turns"], turn_choice["read_turns"])

Public functions (call these from other files):
    choose_turns(picked_notes)

Private functions (start with "_"): small steps used inside the class. They can
still be called directly from graph/test.py to test one step at a time.

With verbose=True, every function prints what it received and what it returned.
"""

import math

from tqdm import tqdm

import config


# The two ways of choosing turns.
TURN_CHOICE_MODES = ["note_order", "turn_scoring"]


class TurnScorer:
    """Chooses the raw turns to open from the picked notes, then adds the surrounding-turns window.

    Attributes:
        verbose (bool): If True, every function prints what it received and returned.
        mode (str): "note_order" or "turn_scoring" (see the top of this file).
        max_opened_turns (int): The most turns opened for one question (before the window).
        window_size (int): How many turns before and after each opened turn are read too.
        notes_per_turn (dict): {turn number: number of notes made from that turn}.
        turns_by_number (dict): {turn number: turn}, for the text of every turn.

    Example:
        turn_scorer = TurnScorer(graph["notes"], turns, mode="turn_scoring", window_size=2)
    """

    def __init__(
        self,
        all_notes,
        turns,
        verbose=False,
        mode=config.SEARCH_TURN_CHOICE_MODE,
        max_opened_turns=config.SEARCH_MAX_OPENED_TURNS,
        window_size=config.SEARCH_WINDOW_SIZE,
    ):
        """Get the scorer ready: count the notes of every turn once.

        Args:
            all_notes (list of dict): Every note in the graph (graph["notes"]).
                Each needs the key turn_number.
            turns (list of dict): The conversation's turns (common format), for
                the window and for the size of what is read.
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            mode (str): "note_order" or "turn_scoring".
                Default: config.SEARCH_TURN_CHOICE_MODE.
            max_opened_turns (int): At least 1. Default: config.SEARCH_MAX_OPENED_TURNS.
            window_size (int): 0 or more (0 = no window).
                Default: config.SEARCH_WINDOW_SIZE.

        Returns:
            None.

        Raises:
            ValueError: If mode is unknown, max_opened_turns is below 1 or
                window_size is below 0.

        Example:
            turn_scorer = TurnScorer(graph["notes"], turns, mode="note_order")
        """
        if mode not in TURN_CHOICE_MODES:
            raise ValueError(f"mode must be one of {TURN_CHOICE_MODES}, not '{mode}'")
        if max_opened_turns < 1:
            raise ValueError(f"max_opened_turns must be at least 1, not {max_opened_turns}")
        if window_size < 0:
            raise ValueError(f"window_size must be 0 or more, not {window_size}")

        self.verbose = verbose
        self.mode = mode
        self.max_opened_turns = max_opened_turns
        self.window_size = window_size

        # How many notes each turn has (needed by borrowed idea 1).
        self.notes_per_turn = self._count_notes_per_turn(all_notes)

        # Every turn by its number, for the window and the size estimate.
        self.turns_by_number = {}
        for turn in turns:
            self.turns_by_number[turn["turn_number"]] = turn

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def choose_turns(self, picked_notes):
        """Choose the turns to open, then add the window around them.

        Steps (each one is a private function below):
            1. _score_turns (turn_scoring) or _turns_in_note_order (note_order)
            2. _add_window        - the turns around each opened turn
            3. _estimate_tokens   - about how big the text read is

        Args:
            picked_notes (list of dict): The notes kept by GraphSearch.search,
                best first. Each needs turn_number.

        Returns:
            dict: With the keys
                mode           - the mode used
                window_size    - the window used
                turn_scores    - [(turn number, score, picked notes, all notes), ...],
                                 best first (empty in note_order mode)
                opened_turns   - the turns opened, best first
                read_turns     - the opened turns plus their windows, in order
                read_tokens    - about how many tokens the read turns take

        Example:
            turn_choice = turn_scorer.choose_turns(search_result["picked_notes"])
            # turn_choice["opened_turns"] -> [120, 45]
            # turn_choice["read_turns"]   -> [44, 45, 46, 119, 120, 121]   (window 1)
        """
        self._print("choose_turns", f"received {len(picked_notes)} notes (mode {self.mode}, window {self.window_size})")

        # Step 1: which turns to open.
        turn_scores = []
        if self.mode == "turn_scoring":
            turn_scores = self._score_turns(picked_notes)
            opened_turns = []
            for turn_number, turn_score, number_picked, number_in_turn in turn_scores:
                if turn_score <= 0:
                    continue
                if len(opened_turns) >= self.max_opened_turns:
                    break
                opened_turns.append(turn_number)
        else:
            opened_turns = self._turns_in_note_order(picked_notes)

        # Step 2: add the turns around each opened turn.
        read_turns = self._add_window(opened_turns)

        # Step 3: how much text that is.
        read_tokens = 0
        for turn_number in read_turns:
            turn_text = self.turns_by_number[turn_number]["text"]
            read_tokens = read_tokens + self._estimate_tokens(turn_text)

        turn_choice = {
            "mode": self.mode,
            "window_size": self.window_size,
            "turn_scores": turn_scores,
            "opened_turns": opened_turns,
            "read_turns": read_turns,
            "read_tokens": read_tokens,
        }
        self._print("choose_turns", f"opened {opened_turns}; read {len(read_turns)} turns (about {read_tokens} tokens)")
        return turn_choice

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _count_notes_per_turn(self, all_notes):
        """Count how many notes were made from each turn.

        Args:
            all_notes (list of dict): Every note in the graph.

        Returns:
            dict: {turn number: number of notes}.

        Example:
            self._count_notes_per_turn(graph["notes"])  # -> {0: 2, 1: 1, 5: 4, ...}
        """
        notes_per_turn = {}
        for note in all_notes:
            turn_number = note["turn_number"]
            if turn_number not in notes_per_turn:
                notes_per_turn[turn_number] = 0
            notes_per_turn[turn_number] = notes_per_turn[turn_number] + 1

        self._print("_count_notes_per_turn", f"{len(notes_per_turn)} turns have notes")
        return notes_per_turn

    def _score_turns(self, picked_notes):
        """Borrowed idea 1: score every turn that has a picked note.

        score = (picked notes of the turn / all notes of the turn) x log(all notes of the turn)

        Args:
            picked_notes (list of dict): The notes kept by the search.

        Returns:
            list of tuple: (turn number, score, picked notes, all notes) for every
                turn with at least one picked note, best score first. Equal
                scores: more picked notes first, then the newer turn first.

        Example:
            self._score_turns(picked_notes)
            # -> [(120, 1.2876, 4, 5), (45, 0.5493, 1, 3), (300, 0.0, 1, 1)]
        """
        # How many picked notes each turn has.
        picked_per_turn = {}
        for picked_note in picked_notes:
            turn_number = picked_note["turn_number"]
            if turn_number not in picked_per_turn:
                picked_per_turn[turn_number] = 0
            picked_per_turn[turn_number] = picked_per_turn[turn_number] + 1

        # Score each of those turns.
        turn_scores = []
        for turn_number in picked_per_turn:
            number_picked = picked_per_turn[turn_number]
            number_in_turn = self.notes_per_turn.get(turn_number, number_picked)

            picked_share = number_picked / number_in_turn
            size_bonus = math.log(number_in_turn)
            turn_score = picked_share * size_bonus

            turn_scores.append((turn_number, round(turn_score, 4), number_picked, number_in_turn))

        turn_scores.sort(key=lambda item: (item[1], item[2], item[0]), reverse=True)

        self._print("_score_turns", f"scores (turn, score, picked, all): {turn_scores[:10]}")
        return turn_scores

    def _turns_in_note_order(self, picked_notes):
        """Without borrowed idea 1: open the turns of the picked notes, best note first.

        Args:
            picked_notes (list of dict): The notes kept by the search, best first.

        Returns:
            list of int: Up to max_opened_turns turn numbers, without repeats.

        Example:
            self._turns_in_note_order(picked_notes)  # -> [120, 45, 300]
        """
        opened_turns = []
        for picked_note in picked_notes:
            if len(opened_turns) >= self.max_opened_turns:
                break

            turn_number = picked_note["turn_number"]
            if turn_number not in opened_turns:
                opened_turns.append(turn_number)

        self._print("_turns_in_note_order", f"opened {opened_turns}")
        return opened_turns

    def _add_window(self, opened_turns):
        """Add the window_size turns before and after every opened turn.

        Turns that do not exist (before the first turn or after the last) are
        left out.

        Args:
            opened_turns (list of int): The opened turns.

        Returns:
            list of int: The opened turns and their neighbours, sorted, without repeats.

        Example:
            # window_size = 1
            self._add_window([45, 120])  # -> [44, 45, 46, 119, 120, 121]
        """
        read_turns = []
        for turn_number in opened_turns:
            first_turn = turn_number - self.window_size
            last_turn = turn_number + self.window_size

            for neighbour_turn in range(first_turn, last_turn + 1):
                if neighbour_turn not in self.turns_by_number:
                    continue
                if neighbour_turn in read_turns:
                    continue
                read_turns.append(neighbour_turn)

        read_turns.sort()

        self._print("_add_window", f"window {self.window_size}: {opened_turns} -> {read_turns}")
        return read_turns

    def _estimate_tokens(self, text):
        """Estimate how many tokens a text takes: about 4 characters per token, plus 1.

        Args:
            text (str): Any text.

        Returns:
            int: The estimate (at least 1).

        Example:
            self._estimate_tokens("Big news: we adopted a puppy!")  # -> 8
        """
        return len(str(text)) // 4 + 1

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.

        Example:
            self._print("_add_window", "window 1: [45] -> [44, 45, 46]")
            # prints:  [TurnScorer._add_window] window 1: [45] -> [44, 45, 46]
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[TurnScorer.{function_name}] {message}")
