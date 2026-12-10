"""
Graph version 2, step 1: anytime search over every original turn.

The goal: a memory from 9 months ago must be found as easily as one from 9 days
ago. This file builds the foundation for that, before any notes, topics or links:

    1. Every original turn is kept, in time order.
    2. Every turn is turned into numbers that capture its meaning (an "embedding"),
       together with the turn before it, so short turns such as "Yes, that one!"
       still carry meaning.
    3. A message is searched in two ways and the two lists are combined:
         - meaning search: turns closest in meaning (no shared words needed)
         - keyword search (BM25): turns that share rare words (good for names
           and numbers such as "RTX 3060")
    4. No date or age is used anywhere in the score.

Example of meaning search:
    message: "How is your little four-legged friend doing?"
    finds:   "We adopted a puppy last weekend, his name is Max!"   (no shared words)

Two modes:

    ask        Type messages and see which turns come back, with their date and
               how many days ago they were said. Try it with your own messages.
    probe-check  The same table, but every question is first REWORDED by the helper
               model so it shares (almost) no words with its answer turns
               (graph/reworded_probes.py). This is the real "any corner" test:
               can old memories be found when the new message uses different
               words? One helper call per question, made once and saved.
    answer-check  Can a model ANSWER from the small memory the search gives it?
               Each question's memory is built within a token budget (default 300),
               a small model and Qwen 27B answer from it alone, and the judge marks
               the answers (graph/answer_checker.py). Saved and resumable.
    weight-sweep  No Groq calls: runs the age check on the original AND the saved
               reworded questions for several keyword weights (how much the
               keyword list counts next to the meaning list), to pick the weight
               that does well on both. Needs probe-check to have been run once.
    age-check  Uses LoCoMo's own questions (no Groq calls). For every question,
               checks whether one of its evidence turns is in the top results, then
               groups the questions by how old their evidence is (oldest third,
               middle third, newest third of the conversation). Equal hit rates in
               every group means old memories are found as well as new ones.

How to run (from the project folder, with the memory-harness environment on):

    python -m graph.anytime_search \
        --mode ask

    python -m graph.anytime_search \
        --mode ask \
        --question "Did anyone get a new pet?"

    python -m graph.anytime_search \
        --mode age-check \
        --top-k 10

    python -m graph.anytime_search \
        --mode probe-check \
        --max-probes 10

    python -m graph.anytime_search \
        --mode weight-sweep

    python -m graph.anytime_search \
        --mode answer-check \
        --use-notes \
        --max-answer-questions 20

Step 2 (notes as a second way in): add --use-notes to any mode. The helper model
first turns every turn into short, self-contained notes ("Nate adopted a third
turtle."), one call per turn, saved after each turn and resumed if stopped
(graph/note_extractor.py; file results/graph/notes_locomo_conversation<index>.json,
shared with the rest of the graph pipeline). Then two extra search kinds appear:
"notes" (meaning search over the notes, each pointing back to its turn) and "all"
(meaning + notes + keyword combined).

    python -m graph.anytime_search \
        --mode probe-check \
        --use-notes

Both checks also print a "budget check": the same questions, but now a hit means
the evidence fits inside a SMALL context (for example 300 tokens), as a small
model would need. Turn-based searches put whole moments (a turn and its
neighbours) in the context; "notes" and "all" put the short note instead of the
turn when the turn has one. This shows whether short notes bring the right
information into far fewer tokens.

Both checks also print a "miss report": hit rates by LoCoMo question type, by
number of evidence turns, and (probe check) by whether the reworded question
still shares words with its answer. It shows WHY questions are missed, so the
right graph part is built next.

Only probe-check makes Groq calls (helper model, once per question). The embedding model runs on this computer and every
turn's numbers are cached (config.EMBEDDING_CACHE_FOLDER), so the second run is fast.

Public functions of AnytimeSearch (call these from other files):
    show_summary(), search(message, search_kind, top_k), show_results(message, results, show_window),
    build_context(message, search_kind, budget), find_memory_age_group(evidence_turn_numbers),
    evidence_is_inside(evidence_turn_numbers, turn_numbers),
    (search keeps the best top_k MOMENTS: a turn right next to a better result is skipped),
    run_age_check(questions, top_k), show_age_check(age_check_summary)

Private functions (start with "_"): small steps used inside the class.
"""

import argparse
import json
import math
import re
from datetime import datetime

import numpy
from tqdm import tqdm

import config
from data.benchmark_format import load_split
from graph.graph_search import clean_words
from graph.answer_checker import AnswerChecker
from graph.note_extractor import NoteExtractor
from graph.reworded_probes import RewordedProbeMaker
from graph.text_embedder import get_text_embedder
from harness.groq_client import AllKeysUsedUpError
from harness.groq_client import GroqClient
from harness.judge_model import JudgeModel


# The ways of searching (see config.ANYTIME_SEARCH_KIND):
#   meaning - turns closest in meaning to the message
#   keyword - turns sharing rare words with the message (BM25)
#   both    - meaning + keyword lists combined
#   notes   - step 2: short notes closest in meaning, each pointing back to its turn
#   all     - step 2: meaning + notes + keyword lists combined
# "notes" and "all" are only available after add_notes() (terminal: --use-notes).

# What "notes" and "all" put into the model's memory (see config.ANYTIME_MEMORY_STYLE):
#   note       - the short note itself ("On 9 November 2022: Nate got a third turtle.")
#   note-turn  - the note only FINDS the place; the memory gets the ORIGINAL turn there
#                (with its date, and the turn before it when the turn is very short)
MEMORY_STYLE_CHOICES = ["note", "note-turn"]

# Image captions in turns ("[shares an image: a photo of a sunset over a lake]")
# are shortened in the memory ("[photo: a sunset over a lake]"): the caption can
# hold the answer, but its fixed words only use up the small token budget.
IMAGE_CAPTION_PATTERN = re.compile(r"\[shares an image:\s*(?:a photo of\s+)?([^\]]*)\]")

BASE_SEARCH_KINDS = ["meaning", "keyword", "both"]
NOTE_SEARCH_KINDS = ["notes", "all"]
SEARCH_KIND_CHOICES = BASE_SEARCH_KINDS + NOTE_SEARCH_KINDS

# The two modes of this script.
MODE_CHOICES = ["ask", "age-check", "probe-check", "weight-sweep", "answer-check"]

# The usual BM25 settings (the same values as graph/flat_search.py):
#   BM25_WORD_REPEAT_LIMIT ("k1") - how fast extra repeats of a word stop adding
#   BM25_LENGTH_CORRECTION ("b")  - how much long turns are held back
BM25_WORD_REPEAT_LIMIT = 1.5
BM25_LENGTH_CORRECTION = 0.75

# The three age groups of the age check, oldest first.
AGE_GROUP_NAMES = ["oldest third", "middle third", "newest third"]


class AnytimeSearch:
    """Searches every original turn of one conversation by meaning and by keywords, with no age in the score.

    Attributes:
        conversation_id (str): For example "conv-42".
        turns (list of dict): The turns in the common format (turn_number,
            session_number, session_date, speaker, text), in time order.
        context_turns_before (int): How many earlier turns are added to each
            turn before it is turned into numbers.
        fusion_constant (int): The constant of the list combining (see
            config.ANYTIME_FUSION_CONSTANT).
        merge_distance (int): Turns this close to a better result are the same
            "moment" and are skipped (see config.ANYTIME_MERGE_DISTANCE).
        keyword_weight (float): How much the keyword list counts next to the
            meaning list when both are combined (see config.ANYTIME_KEYWORD_WEIGHT).
            Can be changed between searches (the weight sweep does this).
        note_weight (float): How much the notes list counts in "all" (see
            config.ANYTIME_NOTE_WEIGHT).
        memory_style (str): What "notes" and "all" put into the memory: "note" or
            "note-turn" (see config.ANYTIME_MEMORY_STYLE).
        search_kinds (list of str): The search kinds available now
            (BASE_SEARCH_KINDS, plus NOTE_SEARCH_KINDS after add_notes).
        notes (list of dict): The notes added with add_notes ([] before).
        note_texts (list of str): The text of every note as searched and shown,
            with its date in front when config.ANYTIME_NOTE_DATE_IN_TEXT is True.
        note_vectors (numpy.ndarray or None): One meaning vector per note.
        best_note_by_turn (dict): Filled per search: {turn index: (note similarity, note text)}.
        verbose (bool): If True, every function prints what it received and returned.
        turn_dates (list of datetime or None): The date of every turn (None if
            the date could not be read).
        today (datetime or None): The newest date in the conversation. "Days ago"
            is counted from here.
        turn_vectors (numpy.ndarray): One meaning vector per turn, shape
            (number of turns, vector length). Every vector has length 1.
        turn_words (list of list of str): The cleaned words of every turn (repeats kept).
        word_rarity (dict): {word: how rare it is among the turns (BM25 "idf")}.
        average_turn_length (float): Average number of cleaned words per turn.

    Example:
        anytime_search = AnytimeSearch(conversation)
        results = anytime_search.search("Did anyone get a new pet?", search_kind="both", top_k=5)
        anytime_search.show_results("Did anyone get a new pet?", results, show_window=0)
    """

    def __init__(
        self,
        conversation,
        context_turns_before=config.ANYTIME_CONTEXT_TURNS_BEFORE,
        fusion_constant=config.ANYTIME_FUSION_CONSTANT,
        merge_distance=config.ANYTIME_MERGE_DISTANCE,
        keyword_weight=config.ANYTIME_KEYWORD_WEIGHT,
        note_weight=config.ANYTIME_NOTE_WEIGHT,
        memory_style=config.ANYTIME_MEMORY_STYLE,
        verbose=False,
    ):
        """Get the search ready: read the dates, turn every turn into numbers, count word rarity.

        Args:
            conversation (dict): One conversation in the common format
                (data/benchmark_format.py). Must have at least one turn.
            context_turns_before (int): 0 or more. 0 = each turn alone;
                1 = each turn together with the turn before it.
                Default: config.ANYTIME_CONTEXT_TURNS_BEFORE.
            fusion_constant (int): More than 0. Default: config.ANYTIME_FUSION_CONSTANT.
            merge_distance (int): 0 or more. A turn this close (in turns) to a
                better result is skipped, because it belongs to the same moment.
                0 = no merging. Default: config.ANYTIME_MERGE_DISTANCE.
            keyword_weight (float): 0 or more. How much the keyword list counts
                next to the meaning list (weight 1) when both are combined.
                0 = meaning only. Default: config.ANYTIME_KEYWORD_WEIGHT.
            note_weight (float): 0 or more. How much the notes list counts in the
                "all" search (only after add_notes). Default: config.ANYTIME_NOTE_WEIGHT.
            memory_style (str): What "notes" and "all" put into the memory: "note"
                (the short note) or "note-turn" (the original turn the note came
                from). Default: config.ANYTIME_MEMORY_STYLE.
            verbose (bool): If True, every function prints what it received and
                returned. Default: False.

        Returns:
            None.

        Raises:
            ValueError: If the conversation has no turns, context_turns_before,
                merge_distance or keyword_weight is below 0, or fusion_constant
                is 0 or less.

        Example:
            anytime_search = AnytimeSearch(conversation, context_turns_before=1, verbose=True)
        """
        # Check the settings first, so a mistake gives a clear message.
        if len(conversation["turns"]) == 0:
            raise ValueError(f"Conversation {conversation['conversation_id']} has no turns.")
        if context_turns_before < 0:
            raise ValueError(f"context_turns_before must be 0 or more, not {context_turns_before}")
        if fusion_constant <= 0:
            raise ValueError(f"fusion_constant must be more than 0, not {fusion_constant}")
        if merge_distance < 0:
            raise ValueError(f"merge_distance must be 0 or more, not {merge_distance}")
        if keyword_weight < 0:
            raise ValueError(f"keyword_weight must be 0 or more, not {keyword_weight}")
        if memory_style not in MEMORY_STYLE_CHOICES:
            raise ValueError(f"memory_style must be one of {MEMORY_STYLE_CHOICES}, not {memory_style!r}")

        self.conversation_id = conversation["conversation_id"]
        self.turns = conversation["turns"]
        self.context_turns_before = context_turns_before
        self.fusion_constant = fusion_constant
        self.merge_distance = merge_distance
        self.keyword_weight = keyword_weight
        self.note_weight = note_weight
        self.memory_style = memory_style
        self.verbose = verbose

        # Notes are added later with add_notes() (step 2); until then only the base kinds exist.
        self.search_kinds = list(BASE_SEARCH_KINDS)
        self.notes = []
        self.note_texts = []
        self.note_vectors = None
        self.note_turn_indexes = []
        self.best_note_by_turn = {}

        # Focused memory (config.ANYTIME_FOCUS_SENTENCES): every turn's sentences and
        # their meaning vectors, made the first time build_context needs them, and
        # the question's vector while build_context packs a memory (else None).
        self.turn_sentences = None
        self.focus_vector = None
        self.compact_piece = False

        # Step 1: read every turn's date and find "today" (the newest date).
        self.turn_dates = []
        for turn in self.turns:
            turn_date = self._read_date(turn["session_date"])
            self.turn_dates.append(turn_date)
        self.today = self._find_newest_date()

        # Step 2: turn every turn (with the turn(s) before it) into a meaning vector.
        search_texts = []
        for turn_index in range(len(self.turns)):
            search_text = self._build_search_text(turn_index)
            search_texts.append(search_text)

        tqdm.write(f"Turning {len(search_texts)} turns into meaning vectors (cached after the first run)...")
        text_embedder = get_text_embedder()
        vectors = text_embedder.embed_texts(search_texts)
        self.turn_vectors = numpy.vstack(vectors)

        # Step 3: get the keyword search ready (each turn's own words, without
        # the earlier turns, so a word only matches the turn that said it).
        self.turn_words = []
        total_length = 0
        for turn in self.turns:
            words = clean_words(turn["text"], keep_repeats=True)
            self.turn_words.append(words)
            total_length = total_length + len(words)

        self.average_turn_length = total_length / len(self.turns)
        self.word_rarity = self._count_word_rarity()

        self._print("__init__", f"{len(self.turns)} turns ready, today = {self._format_date(self.today)}")

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def show_summary(self):
        """Print a short summary of the loaded conversation: turns, sessions, dates, settings.

        Args:
            None.

        Returns:
            None. The summary is printed.

        Example:
            anytime_search.show_summary()
            # Conversation:    conv-42
            # Turns:           629 in 29 sessions
            # ...
        """
        session_numbers = []
        for turn in self.turns:
            if turn["session_number"] not in session_numbers:
                session_numbers.append(turn["session_number"])

        first_turn_age = self._format_days_ago(self._days_ago(0))

        print()
        print(f"Conversation:    {self.conversation_id}")
        print(f"Turns:           {len(self.turns)} in {len(session_numbers)} sessions")
        print(f"First turn:      {self._format_date(self.turn_dates[0])} ({first_turn_age})")
        print(f"Today:           {self._format_date(self.today)} (newest session)")
        print(f"Embedding model: {config.EMBEDDING_MODEL_NAME}")
        print(f"Context turns:   each turn is read with {self.context_turns_before} turn(s) before it")
        print(f"Merging:         turns within {self.merge_distance} of a better result count as the same moment")
        print(f"Keyword weight:  {self.keyword_weight} (meaning list = 1; used when both are combined)")
        print(f"Memory style:    {self.memory_style} (what notes/all put into the model's memory)")

    def add_notes(self, notes):
        """Add the notes as a second way in (step 2): each note is searched by meaning and points back to its turn.

        A short note such as "Nate adopted a third turtle." has a cleaner meaning
        than the long, chatty turn it came from, so a reworded question may match
        the note when it does not match the turn. Notes marked OLD are kept too:
        anything from any time must stay findable.

        Args:
            notes (list of dict): Notes from NoteExtractor, each with at least
                "text" and "turn_number". Must not be empty.

        Returns:
            None. After this, the search kinds "notes" and "all" can be used.

        Raises:
            ValueError: If the list is empty or a note points to a turn that does not exist.

        Example:
            anytime_search.add_notes(notes)
            results = anytime_search.search("How are your shelled pets?", "all", 10)
        """
        self._print("add_notes", f"received {len(notes)} notes")

        if len(notes) == 0:
            raise ValueError("add_notes received no notes.")

        # Step 1: check every note points to a real turn, and remember that turn.
        note_texts = []
        note_turn_indexes = []
        for note in notes:
            turn_index = note["turn_number"]
            if turn_index < 0 or turn_index >= len(self.turns):
                raise ValueError(f"Note {note.get('note_id')} points to turn {turn_index}, which does not exist.")
            note_texts.append(self._build_note_text(note))
            note_turn_indexes.append(turn_index)

        # Step 2: turn every note into a meaning vector (cached like the turns).
        tqdm.write(f"Turning {len(note_texts)} notes into meaning vectors (cached after the first run)...")
        text_embedder = get_text_embedder()
        vectors = text_embedder.embed_texts(note_texts)

        self.notes = notes
        self.note_texts = note_texts
        self.note_vectors = numpy.vstack(vectors)
        self.note_turn_indexes = note_turn_indexes
        self.search_kinds = list(SEARCH_KIND_CHOICES)
        self._print("add_notes", f"{len(notes)} notes ready; search kinds now {self.search_kinds}")

    def search(self, message, search_kind=config.ANYTIME_SEARCH_KIND, top_k=config.ANYTIME_TOP_K):
        """Find the turns most related to a message, from any time in the conversation.

        Args:
            message (str): The new message or question. Must not be empty.
            search_kind (str): "meaning", "keyword" or "both".
                Default: config.ANYTIME_SEARCH_KIND.
            top_k (int): How many turns to return, 1 or more. Default: config.ANYTIME_TOP_K.

        Returns:
            list of dict: Best first. Each result has:
                rank (int, from 1), turn_number (int), score (float, the score
                used for ranking), meaning_similarity (float, -1 to 1),
                keyword_score (float, 0 or more), date_text (str), days_ago
                (int or None), speaker (str), text (str), covered_turn_numbers
                (list of int: the turn plus its neighbours within merge_distance,
                which are the same moment), note_similarity (float or None) and
                note_text (str or None): the turn's best-matching note, if notes are added.

        Raises:
            ValueError: If the message is empty, search_kind is unknown or top_k is below 1.

        Example:
            results = anytime_search.search("Did anyone get a new pet?", "both", 3)
            # results[0] -> {"rank": 1, "turn_number": 212, "days_ago": 143,
            #                "speaker": "Nate", "text": "I got a new turtle ...", ...}
        """
        self._print("search", f"received message={message!r}, search_kind={search_kind}, top_k={top_k}")

        # Check the inputs.
        if message.strip() == "":
            raise ValueError("The message is empty.")
        if search_kind not in self.search_kinds:
            raise ValueError(
                f"search_kind must be one of {self.search_kinds}, not {search_kind!r} "
                f"(\"notes\" and \"all\" need the notes: add --use-notes)"
            )
        if top_k < 1:
            raise ValueError(f"top_k must be 1 or more, not {top_k}")

        # Step 1: score every turn every available way (all are computed, so they can be shown).
        meaning_similarities = self._score_by_meaning(message)
        keyword_scores = self._score_by_keywords(message)
        self.best_note_by_turn = {}
        if self.note_vectors is not None:
            self.best_note_by_turn = self._score_turns_by_notes(message)

        # Step 2: rank the turns with the chosen way.
        if search_kind == "meaning":
            ranked_turns = self._rank_turns(meaning_similarities, keep_zero_scores=True)
        elif search_kind == "keyword":
            ranked_turns = self._rank_turns(keyword_scores, keep_zero_scores=False)
        elif search_kind == "both":
            meaning_ranking = self._rank_turns(meaning_similarities, keep_zero_scores=True)
            keyword_ranking = self._rank_turns(keyword_scores, keep_zero_scores=False)
            ranked_turns = self._combine_rankings(
                [meaning_ranking, keyword_ranking],
                [1.0, self.keyword_weight],
            )
        elif search_kind == "notes":
            ranked_turns = self._rank_turns_by_notes()
        else:
            meaning_ranking = self._rank_turns(meaning_similarities, keep_zero_scores=True)
            notes_ranking = self._rank_turns_by_notes()
            keyword_ranking = self._rank_turns(keyword_scores, keep_zero_scores=False)
            ranked_turns = self._combine_rankings(
                [meaning_ranking, notes_ranking, keyword_ranking],
                [1.0, self.note_weight, self.keyword_weight],
            )

        # Step 3: go down the ranked list and keep the best top_k MOMENTS.
        # A turn right next to a turn already kept is the same moment, so it is
        # skipped; its slot goes to another part of the conversation instead.
        results = []
        kept_turn_indexes = []
        for ranked_turn in ranked_turns:
            if len(results) >= top_k:
                break

            turn_index, score = ranked_turn
            if self._is_same_moment(turn_index, kept_turn_indexes):
                continue

            kept_turn_indexes.append(turn_index)
            result = self._make_result(
                rank=len(results) + 1,
                turn_index=turn_index,
                score=score,
                meaning_similarity=float(meaning_similarities[turn_index]),
                keyword_score=float(keyword_scores[turn_index]),
            )
            results.append(result)

        self._print("search", f"returned turns {self._list_turn_numbers(results)}")
        return results

    def show_results(self, message, results, show_window=config.ANYTIME_SHOW_WINDOW):
        """Print the search results in a clean, readable way.

        Args:
            message (str): The message that was searched (shown at the top).
            results (list of dict): From search().
            show_window (int): Also show this many turns before and after each
                result, 0 or more. Default: config.ANYTIME_SHOW_WINDOW.

        Returns:
            None. The results are printed.

        Example:
            anytime_search.show_results("Did anyone get a new pet?", results, show_window=1)
        """
        print()
        print(f"Message: {message}")
        print("-" * 78)

        if len(results) == 0:
            print("No turns found (keyword search finds nothing when no words match).")
            return

        for result in results:
            # One header line per result: rank, turn, date and age, scores.
            age_text = self._format_days_ago(result["days_ago"])
            print(
                f"#{result['rank']:<2} turn {result['turn_number']:<4} | {result['date_text']} ({age_text}) | "
                f"meaning {result['meaning_similarity']:.2f} | keyword {result['keyword_score']:.1f}"
            )

            # The best-matching note of this turn, when notes are added.
            if result["note_text"] is not None:
                print(f"    note ({result['note_similarity']:.2f}): {self._shorten(result['note_text'], 140)}")

            # The turns before the result, the result itself, the turns after.
            # At least the merged neighbours are shown, since they are part of the moment.
            visible_window = max(show_window, self.merge_distance)
            turn_index = result["turn_number"]
            first_index = max(0, turn_index - visible_window)
            last_index = min(len(self.turns) - 1, turn_index + visible_window)
            for shown_index in range(first_index, last_index + 1):
                shown_turn = self.turns[shown_index]
                marker = ">>" if shown_index == turn_index else "  "
                print(f"   {marker} {shown_turn['speaker']}: {self._shorten(shown_turn['text'], 150)}")
            print()

    def run_age_check(self, questions, top_k=config.ANYTIME_TOP_K, search_kinds=None, show_progress=True):
        """Check whether old evidence is found as often as new evidence, for all three search kinds.

        For every question with evidence turns (abstention questions are skipped),
        each search kind returns its top_k moments. The question is a "hit" when at
        least one evidence turn is inside one of them (the kept turn or a merged
        neighbour within merge_distance). The question's age group comes
        from its OLDEST evidence turn: the conversation's turns are split into
        three equal parts by position (oldest, middle, newest third).

        Args:
            questions (list of dict): The conversation's questions in the common format.
            top_k (int): How many turns count as found, 1 or more. Default: config.ANYTIME_TOP_K.
            search_kinds (list of str or None): Which search kinds to run. None =
                every available kind (self.search_kinds). Kinds not run get 0 hits.
                Default: None.
            show_progress (bool): Show the progress bar. Default: True.

        Extra keys a question may carry (used only for the miss report):
            question_type (str), wording (str, probe check: "shares no words" or
            "shares some words").

        Returns:
            dict: {
                "conversation_id": str, "top_k": int, "number_of_questions": int,
                "groups": {group name: {"questions": int, "oldest_days_ago": int or None,
                           "newest_days_ago": int or None,
                           "hits": {search kind: int}, "hit_rates": {search kind: float}}},
                "overall": {"questions": int, "hits": {...}, "hit_rates": {...}},
                "age_gaps": {search kind: newest-third hit rate minus oldest-third hit rate
                             (points), or None when one of the two groups has no questions},
                "breakdowns": {breakdown name: {group: counter}} for the miss report
                              ("question type", "evidence turns", and "wording" when given),
                "per_question": list of dict (question_id, age_group, evidence turns, hit per kind)
            }

        Example:
            age_check_summary = anytime_search.run_age_check(conversation["questions"], top_k=10)
            anytime_search.show_age_check(age_check_summary)
        """
        self._print("run_age_check", f"received {len(questions)} questions, top_k={top_k}")

        # Step 1: keep only questions with evidence turns (abstention questions have none).
        usable_questions = self._find_usable_questions(questions)

        # Step 2: empty counters for every group and the overall total.
        groups = {}
        for group_name in AGE_GROUP_NAMES:
            groups[group_name] = self._make_empty_counter()
        overall = self._make_empty_counter()

        # Step 3: search every question with every search kind.
        if search_kinds is None:
            search_kinds = self.search_kinds

        per_question = []
        for question in tqdm(usable_questions, desc="Age check", unit="question", disable=not show_progress):
            oldest_evidence_turn = min(question["evidence_turn_numbers"])
            group_name = self._find_age_group(oldest_evidence_turn)
            days_ago = self._days_ago(oldest_evidence_turn)

            question_record = {
                "question_id": question["question_id"],
                "question": question["question"],
                "evidence_turn_numbers": question["evidence_turn_numbers"],
                "age_group": group_name,
                "days_ago": days_ago,
                "question_type": question.get("question_type", "unknown"),
                "evidence_turns": self._describe_evidence_count(question["evidence_turn_numbers"]),
                "wording": question.get("wording"),
                "hit": {},
            }

            for search_kind in search_kinds:
                results = self.search(question["question"], search_kind=search_kind, top_k=top_k)
                found_turn_numbers = self._list_covered_turn_numbers(results)
                is_hit = self._any_evidence_found(question["evidence_turn_numbers"], found_turn_numbers)
                question_record["hit"][search_kind] = is_hit

                if is_hit:
                    groups[group_name]["hits"][search_kind] = groups[group_name]["hits"][search_kind] + 1
                    overall["hits"][search_kind] = overall["hits"][search_kind] + 1

            # Count the question and widen the group's age range.
            groups[group_name]["questions"] = groups[group_name]["questions"] + 1
            overall["questions"] = overall["questions"] + 1
            self._widen_age_range(groups[group_name], days_ago)
            per_question.append(question_record)

        # Step 4: hit rates (in percent) and the age gaps.
        for group_name in AGE_GROUP_NAMES:
            self._fill_hit_rates(groups[group_name])
        self._fill_hit_rates(overall)

        # The gap needs questions in both the oldest and the newest group;
        # otherwise it is None ("n/a"), not a misleading number.
        age_gaps = {}
        both_groups_have_questions = groups["newest third"]["questions"] > 0 and groups["oldest third"]["questions"] > 0
        for search_kind in self.search_kinds:
            if not both_groups_have_questions:
                age_gaps[search_kind] = None
                continue
            newest_rate = groups["newest third"]["hit_rates"][search_kind]
            oldest_rate = groups["oldest third"]["hit_rates"][search_kind]
            age_gaps[search_kind] = newest_rate - oldest_rate

        # Step 5: the miss report: the same hit rates, split in other ways.
        breakdowns = {
            "question type": self._count_by(per_question, "question_type"),
            "evidence turns": self._count_by(per_question, "evidence_turns"),
        }
        wording_counters = self._count_by(per_question, "wording")
        if len(wording_counters) > 0:
            breakdowns["wording"] = wording_counters

        age_check_summary = {
            "conversation_id": self.conversation_id,
            "top_k": top_k,
            "context_turns_before": self.context_turns_before,
            "merge_distance": self.merge_distance,
            "keyword_weight": self.keyword_weight,
            "note_weight": self.note_weight,
            "search_kinds": self.search_kinds,
            "number_of_notes": len(self.notes),
            "embedding_model": config.EMBEDDING_MODEL_NAME,
            "number_of_questions": len(usable_questions),
            "groups": groups,
            "overall": overall,
            "age_gaps": age_gaps,
            "breakdowns": breakdowns,
            "per_question": per_question,
        }
        self._print("run_age_check", f"returned overall hit rates {overall['hit_rates']}")
        return age_check_summary

    def show_age_check(self, age_check_summary, title="Age check"):
        """Print the age check as a small table.

        Args:
            age_check_summary (dict): From run_age_check().
            title (str): The first word(s) of the table's heading, for example
                "Probe check". Default: "Age check".

        Returns:
            None. The table is printed.

        Example:
            anytime_search.show_age_check(age_check_summary)
        """
        print()
        print(
            f"{title}: {age_check_summary['conversation_id']}, "
            f"{age_check_summary['number_of_questions']} questions with evidence, "
            f"hit = an evidence turn in the top {age_check_summary['top_k']}"
        )
        print("-" * self._table_width())
        self._print_table_header("Memory age group")

        # One line per age group, oldest first.
        for group_name in AGE_GROUP_NAMES:
            group = age_check_summary["groups"][group_name]
            group_label = f"{group_name} ({self._format_age_range(group)})"
            self._print_table_line(group_label, group)

        # The overall line.
        print("-" * self._table_width())
        self._print_table_line("all questions", age_check_summary["overall"])
        print("-" * self._table_width())

        # The age gaps: close to 0 means old memories are found as often as new ones.
        gap_parts = []
        for search_kind in self.search_kinds:
            age_gap = age_check_summary["age_gaps"][search_kind]
            if age_gap is None:
                gap_parts.append(f"{search_kind} n/a")
            else:
                gap_parts.append(f"{search_kind} {age_gap:+.1f}")
        print("Age gap (newest third minus oldest third, in points): " + ", ".join(gap_parts))
        print("Close to 0 = old memories are found as often as new ones (n/a = a group has no questions).")

    def run_budget_check(
        self,
        questions,
        budgets=config.ANYTIME_TOKEN_BUDGETS,
        search_top_k=config.ANYTIME_BUDGET_SEARCH_TOP_K,
        show_progress=True,
    ):
        """Check how often the evidence fits inside a small context, for several token budgets.

        A small model can only read a few hundred tokens of memory. For every
        question and every search kind, the results are put into the context in
        rank order until the budget is full (see _pack_within_budget). The question
        is a hit when an evidence turn's text (or its note) is inside.

        Tokens are counted roughly: about 4 characters per token, a common rule
        of thumb for English text.

        Args:
            questions (list of dict): Questions in the common format.
            budgets (list of int): Token budgets to check, each more than 0.
                Default: config.ANYTIME_TOKEN_BUDGETS.
            search_top_k (int): How many results each search returns before packing
                (enough to fill the biggest budget). Default: config.ANYTIME_BUDGET_SEARCH_TOP_K.
            show_progress (bool): Show the progress bar. Default: True.

        Returns:
            dict: {
                "budgets": list of int, "number_of_questions": int,
                "hit_rates": {search kind: {budget: percent}},
                "age_gaps": {search kind: {budget: newest-third minus oldest-third points, or None}},
            }

        Example:
            budget_summary = anytime_search.run_budget_check(reworded_questions, [150, 300, 600])
            anytime_search.show_budget_check(budget_summary)
        """
        self._print("run_budget_check", f"received {len(questions)} questions, budgets={budgets}")
        usable_questions = self._find_usable_questions(questions)

        # Step 1: empty hit counts: overall, and for the oldest and newest third.
        overall_hits = self._make_budget_counts(budgets)
        oldest_hits = self._make_budget_counts(budgets)
        newest_hits = self._make_budget_counts(budgets)
        oldest_questions = 0
        newest_questions = 0

        # Step 2: search every question once per kind, then pack it for every budget.
        for question in tqdm(usable_questions, desc="Budget check", unit="question", disable=not show_progress):
            group_name = self._find_age_group(min(question["evidence_turn_numbers"]))
            if group_name == "oldest third":
                oldest_questions = oldest_questions + 1
            if group_name == "newest third":
                newest_questions = newest_questions + 1

            for search_kind in self.search_kinds:
                results = self.search(question["question"], search_kind=search_kind, top_k=search_top_k)

                for budget in budgets:
                    packed_turn_numbers = self._pack_within_budget(results, search_kind, budget)
                    if not self._any_evidence_found(question["evidence_turn_numbers"], packed_turn_numbers):
                        continue

                    overall_hits[search_kind][budget] = overall_hits[search_kind][budget] + 1
                    if group_name == "oldest third":
                        oldest_hits[search_kind][budget] = oldest_hits[search_kind][budget] + 1
                    if group_name == "newest third":
                        newest_hits[search_kind][budget] = newest_hits[search_kind][budget] + 1

        # Step 3: hit rates in percent, and the age gap for every kind and budget.
        hit_rates = {}
        age_gaps = {}
        for search_kind in self.search_kinds:
            hit_rates[search_kind] = {}
            age_gaps[search_kind] = {}
            for budget in budgets:
                hit_rates[search_kind][budget] = self._percent(overall_hits[search_kind][budget], len(usable_questions))

                if oldest_questions == 0 or newest_questions == 0:
                    age_gaps[search_kind][budget] = None
                    continue
                oldest_rate = self._percent(oldest_hits[search_kind][budget], oldest_questions)
                newest_rate = self._percent(newest_hits[search_kind][budget], newest_questions)
                age_gaps[search_kind][budget] = newest_rate - oldest_rate

        budget_summary = {
            "budgets": budgets,
            "search_top_k": search_top_k,
            "number_of_questions": len(usable_questions),
            "hit_rates": hit_rates,
            "age_gaps": age_gaps,
        }
        self._print("run_budget_check", f"returned hit rates {hit_rates}")
        return budget_summary

    def show_budget_check(self, budget_summary):
        """Print the budget check: hit rate per search kind and token budget, then the age gaps.

        Args:
            budget_summary (dict): From run_budget_check().

        Returns:
            None. The tables are printed.

        Example:
            anytime_search.show_budget_check(budget_summary)
        """
        budgets = budget_summary["budgets"]
        table_width = 16 + 12 * len(budgets)

        # Table 1: hit rates.
        print()
        print(
            f"Budget check: {budget_summary['number_of_questions']} questions, "
            f"hit = an evidence turn (or its note) inside the first N tokens of memory"
        )
        print("-" * table_width)
        header_text = f"{'Search kind':<16}"
        for budget in budgets:
            header_text = header_text + f"{str(budget) + ' tokens':>12}"
        print(header_text)
        for search_kind in self.search_kinds:
            line_text = f"{search_kind:<16}"
            for budget in budgets:
                line_text = line_text + f"{budget_summary['hit_rates'][search_kind][budget]:>11.1f}%"
            print(line_text)
        print("-" * table_width)

        # Table 2: age gaps (newest third minus oldest third), close to 0 is good.
        print("Age gap at each budget (newest third minus oldest third, in points):")
        for search_kind in self.search_kinds:
            line_text = f"{search_kind:<16}"
            for budget in budgets:
                age_gap = budget_summary["age_gaps"][search_kind][budget]
                if age_gap is None:
                    line_text = line_text + f"{'n/a':>12}"
                else:
                    line_text = line_text + f"{age_gap:>+12.1f}"
            print(line_text)
        print("-" * table_width)

    def build_context(self, message, search_kind, budget, search_top_k=config.ANYTIME_BUDGET_SEARCH_TOP_K):
        """Search a message and build the memory text a model would get, within a token budget.

        The pieces are chosen in rank order (best first) until the budget is full,
        then put in TIME order (oldest first), so the model reads the memory as a
        short story of what happened.

        Args:
            message (str): The new message or question.
            search_kind (str): One of self.search_kinds.
            budget (int): The token budget, more than 0 (about 4 characters per token).
            search_top_k (int): How many results the search returns before packing.
                Default: config.ANYTIME_BUDGET_SEARCH_TOP_K.

        Returns:
            dict: {
                "context_text": str (the memory text, pieces separated by blank lines),
                "turn_numbers": list of int (turns whose text or note is inside),
                "used_tokens": int, "number_of_pieces": int
            }

        Example:
            memory = anytime_search.build_context("How are your shelled pets?", "all", 300)
            print(memory["context_text"])
            # On 18 March 2022: Nate keeps two turtles as pets.
            #
            # On 9 November 2022: Nate got a third turtle.
        """
        results = self.search(message, search_kind=search_kind, top_k=search_top_k)

        # Focused memory: long turns keep only the sentences closest to the message.
        if config.ANYTIME_FOCUS_SENTENCES:
            self._prepare_turn_sentences()
            self.focus_vector = get_text_embedder().embed_text(message)
        try:
            packed_pieces = self._collect_pieces_within_budget(results, search_kind, budget)
        finally:
            self.focus_vector = None

        # Time order (oldest first) for reading.
        packed_pieces.sort(key=self._piece_time_key)

        texts = []
        turn_numbers = []
        used_tokens = 0
        for packed_piece in packed_pieces:
            texts.append(packed_piece["text"])
            used_tokens = used_tokens + packed_piece["tokens"]
            for turn_number in packed_piece["turn_numbers"]:
                turn_numbers.append(turn_number)

        memory = {
            "context_text": "\n\n".join(texts),
            "turn_numbers": turn_numbers,
            "used_tokens": used_tokens,
            "number_of_pieces": len(packed_pieces),
        }
        self._print("build_context", f"{len(packed_pieces)} pieces, {used_tokens} tokens, turns {turn_numbers}")
        return memory

    def find_memory_age_group(self, evidence_turn_numbers):
        """Which age group a question belongs to: the third of the conversation holding its OLDEST evidence turn.

        Args:
            evidence_turn_numbers (list of int): The question's evidence turns (not empty).

        Returns:
            str: "oldest third", "middle third" or "newest third".

        Example:
            anytime_search.find_memory_age_group([12, 400])  # -> "oldest third"
        """
        return self._find_age_group(min(evidence_turn_numbers))

    def evidence_is_inside(self, evidence_turn_numbers, turn_numbers):
        """True if at least one evidence turn is among the given turns.

        Args:
            evidence_turn_numbers (list of int): The question's evidence turns.
            turn_numbers (list of int): For example the turns inside a built context.

        Returns:
            bool.

        Example:
            anytime_search.evidence_is_inside([12], memory["turn_numbers"])  # -> True
        """
        return self._any_evidence_found(evidence_turn_numbers, turn_numbers)

    def get_turn_sentences(self):
        """Every turn split into sentences, each with its meaning vector (used by graph/search_benchmark.py).

        Captions are shortened first, exactly as in the memory, so the vectors
        come from the cache made by the focused memory.

        Returns:
            list of list of tuple: One list per turn of (sentence, vector).

        Example:
            sentences = anytime_search.get_turn_sentences()
            sentences[401][0]  # -> ("Hey Joanna, I'm no writer like you, ...", array([...]))
        """
        self._prepare_turn_sentences()
        return self.turn_sentences

    def make_turn_memory_piece(self, turn_index):
        """The memory text one turn adds: its date, the turn (and the turn before it when very short).

        Args:
            turn_index (int): The turn's position in self.turns.

        Returns:
            tuple: (text, list of turn numbers the text stands for).

        Example:
            anytime_search.make_turn_memory_piece(605)
            # -> ("[9 November 2022]\nNate: Turtles really bring me joy ...", [605])
        """
        return self._make_single_turn_piece(turn_index)

    def count_memory_tokens(self, text):
        """Rough token count used for every memory budget (about 4 characters per token).

        Args:
            text (str): Any text.

        Returns:
            int: At least 1.

        Example:
            anytime_search.count_memory_tokens("Nate got a third turtle.")  # -> 6
        """
        return self._count_tokens(text)

    def show_miss_report(self, age_check_summary):
        """Print the miss report: hit rates split by question type, evidence turns and wording.

        It shows WHY questions are missed. For example, if multi-hop questions
        (answer spread over several turns) are missed most, links between notes
        are the graph part to build first.

        Args:
            age_check_summary (dict): From run_age_check().

        Returns:
            None. The tables are printed.

        Example:
            anytime_search.show_miss_report(age_check_summary)
        """
        for breakdown_name in age_check_summary["breakdowns"]:
            counters = age_check_summary["breakdowns"][breakdown_name]

            print()
            print(f"Miss report by {breakdown_name}:")
            self._print_table_header("Group")

            # Biggest groups first, so the important lines are on top.
            group_names = list(counters.keys())
            group_names.sort(key=self._make_group_size_key(counters))
            for group_name in group_names:
                self._print_table_line(group_name, counters[group_name])

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _find_usable_questions(self, questions):
        """Keep only questions with evidence turns (abstention questions have none).

        Args:
            questions (list of dict): Questions in the common format.

        Returns:
            list of dict: The usable questions, in order.

        Example:
            self._find_usable_questions(conversation["questions"])  # -> 199 questions for conv-42
        """
        usable_questions = []
        for question in questions:
            if question["is_abstention"]:
                continue
            if len(question["evidence_turn_numbers"]) == 0:
                continue
            usable_questions.append(question)
        return usable_questions

    def _build_note_text(self, note):
        """The text a note is searched and shown with: its date in front, then the note.

        Without the date, a question such as "When did Nate get his third turtle?"
        matches the note less well (notes lost 12.5 points on time questions).

        Args:
            note (dict): A note with "text" and "date" (the session date).

        Returns:
            str: For example "On 9 November 2022: Nate got a third turtle." Just the
                note text when config.ANYTIME_NOTE_DATE_IN_TEXT is False or the date
                cannot be read.

        Example:
            self._build_note_text({"text": "Nate got a third turtle.", "date": "1:14 pm on 9 November, 2022"})
            # -> "On 9 November 2022: Nate got a third turtle."
        """
        if not config.ANYTIME_NOTE_DATE_IN_TEXT:
            return note["text"]

        note_date = self._read_date(note.get("date", ""))
        if note_date is None:
            return note["text"]
        return f"On {self._format_date(note_date)}: {note['text']}"

    def _make_budget_counts(self, budgets):
        """Empty hit counts: {search kind: {budget: 0}}.

        Args:
            budgets (list of int): The token budgets.

        Returns:
            dict.

        Example:
            self._make_budget_counts([150, 300])  # -> {"meaning": {150: 0, 300: 0}, ...}
        """
        budget_counts = {}
        for search_kind in self.search_kinds:
            budget_counts[search_kind] = {}
            for budget in budgets:
                budget_counts[search_kind][budget] = 0
        return budget_counts

    def _pack_within_budget(self, results, search_kind, budget):
        """Put results into the context in rank order until the token budget is full.

        Args:
            results (list of dict): From search(), best first.
            search_kind (str): The kind that made the results.
            budget (int): The token budget, more than 0.

        Returns:
            list of int: The turn numbers whose text (or note) is inside the context.

        Example:
            self._pack_within_budget(results, "notes", 300)  # -> [605, 100, 35, ...]
        """
        packed_pieces = self._collect_pieces_within_budget(results, search_kind, budget)

        packed_turn_numbers = []
        for packed_piece in packed_pieces:
            for turn_number in packed_piece["turn_numbers"]:
                packed_turn_numbers.append(turn_number)
        return packed_turn_numbers

    def _collect_pieces_within_budget(self, results, search_kind, budget):
        """Take context pieces in rank order until the token budget is full.

        What one result adds (a "piece"):
            - "notes" and "all": the turn's best note when it has one (short), otherwise the moment;
            - other kinds: the moment (the turn and its merged neighbours), with its date.
        Pieces are taken in the order of the search. A piece that no longer fits is
        skipped and smaller, lower-ranked pieces still fill the space left
        (config.ANYTIME_PACK_FILL_GAPS; when False, packing stops at that piece).

        Args:
            results (list of dict): From search(), best first.
            search_kind (str): The kind that made the results.
            budget (int): The token budget, more than 0.

        Returns:
            list of dict: The packed pieces in rank order, each with "text",
                "turn_numbers" (the turns the text stands for), "first_turn_number"
                (for sorting by time) and "tokens".

        Example:
            self._collect_pieces_within_budget(results, "all", 300)
            # -> [{"text": "On 9 November 2022: Nate got a third turtle.", "turn_numbers": [605], ...}, ...]
        """
        used_tokens = 0
        packed_pieces = []
        pieces_per_session = {}

        # Focused memory: the best-ranked pieces stay whole; later ones are made
        # short (their note, or their sentences closest to the question).
        question_vector = self.focus_vector
        for result in results:
            self.focus_vector = None
            self.compact_piece = False
            if question_vector is not None and len(packed_pieces) >= config.ANYTIME_FOCUS_WHOLE_PIECES:
                self.focus_vector = question_vector
                self.compact_piece = True
            piece_text, piece_turn_numbers = self._make_context_piece(result, search_kind)
            piece_tokens = self._count_tokens(piece_text)

            if used_tokens + piece_tokens > budget:
                if config.ANYTIME_PACK_FILL_GAPS:
                    continue
                break

            # Spread a focused memory over the history: a shortened piece is skipped
            # when its chat session already has enough pieces.
            session_number = self.turns[piece_turn_numbers[-1]]["session_number"]
            session_cap = config.ANYTIME_MAX_PIECES_PER_SESSION
            if self.compact_piece and session_cap > 0 and pieces_per_session.get(session_number, 0) >= session_cap:
                continue
            pieces_per_session[session_number] = pieces_per_session.get(session_number, 0) + 1

            used_tokens = used_tokens + piece_tokens
            packed_piece = {
                "text": piece_text,
                "turn_numbers": piece_turn_numbers,
                "first_turn_number": min(piece_turn_numbers),
                "tokens": piece_tokens,
            }
            packed_pieces.append(packed_piece)

        return packed_pieces

    def _make_context_piece(self, result, search_kind):
        """The text one result adds to the context, and which turns that text stands for.

        Args:
            result (dict): One result from search().
            search_kind (str): The kind that made it.

        Returns:
            tuple: (text, list of turn numbers).

        Example:
            self._make_context_piece(result, "notes")
            # -> ("On 9 November 2022: Nate got a third turtle.", [605])
            self._make_context_piece(result, "meaning")
            # -> ("[9 November 2022]\nJoanna: Wow, a third?\nNate: Yes! ...", [604, 605, 606])
        """
        if search_kind in NOTE_SEARCH_KINDS:
            # Style "note-turn": the original words of the turn the search found
            # (the note only pointed to it). Real words keep details notes drop.
            if self.memory_style == "note-turn":
                # A lower-ranked piece of a focused memory: its short dated note,
                # so many more facts from all over the history fit in the budget.
                use_note = self.compact_piece and config.ANYTIME_LATER_PIECES_AS_NOTES
                if use_note and result["note_text"] is not None:
                    return result["note_text"], [result["turn_number"]]
                return self._make_single_turn_piece(result["turn_number"])

            # Style "note": the short note (it carries its date).
            if result["note_text"] is not None:
                return result["note_text"], [result["turn_number"]]

        # Otherwise the whole moment: its date, then the turn and its merged neighbours.
        lines = [f"[{result['date_text']}]"]
        for turn_number in result["covered_turn_numbers"]:
            lines.append(self._make_turn_line(turn_number))
        return "\n".join(lines), result["covered_turn_numbers"]

    def _make_turn_line(self, turn_index):
        """One turn as a memory line ("Speaker: words"), focused on the question when one is set.

        Image captions are shortened. While build_context packs a memory
        (self.focus_vector is set), a long turn keeps only its sentences closest
        in meaning to the question, in their original order; a cut is marked "...".

        Args:
            turn_index (int): The turn's position in self.turns.

        Returns:
            str: For example "Nate: ... Last Monday I taught vegan ice cream on my own cooking show!"

        Example:
            self._make_turn_line(401)
        """
        turn = self.turns[turn_index]
        text = self._shorten_for_memory(turn["text"])
        if self.focus_vector is None or self.turn_sentences is None:
            return f"{turn['speaker']}: {text}"

        sentences = self.turn_sentences[turn_index]
        too_short = len(text.split()) < config.ANYTIME_FOCUS_MIN_WORDS
        if too_short or len(sentences) <= config.ANYTIME_FOCUS_MAX_SENTENCES:
            return f"{turn['speaker']}: {text}"

        # Step 1: how close each sentence is to the question.
        similarities = []
        for sentence_text, sentence_vector in sentences:
            similarities.append(float(numpy.dot(sentence_vector, self.focus_vector)))
        best_similarity = max(similarities)

        # Step 2: the best sentences (within the margin of the best one), at most the maximum.
        ranked_positions = sorted(range(len(sentences)), key=lambda position: -similarities[position])
        kept_positions = []
        for position in ranked_positions:
            if len(kept_positions) >= config.ANYTIME_FOCUS_MAX_SENTENCES:
                break
            if len(kept_positions) > 0 and similarities[position] < best_similarity - config.ANYTIME_FOCUS_MARGIN:
                break
            kept_positions.append(position)
        kept_positions.sort()

        # Step 3: the kept sentences in their original order, "..." where something was cut.
        parts = []
        previous_position = -1
        for position in kept_positions:
            if position > previous_position + 1:
                parts.append("...")
            parts.append(sentences[position][0])
            previous_position = position
        if previous_position < len(sentences) - 1:
            parts.append("...")
        return f"{turn['speaker']}: {' '.join(parts)}"

    def _prepare_turn_sentences(self):
        """Split every turn into sentences and make their meaning vectors (once; cached on disk after the first run).

        Returns:
            None. Fills self.turn_sentences: one list per turn of (sentence, vector).

        Example:
            self._prepare_turn_sentences()
            self.turn_sentences[401][0]  # -> ("Hey Joanna, I'm no writer like you, ...", array([...]))
        """
        if self.turn_sentences is not None:
            return

        sentences_by_turn = []
        all_sentences = []
        for turn in self.turns:
            text = self._shorten_for_memory(turn["text"])
            sentences = self._split_sentences(text)
            sentences_by_turn.append(sentences)
            for sentence in sentences:
                all_sentences.append(sentence)

        tqdm.write(f"Turning {len(all_sentences)} turn sentences into meaning vectors (focused memory; cached after the first run)...")
        vectors = get_text_embedder().embed_texts(all_sentences)

        self.turn_sentences = []
        vector_position = 0
        for sentences in sentences_by_turn:
            pairs = []
            for sentence in sentences:
                pairs.append((sentence, vectors[vector_position]))
                vector_position = vector_position + 1
            self.turn_sentences.append(pairs)

    def _split_sentences(self, text):
        """Split a turn's text into sentences; an image caption ("[photo: ...]") is a sentence of its own.

        Args:
            text (str): A turn's words (captions already shortened).

        Returns:
            list of str: At least one sentence.

        Example:
            self._split_sentences("I won! It was great. [photo: a trophy]")
            # -> ["I won!", "It was great.", "[photo: a trophy]"]
        """
        pieces = re.split(r"(?<=[.!?])\s+|\s+(?=\[photo:)", text.strip())
        sentences = []
        for piece in pieces:
            if piece.strip() != "":
                sentences.append(piece.strip())
        if len(sentences) == 0:
            sentences.append(text)
        return sentences

    def _shorten_for_memory(self, text):
        """Shorten the image captions of a turn's text, so more pieces fit in the memory budget.

        Args:
            text (str): A turn's original words.

        Returns:
            str: The same words with "[shares an image: a photo of X]" written as "[photo: X]".

        Example:
            self._shorten_for_memory("Look! [shares an image: a photo of a sunset]")
            # -> "Look! [photo: a sunset]"
        """
        return IMAGE_CAPTION_PATTERN.sub(r"[photo: \1]", text)

    def _make_single_turn_piece(self, turn_index):
        """One turn's original words with its date, plus the turn before it when this turn is very short.

        A very short turn ("Yes, I won it!") means little without the turn before
        it ("Did you win the tournament?"), so that turn is added in front. A
        "very short" turn has fewer than config.ANYTIME_SHORT_TURN_WORDS words.

        Args:
            turn_index (int): The turn's position in self.turns.

        Returns:
            tuple: (text, list of turn numbers).

        Example:
            self._make_single_turn_piece(605)
            # -> ("[9 November 2022]\nNate: Turtles really bring me joy ... I just had to get him.", [605])
        """
        turn = self.turns[turn_index]
        lines = [f"[{self._format_date(self.turn_dates[turn_index])}]"]
        turn_numbers = []

        # The turn before, only when this turn is very short.
        number_of_words = len(turn["text"].split())
        if number_of_words < config.ANYTIME_SHORT_TURN_WORDS and turn_index > 0:
            previous_turn = self.turns[turn_index - 1]
            lines.append(self._make_turn_line(turn_index - 1))
            turn_numbers.append(previous_turn["turn_number"])

        lines.append(self._make_turn_line(turn_index))
        turn_numbers.append(turn["turn_number"])
        return "\n".join(lines), turn_numbers

    def _piece_time_key(self, packed_piece):
        """Sorting key that puts context pieces in time order (oldest first).

        Args:
            packed_piece (dict): From _collect_pieces_within_budget.

        Returns:
            int: The piece's first turn number.

        Example:
            pieces.sort(key=self._piece_time_key)
        """
        return packed_piece["first_turn_number"]

    def _count_tokens(self, text):
        """Rough token count: about 4 characters per token (a common rule of thumb for English).

        Args:
            text (str): Any text.

        Returns:
            int: At least 1.

        Example:
            self._count_tokens("Nate got a third turtle.")  # -> 6
        """
        return max(1, len(text) // 4)

    def _percent(self, part, whole):
        """part / whole in percent (0 when whole is 0).

        Args:
            part (int): For example hits.
            whole (int): For example questions.

        Returns:
            float.

        Example:
            self._percent(8, 10)  # -> 80.0
        """
        if whole == 0:
            return 0.0
        return 100.0 * part / whole

    def _describe_evidence_count(self, evidence_turn_numbers):
        """Name the evidence group of a question: one evidence turn or several.

        Args:
            evidence_turn_numbers (list of int): The question's evidence turns.

        Returns:
            str: "1 evidence turn" or "2+ evidence turns" (answer spread over turns).

        Example:
            self._describe_evidence_count([12, 40])  # -> "2+ evidence turns"
        """
        if len(evidence_turn_numbers) <= 1:
            return "1 evidence turn"
        return "2+ evidence turns"

    def _count_by(self, per_question, record_key):
        """Count questions and hits per value of one key (for the miss report).

        Args:
            per_question (list of dict): The question records of run_age_check.
            record_key (str): For example "question_type". Records whose value
                is None are skipped.

        Returns:
            dict: {value: filled counter (questions, hits, hit_rates)}. Empty if
                every record has None.

        Example:
            self._count_by(per_question, "question_type")
            # -> {"multi_hop": {"questions": 40, "hit_rates": {"meaning": 55.0, ...}}, ...}
        """
        counters = {}
        for question_record in per_question:
            group_name = question_record[record_key]
            if group_name is None:
                continue

            if group_name not in counters:
                counters[group_name] = self._make_empty_counter()

            counter = counters[group_name]
            counter["questions"] = counter["questions"] + 1
            for search_kind in question_record["hit"]:
                if question_record["hit"][search_kind]:
                    counter["hits"][search_kind] = counter["hits"][search_kind] + 1

        for group_name in counters:
            self._fill_hit_rates(counters[group_name])
        return counters

    def _make_group_size_key(self, counters):
        """Make a sorting key that puts the groups with the most questions first.

        Args:
            counters (dict): {group name: counter}.

        Returns:
            function: Takes a group name, returns minus its number of questions.

        Example:
            names.sort(key=self._make_group_size_key(counters))
        """
        def group_size_key(group_name):
            return -counters[group_name]["questions"]
        return group_size_key

    def _read_date(self, date_text):
        """Read a LoCoMo date such as "1:56 pm on 8 May, 2023" into a datetime.

        Args:
            date_text (str): The session date as the benchmark writes it. Can be "".

        Returns:
            datetime or None: The date, or None if it could not be read.

        Example:
            self._read_date("1:56 pm on 8 May, 2023")  # -> datetime(2023, 5, 8, 13, 56)
            self._read_date("")                        # -> None
        """
        if date_text is None or date_text.strip() == "":
            return None

        # First try the full LoCoMo form: time, "on", day, month, year.
        try:
            return datetime.strptime(date_text.strip(), "%I:%M %p on %d %B, %Y")
        except ValueError:
            pass

        # Otherwise look for "day month year" anywhere in the text.
        date_match = re.search(r"(\d{1,2}) ([A-Za-z]+),? (\d{4})", date_text)
        if date_match is None:
            return None

        day_month_year = f"{date_match.group(1)} {date_match.group(2)} {date_match.group(3)}"
        try:
            return datetime.strptime(day_month_year, "%d %B %Y")
        except ValueError:
            return None

    def _find_newest_date(self):
        """Find the newest date in the conversation ("today" for this conversation).

        Returns:
            datetime or None: The newest date, or None if no date could be read.

        Example:
            self._find_newest_date()  # -> datetime(2023, 10, 21, 10, 31)
        """
        newest_date = None
        for turn_date in self.turn_dates:
            if turn_date is None:
                continue
            if newest_date is None or turn_date > newest_date:
                newest_date = turn_date
        return newest_date

    def _build_search_text(self, turn_index):
        """Build the text that is turned into numbers for one turn: the earlier turn(s), then this turn.

        Args:
            turn_index (int): The turn's position in self.turns.

        Returns:
            str: Lines "Speaker: text", oldest first.

        Example:
            self._build_search_text(5)
            # -> "Joanna: Did you get the puppy?\nNate: Yes, that one!"
        """
        first_index = max(0, turn_index - self.context_turns_before)

        lines = []
        for line_index in range(first_index, turn_index + 1):
            turn = self.turns[line_index]
            lines.append(f"{turn['speaker']}: {turn['text']}")

        return "\n".join(lines)

    def _score_by_meaning(self, message):
        """Score every turn by how close it is in meaning to the message.

        Args:
            message (str): The message.

        Returns:
            numpy.ndarray: One similarity per turn (-1 to 1), in turn order.

        Example:
            self._score_by_meaning("new pet")  # -> array([0.05, 0.12, ..., 0.61, ...])
        """
        text_embedder = get_text_embedder()
        message_vector = text_embedder.embed_text(message)

        # All vectors have length 1, so one matrix product gives every cosine similarity.
        meaning_similarities = self.turn_vectors @ message_vector
        return meaning_similarities

    def _score_turns_by_notes(self, message):
        """Find each turn's best-matching note for the message.

        Args:
            message (str): The message.

        Returns:
            dict: {turn index: (best note similarity, that note's text)}, only for
                turns that have notes.

        Example:
            self._score_turns_by_notes("shelled pets")
            # -> {605: (0.71, "Nate got a third turtle."), 100: (0.66, "Nate keeps turtles ..."), ...}
        """
        text_embedder = get_text_embedder()
        message_vector = text_embedder.embed_text(message)
        note_similarities = self.note_vectors @ message_vector

        best_note_by_turn = {}
        for note_position in range(len(self.notes)):
            turn_index = self.note_turn_indexes[note_position]
            note_similarity = float(note_similarities[note_position])

            # Keep only the best note of each turn.
            if turn_index in best_note_by_turn and best_note_by_turn[turn_index][0] >= note_similarity:
                continue
            best_note_by_turn[turn_index] = (note_similarity, self.note_texts[note_position])

        return best_note_by_turn

    def _rank_turns_by_notes(self):
        """Rank the turns that have notes by their best note's similarity (from the current search).

        Returns:
            list of tuple: (turn index, best note similarity), best first. Turns
                without notes are not in the list.

        Example:
            self._rank_turns_by_notes()  # -> [(605, 0.71), (100, 0.66), ...]
        """
        ranked_turns = []
        for turn_index in self.best_note_by_turn:
            note_similarity = self.best_note_by_turn[turn_index][0]
            ranked_turns.append((turn_index, note_similarity))

        ranked_turns.sort(key=self._sort_key_best_first)
        return ranked_turns

    def _score_by_keywords(self, message):
        """Score every turn with BM25 (shared rare words count most).

        Args:
            message (str): The message.

        Returns:
            numpy.ndarray: One BM25 score per turn (0 = no shared word), in turn order.

        Example:
            self._score_by_keywords("Nate turtle")  # -> array([0.0, 0.0, ..., 7.3, ...])
        """
        message_words = clean_words(message)

        keyword_scores = numpy.zeros(len(self.turns))
        for turn_index in range(len(self.turns)):
            keyword_scores[turn_index] = self._bm25_score(message_words, self.turn_words[turn_index])
        return keyword_scores

    def _bm25_score(self, message_words, turn_words):
        """BM25 score of one turn for the message words.

        Args:
            message_words (list of str): Cleaned message words (each once).
            turn_words (list of str): Cleaned turn words (repeats kept).

        Returns:
            float: 0 or more.

        Example:
            self._bm25_score(["turtle"], ["nate", "turtle", "turtle"])  # -> about 6.0
        """
        if len(turn_words) == 0:
            return 0.0

        length_factor = 1 - BM25_LENGTH_CORRECTION + BM25_LENGTH_CORRECTION * len(turn_words) / self.average_turn_length

        total_score = 0.0
        for word in message_words:
            word_count = turn_words.count(word)
            if word_count == 0:
                continue
            repeat_part = word_count * (BM25_WORD_REPEAT_LIMIT + 1) / (word_count + BM25_WORD_REPEAT_LIMIT * length_factor)
            total_score = total_score + self.word_rarity.get(word, 0.0) * repeat_part

        return total_score

    def _count_word_rarity(self):
        """Count how rare each word is among the turns (BM25's "inverse document frequency").

        rarity = log(1 + (number of turns - turns with the word + 0.5) / (turns with the word + 0.5))

        Returns:
            dict: {word: rarity}. A word in almost every turn gets a rarity close to 0.

        Example:
            self._count_word_rarity()["turtle"]  # -> 4.9 (in few turns)
        """
        # In how many turns each word appears (once per turn).
        turns_per_word = {}
        for words in self.turn_words:
            for word in set(words):
                if word not in turns_per_word:
                    turns_per_word[word] = 0
                turns_per_word[word] = turns_per_word[word] + 1

        number_of_turns = len(self.turn_words)
        word_rarity = {}
        for word in turns_per_word:
            turns_with_word = turns_per_word[word]
            word_rarity[word] = math.log(1 + (number_of_turns - turns_with_word + 0.5) / (turns_with_word + 0.5))
        return word_rarity

    def _rank_turns(self, scores, keep_zero_scores):
        """Sort turns from best to worst score.

        Args:
            scores (numpy.ndarray): One score per turn.
            keep_zero_scores (bool): False = drop turns scoring 0 or less (keyword
                search: no shared word means not found). True = keep every turn.

        Returns:
            list of tuple: (turn index, score), best first. Equal scores keep the
                OLDER turn first, so age never gives an advantage to new turns.

        Example:
            self._rank_turns(numpy.array([0.1, 0.9, 0.0]), keep_zero_scores=False)
            # -> [(1, 0.9), (0, 0.1)]
        """
        ranked_turns = []
        for turn_index in range(len(scores)):
            score = float(scores[turn_index])
            if not keep_zero_scores and score <= 0:
                continue
            ranked_turns.append((turn_index, score))

        # Best score first; for equal scores the smaller turn index (older) first.
        ranked_turns.sort(key=self._sort_key_best_first)
        return ranked_turns

    def _sort_key_best_first(self, ranked_turn):
        """Sorting key: higher score first, then the older turn first.

        Args:
            ranked_turn (tuple): (turn index, score).

        Returns:
            tuple: (minus score, turn index), so a normal sort puts the best first.

        Example:
            self._sort_key_best_first((12, 0.8))  # -> (-0.8, 12)
        """
        turn_index, score = ranked_turn
        return (-score, turn_index)

    def _combine_rankings(self, rankings, weights):
        """Combine several ranked lists into one (weighted "reciprocal rank fusion").

        Each turn gets weight / (fusion constant + rank) from every list it is in,
        and the parts are added. A turn near the top of both lists wins; a turn at
        the top of only one list still scores well. A list with a small weight
        counts less: with weight 0 it does not count at all.

        Args:
            rankings (list of list of tuple): Lists from _rank_turns, best first.
            weights (list of float): One weight (0 or more) per list, same order.

        Returns:
            list of tuple: (turn index, combined score), best first.

        Example:
            meaning list [(7, 0.6), (3, 0.5)] (weight 1) and keyword list [(3, 8.1)] (weight 0.5)
            -> turn 3: 1/62 + 0.5/61, turn 7: 1/61  -> [(3, 0.0243), (7, 0.0164)]
        """
        combined_scores = {}
        for list_position in range(len(rankings)):
            ranking = rankings[list_position]
            weight = weights[list_position]
            for rank_position in range(len(ranking)):
                turn_index = ranking[rank_position][0]
                rank = rank_position + 1
                if turn_index not in combined_scores:
                    combined_scores[turn_index] = 0.0
                combined_scores[turn_index] = combined_scores[turn_index] + weight / (self.fusion_constant + rank)

        combined_ranking = []
        for turn_index in combined_scores:
            combined_ranking.append((turn_index, combined_scores[turn_index]))

        combined_ranking.sort(key=self._sort_key_best_first)
        return combined_ranking

    def _make_result(self, rank, turn_index, score, meaning_similarity, keyword_score):
        """Build one search result.

        Args:
            rank (int): 1 = best.
            turn_index (int): The turn's position in self.turns.
            score (float): The score used for ranking.
            meaning_similarity (float): The turn's meaning similarity to the message.
            keyword_score (float): The turn's BM25 score.

        Returns:
            dict: See search().

        Example:
            self._make_result(1, 212, 0.033, 0.61, 7.3)
        """
        turn = self.turns[turn_index]
        result = {
            "rank": rank,
            "turn_number": turn["turn_number"],
            "score": score,
            "meaning_similarity": meaning_similarity,
            "keyword_score": keyword_score,
            "date_text": self._format_date(self.turn_dates[turn_index]),
            "days_ago": self._days_ago(turn_index),
            "speaker": turn["speaker"],
            "text": turn["text"],
            "covered_turn_numbers": self._covered_turn_numbers(turn_index),
            "note_similarity": None,
            "note_text": None,
        }

        # The turn's best-matching note from this search, if notes are added.
        if turn_index in self.best_note_by_turn:
            note_similarity, note_text = self.best_note_by_turn[turn_index]
            result["note_similarity"] = note_similarity
            result["note_text"] = note_text
        return result

    def _is_same_moment(self, turn_index, kept_turn_indexes):
        """True if a turn is within merge_distance turns of a turn already kept.

        Args:
            turn_index (int): The turn being considered.
            kept_turn_indexes (list of int): Turns already kept, better ones first.

        Returns:
            bool: True = skip it (same moment as a better result).

        Example:
            with merge_distance 1:
            self._is_same_moment(342, [341, 50])  # -> True  (right next to 341)
            self._is_same_moment(345, [341, 50])  # -> False
        """
        for kept_turn_index in kept_turn_indexes:
            if abs(turn_index - kept_turn_index) <= self.merge_distance:
                return True
        return False

    def _covered_turn_numbers(self, turn_index):
        """The turn numbers one result stands for: the turn and its neighbours within merge_distance.

        Args:
            turn_index (int): The kept turn.

        Returns:
            list of int: In time order, inside the conversation.

        Example:
            with merge_distance 1:
            self._covered_turn_numbers(342)  # -> [341, 342, 343]
            self._covered_turn_numbers(0)    # -> [0, 1]
        """
        first_index = max(0, turn_index - self.merge_distance)
        last_index = min(len(self.turns) - 1, turn_index + self.merge_distance)

        covered_turn_numbers = []
        for covered_index in range(first_index, last_index + 1):
            covered_turn_numbers.append(self.turns[covered_index]["turn_number"])
        return covered_turn_numbers

    def _days_ago(self, turn_index):
        """How many days before "today" (the newest date) a turn was said.

        Args:
            turn_index (int): The turn's position in self.turns.

        Returns:
            int or None: Days (0 = the newest day), or None if a date is unknown.

        Example:
            self._days_ago(12)  # -> 284
        """
        turn_date = self.turn_dates[turn_index]
        if turn_date is None or self.today is None:
            return None
        return (self.today.date() - turn_date.date()).days

    def _find_age_group(self, turn_index):
        """Which third of the conversation a turn is in, by position (oldest, middle, newest).

        Position is used (not days), so the three groups always hold the same
        number of turns, even when sessions are spread unevenly in time.

        Args:
            turn_index (int): The turn's position in self.turns.

        Returns:
            str: One of AGE_GROUP_NAMES.

        Example:
            self._find_age_group(10)   # -> "oldest third" (in a 629-turn conversation)
            self._find_age_group(600)  # -> "newest third"
        """
        position = turn_index / len(self.turns)
        if position < 1 / 3:
            return "oldest third"
        if position < 2 / 3:
            return "middle third"
        return "newest third"

    def _any_evidence_found(self, evidence_turn_numbers, found_turn_numbers):
        """True if at least one evidence turn is among the found turns.

        Args:
            evidence_turn_numbers (list of int): The question's evidence turns.
            found_turn_numbers (list of int): The turns the search returned.

        Returns:
            bool.

        Example:
            self._any_evidence_found([12, 40], [5, 12, 99])  # -> True
        """
        for evidence_turn_number in evidence_turn_numbers:
            if evidence_turn_number in found_turn_numbers:
                return True
        return False

    def _make_empty_counter(self):
        """An empty counter for one age group (or the overall total).

        Returns:
            dict: questions 0, no age range yet, 0 hits per search kind.

        Example:
            self._make_empty_counter()["hits"]  # -> {"meaning": 0, "keyword": 0, "both": 0}
        """
        hits = {}
        for search_kind in self.search_kinds:
            hits[search_kind] = 0

        counter = {
            "questions": 0,
            "oldest_days_ago": None,
            "newest_days_ago": None,
            "hits": hits,
            "hit_rates": {},
        }
        return counter

    def _widen_age_range(self, counter, days_ago):
        """Widen a group's "days ago" range so it includes one more question.

        Args:
            counter (dict): From _make_empty_counter.
            days_ago (int or None): The question's evidence age. None is ignored.

        Returns:
            None. The counter is changed.

        Example:
            self._widen_age_range(groups["oldest third"], 280)
        """
        if days_ago is None:
            return
        if counter["oldest_days_ago"] is None or days_ago > counter["oldest_days_ago"]:
            counter["oldest_days_ago"] = days_ago
        if counter["newest_days_ago"] is None or days_ago < counter["newest_days_ago"]:
            counter["newest_days_ago"] = days_ago

    def _fill_hit_rates(self, counter):
        """Turn hit counts into hit rates in percent (0 when there are no questions).

        Args:
            counter (dict): From _make_empty_counter, with its counts filled in.

        Returns:
            None. counter["hit_rates"] is filled.

        Example:
            8 hits of 10 questions -> 80.0
        """
        for search_kind in self.search_kinds:
            if counter["questions"] == 0:
                counter["hit_rates"][search_kind] = 0.0
            else:
                counter["hit_rates"][search_kind] = 100.0 * counter["hits"][search_kind] / counter["questions"]

    def _print_table_line(self, label, counter):
        """Print one line of the age check table.

        Args:
            label (str): The line's name, for example "oldest third (284-150 days ago)".
            counter (dict): A filled counter.

        Returns:
            None.

        Example:
            self._print_table_line("all questions", overall)
        """
        line_text = f"{label:<34}{counter['questions']:>10}"

        # One column per available search kind, in the order of self.search_kinds.
        for search_kind in self.search_kinds:
            if counter["questions"] == 0:
                # A group with no questions shows "-" instead of a misleading 0.0%.
                line_text = line_text + f"{'-':>10}"
            else:
                line_text = line_text + f"{counter['hit_rates'][search_kind]:>9.1f}%"
        print(line_text)

    def _print_table_header(self, first_column_name):
        """Print the header line of a table: first column, Questions, one column per search kind.

        Args:
            first_column_name (str): For example "Memory age group".

        Returns:
            None.

        Example:
            self._print_table_header("Group")
            # Group                               Questions   meaning   keyword      both
        """
        header_text = f"{first_column_name:<34}{'Questions':>10}"
        for search_kind in self.search_kinds:
            header_text = header_text + f"{search_kind:>10}"
        print(header_text)

    def _table_width(self):
        """How wide the tables are (for the dashed lines).

        Returns:
            int: 44 + 10 per search kind.

        Example:
            self._table_width()  # -> 74 with three search kinds
        """
        return 44 + 10 * len(self.search_kinds)

    def _format_age_range(self, counter):
        """Text for a group's age range, for example "284-150 days ago".

        Args:
            counter (dict): A filled counter.

        Returns:
            str: The range, or "no dates" when none are known.

        Example:
            self._format_age_range({"oldest_days_ago": 284, "newest_days_ago": 150, ...})  # -> "284-150 days ago"
        """
        if counter["oldest_days_ago"] is None:
            return "no dates"
        return f"{counter['oldest_days_ago']}-{counter['newest_days_ago']} days ago"

    def _format_date(self, date_value):
        """Short date text, for example "8 May 2023".

        Args:
            date_value (datetime or None).

        Returns:
            str: The date, or "unknown date".

        Example:
            self._format_date(datetime(2023, 5, 8))  # -> "8 May 2023"
        """
        if date_value is None:
            return "unknown date"
        return f"{date_value.day} {date_value.strftime('%B %Y')}"

    def _format_days_ago(self, days_ago):
        """Short text for an age, for example "284 days ago" or "today".

        Args:
            days_ago (int or None).

        Returns:
            str.

        Example:
            self._format_days_ago(0)    # -> "today"
            self._format_days_ago(284)  # -> "284 days ago"
        """
        if days_ago is None:
            return "age unknown"
        if days_ago == 0:
            return "today"
        if days_ago == 1:
            return "1 day ago"
        return f"{days_ago} days ago"

    def _list_turn_numbers(self, results):
        """The turn numbers of a list of results, in order.

        Args:
            results (list of dict): From search().

        Returns:
            list of int.

        Example:
            self._list_turn_numbers(results)  # -> [212, 13, 590]
        """
        turn_numbers = []
        for result in results:
            turn_numbers.append(result["turn_number"])
        return turn_numbers

    def _list_covered_turn_numbers(self, results):
        """Every turn number the results stand for (kept turns plus merged neighbours).

        Args:
            results (list of dict): From search().

        Returns:
            list of int: No repeats.

        Example:
            self._list_covered_turn_numbers(results)  # -> [341, 342, 343, 49, 50, 51]
        """
        covered_turn_numbers = []
        for result in results:
            for turn_number in result["covered_turn_numbers"]:
                if turn_number not in covered_turn_numbers:
                    covered_turn_numbers.append(turn_number)
        return covered_turn_numbers

    def _shorten(self, text, maximum_characters):
        """Cut a long text and add "..." so each printed line stays short.

        Args:
            text (str): Any text.
            maximum_characters (int): More than 3.

        Returns:
            str: The text, cut if longer than maximum_characters.

        Example:
            self._shorten("a very long sentence", 10)  # -> "a very ..."
        """
        if len(text) <= maximum_characters:
            return text
        return text[: maximum_characters - 3] + "..."

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"[AnytimeSearch.{function_name}] {message}")


# ======================================================================
# Running from the terminal
# ======================================================================
def parse_arguments():
    """Read the terminal options (python -m graph.anytime_search --help shows them all).

    Returns:
        argparse.Namespace: mode, question, conversation_index, search_kind,
            top_k, context_turns_before, merge_distance, show_window,
            embedding_model, keyword_weight, use_notes, memory_style, note_weight, budgets,
            answer_budget, answer_models, small_model, answer_search_kinds,
            answer_questions, max_answer_questions, sweep_weights, max_probes,
            fresh_probes, verbose.

    Example:
        arguments = parse_arguments()
    """
    parser = argparse.ArgumentParser(
        description="Graph version 2, step 1: search every turn of a LoCoMo conversation "
                    "by meaning and keywords, with no age in the score."
    )
    parser.add_argument(
        "--mode",
        choices=MODE_CHOICES,
        default="ask",
        help="ask = type messages and see the turns found; "
             "age-check = are old memories found as often as new ones? (LoCoMo questions, no Groq calls); "
             "probe-check = the same with reworded questions (helper calls, made once); "
             "weight-sweep = compare keyword weights on both question sets (no calls). (default: ask)",
    )
    parser.add_argument(
        "--question",
        default=None,
        help="Only with --mode ask: search this one message and stop. "
             "Without it, you can type messages one after another.",
    )
    parser.add_argument(
        "--conversation-index",
        type=int,
        default=config.ANYTIME_CONVERSATION_INDEX,
        help=f"Which LoCoMo development conversation (0 = conv-48, 1 = conv-42, 2 = conv-41). "
             f"(default: {config.ANYTIME_CONVERSATION_INDEX})",
    )
    parser.add_argument(
        "--search-kind",
        choices=SEARCH_KIND_CHOICES,
        default=config.ANYTIME_SEARCH_KIND,
        help=f"Only with --mode ask: meaning, keyword or both; with --use-notes also notes "
             f"or all. The checks always compare every available kind. "
             f"(default: {config.ANYTIME_SEARCH_KIND})",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.ANYTIME_TOP_K,
        help=f"How many turns to return / count as found. (default: {config.ANYTIME_TOP_K})",
    )
    parser.add_argument(
        "--context-turns-before",
        type=int,
        default=config.ANYTIME_CONTEXT_TURNS_BEFORE,
        help=f"How many earlier turns are added to each turn before it is turned into numbers. "
             f"(default: {config.ANYTIME_CONTEXT_TURNS_BEFORE})",
    )
    parser.add_argument(
        "--merge-distance",
        type=int,
        default=config.ANYTIME_MERGE_DISTANCE,
        help=f"Turns this close to a better result count as the same moment and are skipped "
             f"(0 = no merging). (default: {config.ANYTIME_MERGE_DISTANCE})",
    )
    parser.add_argument(
        "--show-window",
        type=int,
        default=config.ANYTIME_SHOW_WINDOW,
        help=f"Only with --mode ask: also show this many turns before and after each result. "
             f"(default: {config.ANYTIME_SHOW_WINDOW})",
    )
    parser.add_argument(
        "--embedding-model",
        default=config.ANYTIME_EMBEDDING_MODEL_NAME,
        help=f"A sentence-transformers model name, to compare models. "
             f"(default: {config.ANYTIME_EMBEDDING_MODEL_NAME})",
    )
    parser.add_argument(
        "--keyword-weight",
        type=float,
        default=config.ANYTIME_KEYWORD_WEIGHT,
        help=f"How much the keyword list counts next to the meaning list (weight 1) when "
             f"both are combined; 0 = meaning only. (default: {config.ANYTIME_KEYWORD_WEIGHT})",
    )
    parser.add_argument(
        "--use-notes",
        action="store_true",
        help="Step 2: add the notes as a second way in (search kinds 'notes' and 'all'). "
             "Notes are made once by the helper model (1 call per turn, saved, resumable).",
    )
    parser.add_argument(
        "--memory-style",
        choices=MEMORY_STYLE_CHOICES,
        default=config.ANYTIME_MEMORY_STYLE,
        help=f"What the notes and all searches put into the model's memory: note = the short "
             f"note; note-turn = the original turn the note came from. (default: {config.ANYTIME_MEMORY_STYLE})",
    )
    parser.add_argument(
        "--note-weight",
        type=float,
        default=config.ANYTIME_NOTE_WEIGHT,
        help=f"How much the notes list counts in the 'all' search. (default: {config.ANYTIME_NOTE_WEIGHT})",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=config.ANYTIME_TOKEN_BUDGETS,
        help=f"Token budgets for the budget check (age-check and probe-check). "
             f"(default: {config.ANYTIME_TOKEN_BUDGETS})",
    )
    parser.add_argument(
        "--answer-budget",
        type=int,
        default=config.ANSWER_CHECK_TOKEN_BUDGET,
        help=f"Only with --mode answer-check: the memory token budget the models read. "
             f"(default: {config.ANSWER_CHECK_TOKEN_BUDGET})",
    )
    parser.add_argument(
        "--answer-models",
        nargs="+",
        choices=["small", "main"],
        default=config.ANSWER_CHECK_MODELS,
        help=f"Only with --mode answer-check: which models answer (small = --small-model, "
             f"main = {config.MAIN_MODEL_NAME}). (default: {config.ANSWER_CHECK_MODELS})",
    )
    parser.add_argument(
        "--small-model",
        default=config.ANSWER_CHECK_SMALL_MODEL_NAME,
        help=f"Only with --mode answer-check: the Groq name of the small model "
             f"(python -m harness.check_groq_models lists them). (default: {config.ANSWER_CHECK_SMALL_MODEL_NAME})",
    )
    parser.add_argument(
        "--answer-search-kinds",
        nargs="+",
        choices=SEARCH_KIND_CHOICES,
        default=config.ANSWER_CHECK_SEARCH_KINDS,
        help=f"Only with --mode answer-check: which searches build the memory "
             f"(notes and all need --use-notes). (default: {config.ANSWER_CHECK_SEARCH_KINDS})",
    )
    parser.add_argument(
        "--answer-questions",
        choices=["reworded", "original"],
        default=config.ANSWER_CHECK_QUESTIONS,
        help=f"Only with --mode answer-check: ask the reworded questions (made by probe-check) "
             f"or LoCoMo's original ones. (default: {config.ANSWER_CHECK_QUESTIONS})",
    )
    parser.add_argument(
        "--max-answer-questions",
        type=int,
        default=config.ANSWER_CHECK_MAX_QUESTIONS,
        help=f"Only with --mode answer-check: 0 = every question; more than 0 = only N, "
             f"spread evenly over the conversation (a quick try). (default: {config.ANSWER_CHECK_MAX_QUESTIONS})",
    )
    parser.add_argument(
        "--sweep-weights",
        type=float,
        nargs="+",
        default=config.ANYTIME_SWEEP_KEYWORD_WEIGHTS,
        help=f"Only with --mode weight-sweep: the keyword weights to compare. "
             f"(default: {config.ANYTIME_SWEEP_KEYWORD_WEIGHTS})",
    )
    parser.add_argument(
        "--max-probes",
        type=int,
        default=config.ANYTIME_MAX_PROBES,
        help=f"Only with --mode probe-check: 0 = reword every question; more than 0 = "
             f"only N questions spread evenly over the conversation (a quick, cheap try). "
             f"(default: {config.ANYTIME_MAX_PROBES})",
    )
    parser.add_argument(
        "--fresh-probes",
        action="store_true",
        help="Only with --mode probe-check: ignore the saved reworded questions and make them again.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print what every function receives and returns.",
    )
    return parser.parse_args()


def load_conversation(conversation_index):
    """Load one LoCoMo development conversation.

    Args:
        conversation_index (int): 0 or more, below the number of development conversations.

    Returns:
        dict: The conversation in the common format.

    Raises:
        ValueError: If the index is too large.

    Example:
        conversation = load_conversation(1)  # conv-42
    """
    dev_conversations = load_split("locomo", "dev")
    if conversation_index < 0 or conversation_index >= len(dev_conversations):
        raise ValueError(
            f"--conversation-index {conversation_index} is not valid: there are "
            f"{len(dev_conversations)} development conversations (0 to {len(dev_conversations) - 1})."
        )
    return dev_conversations[conversation_index]


def run_ask_mode(anytime_search, arguments):
    """Search one message (--question) or let the user type messages until an empty line.

    Args:
        anytime_search (AnytimeSearch): The search.
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None.

    Example:
        run_ask_mode(anytime_search, arguments)
    """
    # One message given in the terminal: search it and stop.
    if arguments.question is not None:
        results = anytime_search.search(arguments.question, arguments.search_kind, arguments.top_k)
        anytime_search.show_results(arguments.question, results, arguments.show_window)
        return

    # Otherwise: type messages one after another.
    print()
    print(f"Type a message and press Enter (search: {arguments.search_kind}, top {arguments.top_k}).")
    print("Press Enter on an empty line to stop.")
    while True:
        try:
            message = input("\nMessage> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if message == "":
            break

        results = anytime_search.search(message, arguments.search_kind, arguments.top_k)
        anytime_search.show_results(message, results, arguments.show_window)


def run_age_check_mode(anytime_search, conversation, arguments):
    """Run the age check, print the table and save the full results.

    Args:
        anytime_search (AnytimeSearch): The search.
        conversation (dict): The conversation (its questions are used).
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. The results are saved in config.ANYTIME_RESULTS_FOLDER.

    Example:
        run_age_check_mode(anytime_search, conversation, arguments)
    """
    age_check_summary = anytime_search.run_age_check(conversation["questions"], arguments.top_k)
    anytime_search.show_age_check(age_check_summary)
    anytime_search.show_miss_report(age_check_summary)

    # How much of it fits in a small context (small models).
    budget_summary = anytime_search.run_budget_check(conversation["questions"], arguments.budgets)
    anytime_search.show_budget_check(budget_summary)
    age_check_summary["budget_check"] = budget_summary

    # Save everything (including every question's result) for later comparison.
    safe_model_name = config.EMBEDDING_MODEL_NAME.replace("/", "__")
    file_name = (
        f"{conversation['conversation_id']}_age_check_top{arguments.top_k}"
        f"_context{arguments.context_turns_before}_merge{arguments.merge_distance}"
        f"_kw{arguments.keyword_weight}{notes_file_marker(arguments)}_{safe_model_name}.json"
    )
    output_path = config.ANYTIME_RESULTS_FOLDER / file_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(age_check_summary, output_file, indent=2, ensure_ascii=False)

    print(f"Saved: {config.show_path(output_path)}")


def notes_file_marker(arguments):
    """A short part for result file names, so runs with and without notes are kept apart.

    Args:
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        str: "" without notes; "_notes<weight>" with notes, for example "_notes1.0",
            "_notesdated1.0" when the notes carry their date, and
            "_notesdated1.0_note-turn" with the note-turn memory style.

    Example:
        notes_file_marker(arguments)  # -> "_notesdated1.0_note-turn"
    """
    if not arguments.use_notes:
        return ""
    date_marker = ""
    if config.ANYTIME_NOTE_DATE_IN_TEXT:
        date_marker = "dated"

    # The memory style changes what the model reads, so it is part of the name
    # (the first style, "note", keeps the old names so saved results are reused).
    style_marker = ""
    if arguments.memory_style != "note":
        style_marker = f"_{arguments.memory_style}"
    return f"_notes{date_marker}{arguments.note_weight}{style_marker}"


def load_or_make_notes(conversation, arguments):
    """Load the conversation's notes, making the missing ones with the helper model first.

    The notes file is the same one the rest of the graph pipeline uses
    (results/graph/notes_locomo_conversation<index>.json), so notes are made once.
    It is saved after every turn: a stopped run continues where it stopped.

    Args:
        conversation (dict): The conversation (its turns are read).
        arguments (argparse.Namespace): The terminal settings (conversation_index, verbose).

    Returns:
        list of dict: Every note of the conversation.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (notes made so
            far are saved; run the same command tomorrow).

    Example:
        notes = load_or_make_notes(conversation, arguments)
    """
    notes_path = config.GRAPH_RESULTS_FOLDER / f"notes_locomo_conversation{arguments.conversation_index}.json"

    # The Groq client is only made when notes are missing, so a run with every
    # note saved needs no keys at all.
    note_extractor = NoteExtractor(None, verbose=arguments.verbose)

    # Count the turns still to do, so the cost is clear before any call.
    saved_notes, finished_turn_numbers = note_extractor.load_notes(notes_path)
    turns_to_do = len(conversation["turns"]) - len(finished_turn_numbers)
    print()
    print(
        f"Notes: {len(saved_notes)} saved in {config.show_path(notes_path)}; "
        f"{turns_to_do} of {len(conversation['turns'])} turns still to read (1 helper call each)"
    )

    # Every note saved: nothing to make.
    if turns_to_do == 0:
        return saved_notes

    groq_client = GroqClient()
    note_extractor.groq_client = groq_client
    notes = note_extractor.extract_notes_from_conversation(conversation["turns"], save_path=notes_path)
    groq_client.print_usage_summary()
    return notes


def build_reworded_questions(probes, original_questions):
    """Turn saved probes into questions in the common format, with the reworded text.

    Each question keeps its LoCoMo question type and gets a "wording" group for
    the miss report ("shares no words" or "shares some words" with its answer).

    Args:
        probes (list of dict): From RewordedProbeMaker.make_probes (or its saved file).
        original_questions (list of dict): The conversation's questions (for the types).

    Returns:
        list of dict: One question per probe, in probe order.

    Example:
        reworded_questions = build_reworded_questions(probes, conversation["questions"])
        # reworded_questions[0]["question"] -> "Has Nate ever come out on top in a gaming competition?"
    """
    # The question type of every original question, by id.
    question_type_by_id = {}
    for original_question in original_questions:
        question_type_by_id[original_question["question_id"]] = original_question["question_type"]

    reworded_questions = []
    for probe in probes:
        wording = "shares some words"
        if len(probe["shared_words"]) == 0:
            wording = "shares no words"

        reworded_question = {
            "question_id": probe["question_id"],
            "question": probe["reworded_question"],
            "question_type": question_type_by_id.get(probe["question_id"], "unknown"),
            "evidence_turn_numbers": probe["evidence_turn_numbers"],
            "is_abstention": False,
            "wording": wording,
        }
        reworded_questions.append(reworded_question)
    return reworded_questions


def run_weight_sweep_mode(anytime_search, conversation, arguments):
    """Compare keyword weights on the original and the saved reworded questions (no Groq calls).

    For every weight, the combined search ("both") is checked on both question
    sets. Weight 0 = meaning only. The best weight does well on BOTH sets:
    original questions reward keywords, reworded questions punish them.

    Args:
        anytime_search (AnytimeSearch): The search (its keyword_weight is changed and restored).
        conversation (dict): The conversation.
        arguments (argparse.Namespace): The terminal settings (sweep_weights, top_k).

    Returns:
        None. The table is printed and saved in config.ANYTIME_RESULTS_FOLDER.

    Example:
        run_weight_sweep_mode(anytime_search, conversation, arguments)
    """
    # Step 1: the saved reworded questions (made by --mode probe-check).
    probes_path = config.ANYTIME_RESULTS_FOLDER / f"{conversation['conversation_id']}_reworded_probes.json"
    if not probes_path.exists():
        print(f"{config.show_path(probes_path)} does not exist yet. Run --mode probe-check first.")
        return

    with open(probes_path, "r", encoding="utf-8") as probes_file:
        probes = json.load(probes_file)
    reworded_questions = build_reworded_questions(probes, conversation["questions"])

    # Step 2: the same questions in their original wording (only those with a probe).
    probe_question_ids = []
    for probe in probes:
        probe_question_ids.append(probe["question_id"])

    original_questions = []
    for question in conversation["questions"]:
        if question["question_id"] in probe_question_ids:
            original_questions.append(question)

    # Step 3: every weight on both question sets (combined search only).
    starting_weight = anytime_search.keyword_weight
    sweep_rows = []
    for keyword_weight in tqdm(arguments.sweep_weights, desc="Weight sweep", unit="weight"):
        anytime_search.keyword_weight = keyword_weight
        original_summary = anytime_search.run_age_check(original_questions, arguments.top_k, ["both"], show_progress=False)
        reworded_summary = anytime_search.run_age_check(reworded_questions, arguments.top_k, ["both"], show_progress=False)

        sweep_row = {
            "keyword_weight": keyword_weight,
            "original_hit_rate": original_summary["overall"]["hit_rates"]["both"],
            "original_age_gap": original_summary["age_gaps"]["both"],
            "reworded_hit_rate": reworded_summary["overall"]["hit_rates"]["both"],
            "reworded_age_gap": reworded_summary["age_gaps"]["both"],
        }
        sweep_row["average_hit_rate"] = (sweep_row["original_hit_rate"] + sweep_row["reworded_hit_rate"]) / 2
        sweep_rows.append(sweep_row)
    anytime_search.keyword_weight = starting_weight

    # Step 4: print the table, best average first marked with "<- best".
    best_row = sweep_rows[0]
    for sweep_row in sweep_rows:
        if sweep_row["average_hit_rate"] > best_row["average_hit_rate"]:
            best_row = sweep_row

    print()
    print(
        f"Weight sweep: {conversation['conversation_id']}, {len(reworded_questions)} questions, "
        f"combined search, hit = evidence in the top {arguments.top_k}"
    )
    print("-" * 78)
    print(f"{'Keyword weight':<16}{'Original':>11}{'Age gap':>10}{'Reworded':>11}{'Age gap':>10}{'Average':>11}")
    for sweep_row in sweep_rows:
        best_marker = "  <- best" if sweep_row is best_row else ""
        print(
            f"{sweep_row['keyword_weight']:<16}"
            f"{sweep_row['original_hit_rate']:>10.1f}%{format_age_gap(sweep_row['original_age_gap']):>10}"
            f"{sweep_row['reworded_hit_rate']:>10.1f}%{format_age_gap(sweep_row['reworded_age_gap']):>10}"
            f"{sweep_row['average_hit_rate']:>10.1f}%{best_marker}"
        )
    print("-" * 78)
    print("Weight 0 = meaning only. Set the best weight as ANYTIME_KEYWORD_WEIGHT in config.py.")

    # Step 5: save the table.
    safe_model_name = config.EMBEDDING_MODEL_NAME.replace("/", "__")
    output_path = config.ANYTIME_RESULTS_FOLDER / f"{conversation['conversation_id']}_weight_sweep_top{arguments.top_k}_{safe_model_name}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(sweep_rows, output_file, indent=2, ensure_ascii=False)
    print(f"Saved: {config.show_path(output_path)}")


def format_age_gap(age_gap):
    """Short text for an age gap, for example "+3.4" or "n/a".

    Args:
        age_gap (float or None): Points, or None when a group had no questions.

    Returns:
        str.

    Example:
        format_age_gap(3.4)   # -> "+3.4"
        format_age_gap(None)  # -> "n/a"
    """
    if age_gap is None:
        return "n/a"
    return f"{age_gap:+.1f}"


def pick_evenly(items, how_many):
    """Pick how_many items spread evenly over a list (all of them when how_many is 0 or too big).

    Args:
        items (list): Any list, in order.
        how_many (int): 0 = all; more than 0 = that many.

    Returns:
        list: The picked items, in order.

    Example:
        pick_evenly([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 3)  # -> [0, 3, 6]
    """
    if how_many <= 0 or how_many >= len(items):
        return items

    step = len(items) / how_many
    picked_items = []
    for pick_number in range(how_many):
        picked_items.append(items[int(pick_number * step)])
    return picked_items


def build_answer_questions(conversation, arguments):
    """The questions for the answer check: reworded (from the saved probes) or original.

    Every question gets: question (what the search and the models see),
    judge_question (LoCoMo's original wording, for the judge), answer,
    question_type, evidence_turn_numbers.

    Args:
        conversation (dict): The conversation.
        arguments (argparse.Namespace): The terminal settings (answer_questions,
            max_answer_questions).

    Returns:
        list of dict or None: The questions, or None if the reworded questions
            are needed but probe-check was not run yet (a message is printed).

    Example:
        questions = build_answer_questions(conversation, arguments)
    """
    # The original questions with evidence, by id.
    original_by_id = {}
    original_questions = []
    for question in conversation["questions"]:
        if question["is_abstention"] or len(question["evidence_turn_numbers"]) == 0:
            continue
        original_by_id[question["question_id"]] = question
        original_questions.append(question)

    answer_questions = []
    if arguments.answer_questions == "original":
        for question in original_questions:
            answer_question = dict(question)
            answer_question["judge_question"] = question["question"]
            answer_questions.append(answer_question)
    else:
        probes_path = config.ANYTIME_RESULTS_FOLDER / f"{conversation['conversation_id']}_reworded_probes.json"
        if not probes_path.exists():
            print(f"{config.show_path(probes_path)} does not exist yet. Run --mode probe-check first.")
            return None

        with open(probes_path, "r", encoding="utf-8") as probes_file:
            probes = json.load(probes_file)

        for probe in probes:
            original_question = original_by_id[probe["question_id"]]
            answer_question = {
                "question_id": probe["question_id"],
                "question": probe["reworded_question"],
                "judge_question": original_question["question"],
                "answer": original_question["answer"],
                "question_type": original_question["question_type"],
                "evidence_turn_numbers": original_question["evidence_turn_numbers"],
            }
            answer_questions.append(answer_question)

    return pick_evenly(answer_questions, arguments.max_answer_questions)


def run_answer_check_mode(anytime_search, conversation, arguments):
    """Answer every question from a small searched memory with the chosen models, judge, print and save.

    Args:
        anytime_search (AnytimeSearch): The search (with notes added when notes or all are used).
        conversation (dict): The conversation.
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. Records and the summary are saved in config.ANYTIME_RESULTS_FOLDER.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (answers so far
            are saved; run the same command tomorrow).

    Example:
        run_answer_check_mode(anytime_search, conversation, arguments)
    """
    # Step 1: the searches need the notes when "notes" or "all" is used.
    for search_kind in arguments.answer_search_kinds:
        if search_kind not in anytime_search.search_kinds:
            print(f"Search kind {search_kind!r} needs the notes: add --use-notes.")
            return

    # Step 2: the questions.
    questions = build_answer_questions(conversation, arguments)
    if questions is None:
        return

    # Step 3: the answer models, by label.
    model_names = {}
    for model_label in arguments.answer_models:
        if model_label == "small":
            model_names["small"] = arguments.small_model
        else:
            model_names["main"] = config.MAIN_MODEL_NAME

    # Step 4: answer and judge (saved after each answer).
    safe_small_model_name = arguments.small_model.replace("/", "__")
    safe_embedding_name = config.EMBEDDING_MODEL_NAME.replace("/", "__")
    records_path = config.ANYTIME_RESULTS_FOLDER / (
        f"{conversation['conversation_id']}_answer_check_{arguments.answer_questions}"
        f"_budget{arguments.answer_budget}_kw{arguments.keyword_weight}{notes_file_marker(arguments)}"
        f"_small-{safe_small_model_name}_{safe_embedding_name}.json"
    )

    groq_client = GroqClient()
    judge_model = JudgeModel(groq_client)
    answer_checker = AnswerChecker(
        groq_client,
        anytime_search,
        judge_model,
        model_names,
        budget=arguments.answer_budget,
        verbose=arguments.verbose,
    )
    records = answer_checker.check_all(questions, arguments.answer_search_kinds, records_path)

    # Step 5: the table.
    summary = answer_checker.summarize(records)
    answer_checker.show_summary(summary)

    summary_path = records_path.with_name(records_path.stem + "_summary.json")
    with open(summary_path, "w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, indent=2, ensure_ascii=False)
    print(f"Saved: {config.show_path(records_path)} (every answer)")
    print(f"Saved: {config.show_path(summary_path)} (the table)")

    if answer_checker.number_of_new_answers > 0:
        groq_client.print_usage_summary()


def run_probe_check_mode(anytime_search, conversation, arguments):
    """Reword the questions (helper model, saved), run the age check on them, print and save.

    Args:
        anytime_search (AnytimeSearch): The search.
        conversation (dict): The conversation (its questions are reworded).
        arguments (argparse.Namespace): The terminal settings.

    Returns:
        None. The results are saved in config.ANYTIME_RESULTS_FOLDER.

    Raises:
        AllKeysUsedUpError: If every Groq key is used up for today (the reworded
            questions made so far are saved; run the same command tomorrow).

    Example:
        run_probe_check_mode(anytime_search, conversation, arguments)
    """
    # Step 1: make (or load) the reworded questions. They do not depend on the
    # embedding model, so one file per conversation is reused by every model.
    probes_path = config.ANYTIME_RESULTS_FOLDER / f"{conversation['conversation_id']}_reworded_probes.json"
    groq_client = GroqClient()
    probe_maker = RewordedProbeMaker(groq_client, verbose=arguments.verbose)
    probes = probe_maker.make_probes(
        conversation,
        probes_path,
        start_fresh=arguments.fresh_probes,
        max_probes=arguments.max_probes,
    )

    # Step 2: questions in the common format, with the reworded text.
    reworded_questions = build_reworded_questions(probes, conversation["questions"])
    fully_reworded_count = 0
    for reworded_question in reworded_questions:
        if reworded_question["wording"] == "shares no words":
            fully_reworded_count = fully_reworded_count + 1

    # Step 3: the same age check, on the reworded questions.
    probe_check_summary = anytime_search.run_age_check(reworded_questions, arguments.top_k)
    probe_check_summary["probe_kind"] = "reworded"
    probe_check_summary["fully_reworded_probes"] = fully_reworded_count
    probe_check_summary["probes_file"] = config.show_path(probes_path)

    anytime_search.show_age_check(probe_check_summary, title="Probe check (reworded questions)")
    anytime_search.show_miss_report(probe_check_summary)

    # How much of it fits in a small context (small models).
    budget_summary = anytime_search.run_budget_check(reworded_questions, arguments.budgets)
    anytime_search.show_budget_check(budget_summary)
    probe_check_summary["budget_check"] = budget_summary
    print()
    print(
        f"{fully_reworded_count} of {len(probes)} reworded questions share no words with their "
        f"answer turns (names not counted). See {config.show_path(probes_path)}"
    )

    # Step 4: save everything for later comparison.
    safe_model_name = config.EMBEDDING_MODEL_NAME.replace("/", "__")
    file_name = (
        f"{conversation['conversation_id']}_probe_check_top{arguments.top_k}"
        f"_context{arguments.context_turns_before}_merge{arguments.merge_distance}"
        f"_kw{arguments.keyword_weight}{notes_file_marker(arguments)}_{safe_model_name}.json"
    )
    output_path = config.ANYTIME_RESULTS_FOLDER / file_name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(probe_check_summary, output_file, indent=2, ensure_ascii=False)

    print(f"Saved: {config.show_path(output_path)}")
    if probe_maker.number_of_helper_calls > 0:
        groq_client.print_usage_summary()


def main():
    """Load the conversation, build the search, then run the chosen mode.

    Returns:
        None.

    Example:
        python -m graph.anytime_search --mode age-check
    """
    arguments = parse_arguments()

    # The embedding model must be set before the shared embedder is made.
    config.EMBEDDING_MODEL_NAME = arguments.embedding_model

    print("Loading the LoCoMo conversation...")
    conversation = load_conversation(arguments.conversation_index)

    anytime_search = AnytimeSearch(
        conversation,
        context_turns_before=arguments.context_turns_before,
        merge_distance=arguments.merge_distance,
        keyword_weight=arguments.keyword_weight,
        note_weight=arguments.note_weight,
        memory_style=arguments.memory_style,
        verbose=arguments.verbose,
    )
    anytime_search.show_summary()

    # Notes and reworded questions are saved after each one, so a stop loses nothing.
    try:
        # Step 2: the notes as a second way in.
        if arguments.use_notes:
            notes = load_or_make_notes(conversation, arguments)
            anytime_search.add_notes(notes)
            print(f"Notes added:     {len(notes)} notes (note weight {arguments.note_weight} in 'all')")

        if arguments.mode == "ask":
            run_ask_mode(anytime_search, arguments)
        elif arguments.mode == "age-check":
            run_age_check_mode(anytime_search, conversation, arguments)
        elif arguments.mode == "weight-sweep":
            run_weight_sweep_mode(anytime_search, conversation, arguments)
        elif arguments.mode == "answer-check":
            run_answer_check_mode(anytime_search, conversation, arguments)
        else:
            run_probe_check_mode(anytime_search, conversation, arguments)
    except AllKeysUsedUpError as error:
        print()
        print(error)


if __name__ == "__main__":
    main()
