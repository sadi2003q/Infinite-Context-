"""
Search benchmark: which SEARCH makes a small memory feel infinite? (no language model needed)

A language model only reads the small memory the search gives it (for example
300 tokens). So the question here is only about the search: for each question,
does the memory it builds contain the evidence turns?

    any evidence inside  - at least one evidence turn is in the memory
    all evidence inside  - every evidence turn is in the memory
                           (what multi-hop and list questions need)

Every search below is run on the same questions (the reworded questions made by
`python -m graph.anytime_search --mode probe-check`), with the same token budgets,
and the results are split by memory age (oldest, middle, newest third of the
conversation). No Groq call is made and no model is loaded: every meaning vector
comes from the embedding cache made by the earlier runs.

Searches (how turns are ranked):
    keyword                  Flat RAG: keyword search (BM25) over turns
    meaning                  Flat RAG: meaning search over turns
    hybrid                   Flat RAG: meaning + keyword (keyword weight 0.2)
    sentences                Sentence RAG: each turn scored by its best-matching sentence
    notes                    Note RAG: each turn scored by its best-matching note
    all                      Current best: meaning + notes + keyword combined
    mention_graph_word       Graph RAG, the OLD graph: question words that equal a
                             mention name start PageRank over co-mention links
    mention_graph_meaning    Weighted graph RAG (HippoRAG style): the mentions of the
                             notes closest in meaning start PageRank over weighted
                             co-mention links
    note_graph_expand        Similarity-link graph (A-Mem / RippleMem style): the
                             closest notes plus their closest neighbour notes
    note_graph_pagerank      Weighted note graph: PageRank over meaning-similarity
                             links between notes
    sentence_graph_pagerank  Sentence graph (SGMem style): PageRank over
                             meaning-similarity links between sentences
    all+mention_graph        all, combined with mention_graph_meaning
    all+note_graph           all, combined with note_graph_pagerank
    all+sentence_graph       all, combined with sentence_graph_pagerank
    all+time_neighbours      all, plus the turns next to its top hits (GAAMA style)
    all+second_step          Two-step search (a "hop" without a graph): search with
                             all, then search AGAIN from the notes of its top hits
                             (question + what was found), and merge the lists.
                             Aimed at multi-hop questions, whose second piece of
                             evidence often shares little meaning with the question.

Packers (how the ranked turns are put into the budget):
    rank       best first; a piece that does not fit is skipped, smaller ones still fill the gap
    variety    Maximal Marginal Relevance: each next piece must be relevant AND different
               from the pieces already chosen
    coverage   budget-aware coverage packing: each next piece is the one that covers the
               most of the still-uncovered relevant candidates per token
    focused    like rank, but after the 3 best pieces each turn keeps only its sentences
               closest to the question (the overnight answer-check setting)
    sentence_pack  SPACE SAVER: the best piece stays whole, then the memory is filled
               with single SENTENCES (at most 2 per turn) from many turns; a sentence
               that repeats one already kept is skipped
    note_pack  SPACE SAVER: the 3 best pieces stay whole, then every other turn is
               replaced by its short dated note (closest to the question)

Two ways to count a question as found:
    evidence inside  - an evidence TURN is in the memory (any / all). Generous for the
                       space savers: one kept sentence or note counts as the whole turn.
    answer inside    - every word of the correct ANSWER appears somewhere in the memory
                       text (small words such as "the" are ignored). Strict: an answer
                       written differently ("7 May" vs "last Sunday") is not found.
    The true "the memory holds the answer" rate lies between the two.

Histories:
    Each chosen conversation alone, and (with 2 or more) all of them JOINED into one
    long history. The joined history is the length test: does the same question still
    find its evidence when the history is twice as long?

How to run (from the project folder, memory-harness environment on):

    python -m graph.search_benchmark

    python -m graph.search_benchmark \\
        --conversation-indexes 1 \\
        --budgets 300 \\
        --methods meaning all all+note_graph

    Space test (the old packers against the two space savers):

    python -m graph.search_benchmark \\
        --conversation-indexes 0 1 \\
        --methods all \\
        --packers rank focused sentence_pack note_pack \\
        --budgets 150 300 600

    Two-step search (one search against two, with the best packers):

    python -m graph.search_benchmark \\
        --conversation-indexes 0 1 \\
        --methods all all+second_step \\
        --packers focused note_pack \\
        --budgets 150 300 600

Output: a leaderboard per history, a length table, and every number saved in
results/graph/search_benchmark/.

Public functions (call these from other files):
    SearchBenchmark(parts), rank_turns(method, question), pack(packer, ranking,
    question, budget), run(methods, packers, budgets), show_leaderboard(results),
    load_part(conversation_index)

Private functions (start with "_"): small steps used inside the class.
"""

import argparse
import json
import math

import numpy
from scipy import sparse
from tqdm import tqdm

import config
from data.benchmark_format import load_split
from graph.anytime_search import AnytimeSearch
from graph.graph_search import clean_words
from graph.note_extractor import NoteExtractor
from graph.text_embedder import get_text_embedder


# ----------------------------------------------------------------------
# What is compared
# ----------------------------------------------------------------------
METHOD_DESCRIPTIONS = {
    "keyword": "Flat RAG: keyword search (BM25) over turns",
    "meaning": "Flat RAG: meaning search over turns",
    "hybrid": "Flat RAG: meaning + keyword (keyword weight 0.2)",
    "sentences": "Sentence RAG: best-matching sentence of each turn",
    "notes": "Note RAG: best-matching note of each turn",
    "all": "Current best: meaning + notes + keyword",
    "mention_graph_word": "Old graph: word-matched mentions, PageRank over co-mention links",
    "mention_graph_meaning": "Weighted graph (HippoRAG style): meaning-matched notes start PageRank over co-mention links",
    "note_graph_expand": "Similarity-link graph (A-Mem / RippleMem style): closest notes + their neighbours",
    "note_graph_pagerank": "Weighted note graph: PageRank over note similarity links",
    "sentence_graph_pagerank": "Sentence graph (SGMem style): PageRank over sentence similarity links",
    "all+mention_graph": "all + weighted co-mention graph",
    "all+note_graph": "all + weighted note graph",
    "all+sentence_graph": "all + sentence graph",
    "all+time_neighbours": "all + turns next to its top hits (GAAMA style)",
    "all+second_step": "Two-step search: all, then search again from the notes of its top hits",
}
METHOD_CHOICES = list(METHOD_DESCRIPTIONS.keys())

PACKER_DESCRIPTIONS = {
    "rank": "best first, gaps filled",
    "variety": "relevant and different (Maximal Marginal Relevance)",
    "coverage": "most uncovered relevant candidates per token",
    "focused": "best first; after the top 3, only the closest sentences",
    "sentence_pack": "space saver: best piece whole, then the best single sentences of many turns",
    "note_pack": "space saver: top 3 pieces whole, then each turn's short dated note",
}
PACKER_CHOICES = list(PACKER_DESCRIPTIONS.keys())

AGE_GROUP_NAMES = ["oldest third", "middle third", "newest third"]

# Small words ignored by the "answer inside" check (they appear in almost every memory).
ANSWER_SMALL_WORDS = {
    "a", "an", "the", "and", "or", "but", "of", "to", "in", "on", "at", "for", "with",
    "by", "from", "as", "is", "was", "are", "were", "be", "been", "it", "its", "this",
    "that", "these", "those", "he", "she", "they", "we", "i", "you", "his", "her",
    "their", "our", "my", "your", "him", "them", "me", "us", "do", "does", "did",
    "has", "have", "had", "will", "would", "can", "could", "about", "into", "than",
    "then", "there", "so", "also", "just", "very", "some", "any", "not", "no",
}

# The usual BM25 settings (the same as graph/anytime_search.py).
BM25_WORD_REPEAT_LIMIT = 1.5
BM25_LENGTH_CORRECTION = 0.75


class SearchBenchmark:
    """One memory (one conversation, or several joined) plus every search and packer to compare.

    Attributes:
        name (str): For example "conv-42" or "conv-48 + conv-42 (joined)".
        turns (list of dict): Every turn of the memory, in order, with
            conversation_id, local_index (position in its own conversation),
            conversation_length, speaker and text.
        turn_vectors (numpy.ndarray): One meaning vector per turn.
        pieces (list of dict): The memory piece of each turn: text, covered turn
            indexes (global) and tokens.
        note_vectors, note_turns, note_mentions: the notes' vectors, global turns and mention names.
        sentence_vectors, sentence_turns, sentence_texts: every turn sentence.
        questions (list of dict): Reworded questions with global evidence turns,
            age group, question type and their meaning vector.
        verbose (bool): If True, every function prints what it received and returned.

    Example:
        parts = [load_part(1)]
        benchmark = SearchBenchmark(parts)
        results = benchmark.run(["meaning", "all"], ["rank"], [300])
        benchmark.show_leaderboard(results)
    """

    def __init__(self, parts, verbose=False):
        """Join the parts into one memory, build the keyword index, the graphs and the questions.

        Args:
            parts (list of dict): From load_part(), oldest conversation first. One
                part = one conversation alone; several parts = one joined history.
            verbose (bool): Default: False.

        Returns:
            None.

        Raises:
            ValueError: If parts is empty.

        Example:
            benchmark = SearchBenchmark([load_part(0), load_part(1)])  # joined history
        """
        if len(parts) == 0:
            raise ValueError("SearchBenchmark needs at least one part.")

        self.verbose = verbose
        self.parts = parts

        names = []
        for part in parts:
            names.append(part["conversation"]["conversation_id"])
        self.name = " + ".join(names)
        if len(parts) > 1:
            self.name = self.name + " (joined)"

        # Step 1: turns, their vectors and their memory pieces.
        self._join_turns()

        # Step 2: keyword search index over the joined turns.
        self._build_keyword_index()

        # Step 3: notes and sentences, with their turns.
        self._join_notes()
        self._join_sentences()

        # Step 4: the graphs.
        self._build_mention_graph()
        self.note_neighbours = self._build_similarity_links(self.note_vectors, config.SEARCH_BENCHMARK_LINKS_PER_NODE)
        self.note_transition = self._make_transition_matrix(self.note_neighbours, len(self.note_turns))
        self.sentence_neighbours = self._build_similarity_links(self.sentence_vectors, config.SEARCH_BENCHMARK_LINKS_PER_NODE)
        self.sentence_transition = self._make_transition_matrix(self.sentence_neighbours, len(self.sentence_turns))

        # Step 5: the questions, with their vectors (from the cache).
        self._build_questions()

        tqdm.write(
            f"Memory {self.name}: {len(self.turns)} turns, {len(self.note_turns)} notes, "
            f"{len(self.sentence_turns)} sentences, {len(self.mention_names)} mention nodes, "
            f"{len(self.questions)} questions"
        )

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def rank_turns(self, method, question):
        """Rank the memory's turns for one question with one search method.

        Args:
            method (str): One of METHOD_CHOICES.
            question (dict): One of self.questions.

        Returns:
            list of tuple: (turn index, score), best first. Can be empty (for
                example mention_graph_word when no question word is a mention name).

        Raises:
            ValueError: If the method is unknown.

        Example:
            ranking = benchmark.rank_turns("all", benchmark.questions[0])
            ranking[0]  # -> (605, 0.033)
        """
        question_vector = question["vector"]

        if method == "keyword":
            return self._rank_from_scores(self._score_turns_by_keywords(question["text"]), keep_zero_scores=False)
        if method == "meaning":
            return self._rank_from_scores(self.turn_vectors @ question_vector, keep_zero_scores=True)
        if method == "hybrid":
            return self._combine([self.rank_turns("meaning", question), self.rank_turns("keyword", question)], [1.0, config.ANYTIME_KEYWORD_WEIGHT])
        if method == "sentences":
            return self._rank_turns_by_items(self.sentence_vectors @ question_vector, self.sentence_turns)
        if method == "notes":
            return self._rank_turns_by_items(self.note_vectors @ question_vector, self.note_turns)
        if method == "all":
            return self._combine(
                [self.rank_turns("meaning", question), self.rank_turns("notes", question), self.rank_turns("keyword", question)],
                [1.0, config.ANYTIME_NOTE_WEIGHT, config.ANYTIME_KEYWORD_WEIGHT],
            )
        if method == "mention_graph_word":
            return self._rank_by_mention_graph(self._seed_mentions_by_words(question["text"]))
        if method == "mention_graph_meaning":
            return self._rank_by_mention_graph(self._seed_mentions_by_meaning(question_vector))
        if method == "note_graph_expand":
            return self._rank_by_note_expansion(question_vector)
        if method == "note_graph_pagerank":
            return self._rank_by_item_pagerank(self.note_vectors @ question_vector, self.note_transition, self.note_turns)
        if method == "sentence_graph_pagerank":
            return self._rank_by_item_pagerank(self.sentence_vectors @ question_vector, self.sentence_transition, self.sentence_turns)
        if method == "all+mention_graph":
            return self._combine([self.rank_turns("all", question), self.rank_turns("mention_graph_meaning", question)], [1.0, 1.0])
        if method == "all+note_graph":
            return self._combine([self.rank_turns("all", question), self.rank_turns("note_graph_pagerank", question)], [1.0, 1.0])
        if method == "all+sentence_graph":
            return self._combine([self.rank_turns("all", question), self.rank_turns("sentence_graph_pagerank", question)], [1.0, 1.0])
        if method == "all+time_neighbours":
            return self._add_time_neighbours(self.rank_turns("all", question))
        if method == "all+second_step":
            return self._rank_with_second_step(question)

        raise ValueError(f"Unknown method {method!r}; choose from {METHOD_CHOICES}")

    def pack(self, packer, ranking, question, budget):
        """Put ranked turns into a memory of at most `budget` tokens; return the turns inside.

        Args:
            packer (str): One of PACKER_CHOICES.
            ranking (list of tuple): From rank_turns, best first.
            question (dict): The question (its vector is used by variety, coverage and focused).
            budget (int): The token budget, more than 0.

        Returns:
            dict: {"inside": set of global turn indexes whose words are inside the memory,
                   "text": the memory text itself (used by the "answer inside" check)}.

        Raises:
            ValueError: If the packer is unknown.

        Example:
            packed = benchmark.pack("variety", ranking, question, 300)
            packed["inside"]  # -> {12, 13, 605, ...}
        """
        candidates = []
        for ranked_turn in ranking[: config.SEARCH_BENCHMARK_POOL_SIZE]:
            candidates.append(ranked_turn)

        if packer == "rank":
            return self._pack_in_rank_order(candidates, budget)
        if packer == "variety":
            return self._pack_with_variety(candidates, budget)
        if packer == "coverage":
            return self._pack_for_coverage(candidates, budget)
        if packer == "focused":
            return self._pack_focused(candidates, question["vector"], budget)
        if packer == "sentence_pack":
            return self._pack_sentences(candidates, question["vector"], budget)
        if packer == "note_pack":
            return self._pack_notes(candidates, question["vector"], budget)

        raise ValueError(f"Unknown packer {packer!r}; choose from {PACKER_CHOICES}")

    def run(self, methods, packers, budgets):
        """Run every method with every packer and budget on every question.

        Args:
            methods (list of str): From METHOD_CHOICES.
            packers (list of str): From PACKER_CHOICES.
            budgets (list of int): Token budgets.

        Returns:
            dict: {"memory": name, "number_of_questions": int, "budgets": budgets,
                   "lines": {"<method> | <packer>": line}} where a line holds, per budget,
                   any / all / answer hit rates (percent), and at config.SEARCH_BENCHMARK_MAIN_BUDGET
                   the age groups, the age gap and the multi-hop rates. Each line also keeps
                   per-question hits for the length table.

        Example:
            results = benchmark.run(["meaning", "all"], ["rank", "variety"], [150, 300, 600])
        """
        lines = {}
        for method in methods:
            for packer in packers:
                lines[f"{method} | {packer}"] = self._make_empty_line(method, packer, budgets)

        progress_bar = tqdm(total=len(self.questions) * len(methods), desc=f"Searching {self.name}", unit="search")
        for question in self.questions:
            for method in methods:
                ranking = self.rank_turns(method, question)
                for packer in packers:
                    line = lines[f"{method} | {packer}"]
                    for budget in budgets:
                        packed = self.pack(packer, ranking, question, budget)
                        self._count_question(line, question, budget, packed["inside"], packed["text"])
                progress_bar.update(1)
        progress_bar.close()

        for line_name in lines:
            self._finish_line(lines[line_name], budgets)

        results = {
            "memory": self.name,
            "number_of_questions": len(self.questions),
            "budgets": budgets,
            "lines": lines,
        }
        return results

    def show_leaderboard(self, results, rows_to_show=config.SEARCH_BENCHMARK_ROWS_SHOWN):
        """Print the leaderboard: best searches first, by (any + all evidence inside) at the main budget.

        Args:
            results (dict): From run().
            rows_to_show (int): How many rows to print (the old graph and plain meaning
                search are always shown as references). Default: config.SEARCH_BENCHMARK_ROWS_SHOWN.

        Returns:
            list of str: The line names in leaderboard order.

        Example:
            order = benchmark.show_leaderboard(results)
        """
        main_budget = self._main_budget(results["budgets"])
        order = self._leaderboard_order(results, main_budget)

        print()
        print(f"Leaderboard: {results['memory']}, {results['number_of_questions']} reworded questions, main budget {main_budget} tokens")
        header = f"{'Rank':<5}{'Search':<26}{'Packer':<10}"
        for budget in results["budgets"]:
            header = header + f"{'any@' + str(budget):>10}"
        header = header + f"{'all@' + str(main_budget):>10}{'age gap':>9}{'multi-hop all':>15}"
        header = header + f"{'answer@' + str(main_budget):>12}{'multi-hop answer':>18}"
        print(header)
        print("-" * len(header))

        for position in range(len(order)):
            line_name = order[position]
            line = results["lines"][line_name]
            is_reference = line["method"] in ("meaning", "mention_graph_word") and line["packer"] == "rank"
            if position >= rows_to_show and not is_reference:
                continue

            text = f"{position + 1:<5}{line['method']:<26}{line['packer']:<10}"
            for budget in results["budgets"]:
                text = text + f"{line['any'][budget]:>9.1f}%"
            text = text + f"{line['all'][main_budget]:>9.1f}%"
            text = text + f"{self._format_gap(line['age_gap']):>9}"
            text = text + f"{line['multi_hop_all']:>14.1f}%"
            text = text + f"{line['answer'][main_budget]:>11.1f}%"
            text = text + f"{line['multi_hop_answer']:>17.1f}%"
            print(text)

        print("-" * len(header))
        print("any = at least one evidence turn inside the memory; all = every evidence turn inside.")
        print("answer = every word of the correct answer appears in the memory text (strict; "
              "questions whose answer has no real words are left out).")
        print(f"age gap = any@{main_budget} newest third minus oldest third (close to 0 = age does not matter).")
        return order

    # ==================================================================
    # PRIVATE FUNCTIONS: building the memory
    # ==================================================================
    def _join_turns(self):
        """Put the parts' turns one after another, with vectors, memory pieces and offsets.

        Returns:
            None. Fills self.turns, self.turn_vectors, self.pieces and self.part_offsets.
        """
        self.turns = []
        self.pieces = []
        self.part_offsets = []
        vector_blocks = []

        for part in self.parts:
            anytime_search = part["search"]
            offset = len(self.turns)
            self.part_offsets.append(offset)
            conversation = part["conversation"]
            vector_blocks.append(anytime_search.turn_vectors)

            for local_index in range(len(conversation["turns"])):
                turn = conversation["turns"][local_index]
                self.turns.append({
                    "conversation_id": conversation["conversation_id"],
                    "local_index": local_index,
                    "conversation_length": len(conversation["turns"]),
                    "speaker": turn["speaker"],
                    "text": turn["text"],
                })

                # The piece the memory gets for this turn (the same text the answer check uses).
                piece_text, local_turn_numbers = anytime_search.make_turn_memory_piece(local_index)
                covered = []
                for local_turn_number in local_turn_numbers:
                    covered.append(offset + local_turn_number)
                self.pieces.append({
                    "text": piece_text,
                    "covered": covered,
                    "tokens": anytime_search.count_memory_tokens(piece_text),
                })

        self.turn_vectors = numpy.vstack(vector_blocks)

    def _build_keyword_index(self):
        """Clean every turn's words and count how rare each word is (BM25).

        Returns:
            None. Fills self.turn_words, self.word_rarity, self.average_turn_length.
        """
        self.turn_words = []
        total_length = 0
        turns_per_word = {}
        for turn in self.turns:
            words = clean_words(turn["text"], keep_repeats=True)
            self.turn_words.append(words)
            total_length = total_length + len(words)
            for word in set(words):
                turns_per_word[word] = turns_per_word.get(word, 0) + 1

        self.average_turn_length = max(1.0, total_length / len(self.turns))
        number_of_turns = len(self.turns)
        self.word_rarity = {}
        for word in turns_per_word:
            turns_with_word = turns_per_word[word]
            self.word_rarity[word] = math.log(1 + (number_of_turns - turns_with_word + 0.5) / (turns_with_word + 0.5))

    def _join_notes(self):
        """Collect every part's notes with their vectors, global turns and mention names.

        Returns:
            None. Fills self.note_vectors, self.note_turns, self.note_mentions,
            self.note_texts (dated note text, as shown in a memory) and
            self.notes_by_turn ({global turn index: [note positions]}).
        """
        vector_blocks = []
        self.note_turns = []
        self.note_mentions = []
        self.note_texts = []
        self.notes_by_turn = {}
        for part_position in range(len(self.parts)):
            anytime_search = self.parts[part_position]["search"]
            offset = self.part_offsets[part_position]
            vector_blocks.append(anytime_search.note_vectors)

            for note_position in range(len(anytime_search.notes)):
                note = anytime_search.notes[note_position]
                global_turn = offset + anytime_search.note_turn_indexes[note_position]
                self.note_turns.append(global_turn)

                # The note's text as a memory shows it (with its date in front).
                self.note_texts.append(anytime_search.note_texts[note_position])

                # Remember which notes belong to which turn (used by note_pack).
                global_note_position = len(self.note_turns) - 1
                if global_turn not in self.notes_by_turn:
                    self.notes_by_turn[global_turn] = []
                self.notes_by_turn[global_turn].append(global_note_position)

                mentions = []
                for mention in note.get("mentions", []):
                    mention_name = str(mention).strip().lower()
                    if mention_name != "" and mention_name not in mentions:
                        mentions.append(mention_name)
                self.note_mentions.append(mentions)

        self.note_vectors = numpy.vstack(vector_blocks)

    def _join_sentences(self):
        """Collect every turn's sentences with their vectors (from the focused-memory cache).

        Returns:
            None. Fills self.sentence_vectors, self.sentence_turns, self.sentence_texts.
        """
        vectors = []
        self.sentence_turns = []
        self.sentence_texts = []
        for part_position in range(len(self.parts)):
            anytime_search = self.parts[part_position]["search"]
            offset = self.part_offsets[part_position]
            turn_sentences = anytime_search.get_turn_sentences()
            for local_index in range(len(turn_sentences)):
                for sentence, vector in turn_sentences[local_index]:
                    vectors.append(vector)
                    self.sentence_turns.append(offset + local_index)
                    self.sentence_texts.append(sentence)

        self.sentence_vectors = numpy.vstack(vectors)
        self.sentences_by_turn = {}
        for sentence_position in range(len(self.sentence_turns)):
            turn_index = self.sentence_turns[sentence_position]
            if turn_index not in self.sentences_by_turn:
                self.sentences_by_turn[turn_index] = []
            self.sentences_by_turn[turn_index].append(sentence_position)

    def _build_mention_graph(self):
        """The co-mention graph (the old graph): mention names are nodes; two names in the same note are linked.

        A link's weight = the number of notes that mention both names.

        Returns:
            None. Fills self.mention_names, self.mention_position, self.mention_transition,
            self.mention_base_scores (PageRank with every node as a start, for the lift).
        """
        self.mention_names = []
        self.mention_position = {}
        for mentions in self.note_mentions:
            for mention_name in mentions:
                if mention_name not in self.mention_position:
                    self.mention_position[mention_name] = len(self.mention_names)
                    self.mention_names.append(mention_name)

        # Count co-mentions.
        link_weights = {}
        for mentions in self.note_mentions:
            for first_name in mentions:
                for second_name in mentions:
                    if first_name == second_name:
                        continue
                    key = (self.mention_position[first_name], self.mention_position[second_name])
                    link_weights[key] = link_weights.get(key, 0.0) + 1.0

        neighbours = []
        for node_position in range(len(self.mention_names)):
            neighbours.append([])
        for key in link_weights:
            neighbours[key[0]].append((key[1], link_weights[key]))

        self.mention_transition = self._make_transition_matrix(neighbours, len(self.mention_names))

        # Usual score of every node (start from all nodes equally): used to divide
        # the personal scores ("lift"), so the speakers, linked to everything, do not win.
        uniform_start = numpy.ones(max(1, len(self.mention_names)))
        self.mention_base_scores = self._personalized_pagerank(self.mention_transition, uniform_start)

    def _build_similarity_links(self, vectors, links_per_node):
        """Link every item to its most similar items (meaning similarity), keeping the similarity as weight.

        Args:
            vectors (numpy.ndarray): One vector per item (length 1 each).
            links_per_node (int): How many neighbours each item keeps.

        Returns:
            list of list of tuple: For each item, (neighbour position, similarity).

        Example:
            self._build_similarity_links(self.note_vectors, 6)[0]  # -> [(17, 0.83), (402, 0.79), ...]
        """
        number_of_items = vectors.shape[0]
        neighbours = []
        block_size = 1000

        for block_start in range(0, number_of_items, block_size):
            block_end = min(number_of_items, block_start + block_size)
            similarities = vectors[block_start:block_end] @ vectors.T

            for row_position in range(block_end - block_start):
                item_position = block_start + row_position
                row = similarities[row_position].copy()
                row[item_position] = -1.0

                best_positions = numpy.argpartition(-row, links_per_node)[:links_per_node]
                item_neighbours = []
                for neighbour_position in best_positions:
                    similarity = float(row[neighbour_position])
                    if similarity > 0:
                        item_neighbours.append((int(neighbour_position), similarity))
                neighbours.append(item_neighbours)

        return neighbours

    def _make_transition_matrix(self, neighbours, number_of_nodes):
        """A sparse "where does the walk go next" matrix from weighted links (each row adds up to 1).

        Args:
            neighbours (list of list of tuple): For each node, (neighbour, weight).
            number_of_nodes (int): How many nodes.

        Returns:
            scipy.sparse.csr_matrix: The transposed transition matrix, ready for PageRank.
        """
        rows = []
        columns = []
        values = []
        for node_position in range(len(neighbours)):
            total_weight = 0.0
            for neighbour_position, weight in neighbours[node_position]:
                total_weight = total_weight + weight
            if total_weight <= 0:
                continue
            for neighbour_position, weight in neighbours[node_position]:
                rows.append(neighbour_position)
                columns.append(node_position)
                values.append(weight / total_weight)

        size = max(1, number_of_nodes)
        return sparse.csr_matrix((values, (rows, columns)), shape=(size, size))

    def _build_questions(self):
        """The reworded questions of every part, with global evidence turns, age group and vector.

        Returns:
            None. Fills self.questions.
        """
        self.questions = []
        for part_position in range(len(self.parts)):
            part = self.parts[part_position]
            offset = self.part_offsets[part_position]
            conversation = part["conversation"]

            question_type_by_id = {}
            answer_by_id = {}
            for question in conversation["questions"]:
                question_type_by_id[question["question_id"]] = question["question_type"]
                answer_by_id[question["question_id"]] = str(question.get("answer", ""))

            for probe in part["probes"]:
                evidence = []
                for local_turn in probe["evidence_turn_numbers"]:
                    evidence.append(offset + local_turn)

                oldest_local = min(probe["evidence_turn_numbers"])
                position = oldest_local / len(conversation["turns"])
                age_group = "newest third"
                if position < 1 / 3:
                    age_group = "oldest third"
                elif position < 2 / 3:
                    age_group = "middle third"

                self.questions.append({
                    "question_id": probe["question_id"],
                    "conversation_id": conversation["conversation_id"],
                    "text": probe["reworded_question"],
                    "evidence": evidence,
                    "age_group": age_group,
                    "question_type": question_type_by_id.get(probe["question_id"], "unknown"),
                    "answer": answer_by_id.get(probe["question_id"], ""),
                    "answer_words": self._answer_words(answer_by_id.get(probe["question_id"], "")),
                })

        # Question vectors from the cache (probe-check made them).
        question_texts = []
        for question in self.questions:
            question_texts.append(question["text"])
        question_vectors = get_text_embedder().embed_texts(question_texts)
        for question_position in range(len(self.questions)):
            self.questions[question_position]["vector"] = question_vectors[question_position]

    # ==================================================================
    # PRIVATE FUNCTIONS: ranking
    # ==================================================================
    def _rank_from_scores(self, scores, keep_zero_scores):
        """Sort turns by score, best first (equal scores: the older turn first).

        Args:
            scores (numpy.ndarray): One score per turn.
            keep_zero_scores (bool): False = drop turns scoring 0 or less.

        Returns:
            list of tuple: (turn index, score).
        """
        ranking = []
        for turn_index in range(len(scores)):
            score = float(scores[turn_index])
            if not keep_zero_scores and score <= 0:
                continue
            ranking.append((turn_index, score))
        ranking.sort(key=self._best_first_key)
        return ranking

    def _best_first_key(self, ranked_turn):
        """Sorting key: higher score first, then the older turn first."""
        return (-ranked_turn[1], ranked_turn[0])

    def _rank_turns_by_items(self, item_scores, item_turns):
        """Score each turn by its best item (note or sentence), then rank the turns.

        Args:
            item_scores (numpy.ndarray): One score per item.
            item_turns (list of int): The turn of every item.

        Returns:
            list of tuple: (turn index, best item score), best first; turns without items are left out.
        """
        best_by_turn = {}
        for item_position in range(len(item_turns)):
            turn_index = item_turns[item_position]
            score = float(item_scores[item_position])
            if turn_index not in best_by_turn or score > best_by_turn[turn_index]:
                best_by_turn[turn_index] = score

        ranking = []
        for turn_index in best_by_turn:
            ranking.append((turn_index, best_by_turn[turn_index]))
        ranking.sort(key=self._best_first_key)
        return ranking

    def _combine(self, rankings, weights):
        """Weighted reciprocal rank fusion: each turn gets weight / (60 + rank) from every list.

        Args:
            rankings (list of list of tuple): Ranked lists, best first.
            weights (list of float): One weight per list.

        Returns:
            list of tuple: (turn index, combined score), best first.
        """
        combined = {}
        for list_position in range(len(rankings)):
            weight = weights[list_position]
            ranking = rankings[list_position]
            for rank_position in range(len(ranking)):
                turn_index = ranking[rank_position][0]
                combined[turn_index] = combined.get(turn_index, 0.0) + weight / (config.ANYTIME_FUSION_CONSTANT + rank_position + 1)

        result = []
        for turn_index in combined:
            result.append((turn_index, combined[turn_index]))
        result.sort(key=self._best_first_key)
        return result

    def _score_turns_by_keywords(self, text):
        """BM25 score of every turn for a text.

        Args:
            text (str): The question.

        Returns:
            numpy.ndarray: One score per turn (0 = no shared word).
        """
        question_words = clean_words(text)
        scores = numpy.zeros(len(self.turns))
        for turn_index in range(len(self.turns)):
            turn_words = self.turn_words[turn_index]
            if len(turn_words) == 0:
                continue
            length_factor = 1 - BM25_LENGTH_CORRECTION + BM25_LENGTH_CORRECTION * len(turn_words) / self.average_turn_length
            total = 0.0
            for word in question_words:
                word_count = turn_words.count(word)
                if word_count == 0:
                    continue
                total = total + self.word_rarity.get(word, 0.0) * word_count * (BM25_WORD_REPEAT_LIMIT + 1) / (word_count + BM25_WORD_REPEAT_LIMIT * length_factor)
            scores[turn_index] = total
        return scores

    def _personalized_pagerank(self, transition, start_weights):
        """Personalized PageRank: a walk that keeps jumping back to the start nodes.

        Args:
            transition (scipy.sparse.csr_matrix): From _make_transition_matrix.
            start_weights (numpy.ndarray): One start weight per node (0 or more).

        Returns:
            numpy.ndarray: One score per node (adds up to about 1).
        """
        total = float(numpy.sum(start_weights))
        if total <= 0:
            return numpy.zeros(len(start_weights))

        start = start_weights / total
        scores = start.copy()
        damping = config.SEARCH_BENCHMARK_DAMPING
        for _ in range(config.SEARCH_BENCHMARK_PAGERANK_STEPS):
            scores = (1 - damping) * start + damping * (transition @ scores)
        return scores

    def _seed_mentions_by_words(self, text):
        """Start nodes of the OLD graph: mention names whose words all appear in the question.

        Args:
            text (str): The question.

        Returns:
            numpy.ndarray: One start weight per mention node (1 or 0).
        """
        question_words = set(clean_words(text))
        start_weights = numpy.zeros(max(1, len(self.mention_names)))
        for node_position in range(len(self.mention_names)):
            name_words = clean_words(self.mention_names[node_position])
            if len(name_words) == 0:
                continue
            all_inside = True
            for word in name_words:
                if word not in question_words:
                    all_inside = False
            if all_inside:
                start_weights[node_position] = 1.0
        return start_weights

    def _seed_mentions_by_meaning(self, question_vector):
        """Start nodes of the weighted graph: the mentions of the notes closest in meaning, weighted by similarity.

        Args:
            question_vector (numpy.ndarray): The question's vector.

        Returns:
            numpy.ndarray: One start weight per mention node.
        """
        note_scores = self.note_vectors @ question_vector
        best_notes = numpy.argsort(-note_scores)[: config.SEARCH_BENCHMARK_SEED_ITEMS]
        start_weights = numpy.zeros(max(1, len(self.mention_names)))
        for note_position in best_notes:
            similarity = max(0.0, float(note_scores[note_position]))
            for mention_name in self.note_mentions[note_position]:
                start_weights[self.mention_position[mention_name]] += similarity
        return start_weights

    def _rank_by_mention_graph(self, start_weights):
        """Rank turns by the co-mention graph: PageRank from the start nodes, divided by each node's usual score.

        A note scores the average "lift" of its mentions; a turn scores its best note.

        Args:
            start_weights (numpy.ndarray): One start weight per mention node.

        Returns:
            list of tuple: (turn index, score), best first (empty when there is no start node).
        """
        if float(numpy.sum(start_weights)) <= 0:
            return []

        personal_scores = self._personalized_pagerank(self.mention_transition, start_weights)
        lift = personal_scores / (self.mention_base_scores + 1e-12)

        note_scores = numpy.zeros(len(self.note_turns))
        for note_position in range(len(self.note_turns)):
            mentions = self.note_mentions[note_position]
            if len(mentions) == 0:
                continue
            total = 0.0
            for mention_name in mentions:
                total = total + float(lift[self.mention_position[mention_name]])
            note_scores[note_position] = total / len(mentions)

        ranking = self._rank_turns_by_items(note_scores, self.note_turns)
        positive_ranking = []
        for ranked_turn in ranking:
            if ranked_turn[1] > 0:
                positive_ranking.append(ranked_turn)
        return positive_ranking

    def _rank_by_note_expansion(self, question_vector):
        """Similarity-link graph: each note scores max(its own similarity, a seed's similarity x link similarity).

        Args:
            question_vector (numpy.ndarray): The question's vector.

        Returns:
            list of tuple: (turn index, score), best first.
        """
        note_scores = self.note_vectors @ question_vector
        expanded_scores = note_scores.copy()
        best_notes = numpy.argsort(-note_scores)[: config.SEARCH_BENCHMARK_SEED_ITEMS]
        for seed_position in best_notes:
            seed_score = float(note_scores[seed_position])
            for neighbour_position, link_similarity in self.note_neighbours[seed_position]:
                passed_score = seed_score * link_similarity
                if passed_score > expanded_scores[neighbour_position]:
                    expanded_scores[neighbour_position] = passed_score
        return self._rank_turns_by_items(expanded_scores, self.note_turns)

    def _rank_by_item_pagerank(self, item_scores, transition, item_turns):
        """PageRank over a similarity graph of items (notes or sentences), started at the closest items.

        Args:
            item_scores (numpy.ndarray): Meaning similarity of every item to the question.
            transition (scipy.sparse.csr_matrix): The items' transition matrix.
            item_turns (list of int): The turn of every item.

        Returns:
            list of tuple: (turn index, score), best first.
        """
        start_weights = numpy.zeros(len(item_scores))
        best_items = numpy.argsort(-item_scores)[: config.SEARCH_BENCHMARK_SEED_ITEMS]
        for item_position in best_items:
            start_weights[item_position] = max(0.0, float(item_scores[item_position]))

        pagerank_scores = self._personalized_pagerank(transition, start_weights)
        return self._rank_turns_by_items(pagerank_scores, item_turns)

    def _add_time_neighbours(self, ranking):
        """Add the turns just before and after the top hits, with a smaller score (GAAMA-style "next" links).

        Args:
            ranking (list of tuple): A ranking, best first.

        Returns:
            list of tuple: The new ranking, best first.
        """
        scores = {}
        for turn_index, score in ranking:
            scores[turn_index] = score

        for turn_index, score in ranking[: config.SEARCH_BENCHMARK_SEED_ITEMS]:
            for distance in (1, 2):
                passed_score = score * (0.5 ** distance)
                for neighbour_index in (turn_index - distance, turn_index + distance):
                    if neighbour_index < 0 or neighbour_index >= len(self.turns):
                        continue
                    if self.turns[neighbour_index]["conversation_id"] != self.turns[turn_index]["conversation_id"]:
                        continue
                    if passed_score > scores.get(neighbour_index, 0.0):
                        scores[neighbour_index] = passed_score

        result = []
        for turn_index in scores:
            result.append((turn_index, scores[turn_index]))
        result.sort(key=self._best_first_key)
        return result

    def _rank_with_second_step(self, question):
        """Two-step search: search once, then search again from what the first search found.

        Why: a multi-hop question ("What did Nate buy for the pet he adopted?")
        often finds the first piece ("Nate adopted a dog named Max") but not the
        second ("I bought Max a new bed"), because the second piece shares little
        meaning with the question. Searching again with "question + first piece"
        finds it. This is the "hop" of a knowledge graph, done by search.

        Steps:
            1. First search: the "all" search with the question.
            2. For each of the top config.SEARCH_BENCHMARK_SECOND_STEP_SEEDS turns,
               make a follow-up question: the question mixed with that turn's note
               closest to the question (meaning vector and words), then search again.
            3. Merge the first list and every follow-up list (weighted reciprocal
               rank fusion). Each follow-up list has weight
               config.SEARCH_BENCHMARK_SECOND_STEP_WEIGHT; the first list has weight 1.

        Args:
            question (dict): One of self.questions.

        Returns:
            list of tuple: (turn index, score), best first.

        Example:
            ranking = benchmark.rank_turns("all+second_step", benchmark.questions[0])
        """
        # Step 1: the first search.
        first_ranking = self.rank_turns("all", question)

        # Step 2: one follow-up search per top turn.
        follow_up_rankings = []
        for turn_index, score in first_ranking:
            if len(follow_up_rankings) >= config.SEARCH_BENCHMARK_SECOND_STEP_SEEDS:
                break
            follow_up_question = self._make_follow_up_question(question, turn_index)
            follow_up_rankings.append(self.rank_turns("all", follow_up_question))

        if len(follow_up_rankings) == 0:
            return first_ranking

        # Step 3: merge everything into one ranking.
        rankings = [first_ranking]
        weights = [1.0]
        for follow_up_ranking in follow_up_rankings:
            rankings.append(follow_up_ranking)
            weights.append(config.SEARCH_BENCHMARK_SECOND_STEP_WEIGHT)
        return self._combine(rankings, weights)

    def _make_follow_up_question(self, question, seed_turn):
        """A follow-up question: the question mixed with what one found turn says.

        The meaning vector = share x question vector + (1 - share) x the vector of
        the turn's note closest to the question (or of the turn itself if it has no
        notes), scaled back to length 1. The words = the question's words plus the
        note's words (so the keyword search can follow names the note mentions).
        The share is config.SEARCH_BENCHMARK_SECOND_STEP_QUESTION_SHARE.

        Args:
            question (dict): One of self.questions.
            seed_turn (int): A turn found by the first search.

        Returns:
            dict: {"vector", "text"}, enough for rank_turns("all", ...).
        """
        # What the found turn says: its best note, or the turn itself.
        note_position = self._best_note_of_turn(seed_turn, question["vector"])
        if note_position is None:
            seed_vector = self.turn_vectors[seed_turn]
            seed_text = self.turns[seed_turn]["text"]
        else:
            seed_vector = self.note_vectors[note_position]
            seed_text = self.note_texts[note_position]

        # Mix the two meaning vectors and scale back to length 1.
        share = config.SEARCH_BENCHMARK_SECOND_STEP_QUESTION_SHARE
        mixed_vector = share * question["vector"] + (1 - share) * seed_vector
        vector_length = float(numpy.linalg.norm(mixed_vector))
        if vector_length > 0:
            mixed_vector = mixed_vector / vector_length

        follow_up_question = {
            "vector": mixed_vector,
            "text": question["text"] + " " + seed_text,
        }
        return follow_up_question

    # ==================================================================
    # PRIVATE FUNCTIONS: packing
    # ==================================================================
    def _pack_in_rank_order(self, candidates, budget):
        """Best first; skip pieces that do not fit or add nothing new; smaller pieces fill the gaps.

        Returns:
            dict: {"inside": set of turn indexes inside the memory, "text": the memory text}.
        """
        used_tokens = 0
        inside = set()
        blocks = []
        for turn_index, score in candidates:
            piece = self.pieces[turn_index]
            if self._adds_nothing(piece, inside):
                continue
            if used_tokens + piece["tokens"] > budget:
                continue
            used_tokens = used_tokens + piece["tokens"]
            blocks.append((turn_index, piece["text"]))
            for covered_turn in piece["covered"]:
                inside.add(covered_turn)
        return {"inside": inside, "text": self._join_blocks(blocks)}

    def _pack_with_variety(self, candidates, budget):
        """Maximal Marginal Relevance: next piece = most relevant minus most similar to what is already chosen.

        Returns:
            dict: {"inside": set of turn indexes inside the memory, "text": the memory text}.
        """
        if len(candidates) == 0:
            return {"inside": set(), "text": ""}

        relevance = self._normalize_scores(candidates)
        candidate_turns = []
        for turn_index, score in candidates:
            candidate_turns.append(turn_index)
        candidate_vectors = self.turn_vectors[candidate_turns]
        similarity_matrix = candidate_vectors @ candidate_vectors.T

        balance = config.SEARCH_BENCHMARK_VARIETY_BALANCE
        chosen_positions = []
        used_tokens = 0
        inside = set()
        blocks = []
        while True:
            best_position = None
            best_value = None
            for position in range(len(candidate_turns)):
                if position in chosen_positions:
                    continue
                piece = self.pieces[candidate_turns[position]]
                if used_tokens + piece["tokens"] > budget or self._adds_nothing(piece, inside):
                    continue
                largest_similarity = 0.0
                for chosen_position in chosen_positions:
                    largest_similarity = max(largest_similarity, float(similarity_matrix[position, chosen_position]))
                value = balance * relevance[position] - (1 - balance) * largest_similarity
                if best_value is None or value > best_value:
                    best_value = value
                    best_position = position

            if best_position is None:
                break

            chosen_positions.append(best_position)
            piece = self.pieces[candidate_turns[best_position]]
            used_tokens = used_tokens + piece["tokens"]
            blocks.append((candidate_turns[best_position], piece["text"]))
            for covered_turn in piece["covered"]:
                inside.add(covered_turn)
        return {"inside": inside, "text": self._join_blocks(blocks)}

    def _pack_for_coverage(self, candidates, budget):
        """Budget-aware coverage: next piece = the one covering the most still-uncovered relevance per token.

        Each candidate c has a weight (its relevance). A chosen piece s covers c by
        their meaning similarity. The gain of s = sum over c of weight(c) x the
        improvement in c's coverage. Pieces are picked by gain per token until the
        budget is full (a classic greedy method for this kind of goal).

        Returns:
            dict: {"inside": set of turn indexes inside the memory, "text": the memory text}.
        """
        if len(candidates) == 0:
            return {"inside": set(), "text": ""}

        relevance = self._normalize_scores(candidates)
        candidate_turns = []
        for turn_index, score in candidates:
            candidate_turns.append(turn_index)
        candidate_vectors = self.turn_vectors[candidate_turns]
        similarity_matrix = numpy.clip(candidate_vectors @ candidate_vectors.T, 0.0, 1.0)
        weights = numpy.array(relevance) + 0.01

        current_coverage = numpy.zeros(len(candidate_turns))
        chosen_positions = []
        used_tokens = 0
        inside = set()
        blocks = []
        while True:
            best_position = None
            best_ratio = None
            for position in range(len(candidate_turns)):
                if position in chosen_positions:
                    continue
                piece = self.pieces[candidate_turns[position]]
                if used_tokens + piece["tokens"] > budget or self._adds_nothing(piece, inside):
                    continue
                improvement = numpy.maximum(similarity_matrix[:, position] - current_coverage, 0.0)
                gain = float(numpy.sum(weights * improvement))
                ratio = gain / piece["tokens"]
                if best_ratio is None or ratio > best_ratio:
                    best_ratio = ratio
                    best_position = position

            if best_position is None or best_ratio <= 0:
                break

            chosen_positions.append(best_position)
            current_coverage = numpy.maximum(current_coverage, similarity_matrix[:, best_position])
            piece = self.pieces[candidate_turns[best_position]]
            used_tokens = used_tokens + piece["tokens"]
            blocks.append((candidate_turns[best_position], piece["text"]))
            for covered_turn in piece["covered"]:
                inside.add(covered_turn)
        return {"inside": inside, "text": self._join_blocks(blocks)}

    def _pack_focused(self, candidates, question_vector, budget):
        """Best first; the top pieces stay whole, later turns keep only their sentences closest to the question.

        Note: a turn counts as inside when any of its sentences is kept, even if the
        kept sentences are not the ones holding the answer (a generous count).

        Returns:
            dict: {"inside": set of turn indexes inside the memory, "text": the memory text}.
        """
        used_tokens = 0
        inside = set()
        blocks = []
        whole_pieces = 0
        for turn_index, score in candidates:
            piece = self.pieces[turn_index]
            if self._adds_nothing(piece, inside):
                continue

            if whole_pieces < config.ANYTIME_FOCUS_WHOLE_PIECES:
                tokens = piece["tokens"]
                covered = piece["covered"]
                text = piece["text"]
            else:
                tokens = self._focused_tokens(turn_index, question_vector)
                covered = [turn_index]
                text = self._focused_text(turn_index, question_vector)

            if used_tokens + tokens > budget:
                continue
            used_tokens = used_tokens + tokens
            whole_pieces = whole_pieces + 1
            blocks.append((turn_index, text))
            for covered_turn in covered:
                inside.add(covered_turn)
        return {"inside": inside, "text": self._join_blocks(blocks)}

    def _focused_sentence_positions(self, turn_index, question_vector):
        """The sentences a focused turn keeps: the closest to the question, within the margin of the best.

        Returns:
            list of int: Sentence positions (best first). Empty if the turn has no sentences.
        """
        sentence_positions = self.sentences_by_turn.get(turn_index, [])
        if len(sentence_positions) == 0:
            return []

        scored = []
        for sentence_position in sentence_positions:
            scored.append((float(self.sentence_vectors[sentence_position] @ question_vector), sentence_position))
        scored.sort(reverse=True)

        best_score = scored[0][0]
        kept_positions = []
        for score, sentence_position in scored:
            if len(kept_positions) >= config.ANYTIME_FOCUS_MAX_SENTENCES or score < best_score - config.ANYTIME_FOCUS_MARGIN:
                break
            kept_positions.append(sentence_position)
        return kept_positions

    def _focused_tokens(self, turn_index, question_vector):
        """Tokens of a turn cut to its sentences closest to the question (plus a short date line).

        Returns:
            int: The tokens of the focused piece.
        """
        kept_positions = self._focused_sentence_positions(turn_index, question_vector)
        if len(kept_positions) == 0:
            return self.pieces[turn_index]["tokens"]

        kept_characters = len("[01 January 2022]\n") + len(self.turns[turn_index]["speaker"]) + 2
        for sentence_position in kept_positions:
            kept_characters = kept_characters + len(self.sentence_texts[sentence_position]) + 1
        return max(1, kept_characters // 4)

    def _focused_text(self, turn_index, question_vector):
        """The text of a focused turn: its date line, then its kept sentences in their original order.

        Returns:
            str: For example "[9 November 2022]\nNate: I just got a third turtle."
        """
        kept_positions = self._focused_sentence_positions(turn_index, question_vector)
        if len(kept_positions) == 0:
            return self.pieces[turn_index]["text"]
        return self._sentences_text(turn_index, kept_positions)

    # ==================================================================
    # PRIVATE FUNCTIONS: the two space-saving packers
    # ==================================================================
    def _pack_sentences(self, candidates, question_vector, budget):
        """SPACE SAVER: the best piece whole, then single sentences from as many turns as possible.

        Why: a whole turn often spends most of its tokens on chat ("Haha, that's
        great!"). Keeping only each turn's best sentences lets evidence from many
        more turns fit into the same budget, which multi-hop questions need.

        Steps:
            1. The top config.SEARCH_BENCHMARK_SENTENCE_PACK_WHOLE_PIECES pieces stay
               whole (the best hit keeps its full context).
            2. Every sentence of the other candidate turns gets a score:
               turn weight x (the turn's search relevance, 0..1)
               + (1 - turn weight) x (the sentence's meaning similarity to the question).
               Very short turns ("Yes, I won it!") stay whole pieces, because one
               sentence alone means nothing without the turn before it.
            3. Sentences go in best first: at most
               config.SEARCH_BENCHMARK_SENTENCE_PACK_MAX_PER_TURN per turn; a sentence
               almost the same in meaning as one already kept is skipped; one that does
               not fit is skipped and smaller ones still fill the gap.
            4. The memory text is written in time order, one block per turn.

        Note: a turn counts as "evidence inside" when any of its sentences is kept
        (generous). The "answer inside" check shows whether the answer itself survived.

        Returns:
            dict: {"inside": set of turn indexes inside the memory, "text": the memory text}.
        """
        used_tokens = 0
        inside = set()
        blocks = []

        # Step 1: the best pieces stay whole.
        whole_pieces = 0
        for turn_index, score in candidates:
            if whole_pieces >= config.SEARCH_BENCHMARK_SENTENCE_PACK_WHOLE_PIECES:
                break
            piece = self.pieces[turn_index]
            if self._adds_nothing(piece, inside):
                continue
            if used_tokens + piece["tokens"] > budget:
                continue
            used_tokens = used_tokens + piece["tokens"]
            whole_pieces = whole_pieces + 1
            blocks.append((turn_index, piece["text"]))
            for covered_turn in piece["covered"]:
                inside.add(covered_turn)

        # Step 2: score the sentences of every other candidate turn.
        sentence_items = self._score_candidate_sentences(candidates, question_vector, inside)

        # Step 3: put sentences in, best first.
        kept_by_turn = {}
        kept_vectors = []
        for item in sentence_items:
            turn_index = item["turn_index"]

            # A very short turn: its whole piece (with the turn before it).
            if item["sentence_position"] is None:
                piece = self.pieces[turn_index]
                if self._adds_nothing(piece, inside):
                    continue
                if used_tokens + piece["tokens"] > budget:
                    continue
                used_tokens = used_tokens + piece["tokens"]
                blocks.append((turn_index, piece["text"]))
                for covered_turn in piece["covered"]:
                    inside.add(covered_turn)
                continue

            # A turn already inside as a whole piece needs none of its sentences.
            if turn_index in inside and turn_index not in kept_by_turn:
                continue

            # At most a few sentences per turn, so more turns get a place.
            kept_positions = kept_by_turn.get(turn_index, [])
            if len(kept_positions) >= config.SEARCH_BENCHMARK_SENTENCE_PACK_MAX_PER_TURN:
                continue

            # Skip a sentence that says (almost) the same as one already kept.
            sentence_vector = self.sentence_vectors[item["sentence_position"]]
            if self._repeats_a_kept_sentence(sentence_vector, kept_vectors):
                continue

            # Its cost: the sentence, plus the date and speaker line for a turn's first sentence.
            cost = self._sentence_tokens(item["sentence_position"])
            if len(kept_positions) == 0:
                cost = cost + self._turn_header_tokens(turn_index)
            if used_tokens + cost > budget:
                continue

            used_tokens = used_tokens + cost
            kept_positions.append(item["sentence_position"])
            kept_by_turn[turn_index] = kept_positions
            kept_vectors.append(sentence_vector)
            inside.add(turn_index)

        # Step 4: one block per turn with kept sentences.
        for turn_index in kept_by_turn:
            blocks.append((turn_index, self._sentences_text(turn_index, kept_by_turn[turn_index])))

        return {"inside": inside, "text": self._join_blocks(blocks)}

    def _score_candidate_sentences(self, candidates, question_vector, inside):
        """Score every sentence of the candidate turns that are not inside yet (for sentence_pack).

        Returns:
            list of dict: {"score", "turn_index", "sentence_position"}, best first.
                sentence_position is None for a very short turn (packed as a whole piece).
        """
        if len(candidates) == 0:
            return []

        relevance = self._normalize_scores(candidates)
        turn_weight = config.SEARCH_BENCHMARK_SENTENCE_PACK_TURN_WEIGHT
        items = []
        for candidate_position in range(len(candidates)):
            turn_index = candidates[candidate_position][0]
            if turn_index in inside:
                continue
            turn_relevance = relevance[candidate_position]

            # A very short turn (or one without sentences) is kept whole.
            sentence_positions = self.sentences_by_turn.get(turn_index, [])
            number_of_words = len(self.turns[turn_index]["text"].split())
            if number_of_words < config.ANYTIME_SHORT_TURN_WORDS or len(sentence_positions) == 0:
                items.append({"score": turn_relevance, "turn_index": turn_index, "sentence_position": None})
                continue

            # Every sentence: the turn's relevance mixed with the sentence's own closeness.
            for sentence_position in sentence_positions:
                similarity = float(self.sentence_vectors[sentence_position] @ question_vector)
                score = turn_weight * turn_relevance + (1 - turn_weight) * similarity
                items.append({"score": score, "turn_index": turn_index, "sentence_position": sentence_position})

        items.sort(key=self._item_score, reverse=True)
        return items

    def _item_score(self, item):
        """The sort key of a scored sentence item (its score)."""
        return item["score"]

    def _repeats_a_kept_sentence(self, sentence_vector, kept_vectors):
        """True if the sentence is almost the same in meaning as one already kept."""
        for kept_vector in kept_vectors:
            similarity = float(sentence_vector @ kept_vector)
            if similarity >= config.SEARCH_BENCHMARK_SENTENCE_PACK_REPEAT_SIMILARITY:
                return True
        return False

    def _sentence_tokens(self, sentence_position):
        """Rough tokens of one sentence (about 4 characters per token, as everywhere else)."""
        return max(1, (len(self.sentence_texts[sentence_position]) + 1) // 4)

    def _turn_header_tokens(self, turn_index):
        """Rough tokens of a turn's date line and "Speaker: " in front of its sentences."""
        header_characters = len(self._date_line(turn_index)) + 1 + len(self.turns[turn_index]["speaker"]) + 2
        return max(1, header_characters // 4)

    def _pack_notes(self, candidates, question_vector, budget):
        """SPACE SAVER: the top pieces whole, then each other turn as its short dated note.

        Why: a note ("On 9 November 2022: Nate got a third turtle.") is a fraction
        of a turn's length, so many more turns fit. The risk: notes can drop
        details, which the "answer inside" check shows.

        Steps:
            1. The top config.SEARCH_BENCHMARK_NOTE_PACK_WHOLE_PIECES pieces stay whole.
            2. Every later turn is replaced by its note closest to the question
               (a turn without notes keeps its whole piece).
            3. A piece or note that does not fit is skipped; smaller ones fill the gap.

        Returns:
            dict: {"inside": set of turn indexes inside the memory, "text": the memory text}.
        """
        used_tokens = 0
        inside = set()
        blocks = []
        whole_pieces = 0
        token_counter = self.parts[0]["search"]

        for turn_index, score in candidates:
            piece = self.pieces[turn_index]
            if self._adds_nothing(piece, inside):
                continue

            # Step 1 or 2: the whole piece, or the turn's best note.
            best_note_position = self._best_note_of_turn(turn_index, question_vector)
            if whole_pieces < config.SEARCH_BENCHMARK_NOTE_PACK_WHOLE_PIECES or best_note_position is None:
                text = piece["text"]
                tokens = piece["tokens"]
                covered = piece["covered"]
                is_whole = True
            else:
                text = self.note_texts[best_note_position]
                tokens = token_counter.count_memory_tokens(text)
                covered = [turn_index]
                is_whole = False

            # Step 3: skip what does not fit.
            if used_tokens + tokens > budget:
                continue
            used_tokens = used_tokens + tokens
            if is_whole:
                whole_pieces = whole_pieces + 1
            blocks.append((turn_index, text))
            for covered_turn in covered:
                inside.add(covered_turn)

        return {"inside": inside, "text": self._join_blocks(blocks)}

    def _best_note_of_turn(self, turn_index, question_vector):
        """The position of the turn's note closest in meaning to the question, or None if it has no notes."""
        note_positions = self.notes_by_turn.get(turn_index, [])
        best_position = None
        best_similarity = None
        for note_position in note_positions:
            similarity = float(self.note_vectors[note_position] @ question_vector)
            if best_similarity is None or similarity > best_similarity:
                best_similarity = similarity
                best_position = note_position
        return best_position

    # ==================================================================
    # PRIVATE FUNCTIONS: memory text
    # ==================================================================
    def _date_line(self, turn_index):
        """The turn's date line as its memory piece starts ("[9 November 2022]"), or "" if none."""
        first_line = self.pieces[turn_index]["text"].split("\n")[0]
        if first_line.startswith("["):
            return first_line
        return ""

    def _sentences_text(self, turn_index, sentence_positions):
        """A turn written with only some of its sentences, in their original order, under its date.

        Returns:
            str: For example "[9 November 2022]\nNate: I just got a third turtle. ..."
        """
        ordered_positions = sorted(sentence_positions)
        sentences = []
        for sentence_position in ordered_positions:
            sentences.append(self.sentence_texts[sentence_position])
        turn_line = f"{self.turns[turn_index]['speaker']}: {' '.join(sentences)}"

        date_line = self._date_line(turn_index)
        if date_line == "":
            return turn_line
        return date_line + "\n" + turn_line

    def _join_blocks(self, blocks):
        """Put memory blocks in time order and join them into one memory text.

        Args:
            blocks (list of tuple): (turn index, text).

        Returns:
            str: The memory text.
        """
        ordered_blocks = sorted(blocks, key=self._block_turn)
        texts = []
        for turn_index, text in ordered_blocks:
            texts.append(text)
        return "\n\n".join(texts)

    def _block_turn(self, block):
        """The sort key of a memory block (its turn index = its place in time)."""
        return block[0]

    def _adds_nothing(self, piece, inside):
        """True if every turn of the piece is already inside the memory."""
        for covered_turn in piece["covered"]:
            if covered_turn not in inside:
                return False
        return True

    def _normalize_scores(self, candidates):
        """Scale the candidates' scores to 0..1 (best = 1).

        Returns:
            list of float: One value per candidate.
        """
        scores = []
        for turn_index, score in candidates:
            scores.append(score)
        lowest = min(scores)
        highest = max(scores)
        normalized = []
        for score in scores:
            if highest - lowest <= 1e-12:
                normalized.append(1.0)
            else:
                normalized.append((score - lowest) / (highest - lowest))
        return normalized

    # ==================================================================
    # PRIVATE FUNCTIONS: counting
    # ==================================================================
    def _make_empty_line(self, method, packer, budgets):
        """Empty counters for one (method, packer) line."""
        line = {
            "method": method,
            "packer": packer,
            "questions": 0,
            "any_hits": {},
            "all_hits": {},
            "group_questions": {},
            "group_any_hits": {},
            "multi_hop_questions": 0,
            "multi_hop_any_hits": 0,
            "multi_hop_all_hits": 0,
            "answer_questions": {},
            "answer_hits": {},
            "multi_hop_answer_questions": 0,
            "multi_hop_answer_hits": 0,
            "hits_by_question": {},
        }
        for budget in budgets:
            line["any_hits"][budget] = 0
            line["all_hits"][budget] = 0
            line["answer_questions"][budget] = 0
            line["answer_hits"][budget] = 0
        for group_name in AGE_GROUP_NAMES:
            line["group_questions"][group_name] = 0
            line["group_any_hits"][group_name] = 0
        return line

    def _count_question(self, line, question, budget, inside, memory_text):
        """Add one question's result at one budget to a line.

        Args:
            line (dict): The counters of one (method, packer) line.
            question (dict): One of self.questions.
            budget (int): The token budget used.
            inside (set of int): Turn indexes inside the memory.
            memory_text (str): The memory text (for the "answer inside" check).
        """
        # Evidence turns inside the memory (any / all).
        any_inside = False
        all_inside = True
        for evidence_turn in question["evidence"]:
            if evidence_turn in inside:
                any_inside = True
            else:
                all_inside = False

        if any_inside:
            line["any_hits"][budget] += 1
        if all_inside:
            line["all_hits"][budget] += 1

        # The answer's words inside the memory text (None = the answer has no real words).
        answer_inside = self._answer_is_inside(question, memory_text)
        if answer_inside is not None:
            line["answer_questions"][budget] += 1
            if answer_inside:
                line["answer_hits"][budget] += 1

        main_budget = self._main_budget(list(line["any_hits"].keys()))
        if budget != main_budget:
            return

        if question["question_type"] == "multi_hop" and answer_inside is not None:
            line["multi_hop_answer_questions"] += 1
            if answer_inside:
                line["multi_hop_answer_hits"] += 1

        line["questions"] += 1
        line["group_questions"][question["age_group"]] += 1
        if any_inside:
            line["group_any_hits"][question["age_group"]] += 1
        if question["question_type"] == "multi_hop":
            line["multi_hop_questions"] += 1
            if any_inside:
                line["multi_hop_any_hits"] += 1
            if all_inside:
                line["multi_hop_all_hits"] += 1
        line["hits_by_question"][question["question_id"]] = {"any": any_inside, "all": all_inside, "answer": answer_inside}

    def _finish_line(self, line, budgets):
        """Turn a line's counts into percentages, the age gap and the multi-hop rates."""
        line["any"] = {}
        line["all"] = {}
        line["answer"] = {}
        for budget in budgets:
            line["any"][budget] = self._percent(line["any_hits"][budget], line["questions"])
            line["all"][budget] = self._percent(line["all_hits"][budget], line["questions"])
            line["answer"][budget] = self._percent(line["answer_hits"][budget], line["answer_questions"][budget])
        line["multi_hop_answer"] = self._percent(line["multi_hop_answer_hits"], line["multi_hop_answer_questions"])

        line["age_groups"] = {}
        for group_name in AGE_GROUP_NAMES:
            line["age_groups"][group_name] = self._percent(line["group_any_hits"][group_name], line["group_questions"][group_name])

        line["age_gap"] = None
        if line["group_questions"]["oldest third"] > 0 and line["group_questions"]["newest third"] > 0:
            line["age_gap"] = line["age_groups"]["newest third"] - line["age_groups"]["oldest third"]

        line["multi_hop_any"] = self._percent(line["multi_hop_any_hits"], line["multi_hop_questions"])
        line["multi_hop_all"] = self._percent(line["multi_hop_all_hits"], line["multi_hop_questions"])

    def _answer_words(self, answer_text):
        """The real words of an answer, cleaned the same way as the memory words.

        Args:
            answer_text (str): For example "Adopted a dog named Max".

        Returns:
            list of str: For example ["adopted", "dog", "named", "max"]. Empty when
                the answer has only small words (for example "Yes").
        """
        answer_words = []
        for word in self._clean_answer_words(answer_text):
            if word in ANSWER_SMALL_WORDS:
                continue
            if word not in answer_words:
                answer_words.append(word)
        return answer_words

    def _clean_answer_words(self, text):
        """Lower-case words and numbers of a text, with a plural "s" removed ("dogs" -> "dog").

        Returns:
            list of str: The cleaned words, in order.
        """
        # Step 1: everything that is not a letter or digit becomes a space.
        characters = []
        for character in text.lower():
            if character.isalnum():
                characters.append(character)
            else:
                characters.append(" ")

        # Step 2: split into words and remove a plural "s" (but keep "class", "is").
        cleaned_words = []
        for word in "".join(characters).split():
            if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
                word = word[:-1]
            cleaned_words.append(word)
        return cleaned_words

    def _answer_is_inside(self, question, memory_text):
        """True if enough of the answer's words appear in the memory text.

        "Enough" = at least config.SEARCH_BENCHMARK_ANSWER_WORD_SHARE of them (1.0 = all).

        Returns:
            bool or None: None when the answer has no real words (the question is left out).
        """
        answer_words = question["answer_words"]
        if len(answer_words) == 0:
            return None

        memory_words = set(self._clean_answer_words(memory_text))
        found = 0
        for answer_word in answer_words:
            if answer_word in memory_words:
                found = found + 1
        share = found / len(answer_words)
        return share >= config.SEARCH_BENCHMARK_ANSWER_WORD_SHARE

    def _leaderboard_order(self, results, main_budget):
        """Line names, best first, by (any + all evidence inside at the main budget) / 2."""
        def leaderboard_key(line_name):
            line = results["lines"][line_name]
            return -(line["any"][main_budget] + line["all"][main_budget]) / 2

        order = list(results["lines"].keys())
        order.sort(key=leaderboard_key)
        return order

    def _main_budget(self, budgets):
        """The budget used for the age groups and multi-hop numbers (config's main budget, or the middle one)."""
        if config.SEARCH_BENCHMARK_MAIN_BUDGET in budgets:
            return config.SEARCH_BENCHMARK_MAIN_BUDGET
        sorted_budgets = sorted(budgets)
        return sorted_budgets[len(sorted_budgets) // 2]

    def _percent(self, part, whole):
        """part / whole in percent (0 when whole is 0)."""
        if whole == 0:
            return 0.0
        return 100.0 * part / whole

    def _format_gap(self, age_gap):
        """'+3.4' or 'n/a'."""
        if age_gap is None:
            return "n/a"
        return f"{age_gap:+.1f}"


# ======================================================================
# Running from the terminal
# ======================================================================
def load_part(conversation_index):
    """Load one LoCoMo development conversation with its search, notes and reworded questions.

    Everything comes from earlier runs (no Groq call, no model): the notes file
    (graph/anytime_search.py --use-notes) and the reworded questions (--mode probe-check).

    Args:
        conversation_index (int): 0 = conv-48, 1 = conv-42, 2 = conv-41.

    Returns:
        dict or None: {"conversation", "search", "probes"}, or None if a file is
            missing (a message says which command makes it).

    Example:
        part = load_part(1)
    """
    conversation = load_split("locomo", "dev")[conversation_index]
    conversation_id = conversation["conversation_id"]

    notes_path = config.GRAPH_RESULTS_FOLDER / f"notes_locomo_conversation{conversation_index}.json"
    probes_path = config.ANYTIME_RESULTS_FOLDER / f"{conversation_id}_reworded_probes.json"
    if not notes_path.exists() or not probes_path.exists():
        print(
            f"{conversation_id}: notes or reworded questions are missing. Make them once with:\n"
            f"    python -m graph.anytime_search --mode probe-check --use-notes --conversation-index {conversation_index}"
        )
        return None

    notes, finished_turn_numbers = NoteExtractor(None, verbose=False).load_notes(notes_path)
    with open(probes_path, "r", encoding="utf-8") as probes_file:
        probes = json.load(probes_file)

    anytime_search = AnytimeSearch(conversation)
    anytime_search.add_notes(notes)

    part = {"conversation": conversation, "search": anytime_search, "probes": probes}
    return part


def show_length_table(separate_results, joined_results, order):
    """Print, for each search, how much any/all evidence drops when the history is joined (longer).

    Args:
        separate_results (dict): {conversation_id: results of that conversation alone}.
        joined_results (dict): Results of the joined history.
        order (list of str): Line names in the order to show (the joined leaderboard order).

    Returns:
        dict: {line name: {conversation_id: {"any_alone", "any_joined", "all_alone", "all_joined"}}}.

    Example:
        show_length_table(separate_results, joined_results, order)
    """
    budgets = joined_results["budgets"]
    main_budget = config.SEARCH_BENCHMARK_MAIN_BUDGET if config.SEARCH_BENCHMARK_MAIN_BUDGET in budgets else sorted(budgets)[len(budgets) // 2]

    print()
    print(f"Length test at {main_budget} tokens: the same questions, each conversation alone vs all joined into one long history")
    header = f"{'Search':<26}{'Packer':<10}{'any alone':>11}{'any joined':>12}{'change':>8}{'all alone':>11}{'all joined':>12}{'change':>8}"
    print(header)
    print("-" * len(header))

    length_table = {}
    for line_name in order[: config.SEARCH_BENCHMARK_ROWS_SHOWN]:
        joined_line = joined_results["lines"][line_name]

        # Alone: the per-question hits of every conversation, put together.
        any_alone = 0
        all_alone = 0
        any_joined = 0
        all_joined = 0
        count = 0
        for conversation_id in separate_results:
            alone_hits = separate_results[conversation_id]["lines"][line_name]["hits_by_question"]
            for question_id in alone_hits:
                joined_hit = joined_line["hits_by_question"].get(question_id)
                if joined_hit is None:
                    continue
                count += 1
                any_alone += alone_hits[question_id]["any"]
                all_alone += alone_hits[question_id]["all"]
                any_joined += joined_hit["any"]
                all_joined += joined_hit["all"]

        if count == 0:
            continue
        rates = {
            "any_alone": 100.0 * any_alone / count,
            "any_joined": 100.0 * any_joined / count,
            "all_alone": 100.0 * all_alone / count,
            "all_joined": 100.0 * all_joined / count,
        }
        length_table[line_name] = rates
        print(
            f"{joined_line['method']:<26}{joined_line['packer']:<10}"
            f"{rates['any_alone']:>10.1f}%{rates['any_joined']:>11.1f}%{rates['any_joined'] - rates['any_alone']:>+8.1f}"
            f"{rates['all_alone']:>10.1f}%{rates['all_joined']:>11.1f}%{rates['all_joined'] - rates['all_alone']:>+8.1f}"
        )
    print("-" * len(header))
    print("change close to 0 = the search does not get worse when the history gets longer.")
    return length_table


def strip_question_hits(results):
    """A copy of results without the per-question hits (to keep the saved file small)."""
    small = {"memory": results["memory"], "number_of_questions": results["number_of_questions"], "budgets": results["budgets"], "lines": {}}
    for line_name in results["lines"]:
        line = dict(results["lines"][line_name])
        line.pop("hits_by_question", None)
        small["lines"][line_name] = line
    return small


def parse_arguments():
    """Read the terminal options (python -m graph.search_benchmark --help shows them)."""
    parser = argparse.ArgumentParser(description="Compare searches (flat RAG, graph RAG, packers) by what fits into a small memory.")
    parser.add_argument("--conversation-indexes", type=int, nargs="+", default=config.SEARCH_BENCHMARK_CONVERSATIONS,
                        help=f"LoCoMo development conversations (0 = conv-48, 1 = conv-42, 2 = conv-41). With 2 or more, "
                             f"they are also joined into one long history. (default: {config.SEARCH_BENCHMARK_CONVERSATIONS})")
    parser.add_argument("--methods", nargs="+", choices=METHOD_CHOICES, default=METHOD_CHOICES,
                        help="Which searches to compare. (default: all of them)")
    parser.add_argument("--packers", nargs="+", choices=PACKER_CHOICES, default=PACKER_CHOICES,
                        help="Which packers to compare. (default: all of them)")
    parser.add_argument("--budgets", type=int, nargs="+", default=config.SEARCH_BENCHMARK_BUDGETS,
                        help=f"Memory token budgets. (default: {config.SEARCH_BENCHMARK_BUDGETS})")
    parser.add_argument("--second-step-seeds", type=int, default=config.SEARCH_BENCHMARK_SECOND_STEP_SEEDS,
                        help=f"all+second_step: how many top turns start a follow-up search. "
                             f"(default: {config.SEARCH_BENCHMARK_SECOND_STEP_SEEDS})")
    parser.add_argument("--second-step-question-share", type=float, default=config.SEARCH_BENCHMARK_SECOND_STEP_QUESTION_SHARE,
                        help=f"all+second_step: share of the question in a follow-up question (the rest is the found note). "
                             f"(default: {config.SEARCH_BENCHMARK_SECOND_STEP_QUESTION_SHARE})")
    parser.add_argument("--second-step-weight", type=float, default=config.SEARCH_BENCHMARK_SECOND_STEP_WEIGHT,
                        help=f"all+second_step: weight of each follow-up list next to the first list (weight 1). "
                             f"(default: {config.SEARCH_BENCHMARK_SECOND_STEP_WEIGHT})")
    parser.add_argument("--skip-joined", action="store_true", help="Do not run the joined history (length test).")
    parser.add_argument("--verbose", action="store_true", help="Print more detail.")
    return parser.parse_args()


def main():
    """Load the conversations, run every search on each alone and joined, print and save the leaderboards."""
    arguments = parse_arguments()
    config.EMBEDDING_MODEL_NAME = config.ANYTIME_EMBEDDING_MODEL_NAME

    # Terminal options override the two-step search defaults from config.py.
    config.SEARCH_BENCHMARK_SECOND_STEP_SEEDS = arguments.second_step_seeds
    config.SEARCH_BENCHMARK_SECOND_STEP_QUESTION_SHARE = arguments.second_step_question_share
    config.SEARCH_BENCHMARK_SECOND_STEP_WEIGHT = arguments.second_step_weight
    if "all+second_step" in arguments.methods:
        print(
            f"Two-step search: {config.SEARCH_BENCHMARK_SECOND_STEP_SEEDS} follow-up searches, "
            f"question share {config.SEARCH_BENCHMARK_SECOND_STEP_QUESTION_SHARE}, "
            f"follow-up weight {config.SEARCH_BENCHMARK_SECOND_STEP_WEIGHT}"
        )

    # Step 1: load the parts (no model: every vector comes from the cache).
    parts = []
    for conversation_index in arguments.conversation_indexes:
        part = load_part(conversation_index)
        if part is None:
            return
        parts.append(part)

    output_folder = config.SEARCH_BENCHMARK_RESULTS_FOLDER
    output_folder.mkdir(parents=True, exist_ok=True)
    saved = {}

    # Step 2: every conversation alone.
    separate_results = {}
    for part in parts:
        benchmark = SearchBenchmark([part], verbose=arguments.verbose)
        results = benchmark.run(arguments.methods, arguments.packers, arguments.budgets)
        benchmark.show_leaderboard(results)
        separate_results[part["conversation"]["conversation_id"]] = results
        saved[benchmark.name] = strip_question_hits(results)

    # Step 3: all joined into one long history (the length test).
    if len(parts) > 1 and not arguments.skip_joined:
        joined_benchmark = SearchBenchmark(parts, verbose=arguments.verbose)
        joined_results = joined_benchmark.run(arguments.methods, arguments.packers, arguments.budgets)
        order = joined_benchmark.show_leaderboard(joined_results)
        saved[joined_benchmark.name] = strip_question_hits(joined_results)
        saved["length_test"] = show_length_table(separate_results, joined_results, order)

    # Step 4: save everything.
    names = []
    for part in parts:
        names.append(part["conversation"]["conversation_id"])
    output_path = output_folder / f"search_benchmark_{'_'.join(names)}.json"
    with open(output_path, "w", encoding="utf-8") as output_file:
        json.dump(saved, output_file, indent=2, ensure_ascii=False, default=str)
    print(f"\nSaved: {config.show_path(output_path)}")


if __name__ == "__main__":
    main()
