"""
Phase 3, Stage 4: searching the graph with Personalized PageRank.

No model calls are made here, so a search is free and fast.

How one search works, step by step:

    1. Starting nodes. The question's words are compared with the names of the
       graph's nodes, in plain code (no model). A node whose words are all in
       the question becomes a starting node.
         Question: "What is the name of Melanie's dog?"
         Starting nodes: "melanie", "dog"
       When no node matches, the search starts from the speakers' nodes
       (the "root" of the conversation), or from the most connected node.
       With start_nodes_by "words_and_meaning" (borrowed idea 4, Stage 5b),
       the node names most similar in MEANING to the question are added too
       (embedding model, text_embedder.py), so a question can enter the graph
       with no shared word:
         Question: "I panic whenever I wake up before sunrise."
         Word match: none. Meaning match: "alarm clocks" (0.38), "exam" (0.31)

    2. Personalized PageRank. Imagine a walker that starts on a starting node
       and moves along the links again and again. A heavier link is chosen more
       often. At every step the walker may also jump back to a starting node
       (with chance 1 - damping). After many steps, the share of time spent on
       each node is that node's score. Nodes close to the question, through
       strong links, get high scores.
         Example: "melanie" and "dog" start; "max" is linked strongly to both,
         so "max" gets a high score even though the question never says "Max".

    3. Note ranking. Every note gets the sum of the scores of the nodes it
       mentions. Notes are kept from the best down, until the note budget
       (about config.SEARCH_NOTES_TOKEN_BUDGET tokens) is full.
         Example: "Melanie adopted a puppy named Max." mentions melanie and max,
         both high, so it comes first.
       Three ways to score (note_scoring, config.SEARCH_NOTE_SCORING):
         "sum"           - add the PageRank scores of all the note's nodes
                           (the first version; on LoCoMo the two speakers are
                           linked to almost everything, so every note naming
                           both of them won, whatever the question was)
         "skip_speakers" - the same, but the speakers' nodes add nothing; they
                           still carry the walk, but a note must win with its
                           topic ("Joanna enjoys writing" scores from "writing")
         "lift"          - each node's PageRank score is divided by its usual
                           score (plain PageRank with no question). A busy node
                           like a speaker is high every time, so its lift is
                           about 1; a node that is high only for THIS question
                           gets a big lift. Notes add up the lifts.

What happens next (choosing which raw turns to open, borrowed idea 1, and the
surrounding-turns window) is done by turn_scorer.py.

How to use it:

    from graph.graph_search import GraphSearch

    graph_search = GraphSearch(graph, verbose=True)
    search_result = graph_search.search("What is the name of Melanie's dog?",
                                        speaker_names=["Caroline", "Melanie"])
    for picked_note in search_result["picked_notes"]:
        print(picked_note["score"], picked_note["text"])

Public functions (call these from other files):
    search(question_text, speaker_names)

Private functions (start with "_"): small steps used inside the class. They can
still be called directly from graph/test.py to test one step at a time.

With verbose=True, every function prints what it received and what it returned.
"""

import re

import networkx
from tqdm import tqdm

import config


# ------------------------------------------------------------------
# Word cleaning, shared with flat_search.py
# ------------------------------------------------------------------
# Both searches clean words with exactly these rules, so the Stage 5
# comparison (keyword search against graph search) is fair.
def simple_stem(word):
    """Cut common endings so different forms of a word match ("dogs" -> "dog").

    This is a deliberately simple rule list (no library), so it is easy to
    read and change. It is not perfect ("running" -> "runn"), but the same
    rule is used on both sides, so a word still matches itself.

    Args:
        word (str): One word in small letters.

    Returns:
        str: The shorter form of the word.

    Example:
        simple_stem("melanie's")  # -> "melanie"
        simple_stem("classes")    # -> "class"
        simple_stem("painting")   # -> "paint"
    """
    # Owner form: "melanie's" -> "melanie".
    if word.endswith("'s"):
        word = word[:-2]
    word = word.replace("'", "")

    # Short words stay as they are ("is", "bus").
    if len(word) <= 3:
        return word

    # Plurals.
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("sses") or word.endswith("shes") or word.endswith("ches") or word.endswith("xes"):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]

    # Verb endings.
    if word.endswith("ing") and len(word) > 5:
        return word[:-3]
    if word.endswith("ed") and len(word) > 4:
        return word[:-2]

    return word


def clean_words(text, keep_repeats=False):
    """Split a text into simple, comparable words: small letters, no stop words, simple word stems.

    The same cleaning is used for the question, the node names and (in
    flat_search.py) the note texts, so "Melanie's dogs" and "melanie dog"
    give the same words.

    Args:
        text (str): Any text.
        keep_repeats (bool): False = each word once (for matching nodes).
            True = keep every word (for counting words in the keyword search).
            Default: False.

    Returns:
        list of str: The cleaned words, in order.

    Example:
        clean_words("What did Melanie's kids paint?")  # -> ["melanie", "kid", "paint"]
    """
    # Small letters; keep only letters, digits and apostrophes.
    small_text = str(text).lower()
    raw_words = re.findall(r"[a-z0-9']+", small_text)

    cleaned_words = []
    for raw_word in raw_words:
        word_stem = simple_stem(raw_word)

        # Skip empty words and stop words ("what", "the", ...).
        if word_stem == "":
            continue
        if word_stem in config.SEARCH_STOP_WORDS:
            continue

        # Skip repeats, unless they are wanted.
        if not keep_repeats and word_stem in cleaned_words:
            continue

        cleaned_words.append(word_stem)

    return cleaned_words


# The three ways of scoring notes (see the top of this file).
NOTE_SCORING_CHOICES = ["sum", "skip_speakers", "lift"]

# The two ways of spreading score from the starting nodes:
#   "pagerank" - Personalized PageRank: the score keeps flowing along the links,
#                round after round, until it settles (reaches far nodes too)
#   "one_step" - the score moves along the links ONCE: only the starting nodes
#                and their direct neighbours get a score (a simpler graph
#                search, used as a rung of the Stage 5 comparison ladder)
SPREAD_CHOICES = ["pagerank", "one_step"]

# The two ways of finding starting nodes:
#   "words"             - a node starts when its words are in the question (Stage 4)
#   "words_and_meaning" - the same, plus the node names most similar in meaning
#                         to the question (config.MEANING_START_NODES of them,
#                         each at least config.MEANING_START_MINIMUM_SIMILARITY)
START_NODES_BY_CHOICES = ["words", "words_and_meaning"]


class GraphSearch:
    """Finds the notes that best answer a question, by Personalized PageRank over the graph.

    The graph is the dictionary made by GraphBuilder (graph_builder.py). It is
    turned into a networkx graph once, when the class is made, and reused for
    every question.

    Attributes:
        graph (dict): The graph from GraphBuilder (nodes, links, notes).
        verbose (bool): If True, every function prints what it received and returned.
        damping (float): Chance that the walker keeps walking at each step
            (1 - damping = chance it jumps back to a starting node).
        use_link_weights (bool): True = heavier links pass on more score.
            False = every link counts the same (the "unweighted graph" rung of
            the Stage 5 comparison).
        notes_token_budget (int): About how many tokens of notes are kept.
        minimum_match_share (float): Share of a node's words that must be in the
            question for the node to become a starting node (1.0 = all words).
        note_scoring (str): "sum", "skip_speakers" or "lift".
        spread (str): "pagerank" or "one_step".
        usual_node_scores (dict or None): Plain PageRank of every node (for "lift").
        networkx_graph (networkx.Graph): The same graph, in networkx form.
        node_word_lists (dict): For each node key, its cleaned words.
        notes_by_id (dict): Every note of the graph, by note id.

    Example:
        graph_search = GraphSearch(graph)
        search_result = graph_search.search("Where did Caroline move from?", ["Caroline", "Melanie"])
    """

    def __init__(
        self,
        graph,
        verbose=False,
        damping=config.SEARCH_PAGERANK_DAMPING,
        use_link_weights=config.SEARCH_USE_LINK_WEIGHTS,
        notes_token_budget=config.SEARCH_NOTES_TOKEN_BUDGET,
        minimum_match_share=config.SEARCH_MINIMUM_MATCH_SHARE,
        note_scoring=config.SEARCH_NOTE_SCORING,
        spread="pagerank",
        start_nodes_by="words",
    ):
        """Get the search ready: build the networkx graph and clean every node name once.

        Args:
            graph (dict): The graph from GraphBuilder.build_graph (or load_graph).
                Needs the keys "nodes", "links" and "notes".
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            damping (float): Chance of walking on at each step, between 0 and 1
                (not 0 and not 1). Default: config.SEARCH_PAGERANK_DAMPING (0.85).
            use_link_weights (bool): True = use the link weights; False = all links
                equal. Default: config.SEARCH_USE_LINK_WEIGHTS (True).
            notes_token_budget (int): About how many tokens of notes to keep, more
                than 0. Default: config.SEARCH_NOTES_TOKEN_BUDGET.
            minimum_match_share (float): From more than 0 up to 1. Default:
                config.SEARCH_MINIMUM_MATCH_SHARE (1.0 = every word of the node
                name must be in the question).
            note_scoring (str): "sum", "skip_speakers" or "lift" (see the top of
                this file). Default: config.SEARCH_NOTE_SCORING.
            spread (str): "pagerank" or "one_step" (see SPREAD_CHOICES).
                Default: "pagerank".
            start_nodes_by (str): "words" or "words_and_meaning" (see
                START_NODES_BY_CHOICES). Default: "words".

        Returns:
            None.

        Raises:
            ValueError: If damping, notes_token_budget or minimum_match_share is
                outside its allowed range, or note_scoring, spread or
                start_nodes_by is unknown.

        Example:
            graph_search = GraphSearch(graph, verbose=True, use_link_weights=False)
        """
        if damping <= 0 or damping >= 1:
            raise ValueError(f"damping must be between 0 and 1 (not equal to either), not {damping}")
        if notes_token_budget <= 0:
            raise ValueError(f"notes_token_budget must be more than 0, not {notes_token_budget}")
        if minimum_match_share <= 0 or minimum_match_share > 1:
            raise ValueError(f"minimum_match_share must be more than 0 and at most 1, not {minimum_match_share}")
        if note_scoring not in NOTE_SCORING_CHOICES:
            raise ValueError(f"note_scoring must be one of {NOTE_SCORING_CHOICES}, not '{note_scoring}'")
        if spread not in SPREAD_CHOICES:
            raise ValueError(f"spread must be one of {SPREAD_CHOICES}, not '{spread}'")
        if start_nodes_by not in START_NODES_BY_CHOICES:
            raise ValueError(f"start_nodes_by must be one of {START_NODES_BY_CHOICES}, not '{start_nodes_by}'")

        self.graph = graph
        self.verbose = verbose
        self.damping = damping
        self.use_link_weights = use_link_weights
        self.notes_token_budget = notes_token_budget
        self.minimum_match_share = minimum_match_share
        self.note_scoring = note_scoring
        self.spread = spread
        self.start_nodes_by = start_nodes_by

        # Every note, by its id, so a node's note ids lead straight to the notes.
        self.notes_by_id = {}
        for note in graph["notes"]:
            self.notes_by_id[note["note_id"]] = note

        # The cleaned words of every node name, made once and reused for every question.
        self.node_word_lists = {}
        for node_key in graph["nodes"]:
            self.node_word_lists[node_key] = self._clean_words(node_key)

        # The networkx form of the graph, made once.
        self.networkx_graph = self._build_networkx_graph()

        # The usual score of every node (plain PageRank, no question). Needed
        # only for note_scoring "lift"; made once, the first time it is used.
        self.usual_node_scores = None

        # Meaning-based starting nodes: every node name's meaning vector, made
        # once (from the embedding cache after the first time).
        self.text_embedder = None
        self.node_keys_in_order = []
        self.node_vectors = []
        if start_nodes_by == "words_and_meaning":
            self._prepare_node_vectors()

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def search(self, question_text, speaker_names=None, extra_start_nodes=None):
        """Search the graph for one question: starting nodes -> PageRank -> best notes.

        Steps (each one is a private function below):
            1. _find_start_nodes      - question words -> starting nodes
               _fallback_start_nodes  - only when nothing matched
            2. _run_pagerank          - a score for every node
               (or _spread_one_step, with spread "one_step")
               _compute_lift          - only with note_scoring "lift"
               _find_speaker_node_keys - only with note_scoring "skip_speakers"
            3. _score_notes           - a score for every note
            4. _pick_notes_within_budget - the best notes, until the budget is full

        Args:
            question_text (str): The question, for example "What is Melanie's dog called?".
            speaker_names (list of str or None): The people talking in the
                conversation, used only when no node matches the question.
                None = no speakers known.
            extra_start_nodes (dict or None): More starting nodes, {node key:
                weight}, added to the question's own (hybrid_search.py gives the
                nodes of the keyword search's best notes here). A node in both
                keeps the higher weight. None = only the question's nodes.

        Returns:
            dict: With the keys
                question         - the question text
                note_scoring     - "sum", "skip_speakers" or "lift"
                spread           - "pagerank" or "one_step"
                skipped_node_keys - nodes that added nothing to note scores
                                   (the speakers, with "skip_speakers")
                start_nodes      - {node key: starting weight}
                used_fallback    - True if no node matched the question
                top_nodes        - [(node key, score), ...] the best nodes,
                                   config.SEARCH_TRACE_TOP_NODES of them
                                   (lift values with "lift", else PageRank)
                path_node_scores - {node key: score} for every node on the
                                   search path (starting nodes, best nodes and
                                   the nodes of the picked notes)
                picked_notes     - the kept notes, best first; each is a copy of
                                   the note with an added "score" and "rank"
                picked_tokens    - about how many tokens the kept notes take

        Example:
            search_result = graph_search.search("What is Melanie's dog called?", ["Caroline", "Melanie"])
            # search_result["start_nodes"]           -> {"melanie": 1.0, "dog": 1.0}
            # search_result["picked_notes"][0]["text"] -> "Melanie adopted a puppy named Max."
        """
        self._print("search", f"received question: {question_text}")

        # Step 1: where the walk starts (words, and meaning if switched on).
        start_nodes = self._find_start_nodes(question_text)
        if self.start_nodes_by == "words_and_meaning":
            meaning_start_nodes = self._find_meaning_start_nodes(question_text)
            for node_key in meaning_start_nodes:
                meaning_weight = meaning_start_nodes[node_key]
                if node_key not in start_nodes or start_nodes[node_key] < meaning_weight:
                    start_nodes[node_key] = meaning_weight

        # Extra starting nodes (hybrid search), keeping the higher weight.
        if extra_start_nodes is not None:
            for node_key in extra_start_nodes:
                if node_key not in self.graph["nodes"]:
                    continue
                extra_weight = extra_start_nodes[node_key]
                if node_key not in start_nodes or start_nodes[node_key] < extra_weight:
                    start_nodes[node_key] = extra_weight
        used_fallback = False
        if len(start_nodes) == 0:
            start_nodes = self._fallback_start_nodes(speaker_names)
            used_fallback = True

        # Step 2: a score for every node.
        if self.spread == "pagerank":
            node_scores = self._run_pagerank(start_nodes)
        else:
            node_scores = self._spread_one_step(start_nodes)

        # With "lift", each score is compared with the node's usual score.
        if self.note_scoring == "lift":
            node_scores = self._compute_lift(node_scores)

        # With "skip_speakers", the speakers' nodes add nothing to a note's score.
        skipped_node_keys = []
        if self.note_scoring == "skip_speakers":
            skipped_node_keys = self._find_speaker_node_keys(speaker_names)

        # Step 3: a score for every note.
        scored_notes = self._score_notes(node_scores, skipped_node_keys)

        # Step 4: keep the best notes until the budget is full.
        picked_notes, picked_tokens = self._pick_notes_within_budget(scored_notes)

        # The best nodes, for the trace file.
        sorted_node_keys = sorted(node_scores, key=lambda node_key: node_scores[node_key], reverse=True)
        top_nodes = []
        for node_key in sorted_node_keys[:config.SEARCH_TRACE_TOP_NODES]:
            top_nodes.append((node_key, node_scores[node_key]))

        # The scores of every node on the search path (starting nodes, best
        # nodes and the nodes of the picked notes), for the answer-path picture.
        path_node_scores = self._collect_path_node_scores(node_scores, start_nodes, top_nodes, picked_notes)

        search_result = {
            "question": question_text,
            "note_scoring": self.note_scoring,
            "spread": self.spread,
            "skipped_node_keys": skipped_node_keys,
            "start_nodes": start_nodes,
            "used_fallback": used_fallback,
            "top_nodes": top_nodes,
            "path_node_scores": path_node_scores,
            "picked_notes": picked_notes,
            "picked_tokens": picked_tokens,
        }
        self._print("search", f"returned {len(picked_notes)} notes (about {picked_tokens} tokens)")
        return search_result

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _build_networkx_graph(self):
        """Turn the graph dictionary into a networkx graph (nodes and weighted links).

        Every node is added, even nodes without links, so every note can get a score.

        Args:
            None. Uses self.graph and self.use_link_weights.

        Returns:
            networkx.Graph: One node per node key; one edge per link, with the
                attribute "weight" (the link weight, or 1.0 when link weights
                are switched off).

        Example:
            networkx_graph = self._build_networkx_graph()
            # networkx_graph["max"]["melanie"]["weight"] -> 1.95
        """
        networkx_graph = networkx.Graph()

        # Every node, linked or not.
        for node_key in self.graph["nodes"]:
            networkx_graph.add_node(node_key)

        # Every link, with its weight (or 1.0 for the unweighted version).
        for link in self.graph["links"]:
            link_weight = 1.0
            if self.use_link_weights:
                link_weight = link["weight"]

            # A link with no weight left (fully faded) cannot pass on any score.
            if link_weight <= 0:
                continue

            networkx_graph.add_edge(link["node_a"], link["node_b"], weight=link_weight)

        self._print(
            "_build_networkx_graph",
            f"{networkx_graph.number_of_nodes()} nodes, {networkx_graph.number_of_edges()} links "
            f"(link weights {'on' if self.use_link_weights else 'off'})",
        )
        return networkx_graph

    def _clean_words(self, text):
        """Split a text into simple, comparable words (see the module function clean_words).

        Args:
            text (str): Any text, for example a question or a node name.

        Returns:
            list of str: The cleaned words, in order, without repeats.

        Example:
            self._clean_words("What did Melanie's kids paint?")
            # -> ["melanie", "kid", "paint"]
        """
        return clean_words(text)

    def _find_start_nodes(self, question_text):
        """Find the nodes the question talks about, by comparing words (no model).

        A node matches when at least minimum_match_share of its words are in the
        question. Its starting weight is that share (1.0 = every word matched).

        Args:
            question_text (str): The question.

        Returns:
            dict: {node key: starting weight}. Empty if no node matched.

        Example:
            self._find_start_nodes("When did Caroline go to the LGBTQ support group?")
            # -> {"caroline": 1.0, "lgbtq support group": 1.0, "support group": 1.0}
        """
        question_words = self._clean_words(question_text)

        start_nodes = {}
        for node_key in self.node_word_lists:
            node_words = self.node_word_lists[node_key]

            # A node made only of stop words ("it", "the one") cannot match.
            if len(node_words) == 0:
                continue

            # Share of the node's words found in the question.
            number_found = 0
            for node_word in node_words:
                if node_word in question_words:
                    number_found = number_found + 1
            match_share = number_found / len(node_words)

            if match_share >= self.minimum_match_share:
                start_nodes[node_key] = round(match_share, 4)

        self._print("_find_start_nodes", f"question words {question_words} -> start nodes {start_nodes}")
        return start_nodes

    def _prepare_node_vectors(self):
        """Turn every node name into a meaning vector, once (for meaning-based starting nodes).

        Args:
            None. Uses self.graph["nodes"].

        Returns:
            None. Sets self.text_embedder, self.node_keys_in_order and self.node_vectors.
        """
        # Imported here so the word-only search never needs the embedding library.
        from graph.text_embedder import get_text_embedder

        self.text_embedder = get_text_embedder()
        self.node_keys_in_order = list(self.graph["nodes"].keys())
        self.node_vectors = self.text_embedder.embed_texts(self.node_keys_in_order)
        self._print("_prepare_node_vectors", f"{len(self.node_vectors)} node names turned into vectors")

    def _find_meaning_start_nodes(self, question_text):
        """Find the node names most similar in meaning to the question (borrowed idea 4).

        Keeps at most config.MEANING_START_NODES nodes, each with a similarity of
        at least config.MEANING_START_MINIMUM_SIMILARITY. The starting weight is
        the similarity (always below 1, so an exact word match weighs more).

        Args:
            question_text (str): The question.

        Returns:
            dict: {node key: starting weight}. Can be empty.

        Example:
            self._find_meaning_start_nodes("I panic when I wake before sunrise.")
            # -> {"alarm clocks": 0.38, "exam": 0.31}
        """
        question_vector = self.text_embedder.embed_text(question_text)

        # Similarity of every node name to the question.
        scored_nodes = []
        for node_key, node_vector in zip(self.node_keys_in_order, self.node_vectors):
            node_similarity = self.text_embedder.similarity(question_vector, node_vector)
            if node_similarity >= config.MEANING_START_MINIMUM_SIMILARITY:
                scored_nodes.append((node_key, node_similarity))

        # The most similar first; keep the first few.
        scored_nodes.sort(key=lambda scored_node: scored_node[1], reverse=True)
        scored_nodes = scored_nodes[:config.MEANING_START_NODES]

        meaning_start_nodes = {}
        for node_key, node_similarity in scored_nodes:
            meaning_start_nodes[node_key] = round(node_similarity, 4)

        self._print("_find_meaning_start_nodes", f"meaning start nodes {meaning_start_nodes}")
        return meaning_start_nodes

    def _fallback_start_nodes(self, speaker_names):
        """Choose starting nodes when no node matched the question: the speakers, else the most connected node.

        The speakers are the "root" of a conversation: almost everything links
        back to them.

        Args:
            speaker_names (list of str or None): The people in the conversation.

        Returns:
            dict: {node key: 1.0}. Empty only if the graph has no nodes at all.

        Example:
            self._fallback_start_nodes(["Caroline", "Melanie"])
            # -> {"caroline": 1.0, "melanie": 1.0}
        """
        start_nodes = {}

        # First choice: the speakers' own nodes.
        if speaker_names is not None:
            for speaker_name in speaker_names:
                node_key = " ".join(str(speaker_name).split()).lower()
                if node_key in self.graph["nodes"]:
                    start_nodes[node_key] = 1.0

        # Second choice: the node with the most links.
        if len(start_nodes) == 0 and self.networkx_graph.number_of_nodes() > 0:
            most_connected_key = None
            most_links = -1
            for node_key in self.networkx_graph.nodes:
                number_of_links = self.networkx_graph.degree(node_key)
                if number_of_links > most_links:
                    most_links = number_of_links
                    most_connected_key = node_key
            start_nodes[most_connected_key] = 1.0

        self._print("_fallback_start_nodes", f"no node matched; starting from {start_nodes}")
        return start_nodes

    def _run_pagerank(self, start_nodes):
        """Spread score from the starting nodes along the links (Personalized PageRank).

        Args:
            start_nodes (dict): {node key: starting weight}, from
                _find_start_nodes or _fallback_start_nodes.

        Returns:
            dict: {node key: score} for every node. The scores add up to 1.
                Empty if the graph has no nodes.

        Example:
            node_scores = self._run_pagerank({"melanie": 1.0, "dog": 1.0})
            # node_scores["max"] -> 0.08 (high: strongly linked to both)
        """
        if self.networkx_graph.number_of_nodes() == 0 or len(start_nodes) == 0:
            self._print("_run_pagerank", "nothing to rank (no nodes or no starting nodes)")
            return {}

        # Where the walker jumps back to: only the starting nodes, by their weights.
        jump_back_weights = {}
        for node_key in self.networkx_graph.nodes:
            jump_back_weights[node_key] = start_nodes.get(node_key, 0.0)

        node_scores = networkx.pagerank(
            self.networkx_graph,
            alpha=self.damping,
            personalization=jump_back_weights,
            weight="weight",
        )

        # Show the five best nodes when verbose.
        sorted_node_keys = sorted(node_scores, key=lambda node_key: node_scores[node_key], reverse=True)
        best_texts = []
        for node_key in sorted_node_keys[:5]:
            best_texts.append(f"{node_key} ({node_scores[node_key]:.3f})")
        self._print("_run_pagerank", f"best nodes: {', '.join(best_texts)}")
        return node_scores

    def _spread_one_step(self, start_nodes):
        """Move score from the starting nodes along their links ONCE (no repeated rounds).

        Same rule as one round of PageRank, starting with all the score on the
        starting nodes:
            score of a node = 0.15 x (its share of the starting weight)
                            + 0.85 x sum over its neighbours that are starting nodes of
                              [ neighbour's share x link weight / neighbour's total link weight ]
        (0.85 is the damping.) Only the starting nodes and their direct
        neighbours get a score; everything further away gets 0.

        Args:
            start_nodes (dict): {node key: starting weight}.

        Returns:
            dict: {node key: score} for every node (most are 0).

        Example:
            self._spread_one_step({"melanie": 1.0})
            # -> {"melanie": 0.15, "max": 0.57, "beach": 0.28, "caroline": 0.0, ...}
        """
        node_scores = {}
        for node_key in self.networkx_graph.nodes:
            node_scores[node_key] = 0.0

        # Each starting node's share of the starting weight (the shares add up to 1).
        total_start_weight = 0.0
        for node_key in start_nodes:
            total_start_weight = total_start_weight + start_nodes[node_key]
        if total_start_weight <= 0:
            return node_scores

        for start_key in start_nodes:
            if start_key not in node_scores:
                continue
            start_share = start_nodes[start_key] / total_start_weight

            # The part that stays (the "jump back" part).
            node_scores[start_key] = node_scores[start_key] + (1 - self.damping) * start_share

            # The part that moves to the neighbours, by link weight.
            total_link_weight = 0.0
            for neighbour_key in self.networkx_graph.neighbors(start_key):
                total_link_weight = total_link_weight + self.networkx_graph[start_key][neighbour_key]["weight"]
            if total_link_weight <= 0:
                continue

            for neighbour_key in self.networkx_graph.neighbors(start_key):
                link_weight = self.networkx_graph[start_key][neighbour_key]["weight"]
                moved_score = self.damping * start_share * link_weight / total_link_weight
                node_scores[neighbour_key] = node_scores[neighbour_key] + moved_score

        self._print("_spread_one_step", f"{sum(1 for key in node_scores if node_scores[key] > 0)} nodes got a score")
        return node_scores

    def _score_notes(self, node_scores, skipped_node_keys=None):
        """Give every note the sum of the scores of the nodes it mentions, best first.

        Args:
            node_scores (dict): {node key: score} from _run_pagerank (or _compute_lift).
            skipped_node_keys (list of str or None): Nodes that add nothing to a
                note's score (the speakers, with "skip_speakers"). None = none.

        Returns:
            list of dict: Every note with a score above 0, best first. Each is a
                copy of the note with an added "score" key.

        Example:
            scored_notes = self._score_notes(node_scores)
            # scored_notes[0]["score"] -> 0.21
        """
        if skipped_node_keys is None:
            skipped_node_keys = []

        scored_notes = []
        for note in self.graph["notes"]:

            # Add up the scores of this note's nodes (each node once).
            note_score = 0.0
            counted_node_keys = []
            for mention in note["mentions"]:
                node_key = " ".join(str(mention).split()).lower()
                if node_key in counted_node_keys:
                    continue
                if node_key in skipped_node_keys:
                    continue
                counted_node_keys.append(node_key)
                note_score = note_score + node_scores.get(node_key, 0.0)

            if note_score <= 0:
                continue

            scored_note = dict(note)
            scored_note["score"] = note_score
            scored_notes.append(scored_note)

        # Best first. Equal scores: the newer turn first.
        scored_notes.sort(key=lambda scored_note: (scored_note["score"], scored_note["turn_number"]), reverse=True)

        self._print("_score_notes", f"{len(scored_notes)} notes have a score above 0")
        return scored_notes

    def _find_speaker_node_keys(self, speaker_names):
        """Find the node keys of the speakers (for note_scoring "skip_speakers").

        Args:
            speaker_names (list of str or None): The people in the conversation.

        Returns:
            list of str: The speakers' node keys that exist in the graph.

        Example:
            self._find_speaker_node_keys(["Joanna", "Nate"])  # -> ["joanna", "nate"]
        """
        speaker_node_keys = []
        if speaker_names is None:
            return speaker_node_keys

        for speaker_name in speaker_names:
            node_key = " ".join(str(speaker_name).split()).lower()
            if node_key in self.graph["nodes"] and node_key not in speaker_node_keys:
                speaker_node_keys.append(node_key)

        self._print("_find_speaker_node_keys", f"speakers left out of note scores: {speaker_node_keys}")
        return speaker_node_keys

    def _compute_usual_node_scores(self):
        """Plain PageRank with no question: how often the walker visits each node anyway.

        Busy nodes (the speakers) get a high usual score. Made once and reused.

        Args:
            None. Uses self.networkx_graph, self.damping.

        Returns:
            dict: {node key: usual score}. The scores add up to 1.

        Example:
            usual_node_scores = self._compute_usual_node_scores()
            # usual_node_scores["joanna"] -> 0.19 (high: linked to almost everything)
        """
        usual_node_scores = networkx.pagerank(self.networkx_graph, alpha=self.damping, weight="weight")
        self._print("_compute_usual_node_scores", f"usual scores made for {len(usual_node_scores)} nodes")
        return usual_node_scores

    def _compute_lift(self, node_scores):
        """Turn PageRank scores into lift: this question's score / the node's usual score.

        A lift of 1 means "as busy as always"; 5 means "five times more than usual,
        so it matters for this question".
            Example: joanna 0.23 now, 0.20 usually  -> lift 1.15 (always busy)
                     hobbies 0.075 now, 0.002 usually -> lift 37.5 (this question)

        Args:
            node_scores (dict): {node key: score} from _run_pagerank.

        Returns:
            dict: {node key: lift}. A node with a usual score of 0 gets lift 0.

        Example:
            lift_scores = self._compute_lift(node_scores)
        """
        # The usual scores are made only once.
        if self.usual_node_scores is None:
            self.usual_node_scores = self._compute_usual_node_scores()

        lift_scores = {}
        for node_key in node_scores:
            usual_score = self.usual_node_scores.get(node_key, 0.0)
            if usual_score <= 0:
                lift_scores[node_key] = 0.0
            else:
                lift_scores[node_key] = node_scores[node_key] / usual_score

        # Show the five highest lifts when verbose.
        sorted_node_keys = sorted(lift_scores, key=lambda node_key: lift_scores[node_key], reverse=True)
        best_texts = []
        for node_key in sorted_node_keys[:5]:
            best_texts.append(f"{node_key} ({lift_scores[node_key]:.2f})")
        self._print("_compute_lift", f"highest lifts: {', '.join(best_texts)}")
        return lift_scores

    def _pick_notes_within_budget(self, scored_notes):
        """Keep the best notes, one by one, until the note budget is full.

        Args:
            scored_notes (list of dict): From _score_notes, best first.

        Returns:
            tuple: (picked_notes, picked_tokens)
                picked_notes (list of dict): the kept notes, best first, each with
                    an added "rank" (1 = best).
                picked_tokens (int): about how many tokens they take.

        Example:
            picked_notes, picked_tokens = self._pick_notes_within_budget(scored_notes)
            # len(picked_notes) -> 18, picked_tokens -> 492
        """
        picked_notes = []
        picked_tokens = 0

        for scored_note in scored_notes:
            note_tokens = self._estimate_tokens(scored_note["text"])

            # Stop when the next note does not fit any more.
            if picked_tokens + note_tokens > self.notes_token_budget:
                break

            picked_note = dict(scored_note)
            picked_note["rank"] = len(picked_notes) + 1
            picked_notes.append(picked_note)
            picked_tokens = picked_tokens + note_tokens

        self._print("_pick_notes_within_budget", f"kept {len(picked_notes)} of {len(scored_notes)} notes ({picked_tokens} tokens)")
        return picked_notes, picked_tokens

    def _collect_path_node_scores(self, node_scores, start_nodes, top_nodes, picked_notes):
        """Collect the scores of every node on the search path (used by the answer-path picture).

        The path nodes are: the starting nodes, the best nodes after PageRank,
        and every node that a picked note mentions.

        Args:
            node_scores (dict): {node key: score} from _run_pagerank.
            start_nodes (dict): {node key: starting weight}.
            top_nodes (list of tuple): [(node key, score), ...] the best nodes.
            picked_notes (list of dict): The kept notes.

        Returns:
            dict: {node key: score}, rounded to 6 digits.

        Example:
            self._collect_path_node_scores(node_scores, {"dog": 1.0}, [("max", 0.3)], picked_notes)
            # -> {"dog": 0.21, "max": 0.3, "melanie": 0.18}
        """
        path_node_keys = []

        # The starting nodes.
        for node_key in start_nodes:
            if node_key not in path_node_keys:
                path_node_keys.append(node_key)

        # The best nodes.
        for node_key, node_score in top_nodes:
            if node_key not in path_node_keys:
                path_node_keys.append(node_key)

        # The nodes of the picked notes.
        for picked_note in picked_notes:
            for mention in picked_note["mentions"]:
                node_key = " ".join(str(mention).split()).lower()
                if node_key in self.graph["nodes"] and node_key not in path_node_keys:
                    path_node_keys.append(node_key)

        path_node_scores = {}
        for node_key in path_node_keys:
            path_node_scores[node_key] = round(node_scores.get(node_key, 0.0), 6)

        self._print("_collect_path_node_scores", f"{len(path_node_scores)} nodes on the search path")
        return path_node_scores

    def _estimate_tokens(self, text):
        """Estimate how many tokens a text takes: about 4 characters per token, plus 1.

        Args:
            text (str): Any text.

        Returns:
            int: The estimate (at least 1).

        Example:
            self._estimate_tokens("Melanie adopted a puppy named Max.")  # -> 9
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
            self._print("_run_pagerank", "best nodes: max (0.081)")
            # prints:  [GraphSearch._run_pagerank] best nodes: max (0.081)
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[GraphSearch.{function_name}] {message}")
