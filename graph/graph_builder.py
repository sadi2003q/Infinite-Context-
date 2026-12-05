"""
Phase 3, Stage 3: building the graph.

The notes from Stages 1 and 2 are turned into a weighted graph. No model calls
are made here, so this step is free and fast.

    - A node is one thing that notes mention: a person, pet, place or thing.
    - A link joins two things that are mentioned in the SAME note.
    - A link's weight says how strong the connection is:
        * every note that mentions both things adds to the weight,
        * an older note adds less than a newer one (the weight fades with age),
        * a note marked OLD in Stage 2 adds less again.

Example (two notes):
    turn2_note1: "Melanie adopted a puppy named Max."   mentions Melanie, Max
    turn8_note1: "Melanie walks Max every morning."     mentions Melanie, Max
gives two nodes (Melanie, Max) and one link Melanie -- Max with 2 notes,
so its weight is close to 2 (a little less if the notes are old).

A turn with several notes is no problem: the builder works note by note. Two
things from the same turn but from DIFFERENT notes get no link.

How the weight is counted (config.LINK_WEIGHT_COUNTS):
    "notes" - every note adds to the weight (the plan's rule; default)
    "turns" - several notes from the same turn add only once, so one long
              turn cannot make a link look more important than it is

How to use it:

    from graph.graph_builder import GraphBuilder

    graph_builder = GraphBuilder(verbose=True)
    graph = graph_builder.build_graph(checked_notes)
    graph_builder.save_graph(graph, "results/graph/graph_sample.json")
    summary = graph_builder.summarize_graph(graph)

Public functions (call these from other files):
    build_graph(notes)
    summarize_graph(graph, number_of_top_items)
    save_graph(graph, save_path) and load_graph(save_path)

Private functions (start with "_"): small steps used inside the class. They can
still be called directly from graph/test.py to test one step at a time.

With verbose=True, every function prints what it received and what it returned.
"""

import json
import re
from datetime import datetime
from pathlib import Path

from tqdm import tqdm

import config


# ------------------------------------------------------------------
# Date formats found in the benchmarks
# ------------------------------------------------------------------
# The session dates are written differently in each benchmark:
#     LoCoMo       "1:56 pm on 8 May, 2023"   (the part after " on " is used)
#     sample chat  "8 May, 2023"
#     LongMemEval  "2023/05/20 (Sat) 02:21"   (the day name in brackets is removed)
# Each format below is tried in order until one works.
DATE_FORMATS = [
    "%d %B, %Y",        # 8 May, 2023
    "%d %B %Y",         # 8 May 2023
    "%B %d, %Y",        # May 8, 2023
    "%d %b, %Y",        # 8 Jun, 2023
    "%d %b %Y",         # 8 Jun 2023
    "%Y/%m/%d %H:%M",   # 2023/05/20 02:21
    "%Y/%m/%d",         # 2023/05/20
    "%Y-%m-%d",         # 2023-05-20
]


class GraphBuilder:
    """Turns checked notes into a weighted graph of things and their links.

    The graph is a plain Python dictionary, so it can be saved as JSON and read
    back by the search in Stage 4:

        {
          "settings": {...},              the settings used to build it
          "reference_date": "2023-06-20", the newest note date ("today" for fading)
          "nodes": {
              "max": {"name": "Max", "note_ids": [...], "turn_numbers": [...]},
              ...
          },
          "links": [
              {"node_a": "max", "node_b": "melanie",
               "name_a": "Max", "name_b": "Melanie",
               "weight": 1.95, "note_count": 2,
               "note_ids": [...], "turn_numbers": [...],
               "only_old_notes": False,
               "label": None, "label_from": None, "label_to": None},
              ...
          ],
          "notes": [...]                  the notes used, so Stage 4 can go from
                                          a node to its notes and their raw turns
        }

    Node keys are the names in small letters with single spaces ("macbook air"),
    so "MacBook Air" and "Macbook air" become ONE node. The "name" keeps the
    first spelling seen, for printing.

    The "label", "label_from" and "label_to" of every link stay None here.
    Borrowed idea 3 (relation labels, for example Melanie -> "owns" -> Max) fills
    them in later, in relation_labeler.py.

    Attributes:
        verbose (bool): If True, every function prints what it received and returned.
        link_weight_counts (str): "notes" or "turns" (see the top of this file).
        fade_half_life_days (float): After this many days a note adds only half as
            much to a link. 0 = no fading.
        old_note_factor (float): How much a note marked OLD adds, compared with a
            current note. 0 = OLD notes are left out of the graph completely.

    Example:
        graph_builder = GraphBuilder(verbose=False)
        graph = graph_builder.build_graph(checked_notes)
    """

    def __init__(
        self,
        verbose=False,
        link_weight_counts=config.LINK_WEIGHT_COUNTS,
        fade_half_life_days=config.LINK_FADE_HALF_LIFE_DAYS,
        old_note_factor=config.OLD_NOTE_LINK_FACTOR,
    ):
        """Get the builder ready. No model call is made anywhere in this class.

        Args:
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            link_weight_counts (str): "notes" or "turns".
                Default: config.LINK_WEIGHT_COUNTS ("notes").
            fade_half_life_days (float): Days until a note adds only half as much.
                0 or less = no fading. Default: config.LINK_FADE_HALF_LIFE_DAYS (90).
            old_note_factor (float): Share of a full note that an OLD note adds,
                from 0 to 1. Default: config.OLD_NOTE_LINK_FACTOR (0.5).

        Returns:
            None.

        Raises:
            ValueError: If link_weight_counts is not "notes" or "turns", or
                old_note_factor is not between 0 and 1.

        Example:
            graph_builder = GraphBuilder(verbose=True, link_weight_counts="turns")
        """
        if link_weight_counts not in ["notes", "turns"]:
            raise ValueError(f"link_weight_counts must be 'notes' or 'turns', not '{link_weight_counts}'")

        if old_note_factor < 0 or old_note_factor > 1:
            raise ValueError(f"old_note_factor must be between 0 and 1, not {old_note_factor}")

        self.verbose = verbose
        self.link_weight_counts = link_weight_counts
        self.fade_half_life_days = fade_half_life_days
        self.old_note_factor = old_note_factor

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def build_graph(self, notes):
        """Build the weighted graph from a list of notes.

        Steps (each one is a private function below):
            1. _find_reference_date - the newest note date, used as "today"
            2. for every note:
                 _note_strength     - how much this note adds (fading, OLD)
                 _add_nodes         - every mention becomes a node (or joins one)
                 _make_pairs        - every pair of mentions in the note
                 _add_note_to_link  - remember the note on that pair's link
            3. _finish_links        - add up each link's weight and sort the links

        Args:
            notes (list of dict): Notes from Stage 1, usually checked by Stage 2.
                Each note needs the keys note_id, mentions, turn_number and date.
                The key status ("current" or "OLD") is optional; a note without it
                counts as current.

        Returns:
            dict: The graph (see the class docstring for its shape).

        Example:
            graph = graph_builder.build_graph(checked_notes)
            # len(graph["nodes"]) -> 6
            # graph["links"][0]   -> the strongest link
        """
        self._print("build_graph", f"received {len(notes)} notes")

        # Step 1: the newest date among the notes is "today" for fading.
        reference_date = self._find_reference_date(notes)

        # Step 2: go through the notes one by one.
        nodes = {}
        links_in_progress = {}
        notes_used = []
        number_of_skipped_old_notes = 0

        for note in notes:

            # How much this note adds to its links (0 = leave it out).
            strength = self._note_strength(note, reference_date)
            if strength == 0:
                number_of_skipped_old_notes = number_of_skipped_old_notes + 1
                self._print("build_graph", f"{note['note_id']} left out (OLD notes switched off)")
                continue

            notes_used.append(note)

            # Every mention becomes a node; we get back the node keys of this note.
            node_keys = self._add_nodes(note, nodes)

            # Every pair of things in this note gets a link.
            pairs = self._make_pairs(node_keys)
            for node_a, node_b in pairs:
                self._add_note_to_link(links_in_progress, node_a, node_b, note, strength)

        # Step 3: add up the weights and sort the links, strongest first.
        links = self._finish_links(links_in_progress, nodes)

        graph = {
            "settings": {
                "link_weight_counts": self.link_weight_counts,
                "fade_half_life_days": self.fade_half_life_days,
                "old_note_factor": self.old_note_factor,
            },
            "reference_date": self._date_to_text(reference_date),
            "nodes": nodes,
            "links": links,
            "notes": notes_used,
            "number_of_skipped_old_notes": number_of_skipped_old_notes,
        }

        self._print("build_graph", f"returned {len(nodes)} nodes and {len(links)} links")
        return graph

    def summarize_graph(self, graph, number_of_top_items=config.GRAPH_TEST_TOP_ITEMS):
        """Count the main numbers of a graph (the Stage 3 result).

        Args:
            graph (dict): A graph from build_graph.
            number_of_top_items (int): How many of the strongest links and of the
                most connected nodes to list. Default: config.GRAPH_TEST_TOP_ITEMS.

        Returns:
            dict: With the keys
                number_of_notes        - notes used to build the graph
                number_of_old_notes    - of those, notes marked OLD
                number_of_nodes        - things in the graph
                number_of_links        - links in the graph
                average_weight         - average link weight (0 if no links)
                nodes_without_links    - nodes that no link touches
                top_links              - the strongest links (list of dict)
                top_nodes              - (name, number of links) of the most
                                         connected nodes

        Example:
            summary = graph_builder.summarize_graph(graph)
            # summary["number_of_nodes"] -> 6
        """
        nodes = graph["nodes"]
        links = graph["links"]

        # Count the notes marked OLD.
        number_of_old_notes = 0
        for note in graph["notes"]:
            if note.get("status") == "OLD":
                number_of_old_notes = number_of_old_notes + 1

        # Average link weight.
        total_weight = 0.0
        for link in links:
            total_weight = total_weight + link["weight"]
        average_weight = 0.0
        if len(links) > 0:
            average_weight = total_weight / len(links)

        # How many links touch each node.
        links_per_node = {}
        for node_key in nodes:
            links_per_node[node_key] = 0
        for link in links:
            links_per_node[link["node_a"]] = links_per_node[link["node_a"]] + 1
            links_per_node[link["node_b"]] = links_per_node[link["node_b"]] + 1

        # Nodes that no link touches (notes with only one mention make these).
        nodes_without_links = 0
        for node_key in links_per_node:
            if links_per_node[node_key] == 0:
                nodes_without_links = nodes_without_links + 1

        # The most connected nodes, most links first.
        sorted_node_keys = sorted(links_per_node, key=lambda node_key: links_per_node[node_key], reverse=True)
        top_nodes = []
        for node_key in sorted_node_keys[:number_of_top_items]:
            top_nodes.append((nodes[node_key]["name"], links_per_node[node_key]))

        # The links are already sorted, strongest first.
        top_links = links[:number_of_top_items]

        summary = {
            "number_of_notes": len(graph["notes"]),
            "number_of_old_notes": number_of_old_notes,
            "number_of_nodes": len(nodes),
            "number_of_links": len(links),
            "average_weight": average_weight,
            "nodes_without_links": nodes_without_links,
            "top_links": top_links,
            "top_nodes": top_nodes,
        }
        self._print(
            "summarize_graph",
            f"{summary['number_of_nodes']} nodes, {summary['number_of_links']} links, "
            f"average weight {average_weight:.2f}",
        )
        return summary

    def save_graph(self, graph, save_path):
        """Save a graph to a JSON file. The folder is made if it does not exist yet.

        Args:
            graph (dict): A graph from build_graph.
            save_path (str or pathlib.Path): Where to save it.

        Returns:
            None. The file is written.

        Example:
            graph_builder.save_graph(graph, "results/graph/graph_sample.json")
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        with open(save_path, "w", encoding="utf-8") as file:
            json.dump(graph, file, indent=2, ensure_ascii=False)

        self._print("save_graph", f"saved to {config.show_path(save_path)}")

    def load_graph(self, save_path):
        """Load a graph saved earlier by save_graph.

        Args:
            save_path (str or pathlib.Path): The JSON file to read.

        Returns:
            dict: The graph.

        Raises:
            FileNotFoundError: If the file does not exist.

        Example:
            graph = graph_builder.load_graph("results/graph/graph_sample.json")
        """
        save_path = Path(save_path)

        with open(save_path, "r", encoding="utf-8") as file:
            graph = json.load(file)

        self._print("load_graph", f"loaded {len(graph['nodes'])} nodes and {len(graph['links'])} links")
        return graph

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _parse_date(self, date_text):
        """Read a session date written in any of the benchmark formats.

        Args:
            date_text (str or None): For example "1:56 pm on 8 May, 2023",
                "8 May, 2023" or "2023/05/20 (Sat) 02:21".

        Returns:
            datetime.date or None: The date, or None if it could not be read.

        Example:
            self._parse_date("1:56 pm on 8 May, 2023")  # -> date(2023, 5, 8)
        """
        if date_text is None:
            return None

        cleaned_text = str(date_text)

        # LoCoMo: keep only the part after " on " ("1:56 pm on 8 May, 2023" -> "8 May, 2023").
        if " on " in cleaned_text:
            cleaned_text = cleaned_text.split(" on ")[-1]

        # LongMemEval: remove the day name in brackets ("(Sat)").
        cleaned_text = re.sub(r"\(.*?\)", " ", cleaned_text)

        # Turn several spaces into one, and remove spaces at both ends.
        cleaned_text = " ".join(cleaned_text.split())

        # Try each known format until one works.
        for date_format in DATE_FORMATS:
            try:
                parsed = datetime.strptime(cleaned_text, date_format)
                return parsed.date()
            except ValueError:
                continue

        self._print("_parse_date", f"could not read the date '{date_text}' (this note will not fade)")
        return None

    def _date_to_text(self, date_value):
        """Write a date as "YYYY-MM-DD" text, or None if there is no date.

        Args:
            date_value (datetime.date or None): Any date.

        Returns:
            str or None: For example "2023-05-08".

        Example:
            self._date_to_text(date(2023, 5, 8))  # -> "2023-05-08"
        """
        if date_value is None:
            return None
        return date_value.isoformat()

    def _find_reference_date(self, notes):
        """Find the newest date among the notes. It is used as "today" for fading.

        Args:
            notes (list of dict): The notes, each with a "date" key.

        Returns:
            datetime.date or None: The newest date, or None if no date could be read.

        Example:
            self._find_reference_date(notes)  # -> date(2023, 6, 20)
        """
        newest_date = None
        for note in notes:
            note_date = self._parse_date(note.get("date"))
            if note_date is None:
                continue
            if newest_date is None or note_date > newest_date:
                newest_date = note_date

        self._print("_find_reference_date", f"newest note date: {self._date_to_text(newest_date)}")
        return newest_date

    def _note_strength(self, note, reference_date):
        """Work out how much one note adds to each of its links.

        strength = fading x OLD factor
            fading     = 0.5 ** (age in days / half-life). A new note gives 1.0;
                         a note one half-life old gives 0.5.
            OLD factor = config.OLD_NOTE_LINK_FACTOR for notes marked OLD, else 1.

        Args:
            note (dict): One note (needs "date"; "status" is optional).
            reference_date (datetime.date or None): "Today" for fading.

        Returns:
            float: From 0 to 1. 0 means the note is left out of the graph.

        Example:
            # half-life 90 days, a current note 90 days older than the newest note:
            self._note_strength(note, reference_date)  # -> 0.5
        """
        # Step 1: fading with age.
        fading = 1.0
        note_date = self._parse_date(note.get("date"))
        if self.fade_half_life_days > 0 and note_date is not None and reference_date is not None:
            age_in_days = (reference_date - note_date).days
            if age_in_days < 0:
                age_in_days = 0
            fading = 0.5 ** (age_in_days / self.fade_half_life_days)

        # Step 2: notes marked OLD in Stage 2 add less.
        old_factor = 1.0
        if note.get("status") == "OLD":
            old_factor = self.old_note_factor

        strength = fading * old_factor
        self._print(
            "_note_strength",
            f"{note['note_id']}: fading {fading:.3f} x OLD factor {old_factor} = {strength:.3f}",
        )
        return strength

    def _make_node_key(self, mention):
        """Turn a mention into a node key: small letters and single spaces.

        Args:
            mention (str): A thing the note mentions, for example "MacBook  Air".

        Returns:
            str: The node key, for example "macbook air". Empty if the mention was empty.

        Example:
            self._make_node_key(" MacBook  Air ")  # -> "macbook air"
        """
        words = str(mention).split()
        return " ".join(words).lower()

    def _add_nodes(self, note, nodes):
        """Add the note's mentions to the nodes, and remember the note on each node.

        A mention already in the graph (same node key) is not added twice; the
        note is only added to that node's lists.

        Args:
            note (dict): One note (needs note_id, mentions, turn_number).
            nodes (dict): The nodes so far, by node key. Changed in place.

        Returns:
            list of str: The node keys of this note, without repeats, in the
                order they were mentioned.

        Example:
            node_keys = self._add_nodes(note, nodes)  # -> ["melanie", "max"]
        """
        node_keys = []
        for mention in note["mentions"]:
            node_key = self._make_node_key(mention)

            # Skip empty mentions and repeats inside the same note.
            if node_key == "":
                continue
            if node_key in node_keys:
                continue
            node_keys.append(node_key)

            # A new thing: make its node, keeping this spelling as its name.
            if node_key not in nodes:
                nodes[node_key] = {"name": " ".join(str(mention).split()), "note_ids": [], "turn_numbers": []}

            # Remember which note (and which raw turn) mentions this thing.
            nodes[node_key]["note_ids"].append(note["note_id"])
            if note["turn_number"] not in nodes[node_key]["turn_numbers"]:
                nodes[node_key]["turn_numbers"].append(note["turn_number"])

        self._print("_add_nodes", f"{note['note_id']} -> nodes {node_keys}")
        return node_keys

    def _make_pairs(self, node_keys):
        """List every pair of node keys, each pair once, in alphabetical order.

        Args:
            node_keys (list of str): The node keys of one note.

        Returns:
            list of tuple: (node_a, node_b) pairs with node_a < node_b.
                Empty if the note mentions fewer than 2 things.

        Example:
            self._make_pairs(["melanie", "max", "park"])
            # -> [("max", "melanie"), ("melanie", "park"), ("max", "park")]
        """
        pairs = []
        for first_position in range(len(node_keys)):
            for second_position in range(first_position + 1, len(node_keys)):
                first_key = node_keys[first_position]
                second_key = node_keys[second_position]

                # Alphabetical order, so "max--melanie" and "melanie--max" are the same link.
                if first_key < second_key:
                    pairs.append((first_key, second_key))
                else:
                    pairs.append((second_key, first_key))

        self._print("_make_pairs", f"{len(pairs)} pairs: {pairs}")
        return pairs

    def _add_note_to_link(self, links_in_progress, node_a, node_b, note, strength):
        """Remember one note on the link between two nodes (the weight is added up later).

        Args:
            links_in_progress (dict): Links so far, keyed by (node_a, node_b).
                Changed in place.
            node_a (str): First node key (alphabetically first).
            node_b (str): Second node key.
            note (dict): The note that mentions both things.
            strength (float): How much this note adds (from _note_strength).

        Returns:
            None.

        Example:
            self._add_note_to_link(links_in_progress, "max", "melanie", note, 0.84)
        """
        link_key = (node_a, node_b)

        # First note for this pair: start an empty link.
        if link_key not in links_in_progress:
            links_in_progress[link_key] = []

        links_in_progress[link_key].append({
            "note_id": note["note_id"],
            "turn_number": note["turn_number"],
            "strength": strength,
            "is_old": note.get("status") == "OLD",
        })
        self._print("_add_note_to_link", f"{node_a} -- {node_b} += {note['note_id']} (strength {strength:.3f})")

    def _link_weight(self, link_notes):
        """Add up the weight of one link from the notes that mention both ends.

        With link_weight_counts = "notes", every note adds its strength.
        With link_weight_counts = "turns", the notes of one turn add only once
        (the strongest of them).

        Args:
            link_notes (list of dict): The notes of one link (from _add_note_to_link).

        Returns:
            float: The link's weight.

        Example:
            # two notes from turn 5 with strength 1.0 each:
            #   "notes" -> 2.0      "turns" -> 1.0
            self._link_weight(link_notes)
        """
        # Counting notes: simply add every strength.
        if self.link_weight_counts == "notes":
            weight = 0.0
            for link_note in link_notes:
                weight = weight + link_note["strength"]
            return weight

        # Counting turns: keep the strongest note of each turn, then add those.
        strongest_per_turn = {}
        for link_note in link_notes:
            turn_number = link_note["turn_number"]
            if turn_number not in strongest_per_turn:
                strongest_per_turn[turn_number] = link_note["strength"]
            elif link_note["strength"] > strongest_per_turn[turn_number]:
                strongest_per_turn[turn_number] = link_note["strength"]

        weight = 0.0
        for turn_number in strongest_per_turn:
            weight = weight + strongest_per_turn[turn_number]
        return weight

    def _finish_links(self, links_in_progress, nodes):
        """Turn the collected notes of every link into finished links, strongest first.

        Args:
            links_in_progress (dict): From _add_note_to_link, keyed by (node_a, node_b).
            nodes (dict): The nodes, used for the printable names.

        Returns:
            list of dict: The finished links (see the class docstring), sorted by
                weight, strongest first.

        Example:
            links = self._finish_links(links_in_progress, nodes)
            # links[0]["weight"] -> 1.95
        """
        links = []
        for link_key in links_in_progress:
            node_a, node_b = link_key
            link_notes = links_in_progress[link_key]

            # Collect the note ids and raw turns of this link.
            note_ids = []
            turn_numbers = []
            only_old_notes = True
            for link_note in link_notes:
                note_ids.append(link_note["note_id"])
                if link_note["turn_number"] not in turn_numbers:
                    turn_numbers.append(link_note["turn_number"])
                if not link_note["is_old"]:
                    only_old_notes = False

            weight = self._link_weight(link_notes)

            links.append({
                "node_a": node_a,
                "node_b": node_b,
                "name_a": nodes[node_a]["name"],
                "name_b": nodes[node_b]["name"],
                "weight": round(weight, 4),
                "note_count": len(note_ids),
                "note_ids": note_ids,
                "turn_numbers": turn_numbers,
                "only_old_notes": only_old_notes,
                "label": None,
                "label_from": None,
                "label_to": None,
            })

        # Strongest links first.
        links.sort(key=lambda link: link["weight"], reverse=True)

        self._print("_finish_links", f"{len(links)} links finished")
        return links

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.

        Example:
            self._print("_make_pairs", "1 pairs: [('max', 'melanie')]")
            # prints:  [GraphBuilder._make_pairs] 1 pairs: [('max', 'melanie')]
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[GraphBuilder.{function_name}] {message}")
