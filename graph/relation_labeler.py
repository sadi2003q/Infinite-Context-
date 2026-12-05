"""
Phase 3, Stage 3: relation labels on links (borrowed idea 3, from AriGraph).

The graph from graph_builder.py says THAT two things are connected and how
strongly (the weight). This file adds a short label saying HOW they are
connected, written by the helper model from the notes of that link.

Example:
    Link:   Melanie -- Max   (notes: "Melanie adopted a puppy named Max.",
                                     "Melanie walks Max every morning.")
    Label:  Melanie -> owns -> Max

    Link:   Caroline -- Windows laptop   (only OLD notes)
    Label:  Caroline -> used to study on -> Windows laptop

Each label has a direction: it reads "<from> <label> <to>" as a short sentence.

To save helper calls, several links are sent in ONE call
(config.RELATION_LINKS_PER_CALL, 10 by default). Links that a reply skips (for
example when a long reply is cut off) are tried once more in the same run, in
smaller groups (config.RELATION_RETRY_LINKS_PER_CALL).

Labels are also saved in their own file (the "label file"). When the graph is
built again (for example with other weight settings), the links usually keep
the same notes, so their labels are reused from the label file with no helper
call. A label is made again only when a link's notes changed.

How to use it:

    from harness.groq_client import GroqClient
    from graph.relation_labeler import RelationLabeler

    groq_client = GroqClient()
    relation_labeler = RelationLabeler(groq_client, verbose=True)
    graph = relation_labeler.label_graph(graph, labels_path="results/graph/labels_sample.json")

Public functions (call these from other files):
    label_graph(graph, labels_path, start_fresh, show_progress_bar)
    save_labels(...) and load_labels(...)

Private functions (start with "_"): small steps used inside the class. They can
still be called directly from graph/test.py to test one step at a time.

With verbose=True, every function prints what it received and what it returned.

All model calls go through harness/groq_client.py (automatic key switching).
"""

import json
from pathlib import Path

from tqdm import tqdm

import config
from harness.groq_client import make_messages


# ------------------------------------------------------------------
# The instructions given to the helper model
# ------------------------------------------------------------------
# Our own first prompt. Borrowed idea 6 (research_plan.md, section 7b) may later
# compare it with a prompt based on AriGraph's triplet-extraction prompt.
RELATION_LABEL_SYSTEM_PROMPT = """You name how two things in a memory graph are connected.
You get a numbered list of links. Each link joins two things and shows the notes
that mention both of them.

For each link, write a short label so that "<from> <label> <to>" reads as a short
sentence that the notes clearly say is true.

Good examples:
- from "Melanie", label "owns", to "Max"                     (Melanie owns Max)
- from "Caroline", label "studies on", to "MacBook Air"      (Caroline studies on MacBook Air)
- from "bench", label "was used by", to "Deborah's mother"   (the notes say her MOTHER sat there)
- from "Jolene", label "talks about", to "Deborah's parents"  (Jolene is the one speaking)
- from "pendant", label "was bought in", to "Paris"
- from "Deborah", label "is married to", to "Deborah's husband"

Bad examples (never do this):
- "Deborah's parents mentions Jolene"   (backwards: pick the direction that is true)
- "Deborah has mom mom"                  (do not repeat a name inside the label: use "is a child of")
- "Paris gave pendant", "others receives yoga from yoga" (not a real, true sentence)
- "bench is used by Deborah" when the notes say Deborah's MOTHER used it

Rules:
1. The label is 1 to 4 words, in small letters, usually a verb ("owns", "works at",
   "likes", "lives in", "is married to").
2. "from" and "to" must be the two names of that link, written exactly as given.
   Choose the direction that makes the sentence true; it can be either way.
3. Never put the "from" or "to" name inside the label.
4. Notes marked OLD are no longer true. If EVERY note of a link is marked OLD,
   use a past form, for example "used to study on" or "used to live in".
5. If the notes only mention the two things together and do not say how they are
   connected, use "related to". This is better than a wrong label.
6. Give exactly one entry for EVERY link number, in order.

Reply with JSON only, no other text, one entry per link, in exactly this shape:
{"labels": [{"number": 1, "from": "Melanie", "label": "owns", "to": "Max"}]}"""


class RelationLabeler:
    """Adds a short relation label to every link of a graph, using the helper model.

    After label_graph, every labelled link has three more filled keys:
        "label"      - the label text, for example "owns"
        "label_from" - the node key the label starts from, for example "melanie"
        "label_to"   - the node key it points to, for example "max"
    so the link reads: Melanie -> owns -> Max.

    Attributes:
        groq_client (GroqClient): The shared Groq client (harness/groq_client.py).
        verbose (bool): If True, every function prints what it received and returned.
        links_per_call (int): How many links are sent in one helper call.
        max_notes_per_link (int): The most notes shown for one link (newest first).
        max_label_words (int): Longer labels are cut to this many words.
        number_of_helper_calls (int): Helper-model calls made by this labeler.
        number_of_reused_labels (int): Labels taken from the label file (no call).
        number_of_new_labels (int): Labels made by the helper model in this run.
        number_of_missing_labels (int): Links still without a label after the retry
            (tried again on the next run).
        number_of_unreadable_replies (int): Replies that were not valid JSON.

    Example:
        relation_labeler = RelationLabeler(groq_client, verbose=False)
        graph = relation_labeler.label_graph(graph, labels_path)
    """

    def __init__(
        self,
        groq_client,
        verbose=False,
        links_per_call=config.RELATION_LINKS_PER_CALL,
        max_notes_per_link=config.RELATION_MAX_NOTES_PER_LINK,
        max_label_words=config.RELATION_MAX_LABEL_WORDS,
        retry_links_per_call=config.RELATION_RETRY_LINKS_PER_CALL,
    ):
        """Get the labeler ready. No model call is made here.

        Args:
            groq_client (GroqClient): The shared Groq client. Every model call goes
                through it, so key switching works as in Phase 1.
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            links_per_call (int): Links sent in one helper call. Must be 1 or more.
                Default: config.RELATION_LINKS_PER_CALL (10).
            max_notes_per_link (int): The most notes shown for one link. Must be 1
                or more. Default: config.RELATION_MAX_NOTES_PER_LINK (3).
            max_label_words (int): The most words kept in a label.
                Default: config.RELATION_MAX_LABEL_WORDS (5).
            retry_links_per_call (int): Links per call when skipped links are tried
                once more. Must be 1 or more. Default: config.RELATION_RETRY_LINKS_PER_CALL (3).

        Returns:
            None.

        Raises:
            ValueError: If links_per_call or max_notes_per_link is below 1.

        Example:
            relation_labeler = RelationLabeler(groq_client, verbose=True, links_per_call=5)
        """
        if links_per_call < 1:
            raise ValueError(f"links_per_call must be 1 or more, not {links_per_call}")
        if max_notes_per_link < 1:
            raise ValueError(f"max_notes_per_link must be 1 or more, not {max_notes_per_link}")

        self.groq_client = groq_client
        self.verbose = verbose
        self.links_per_call = links_per_call
        self.max_notes_per_link = max_notes_per_link
        self.max_label_words = max_label_words
        self.retry_links_per_call = max(1, retry_links_per_call)

        # Simple counters for the summary at the end of a run.
        self.number_of_helper_calls = 0
        self.number_of_reused_labels = 0
        self.number_of_new_labels = 0
        self.number_of_missing_labels = 0
        self.number_of_unreadable_replies = 0

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def label_graph(self, graph, labels_path=None, start_fresh=False, show_progress_bar=True):
        """Give every link of the graph a relation label. The graph is changed in place.

        Steps (each one is a private function below):
            1. load_labels           - labels saved by an earlier run
            2. for every link:
                 _make_link_signature - which notes (and statuses) the link has now
                 reuse the saved label if the signature is the same
            3. the other links, in groups of links_per_call (_label_groups):
                 _build_prompt        - write the message for the helper model
                 _ask_helper_model    - send it and get the reply text
                 _parse_reply         - read the labels in the reply
                 _apply_label         - put each label on its link
               then save the label file (so a stopped run loses nothing)
            4. links a reply skipped: one more try, in groups of retry_links_per_call

        Args:
            graph (dict): A graph from GraphBuilder.build_graph (needs "links" and "notes").
            labels_path (str or pathlib.Path or None): The label file. None = do not
                save or reuse labels.
            start_fresh (bool): If True, ignore saved labels and make every label
                again. Default: False.
            show_progress_bar (bool): If True, show a tqdm progress bar. Default: True.

        Returns:
            dict: The same graph, with "label", "label_from" and "label_to" filled on
                every link the helper model labelled.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today. The labels
                made so far are already saved.

        Example:
            graph = relation_labeler.label_graph(graph, "results/graph/labels_sample.json")
            # graph["links"][0]["label"] -> "owns"
        """
        links = graph["links"]
        self._print("label_graph", f"received a graph with {len(links)} links")

        # Look up notes by their id, so each link can show its notes.
        note_by_id = {}
        for note in graph["notes"]:
            note_by_id[note["note_id"]] = note

        # Step 1: load the labels saved earlier.
        saved_labels = {}
        if labels_path is not None and not start_fresh:
            saved_labels = self.load_labels(labels_path)

        # Step 2: reuse saved labels for links whose notes did not change.
        links_to_label = []
        for link in links:
            link_key = self._make_link_key(link)
            signature = self._make_link_signature(link, note_by_id)

            saved_entry = saved_labels.get(link_key)
            if saved_entry is not None and saved_entry["signature"] == signature:
                link["label"] = saved_entry["label"]
                link["label_from"] = saved_entry["label_from"]
                link["label_to"] = saved_entry["label_to"]
                self.number_of_reused_labels = self.number_of_reused_labels + 1
                continue

            links_to_label.append(link)

        self._print(
            "label_graph",
            f"{self.number_of_reused_labels} labels reused; {len(links_to_label)} links need a helper call",
        )

        # Step 3: label the other links, a group at a time.
        groups = self._make_groups(links_to_label, self.links_per_call)
        skipped_links = self._label_groups(
            groups, note_by_id, saved_labels, labels_path, "Labelling links ", show_progress_bar
        )

        # Step 4: links a reply skipped get ONE more try, in smaller groups.
        if len(skipped_links) > 0:
            self._print("label_graph", f"{len(skipped_links)} links were skipped; trying them once more")
            retry_groups = self._make_groups(skipped_links, self.retry_links_per_call)
            still_skipped_links = self._label_groups(
                retry_groups, note_by_id, saved_labels, labels_path, "Retrying links  ", show_progress_bar
            )
            self.number_of_missing_labels = len(still_skipped_links)

        self._print(
            "label_graph",
            f"finished: {self.number_of_new_labels} new, {self.number_of_reused_labels} reused, "
            f"{self.number_of_missing_labels} missing",
        )
        return graph

    def save_labels(self, saved_labels, labels_path):
        """Save the label file. The folder is made if it does not exist yet.

        Args:
            saved_labels (dict): Labels by link key ("node_a|node_b"), each with
                signature, label, label_from and label_to.
            labels_path (str or pathlib.Path): Where to save it.

        Returns:
            None. The file is written.

        Example:
            relation_labeler.save_labels(saved_labels, "results/graph/labels_sample.json")
        """
        labels_path = Path(labels_path)
        labels_path.parent.mkdir(parents=True, exist_ok=True)

        file_content = {
            "helper_model": config.HELPER_MODEL_NAME,
            "labels": saved_labels,
        }
        with open(labels_path, "w", encoding="utf-8") as file:
            json.dump(file_content, file, indent=2, ensure_ascii=False)

    def load_labels(self, labels_path):
        """Load the label file saved earlier by save_labels.

        Args:
            labels_path (str or pathlib.Path): The file to read.

        Returns:
            dict: Labels by link key ({} if the file does not exist yet).

        Example:
            saved_labels = relation_labeler.load_labels("results/graph/labels_sample.json")
        """
        labels_path = Path(labels_path)

        if not labels_path.exists():
            self._print("load_labels", f"no saved labels at {config.show_path(labels_path)}")
            return {}

        with open(labels_path, "r", encoding="utf-8") as file:
            file_content = json.load(file)

        saved_labels = file_content.get("labels", {})
        self._print("load_labels", f"loaded {len(saved_labels)} saved labels from {config.show_path(labels_path)}")
        return saved_labels

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _label_groups(self, groups, note_by_id, saved_labels, labels_path, progress_text, show_progress_bar):
        """Label every group of links: one helper call per group, saving after each call.

        Args:
            groups (list of list): Groups of links (from _make_groups).
            note_by_id (dict): Every note of the graph, by note id.
            saved_labels (dict): The label file content. Changed in place.
            labels_path (str or pathlib.Path or None): The label file (None = do not save).
            progress_text (str): The text in front of the progress bar.
            show_progress_bar (bool): If True, show a tqdm progress bar.

        Returns:
            list of dict: The links a reply skipped (no usable label). Can be [].

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today (labels made
                so far are already saved).

        Example:
            skipped_links = self._label_groups(groups, note_by_id, saved_labels, labels_path, "Labelling", True)
        """
        skipped_links = []

        progress_bar = tqdm(groups, desc=progress_text, unit="call", disable=not show_progress_bar)
        for group in progress_bar:
            prompt_text = self._build_prompt(group, note_by_id)
            reply_text = self._ask_helper_model(prompt_text)
            labels_by_number = self._parse_reply(reply_text, len(group))

            # Put each label on its link, and remember it in the label file.
            for number, link in enumerate(group, start=1):
                reply_label = labels_by_number.get(number)
                if reply_label is None:
                    skipped_links.append(link)
                    self._print("_label_groups", f"no label for {link['name_a']} -- {link['name_b']}")
                    continue

                self._apply_label(link, reply_label)
                self.number_of_new_labels = self.number_of_new_labels + 1

                saved_labels[self._make_link_key(link)] = {
                    "signature": self._make_link_signature(link, note_by_id),
                    "label": link["label"],
                    "label_from": link["label_from"],
                    "label_to": link["label_to"],
                }

            # Save after every call, so nothing is lost if the run stops.
            if labels_path is not None:
                self.save_labels(saved_labels, labels_path)

            progress_bar.set_postfix(labelled=self.number_of_new_labels)
        progress_bar.close()

        return skipped_links

    def _make_link_key(self, link):
        """Make the key of a link in the label file: its two node keys joined by "|".

        Args:
            link (dict): One link (needs node_a and node_b).

        Returns:
            str: For example "max|melanie".

        Example:
            self._make_link_key(link)  # -> "max|melanie"
        """
        return f"{link['node_a']}|{link['node_b']}"

    def _make_link_signature(self, link, note_by_id):
        """Describe which notes a link has now, so we can tell if a saved label is still right.

        The signature lists every note of the link as [note id, status, text].
        If a note is added, removed, re-written or marked OLD, the signature
        changes and the label is made again.

        Args:
            link (dict): One link (needs note_ids).
            note_by_id (dict): Every note of the graph, by note id.

        Returns:
            list of list: [[note_id, status, text], ...] in the link's note order.

        Example:
            self._make_link_signature(link, note_by_id)
            # -> [["turn5_note1", "current", "Melanie adopted a puppy named Max."]]
        """
        signature = []
        for note_id in link["note_ids"]:
            note = note_by_id[note_id]
            signature.append([note_id, note.get("status", "current"), note["text"]])
        return signature

    def _make_groups(self, links, group_size):
        """Split the links into groups of group_size (one helper call per group).

        Args:
            links (list of dict): The links that need a label.
            group_size (int): Links per group. Must be 1 or more.

        Returns:
            list of list: The groups, in order. The last group can be smaller.

        Example:
            # 23 links, group size 10 -> 3 groups of 10, 10 and 3 links
            groups = self._make_groups(links, 10)
        """
        groups = []
        for start_position in range(0, len(links), group_size):
            group = links[start_position:start_position + group_size]
            groups.append(group)

        self._print("_make_groups", f"{len(links)} links -> {len(groups)} groups (helper calls)")
        return groups

    def _find_link_notes(self, link, note_by_id):
        """Return the notes of a link, newest turn first, at most max_notes_per_link.

        Args:
            link (dict): One link (needs note_ids).
            note_by_id (dict): Every note of the graph, by note id.

        Returns:
            list of dict: The notes to show for this link.

        Example:
            link_notes = self._find_link_notes(link, note_by_id)
        """
        link_notes = []
        for note_id in link["note_ids"]:
            link_notes.append(note_by_id[note_id])

        # Newest first, so the current situation is shown when notes are cut.
        link_notes.sort(key=lambda note: note["turn_number"], reverse=True)
        return link_notes[:self.max_notes_per_link]

    def _build_prompt(self, group, note_by_id):
        """Write the user message for the helper model: the numbered links with their notes.

        Args:
            group (list of dict): The links of this call.
            note_by_id (dict): Every note of the graph, by note id.

        Returns:
            str: The message text.

        Example:
            LINK 1: Melanie -- Max
              - (8 May, 2023) Melanie adopted a puppy named Max.

            LINK 2: Caroline -- Windows laptop
              - (8 May, 2023, OLD) Caroline studies on an old Windows laptop.
        """
        lines = []
        for number, link in enumerate(group, start=1):
            lines.append(f"LINK {number}: {link['name_a']} -- {link['name_b']}")

            for note in self._find_link_notes(link, note_by_id):
                old_text = ""
                if note.get("status") == "OLD":
                    old_text = ", OLD"
                lines.append(f"  - ({note['date']}{old_text}) {note['text']}")

            lines.append("")

        prompt_text = "\n".join(lines).strip()
        self._print("_build_prompt", f"prompt:\n{self._indent(prompt_text)}")
        return prompt_text

    def _ask_helper_model(self, prompt_text):
        """Send the prompt to the helper model and return the text of its reply.

        Args:
            prompt_text (str): The user message (from _build_prompt).

        Returns:
            str: The reply text (thinking removed by groq_client).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            reply_text = self._ask_helper_model(prompt_text)
            # -> '{"labels": [{"number": 1, "from": "Melanie", "label": "owns", "to": "Max"}]}'
        """
        messages = make_messages(RELATION_LABEL_SYSTEM_PROMPT, prompt_text)
        reply = self.groq_client.ask_helper_model(messages)
        self.number_of_helper_calls = self.number_of_helper_calls + 1

        self._print("_ask_helper_model", f"reply: {reply.text}")
        return reply.text

    def _parse_reply(self, reply_text, number_of_links):
        """Read the labels from the helper model's reply.

        The reply should be JSON like
            {"labels": [{"number": 1, "from": "Melanie", "label": "owns", "to": "Max"}]}
        Only the part from the first "{" to the last "}" is read. Entries with a
        wrong number, a repeated number or an empty label are skipped. A reply
        that cannot be read gives {} (those links are tried again next run).

        Args:
            reply_text (str): The reply text (from _ask_helper_model).
            number_of_links (int): How many links were in the prompt.

        Returns:
            dict: {link number: {"from": str, "label": str}}. Can be {}.

        Example:
            self._parse_reply('{"labels": [{"number": 1, "from": "Melanie", "label": "Owns.", "to": "Max"}]}', 1)
            # -> {1: {"from": "Melanie", "label": "owns"}}
        """
        # Step 1: cut out the JSON part and read it.
        start_position = reply_text.find("{")
        end_position = reply_text.rfind("}")

        reply_content = None
        if start_position != -1 and end_position > start_position:
            json_text = reply_text[start_position:end_position + 1]
            try:
                reply_content = json.loads(json_text)
            except json.JSONDecodeError:
                reply_content = None

        if not isinstance(reply_content, dict):
            self.number_of_unreadable_replies = self.number_of_unreadable_replies + 1
            self._print("_parse_reply", "WARNING: unreadable reply; these links stay without a label")
            return {}

        raw_entries = reply_content.get("labels", [])
        if not isinstance(raw_entries, list):
            raw_entries = []

        # Step 2: keep only valid entries.
        labels_by_number = {}
        for raw_entry in raw_entries:
            if not isinstance(raw_entry, dict):
                continue

            number = raw_entry.get("number")
            if not isinstance(number, int) or isinstance(number, bool):
                continue
            if number < 1 or number > number_of_links:
                continue
            if number in labels_by_number:
                continue

            label = self._clean_label(raw_entry.get("label"))
            if label is None:
                continue

            labels_by_number[number] = {"from": str(raw_entry.get("from", "")), "label": label}

        self._print("_parse_reply", f"labels read: {labels_by_number}")
        return labels_by_number

    def _clean_label(self, raw_label):
        """Tidy a label: small letters, no full stop or quotes, at most max_label_words words.

        Args:
            raw_label: The label from the reply (should be a string).

        Returns:
            str or None: The clean label, or None if it was empty or not text.

        Example:
            self._clean_label(' "Studies On." ')  # -> "studies on"
        """
        if not isinstance(raw_label, str):
            return None

        # Remove quotes and full stops at both ends, then use small letters.
        cleaned_label = raw_label.strip().strip("\"'.").strip().lower()

        # Keep at most max_label_words words, with single spaces between them.
        words = cleaned_label.split()
        if len(words) == 0:
            return None
        words = words[:self.max_label_words]
        return " ".join(words)

    def _apply_label(self, link, reply_label):
        """Put a label on a link, and work out its direction from the "from" name.

        If "from" names the link's second thing (name_b), the label points from
        node_b to node_a. Otherwise it points from node_a to node_b.

        Args:
            link (dict): The link. Changed in place.
            reply_label (dict): {"from": str, "label": str} from _parse_reply.

        Returns:
            None.

        Example:
            # link: Max -- Melanie, reply: from "Melanie", label "owns"
            self._apply_label(link, {"from": "Melanie", "label": "owns"})
            # link["label_from"] -> "melanie", link["label_to"] -> "max"
        """
        from_name = " ".join(reply_label["from"].split()).lower()

        if from_name == link["node_b"]:
            link["label_from"] = link["node_b"]
            link["label_to"] = link["node_a"]
        else:
            link["label_from"] = link["node_a"]
            link["label_to"] = link["node_b"]

        link["label"] = reply_label["label"]
        self._print("_apply_label", f"{link['label_from']} -> {link['label']} -> {link['label_to']}")

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.

        Example:
            self._print("_apply_label", "melanie -> owns -> max")
            # prints:  [RelationLabeler._apply_label] melanie -> owns -> max
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[RelationLabeler.{function_name}] {message}")

    def _indent(self, text):
        """Indent every line of a text by 4 spaces, for readable printing.

        Args:
            text (str): Any text.

        Returns:
            str: The same text with 4 spaces before every line.

        Example:
            self._indent("a\\nb")  # -> "    a\\n    b"
        """
        indented_lines = []
        for line in text.split("\n"):
            indented_lines.append("    " + line)
        return "\n".join(indented_lines)
