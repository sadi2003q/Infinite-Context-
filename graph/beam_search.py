"""
Phase 3, Stage 5c: LLM-guided beam search over the note graph (Think-on-Graph style).

The idea comes from "Think-on-Graph" (ToG, ICLR 2024), adapted to our memory:
instead of a blind walk (PageRank) that follows link weights, a language model
looks at the neighbours at every step and keeps only the few that connect to the
new message. The few paths kept at each step are the "beam".

Why it should help: the meaning search finds the old cue only when the cue is
DIRECTLY similar to the new message. A cue linked to it through a note in
between is missed. The beam walks one or two steps from the meaning search's
best notes, and the model judges each neighbour by meaning, not by words.

    New message: "I panic whenever I wake up before sunrise."
    Start (meaning search):  "Nate had an important certification exam."
    Step 1 neighbours: ... the model keeps "Nate's phone alarm failed that morning."
    Step 2 neighbours: ... the model keeps "Nate bought two separate alarm clocks."  <- the cue

The note graph is the one from meaning_link_search.py: every note is a dot,
linked to its most similar notes in meaning, and to notes that share a topic
name (the speakers make no links). Links never fade.

How one search works:
    1. Start: the meaning search's best config.BEAM_START_NOTES notes.
    2. For each of config.BEAM_STEPS steps:
         - candidates = the neighbours of the current beam not seen yet
           (at most config.BEAM_NEIGHBOURS_PER_NOTE per beam note, strongest links first),
         - the model (one call) picks the candidates that connect to the new
           message, at most config.BEAM_WIDTH, best first,
         - the picked notes are the new beam (stop early if none are picked).
    3. Final order: the beam-picked notes first (the associations the meaning
       search missed), then every other note in meaning order; notes are kept
       until the note budget is full.

Cost: config.BEAM_STEPS model calls per question (2 by default).

The result has the same shape as GraphSearch.search, so TurnScorer, the trace,
the reply test and the ladder all work unchanged.

How to use it:

    from graph.beam_search import BeamGraphSearch

    beam_search = BeamGraphSearch(graph, groq_client, model="helper")
    search_result = beam_search.search("I panic before sunrise.", ["Joanna", "Nate"])

Public functions (call these from other files):
    search(question_text, speaker_names)

Private functions (start with "_"): small steps used inside the class.
"""

import json
import re

from tqdm import tqdm

import config
from graph.meaning_link_search import MeaningLinkSearch
from harness.groq_client import make_messages


# The models that can choose the beam.
BEAM_MODEL_CHOICES = ["helper", "main"]

BEAM_SYSTEM_PROMPT = """You help a person remember. You read numbered EARLIER NOTES from their
conversations with a friend, and a NEW MESSAGE from that friend.

Pick the earlier notes that connect to the new message, EVEN IF THEY SHARE NO
WORDS: an earlier event that explains a feeling now, an earlier goal, plan or habit
the new message touches, an earlier value it goes against, an earlier state that
changed, or a step on the way to such a moment. Ignore notes that only share a
topic word.

Reply with JSON only: {{"connected": [numbers, best first]}} with at most {beam_width}
numbers. If none connect, reply {{"connected": []}}."""

BEAM_USER_TEMPLATE = """ALREADY FOUND (for context):
{found_notes}

EARLIER NOTES TO CHOOSE FROM:
{numbered_notes}

NEW MESSAGE from {speaker}:
{message}

Which of the numbered earlier notes connect to the new message? JSON only."""


class BeamGraphSearch:
    """Meaning search for the start, then an LLM-guided beam over the note graph (Think-on-Graph style).

    Attributes:
        graph (dict): The graph from GraphBuilder (notes and nodes).
        groq_client (GroqClient): The shared Groq client (the beam choices are model calls).
        model (str): "helper" (gpt-oss-20b) or "main" (Qwen 27B) chooses the beam.
        verbose (bool): If True, every function prints what it is doing.
        link_search (MeaningLinkSearch): Holds the meaning search and the note graph.
        notes_by_id (dict): Every note, by note id.
        number_of_model_calls (int): Beam calls made by this search object.

    Example:
        beam_search = BeamGraphSearch(graph, groq_client)
    """

    def __init__(self, graph, groq_client, model="helper", verbose=False):
        """Get ready: the meaning search and the note graph (meaning + name links).

        Args:
            graph (dict): The graph (notes, nodes).
            groq_client (GroqClient): The shared Groq client.
            model (str): "helper" or "main". Default: "helper".
            verbose (bool): Default: False.

        Returns:
            None.

        Raises:
            ValueError: If model is unknown or groq_client is None.
        """
        if model not in BEAM_MODEL_CHOICES:
            raise ValueError(f"model must be one of {BEAM_MODEL_CHOICES}, not '{model}'")
        if groq_client is None:
            raise ValueError("BeamGraphSearch needs a Groq client (its beam choices are model calls).")

        self.graph = graph
        self.groq_client = groq_client
        self.model = model
        self.verbose = verbose
        self.number_of_model_calls = 0

        # The note graph with meaning links and shared-topic links (see meaning_link_search.py).
        self.link_search = MeaningLinkSearch(graph, verbose=verbose, use_name_links=True)

        self.notes_by_id = {}
        for note in graph["notes"]:
            self.notes_by_id[note["note_id"]] = note

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def search(self, question_text, speaker_names=None):
        """Start from the meaning search's best notes, then walk the beam for a few steps.

        Args:
            question_text (str): The new message (or question).
            speaker_names (list of str or None): Used only to name the sender in
                the prompt (the first speaker if not known).

        Returns:
            dict: The same keys as GraphSearch.search (note_scoring is "beam";
                start_nodes are the starting note ids; top_nodes list the
                beam-picked note ids with their step number).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.
        """
        self._print("search", f"received question: {question_text}")

        # Step 1: the meaning search ranks every note; its best notes start the beam.
        ranked_notes = self.link_search.meaning_search.rank_all_notes(question_text)
        beam_note_ids = []
        for ranked_note in ranked_notes[:config.BEAM_START_NOTES]:
            beam_note_ids.append(ranked_note["note_id"])

        seen_note_ids = list(beam_note_ids)
        found_note_ids = list(beam_note_ids)
        beam_picked = []

        speaker = "the friend"
        if speaker_names is not None and len(speaker_names) > 0:
            speaker = speaker_names[0]

        # Step 2: a few beam steps, each one model call.
        for step_number in range(1, config.BEAM_STEPS + 1):
            candidate_ids = self._collect_candidates(beam_note_ids, seen_note_ids)
            if len(candidate_ids) == 0:
                break

            for candidate_id in candidate_ids:
                seen_note_ids.append(candidate_id)

            picked_ids = self._choose_with_model(candidate_ids, found_note_ids, question_text, speaker)
            self._print("search", f"step {step_number}: {len(candidate_ids)} candidates, {len(picked_ids)} picked")
            if len(picked_ids) == 0:
                break

            for picked_id in picked_ids:
                beam_picked.append((picked_id, step_number))
                found_note_ids.append(picked_id)
            beam_note_ids = picked_ids

        # Step 3: beam-picked notes first, then every other note in meaning order.
        ordered_notes = []
        used_ids = []
        for picked_id, step_number in beam_picked:
            picked_note = dict(self.notes_by_id[picked_id])
            picked_note["score"] = 1.0 + 1.0 / step_number
            ordered_notes.append(picked_note)
            used_ids.append(picked_id)
        for ranked_note in ranked_notes:
            if ranked_note["note_id"] in used_ids:
                continue
            ordered_notes.append(ranked_note)

        picked_notes, picked_tokens = self.link_search.meaning_search._pick_notes_within_budget(ordered_notes)

        start_nodes = {}
        for ranked_note in ranked_notes[:config.BEAM_START_NOTES]:
            start_nodes[ranked_note["note_id"]] = ranked_note["score"]

        search_result = {
            "question": question_text,
            "note_scoring": f"beam ({self.model})",
            "spread": "beam",
            "skipped_node_keys": [],
            "start_nodes": start_nodes,
            "used_fallback": False,
            "top_nodes": beam_picked,
            "path_node_scores": {},
            "picked_notes": picked_notes,
            "picked_tokens": picked_tokens,
        }
        return search_result

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _collect_candidates(self, beam_note_ids, seen_note_ids):
        """The neighbours of the beam notes not seen yet, strongest links first.

        Args:
            beam_note_ids (list of str): The current beam.
            seen_note_ids (list of str): Notes already shown or found.

        Returns:
            list of str: Candidate note ids (at most config.BEAM_NEIGHBOURS_PER_NOTE
                per beam note, no repeats).
        """
        note_graph = self.link_search.note_graph
        candidate_ids = []

        for beam_note_id in beam_note_ids:
            if beam_note_id not in note_graph:
                continue

            # This note's neighbours, strongest link first.
            neighbours = []
            for neighbour_id in note_graph.neighbors(beam_note_id):
                link_weight = note_graph[beam_note_id][neighbour_id]["weight"]
                neighbours.append((neighbour_id, link_weight))
            neighbours.sort(key=lambda neighbour: neighbour[1], reverse=True)

            number_added = 0
            for neighbour_id, link_weight in neighbours:
                if neighbour_id in seen_note_ids or neighbour_id in candidate_ids:
                    continue
                candidate_ids.append(neighbour_id)
                number_added = number_added + 1
                if number_added >= config.BEAM_NEIGHBOURS_PER_NOTE:
                    break

        return candidate_ids

    def _choose_with_model(self, candidate_ids, found_note_ids, question_text, speaker):
        """Ask the model which candidates connect to the new message (one call).

        Args:
            candidate_ids (list of str): The candidate notes.
            found_note_ids (list of str): Notes found so far (shown for context).
            question_text (str): The new message.
            speaker (str): Who sent it.

        Returns:
            list of str: The chosen note ids, best first, at most config.BEAM_WIDTH.
        """
        found_lines = []
        for found_id in found_note_ids[:10]:
            found_note = self.notes_by_id[found_id]
            found_lines.append(f"- ({found_note['date']}) {found_note['text']}")

        numbered_lines = []
        for position, candidate_id in enumerate(candidate_ids, start=1):
            candidate_note = self.notes_by_id[candidate_id]
            numbered_lines.append(f"{position}. ({candidate_note['date']}) {candidate_note['text']}")

        system_text = BEAM_SYSTEM_PROMPT.format(beam_width=config.BEAM_WIDTH)
        user_text = BEAM_USER_TEMPLATE.format(
            found_notes="\n".join(found_lines),
            numbered_notes="\n".join(numbered_lines),
            speaker=speaker,
            message=question_text,
        )
        messages = make_messages(system_text, user_text)

        if self.model == "main":
            model_reply = self.groq_client.ask_main_model(messages)
        else:
            model_reply = self.groq_client.ask_helper_model(messages)
        self.number_of_model_calls = self.number_of_model_calls + 1

        chosen_ids = []
        for position in self._read_numbers(model_reply.text):
            if position < 1 or position > len(candidate_ids):
                continue
            candidate_id = candidate_ids[position - 1]
            if candidate_id in chosen_ids:
                continue
            chosen_ids.append(candidate_id)
            if len(chosen_ids) >= config.BEAM_WIDTH:
                break
        return chosen_ids

    def _read_numbers(self, reply_text):
        """Read the list of numbers from a reply like {"connected": [4, 12]}.

        Args:
            reply_text (str): The model's reply.

        Returns:
            list of int: The numbers in order. [] if none.
        """
        start_position = reply_text.find("{")
        end_position = reply_text.rfind("}")
        if start_position != -1 and end_position > start_position:
            try:
                parsed = json.loads(reply_text[start_position:end_position + 1])
                numbers = []
                for value in parsed.get("connected", []):
                    numbers.append(int(value))
                return numbers
            except (ValueError, TypeError, AttributeError):
                pass

        numbers = []
        for word in re.findall(r"\d+", reply_text):
            numbers.append(int(word))
        return numbers

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"[BeamGraphSearch.{function_name}] {message}")
