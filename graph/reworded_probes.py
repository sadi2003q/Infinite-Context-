"""
Graph version 2, step 1: reworded probe questions for the "any corner" test.

LoCoMo's own questions often share words with the turns that answer them
("Did Nate win a video game tournament?" -> "I won my first video game
tournament"). That makes them easy for keyword search and says little about
finding a memory when the new message uses DIFFERENT words.

This file asks the helper model to rewrite each LoCoMo question so it asks for
the same information but avoids the words of the question and of its evidence
turns (people's names may stay). Example:

    original:  "Did Nate win a video game tournament?"
    evidence:  "Nate: I won my first video game tournament last week!"
    reworded:  "Has Nate ever come out on top in a gaming competition?"

The search then gets the reworded question, and the age check tells whether old
memories are still found as often as new ones.

One helper call per question, made ONCE: every reworded question is saved right
away, so a stopped run (for example all Groq keys used up for today) continues
where it stopped, and later runs (other embedding models, other settings) cost
no calls at all.

How to use it (anytime_search.py --mode probe-check does all of this):

    from harness.groq_client import GroqClient
    from graph.reworded_probes import RewordedProbeMaker

    probe_maker = RewordedProbeMaker(GroqClient())
    probes = probe_maker.make_probes(conversation, save_path)

Public functions (call these from other files):
    make_probes(conversation, save_path, start_fresh, max_probes)

Private functions (start with "_"): small steps used inside the class.
"""

import json

from tqdm import tqdm

import config
from graph.graph_search import clean_words
from harness.groq_client import make_messages


# The instructions for the helper model.
REWORD_SYSTEM_PROMPT = """You rewrite questions about a conversation so they ask for the SAME information with DIFFERENT words.

Rules:
- Ask for exactly the same information as the original question.
- Do not use any noun, verb or adjective that appears in the original question or in the answer turns you are shown. Use synonyms, descriptions or everyday phrasing instead.
- People's names may be kept.
- One short, natural question, as a friend might ask it in a chat.
- Reply with the rewritten question only: no quotes, no explanation.

Example:
Original question: Did Nate win a video game tournament?
Answer turns:
- Nate: I won my first video game tournament last week - so exciting!
Rewritten: Has Nate ever come out on top in a gaming competition?"""


class RewordedProbeMaker:
    """Makes and saves reworded versions of a conversation's questions with the helper model.

    Attributes:
        groq_client (GroqClient): The shared Groq client (key switching included).
        verbose (bool): If True, every function prints what it received and returned.
        number_of_helper_calls (int): Helper calls made in this run (saved ones are free).

    Example:
        probe_maker = RewordedProbeMaker(GroqClient(), verbose=True)
        probes = probe_maker.make_probes(conversation, save_path, max_probes=5)
    """

    def __init__(self, groq_client, verbose=False):
        """Get ready. No model call is made here.

        Args:
            groq_client (GroqClient): The shared Groq client. Every call goes
                through it, so key switching works as everywhere else.
            verbose (bool): Default: False.

        Returns:
            None.

        Example:
            probe_maker = RewordedProbeMaker(GroqClient())
        """
        self.groq_client = groq_client
        self.verbose = verbose
        self.number_of_helper_calls = 0

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def make_probes(self, conversation, save_path, start_fresh=False, max_probes=0):
        """Reword every usable question of a conversation, saving after each one.

        A usable question has evidence turns and is not an abstention question.
        Questions already in the save file are not asked again.

        Args:
            conversation (dict): One conversation in the common format.
            save_path (pathlib.Path): The JSON file for the probes. Its folder is
                made if needed.
            start_fresh (bool): If True, ignore the saved probes and reword every
                question again. Default: False.
            max_probes (int): 0 = every usable question; more than 0 = only
                max_probes questions, spread evenly over the conversation (for a
                quick, cheap try). Default: 0.

        Returns:
            list of dict: One probe per question, in question order:
                question_id (str), original_question (str), reworded_question (str),
                evidence_turn_numbers (list of int), shared_words (list of str:
                words the reworded question still shares with the question or
                the evidence, names left out).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today. The
                probes made so far are already saved; run again tomorrow.

        Example:
            probes = probe_maker.make_probes(conversation, save_path, max_probes=5)
            # probes[0]["reworded_question"] -> "Has Nate ever come out on top in a gaming competition?"
        """
        self._print("make_probes", f"received {conversation['conversation_id']}, start_fresh={start_fresh}, max_probes={max_probes}")

        # Step 1: the questions to reword.
        usable_questions = self._find_usable_questions(conversation["questions"], max_probes)

        # Step 2: the probes saved earlier (none when starting fresh).
        saved_probe_by_id = {}
        if not start_fresh:
            saved_probe_by_id = self._load_saved_probes(save_path)

        # Step 3: the speakers' names, which may be shared (they are not "the answer's words").
        speaker_words = self._find_speaker_words(conversation["turns"])

        # Step 4: reword the questions that are not saved yet, saving after each one.
        questions_to_do = []
        for question in usable_questions:
            if question["question_id"] not in saved_probe_by_id:
                questions_to_do.append(question)

        tqdm.write(
            f"Reworded probes: {len(usable_questions) - len(questions_to_do)} saved, "
            f"{len(questions_to_do)} to make (1 helper call each)"
        )

        for question in tqdm(questions_to_do, desc="Rewording", unit="question"):
            evidence_lines = self._find_evidence_lines(conversation["turns"], question["evidence_turn_numbers"])
            reworded_question = self._ask_helper_model(question["question"], evidence_lines)
            shared_words = self._find_shared_words(reworded_question, question["question"], evidence_lines, speaker_words)

            saved_probe_by_id[question["question_id"]] = {
                "question_id": question["question_id"],
                "original_question": question["question"],
                "reworded_question": reworded_question,
                "evidence_turn_numbers": question["evidence_turn_numbers"],
                "shared_words": shared_words,
            }
            self._save_probes(saved_probe_by_id, save_path)

        # Step 5: the probes in question order.
        probes = []
        for question in usable_questions:
            probes.append(saved_probe_by_id[question["question_id"]])

        self._print("make_probes", f"returned {len(probes)} probes ({self.number_of_helper_calls} new helper calls)")
        return probes

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _find_usable_questions(self, questions, max_probes):
        """Keep questions with evidence turns that are not abstention questions.

        Args:
            questions (list of dict): Questions in the common format.
            max_probes (int): 0 = all; more than 0 = max_probes questions spread
                evenly over the list (so every age group is covered).

        Returns:
            list of dict: The usable (or picked) questions, in order.

        Example:
            self._find_usable_questions(conversation["questions"], 5)
            # -> 5 questions: the 1st, 41st, 81st, 120th and 160th of 199
        """
        usable_questions = []
        for question in questions:
            if question["is_abstention"]:
                continue
            if len(question["evidence_turn_numbers"]) == 0:
                continue
            usable_questions.append(question)

        # All of them, or fewer questions than asked for: keep every one.
        if max_probes <= 0 or max_probes >= len(usable_questions):
            return usable_questions

        # Otherwise pick max_probes questions spread EVENLY over the list. LoCoMo
        # lists its questions roughly in conversation order, so the first N would
        # all be about the oldest sessions; spreading them covers every age group.
        step = len(usable_questions) / max_probes
        picked_questions = []
        for pick_number in range(max_probes):
            picked_index = int(pick_number * step)
            picked_questions.append(usable_questions[picked_index])
        return picked_questions

    def _find_speaker_words(self, turns):
        """The cleaned words of every speaker name (allowed to be shared).

        Args:
            turns (list of dict): The conversation's turns.

        Returns:
            list of str: For example ["joanna", "nate"].

        Example:
            self._find_speaker_words(conversation["turns"])  # -> ["joanna", "nate"]
        """
        speaker_words = []
        for turn in turns:
            for word in clean_words(turn["speaker"]):
                if word not in speaker_words:
                    speaker_words.append(word)
        return speaker_words

    def _find_evidence_lines(self, turns, evidence_turn_numbers):
        """The evidence turns as lines "Speaker: text".

        Args:
            turns (list of dict): The conversation's turns (turn_number = position).
            evidence_turn_numbers (list of int): The question's evidence turns.

        Returns:
            list of str: One line per evidence turn, in the given order.

        Example:
            self._find_evidence_lines(turns, [3])  # -> ["Nate: I won my first video game tournament ..."]
        """
        evidence_lines = []
        for turn_number in evidence_turn_numbers:
            turn = turns[turn_number]
            evidence_lines.append(f"{turn['speaker']}: {turn['text']}")
        return evidence_lines

    def _ask_helper_model(self, original_question, evidence_lines):
        """Ask the helper model for one reworded question.

        Args:
            original_question (str): The LoCoMo question.
            evidence_lines (list of str): The answer turns ("Speaker: text").

        Returns:
            str: The reworded question, cleaned (see _clean_reply). If the reply
                is empty, the original question is returned so the run continues
                (it then shows up with many shared words).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            self._ask_helper_model("Did Nate win a video game tournament?", ["Nate: I won ..."])
            # -> "Has Nate ever come out on top in a gaming competition?"
        """
        # Build the user message: the question, then its answer turns.
        prompt_lines = [f"Original question: {original_question}", "Answer turns:"]
        for evidence_line in evidence_lines:
            prompt_lines.append(f"- {evidence_line}")
        prompt_lines.append("Rewritten:")
        prompt_text = "\n".join(prompt_lines)

        messages = make_messages(REWORD_SYSTEM_PROMPT, prompt_text)
        reply = self.groq_client.ask_helper_model(messages)
        self.number_of_helper_calls = self.number_of_helper_calls + 1

        reworded_question = self._clean_reply(reply.text)
        if reworded_question == "":
            reworded_question = original_question

        self._print("_ask_helper_model", f"{original_question!r} -> {reworded_question!r}")
        return reworded_question

    def _clean_reply(self, reply_text):
        """Keep only the question: first non-empty line, without a label or quotes.

        Args:
            reply_text (str): The helper model's reply.

        Returns:
            str: The cleaned question ("" if nothing is left).

        Example:
            self._clean_reply('Rewritten: "Has Nate won a gaming contest?"')
            # -> "Has Nate won a gaming contest?"
        """
        for line in str(reply_text).splitlines():
            cleaned_line = line.strip()
            if cleaned_line == "":
                continue

            # Drop a leading label such as "Rewritten:".
            if cleaned_line.lower().startswith("rewritten:"):
                cleaned_line = cleaned_line[len("rewritten:"):].strip()

            # Drop surrounding quotes.
            cleaned_line = cleaned_line.strip('"').strip("'").strip()
            return cleaned_line

        return ""

    def _find_shared_words(self, reworded_question, original_question, evidence_lines, speaker_words):
        """Words the reworded question still shares with the original question or the evidence.

        Words are cleaned the same way as in keyword search (small letters,
        stop words removed, simple stems), and speaker names are left out.

        Args:
            reworded_question (str): The helper model's question.
            original_question (str): The LoCoMo question.
            evidence_lines (list of str): The answer turns.
            speaker_words (list of str): Cleaned speaker names (allowed).

        Returns:
            list of str: The shared words ([] = a fully reworded probe).

        Example:
            self._find_shared_words("Has Nate won a gaming contest?", "Did Nate win ...",
                                    ["Nate: I won my first video game tournament"], ["nate"])
            # -> ["won"]
        """
        original_words = clean_words(original_question)
        for evidence_line in evidence_lines:
            for word in clean_words(evidence_line):
                if word not in original_words:
                    original_words.append(word)

        shared_words = []
        for word in clean_words(reworded_question):
            if word in speaker_words:
                continue
            if word in original_words:
                shared_words.append(word)
        return shared_words

    def _load_saved_probes(self, save_path):
        """Load the probes saved earlier ({} if there are none).

        Args:
            save_path (pathlib.Path): The probes file.

        Returns:
            dict: {question_id: probe}.

        Example:
            self._load_saved_probes(save_path)  # -> {"conv-42_q0": {...}, ...}
        """
        if not save_path.exists():
            return {}

        with open(save_path, "r", encoding="utf-8") as saved_file:
            saved_probes = json.load(saved_file)

        saved_probe_by_id = {}
        for probe in saved_probes:
            saved_probe_by_id[probe["question_id"]] = probe

        tqdm.write(f"Loaded {len(saved_probe_by_id)} saved probes from {config.show_path(save_path)}")
        return saved_probe_by_id

    def _save_probes(self, probe_by_id, save_path):
        """Save every probe made so far (called after each new probe).

        Args:
            probe_by_id (dict): {question_id: probe}.
            save_path (pathlib.Path): The probes file.

        Returns:
            None.

        Example:
            self._save_probes(saved_probe_by_id, save_path)
        """
        probes = []
        for question_id in probe_by_id:
            probes.append(probe_by_id[question_id])

        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as save_file:
            json.dump(probes, save_file, indent=2, ensure_ascii=False)

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"[RewordedProbeMaker.{function_name}] {message}")
