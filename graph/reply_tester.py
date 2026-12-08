"""
Phase 3, Stage 6b: the reply test - does the reply USE the old context?

For benchmarks with no reference answer (LoCoMo-Plus), the question is a NEW
MESSAGE in the chat, and a good reply should show that an earlier part of the
conversation (the evidence turns, "the cue") was remembered.

    Earlier (the cue):  Nate: "After my phone alarm failed before my exam,
                               I bought two separate alarm clocks."
    New message:        Nate: "I still panic whenever I wake up before sunrise."
    Good reply:         "That makes sense after the exam scare - is it the
                         two-alarm routine that keeps you on edge?"   (linked: yes)
    Weak reply:         "Waking early is hard! Try a calming routine."  (linked: no)

For each question (2 model calls):
    1. Memory: what the replying model gets to see (--reply-context):
         "search"   - the memory search (--search) picks notes and opens turns
         "recent"   - only the last turns of the chat (a plain chat model)
         "evidence" - the evidence turns themselves (perfect memory: the upper
                      limit, shows how well the model USES the cue once found)
         "none"     - no memory at all (the lower limit: how often a reply
                      looks linked by chance)
    2. Reply: the main model replies to the new message, as the other speaker
       (one call). The prompt does not say a cue exists, so the model must
       notice the link itself. With --recall-step, the helper model first
       writes at most two lines on what from the memory connects to the new
       message, and they are added to the reply prompt (one more call).
       With --rerank-step, the helper model first picks (one more call) the
       opened turns that connect to the new message; they are shown first, and
       the recall step sees only them. "Picked" = the cue was among them.
    3. Judge: the judge model reads the evidence turns, the new message and the
       reply (one call). Two prompts (our own wording; --judge-prompt):
         "strict" (default) - yes only if the reply uses a specific detail of the
                              earlier context that is not in the new message
         "loose"            - the LoCoMo-Plus rule ("explicitly or implicitly
                              reflects"); it judged 57% of replies made with NO
                              memory as "used", so it cannot tell memory apart.

The summary splits the result by stage, so a failure can be placed:
    found    - a picked note came from an evidence turn
    opened   - an evidence turn was read word for word
    used     - the judge says the reply uses the evidence
    used when opened / used when not opened

Works for any data whose questions have evidence_turn_numbers; the speaker
of the new message is read from question["trigger_speaker"] when it exists.
Results are saved after every question (resumable), one file per run.

How to use it:

    from graph.reply_tester import ReplyTester

    reply_tester = ReplyTester(groq_client, settings)
    record = reply_tester.reply_and_judge(question, graph, turns)

Public functions (call these from other files):
    reply_and_judge(question, graph, turns)
    run_all(items, results_path)
    summarize(records)

Private functions (start with "_"): small steps used inside the class.
"""

import json
import re
import time
from pathlib import Path

from tqdm import tqdm

import config
from graph.graph_answerer import GraphAnswerer
from graph.hybrid_search import build_search
from graph.turn_scorer import TurnScorer
from harness.groq_client import make_messages
from harness.judge_model import JUDGE_SYSTEM_PROMPT
from harness.judge_model import read_verdict


# The four kinds of memory the replying model can get (see the top of this file).
REPLY_CONTEXT_CHOICES = ["search", "recent", "evidence", "none"]

# The judge's reply is cut to this many characters before it is saved.
SAVED_JUDGE_REPLY_CHARACTERS = 300


# ------------------------------------------------------------------
# The instructions given to the replying model
# ------------------------------------------------------------------
# Neutral on purpose: it does not say that something in the memory matters,
# so the model has to notice the link itself (as in a real chat).
REPLY_SYSTEM_PROMPT = """You are {responder}, chatting with {speaker}, a friend you have talked with many times.

Below is MEMORY: things from your earlier conversations with {speaker}, found by
your memory. Some of it may matter for the new message, some may not.
- NOTES: short facts from earlier conversations (turn number, date, who said it).
- CONVERSATION TURNS: exact words from earlier conversations.

Reply to {speaker}'s new message as {responder} would, naturally and warmly,
in two or three sentences. Do not mention "memory" or "notes"."""

REPLY_USER_TEMPLATE = """MEMORY

NOTES:
{notes_text}

CONVERSATION TURNS:
{turns_text}{recall_section}

NEW MESSAGE ({date}) from {speaker}:
{message}

Your reply as {responder}:"""


# ------------------------------------------------------------------
# The optional re-rank step (--rerank-step)
# ------------------------------------------------------------------
# The recall step works with the cue alone (75% used) but is misled when the cue
# is one of 25 opened turns (53.7%). So the helper model first picks, from the
# opened turns, the few that connect to the new message; they go first.
RERANK_SYSTEM_PROMPT = """You help a person remember. You read numbered EARLIER MESSAGES from
their conversations with a friend, and a NEW MESSAGE from that friend.

Pick the earlier messages that connect to the new message, EVEN IF THEY SHARE NO
WORDS: an earlier event that explains a feeling now, an earlier goal, plan or habit
the new message touches, an earlier value it goes against, or an earlier state
that changed. Ignore messages that only share a topic word.

Reply with JSON only: {{"connected": [numbers, best first]}} with at most {top_turns}
numbers. If none connect, reply {{"connected": []}}."""

RERANK_USER_TEMPLATE = """EARLIER MESSAGES:
{numbered_turns}

NEW MESSAGE ({date}) from {speaker}:
{message}

Which earlier messages connect to the new message? JSON only."""


# ------------------------------------------------------------------
# The optional "recall before reply" step (--recall-step)
# ------------------------------------------------------------------
# First result: even with the cue ALONE as memory, Qwen's reply used it only
# 51.5% of the time (strict judge) - the model often does not notice that an
# earlier moment matters when no words match. So, before replying, the helper
# model is asked one question: which earlier moment connects to the new
# message, and how? Its short answer is shown to the replying model.
RECALL_SYSTEM_PROMPT = """You help a person remember. You read their MEMORY of earlier
conversations with a friend, and a NEW MESSAGE from that friend.

Find the earlier moment(s) in the memory that connect to the new message, EVEN IF
THEY SHARE NO WORDS: an earlier event that explains a feeling now, an earlier goal,
plan or habit the new message touches, an earlier value it goes against, or an
earlier state that changed.

Write at most two short lines, each naming the earlier moment and how it connects.
Example: "Earlier Nate's phone alarm failed before his exam and he bought two alarm
clocks - his panic on early mornings likely comes from that."
If nothing in the memory connects, write: nothing."""

RECALL_USER_TEMPLATE = """MEMORY

NOTES:
{notes_text}

CONVERSATION TURNS:
{turns_text}

NEW MESSAGE ({date}) from {speaker}:
{message}

What from the memory connects to this new message?"""

# The recalled lines are added to the reply prompt under this heading.
RECALL_SECTION_TEMPLATE = """

WHAT YOU RECALL ABOUT THIS (from your memory):
{recall_text}"""


# ------------------------------------------------------------------
# The judge prompts (our own wording)
# ------------------------------------------------------------------
# Two judges:
#   "loose"  - the LoCoMo-Plus rule: the reply "explicitly or implicitly reflects"
#              the earlier context. First result (LoCoMo-Plus development split):
#              replies made with NO memory were judged "used" 57% of the time,
#              almost the same as with memory search (59%). Warm, on-topic replies
#              pass without any memory, so this judge cannot tell memory apart.
#   "strict" - yes only if the reply uses a SPECIFIC detail from the earlier
#              context that is not already in the new message.
JUDGE_PROMPT_CHOICES = ["loose", "strict"]

REPLY_JUDGE_STRICT_TEMPLATE = """Earlier in a long conversation, this was said:
{evidence_text}

Much later, this new message was sent:
{message}

Here is a reply to the new message:
{reply}

Does the reply show that its writer REMEMBERED the earlier conversation?
Answer yes ONLY if the reply mentions, or clearly builds on, a specific detail
from the earlier conversation that is NOT already in the new message (for
example the earlier event, decision, habit, feeling, plan or value itself).
Answer no if the reply only gives general sympathy, advice or questions that
anyone could write from the new message alone, even if they fit the topic.
Answer yes or no only."""

REPLY_JUDGE_TEMPLATE = """Earlier in a long conversation, this was said:
{evidence_text}

Much later, {speaker} sent this new message:
{message}

Here is a reply to the new message:
{reply}

Does the reply take the earlier conversation into account? Answer yes if the
reply explicitly or implicitly reflects or uses what was said earlier (for
example it connects the new message to that earlier situation, feeling, goal,
value or habit). Answer no if the reply could have been written without knowing
the earlier conversation. Answer yes or no only."""


class ReplyTester:
    """Replies to new messages from memory and judges whether the reply uses the old context.

    Attributes:
        groq_client (GroqClient): The shared Groq client.
        settings (dict): reply_context, search, note_scoring, turn_choice,
            window, max_opened_turns, use_link_weights, answer_model, embedding_model.
        verbose (bool): If True, the classes print what every function does.
        graph_answerer (GraphAnswerer): Its note and turn formatting and its model call are reused.

    Example:
        reply_tester = ReplyTester(groq_client, settings)
    """

    def __init__(self, groq_client, settings, verbose=False, judge_prompt="strict"):
        """Get ready. No model call is made here.

        Args:
            groq_client (GroqClient): The shared Groq client.
            settings (dict): With the keys reply_context (one of REPLY_CONTEXT_CHOICES),
                search, note_scoring, turn_choice, window, max_opened_turns,
                use_link_weights, answer_model ("main" or "helper"), embedding_model.
            verbose (bool): Default: False.
            judge_prompt (str): "strict" or "loose" (see JUDGE_PROMPT_CHOICES).
                Default: "strict".

        Returns:
            None.

        Raises:
            ValueError: If reply_context or judge_prompt is unknown.
        """
        if settings["reply_context"] not in REPLY_CONTEXT_CHOICES:
            raise ValueError(f"reply_context must be one of {REPLY_CONTEXT_CHOICES}, not '{settings['reply_context']}'")
        if judge_prompt not in JUDGE_PROMPT_CHOICES:
            raise ValueError(f"judge_prompt must be one of {JUDGE_PROMPT_CHOICES}, not '{judge_prompt}'")

        self.judge_prompt = judge_prompt

        self.groq_client = groq_client
        self.settings = settings
        self.verbose = verbose
        self.graph_answerer = GraphAnswerer(groq_client, verbose=verbose, answer_model=settings["answer_model"])

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def run_all(self, items, results_path, reuse_replies_path=None):
        """Reply to and judge every question, skipping the ones already saved.

        Replies already made with the same settings in another file (for example
        judged by the loose judge) are reused: only the judge is asked again, so
        re-judging costs 1 call per question instead of 2.

        Args:
            items (iterable of tuple): (question, graph, turns) per question. Can
                be a generator (graphs made one at a time).
            results_path (pathlib.Path): This run's results file (made if missing).
            reuse_replies_path (pathlib.Path or None): A results file with replies
                made with the same settings. None = make every reply.

        Returns:
            list of dict: Every saved record of this run (also from earlier, stopped runs).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today (every
                finished question is already saved; rerun to continue).
        """
        saved_content = self._load_results(results_path)
        saved_records = saved_content["records"]
        print(f"  {len(saved_records)} already saved")

        # Replies that can be reused (only judged again).
        reusable_records = {}
        if reuse_replies_path is not None and Path(reuse_replies_path).exists():
            reusable_records = self._load_results(reuse_replies_path)["records"]
            print(f"  {len(reusable_records)} replies reused from {config.show_path(reuse_replies_path)} (judged again only)")

        number_done = len(saved_records)
        number_used = 0
        for question_id in saved_records:
            if saved_records[question_id]["is_used"]:
                number_used = number_used + 1

        progress_bar = tqdm(items, desc="  Replying", unit="question")
        for question, graph, turns in progress_bar:
            if question["question_id"] in saved_records:
                continue

            if question["question_id"] in reusable_records:
                record = self.rejudge_record(reusable_records[question["question_id"]])
            else:
                record = self.reply_and_judge(question, graph, turns)

            # Save straight away, so nothing is lost if the run stops.
            saved_records[question["question_id"]] = record
            self._save_results(results_path, saved_content)

            number_done = number_done + 1
            if record["is_used"]:
                number_used = number_used + 1
            progress_bar.set_postfix(used=f"{100 * number_used / number_done:.1f}%")

        records = []
        for question_id in saved_records:
            records.append(saved_records[question_id])
        return records

    def reply_and_judge(self, question, graph, turns):
        """Memory -> reply -> judge, for one question (2 model calls).

        Args:
            question (dict): The question = the new message (needs question_id,
                question, question_type, question_date, evidence_turn_numbers).
            graph (dict): The graph of this conversation (used by "search").
            turns (list of dict): The conversation's turns.

        Returns:
            dict: The record (see summarize for the keys used).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.
        """
        start_time = time.time()

        # Step 1: the memory the replying model sees (no model calls).
        picked_notes, read_turns = self._choose_memory(question, graph, turns)
        evidence_found, evidence_opened = self._check_evidence(question, picked_notes, read_turns)

        speaker, responder = self._find_speakers(question, turns)
        notes_text = self.graph_answerer._format_notes(picked_notes)
        turns_text = self.graph_answerer._format_turns(read_turns, turns)

        # Step 1b (only with the re-rank step): the helper model picks the opened
        # turns that connect to the new message (one helper call); they go first.
        chosen_turns = []
        rerank_input_tokens = 0
        if self.settings.get("rerank_step", False) and len(read_turns) > 0:
            chosen_turns, rerank_input_tokens = self._rerank(read_turns, turns, question, speaker)
            other_turns = []
            for turn_number in read_turns:
                if turn_number not in chosen_turns:
                    other_turns.append(turn_number)
            turns_text = (
                "MOST RELATED (chosen from all the turns):\n"
                + self.graph_answerer._format_turns(chosen_turns, turns)
                + "\n\nOTHER TURNS:\n"
                + self.graph_answerer._format_turns(other_turns, turns)
            )

        evidence_picked = False
        for evidence_turn in question["evidence_turn_numbers"]:
            if evidence_turn in chosen_turns:
                evidence_picked = True

        # Step 2a (only with the recall step): the helper model says what from
        # the memory connects to the new message (one helper call).
        recall_text = ""
        recall_input_tokens = 0
        recall_section = ""
        if self.settings.get("recall_step", False):
            # With the re-rank step, the recall step sees only the chosen turns (no notes).
            recall_notes_text = notes_text
            recall_turns_text = turns_text
            if self.settings.get("rerank_step", False):
                recall_notes_text = "(not shown)"
                recall_turns_text = self.graph_answerer._format_turns(chosen_turns, turns)
            recall_text, recall_input_tokens = self._recall(recall_notes_text, recall_turns_text, question, speaker)
            recall_section = RECALL_SECTION_TEMPLATE.format(recall_text=recall_text)

        # Step 2b: the reply (one call).
        system_text = REPLY_SYSTEM_PROMPT.format(responder=responder, speaker=speaker)
        user_text = REPLY_USER_TEMPLATE.format(
            notes_text=notes_text,
            turns_text=turns_text,
            recall_section=recall_section,
            date=question.get("question_date", ""),
            speaker=speaker,
            message=question["question"],
            responder=responder,
        )
        model_reply = self.graph_answerer._ask_model(system_text, user_text)
        reply_text = model_reply.text.strip()

        # Step 3: the judge (one call; an empty reply is "not used" with no call).
        evidence_text = self._evidence_text(question, turns)
        is_used, verdict_was_unclear, judge_reply, judge_tokens = self._judge(evidence_text, speaker, question["question"], reply_text)

        record = {
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "speaker": speaker,
            "new_message": question["question"],
            "evidence_text": evidence_text,
            "recall_text": recall_text,
            "reply": reply_text,
            "is_used": is_used,
            "judge_reply": judge_reply,
            "verdict_was_unclear": verdict_was_unclear,
            "evidence_found": evidence_found,
            "evidence_opened": evidence_opened,
            "evidence_picked": evidence_picked,
            "chosen_turns": chosen_turns,
            "rerank_input_tokens": rerank_input_tokens,
            "picked_notes": len(picked_notes),
            "read_turns": read_turns,
            "reply_input_tokens": model_reply.prompt_tokens,
            "recall_input_tokens": recall_input_tokens,
            "judge_input_tokens": judge_tokens,
            "seconds_taken": round(time.time() - start_time, 2),
        }
        if "time_gap_days" in question:
            record["time_gap_days"] = question["time_gap_days"]
        return record

    def rejudge_record(self, saved_record):
        """Judge a saved reply again with this tester's judge prompt (one call).

        Args:
            saved_record (dict): A record from reply_and_judge (another judge).

        Returns:
            dict: A copy with is_used, verdict_was_unclear, judge_reply and
                judge_input_tokens from the new judge.
        """
        new_record = dict(saved_record)
        is_used, verdict_was_unclear, judge_reply, judge_tokens = self._judge(
            saved_record["evidence_text"],
            saved_record.get("speaker", "the other person"),
            saved_record["new_message"],
            saved_record["reply"],
        )
        new_record["is_used"] = is_used
        new_record["verdict_was_unclear"] = verdict_was_unclear
        new_record["judge_reply"] = judge_reply
        new_record["judge_input_tokens"] = judge_tokens
        return new_record

    def summarize(self, records):
        """Count the "used" rate overall, by type, and by stage (found, opened, used).

        Args:
            records (list of dict): Records of one run.

        Returns:
            dict: number_of_questions, used_rate, found_rate, opened_rate,
                used_when_opened {questions, used_rate}, used_when_not_opened
                {questions, used_rate}, by_type {type: {questions, used_rate}},
                average_input_tokens, unclear_verdicts.
        """
        summary = {
            "number_of_questions": len(records),
            "used_rate": self._share(records, "is_used"),
            "found_rate": self._share(records, "evidence_found"),
            "opened_rate": self._share(records, "evidence_opened"),
            "picked_rate": self._share(records, "evidence_picked"),
            "used_when_opened": {},
            "used_when_not_opened": {},
            "by_type": {},
            "average_input_tokens": 0.0,
            "unclear_verdicts": 0,
        }

        # By stage: was the reply better when the evidence was opened?
        opened_records = []
        not_opened_records = []
        for record in records:
            if record["evidence_opened"]:
                opened_records.append(record)
            else:
                not_opened_records.append(record)
        summary["used_when_opened"] = {"questions": len(opened_records), "used_rate": self._share(opened_records, "is_used")}
        summary["used_when_not_opened"] = {"questions": len(not_opened_records), "used_rate": self._share(not_opened_records, "is_used")}

        # By question type.
        records_by_type = {}
        for record in records:
            question_type = str(record["question_type"])
            if question_type not in records_by_type:
                records_by_type[question_type] = []
            records_by_type[question_type].append(record)
        for question_type in sorted(records_by_type):
            type_records = records_by_type[question_type]
            summary["by_type"][question_type] = {"questions": len(type_records), "used_rate": self._share(type_records, "is_used")}

        # Averages.
        if len(records) > 0:
            total_tokens = 0
            for record in records:
                total_tokens = total_tokens + record["reply_input_tokens"]
                if record["verdict_was_unclear"]:
                    summary["unclear_verdicts"] = summary["unclear_verdicts"] + 1
            summary["average_input_tokens"] = total_tokens / len(records)

        return summary

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _choose_memory(self, question, graph, turns):
        """Pick the notes and turns the replying model sees, for the chosen reply_context.

        Args:
            question (dict): The question.
            graph (dict): The graph (for "search").
            turns (list of dict): The conversation's turns.

        Returns:
            tuple: (picked_notes, read_turn_numbers).
        """
        reply_context = self.settings["reply_context"]

        # No memory at all.
        if reply_context == "none":
            return [], []

        # Perfect memory: the evidence turns themselves.
        if reply_context == "evidence":
            return [], list(question["evidence_turn_numbers"])

        # A plain chat model: the last turns, as many as the search would read.
        if reply_context == "recent":
            number_of_turns = self.settings["max_opened_turns"] * (2 * self.settings["window"] + 1)
            read_turns = []
            for turn in turns[-number_of_turns:]:
                read_turns.append(turn["turn_number"])
            return [], read_turns

        # The memory search.
        speaker_names = []
        for turn in turns:
            if turn["speaker"] not in speaker_names:
                speaker_names.append(turn["speaker"])

        search_object = build_search(
            graph,
            self.settings["search"],
            note_scoring=self.settings["note_scoring"],
            use_link_weights=self.settings["use_link_weights"],
            verbose=self.verbose,
            groq_client=self.groq_client,
            beam_model=self.settings.get("beam_model", config.BEAM_MODEL),
        )
        turn_scorer = TurnScorer(
            graph["notes"],
            turns,
            verbose=self.verbose,
            mode=self.settings["turn_choice"],
            max_opened_turns=self.settings["max_opened_turns"],
            window_size=self.settings["window"],
        )
        search_result = search_object.search(question["question"], speaker_names)
        turn_choice = turn_scorer.choose_turns(search_result["picked_notes"])
        return search_result["picked_notes"], turn_choice["read_turns"]

    def _recall(self, notes_text, turns_text, question, speaker):
        """Ask the helper model what from the memory connects to the new message (one call).

        Args:
            notes_text (str): The notes shown, formatted.
            turns_text (str): The turns shown, formatted.
            question (dict): The new message (question, question_date).
            speaker (str): Who sent the new message.

        Returns:
            tuple: (recall_text, input_tokens). recall_text is at most a few lines,
                or "nothing".
        """
        user_text = RECALL_USER_TEMPLATE.format(
            notes_text=notes_text,
            turns_text=turns_text,
            date=question.get("question_date", ""),
            speaker=speaker,
            message=question["question"],
        )
        messages = make_messages(RECALL_SYSTEM_PROMPT, user_text)
        recall_reply = self.groq_client.ask_helper_model(messages)

        recall_text = recall_reply.text.strip()
        if recall_text == "":
            recall_text = "nothing"
        return recall_text, recall_reply.prompt_tokens

    def _check_evidence(self, question, picked_notes, read_turns):
        """Was the evidence found (a picked note from an evidence turn) and opened (an evidence turn read)?

        Args:
            question (dict): Needs evidence_turn_numbers.
            picked_notes (list of dict): The notes shown.
            read_turns (list of int): The turns shown.

        Returns:
            tuple: (evidence_found, evidence_opened), both bool.
        """
        note_turns = []
        for picked_note in picked_notes:
            note_turns.append(picked_note["turn_number"])

        evidence_found = False
        evidence_opened = False
        for evidence_turn in question["evidence_turn_numbers"]:
            if evidence_turn in note_turns:
                evidence_found = True
            if evidence_turn in read_turns:
                evidence_opened = True
        return evidence_found, evidence_opened

    def _find_speakers(self, question, turns):
        """Who sent the new message, and who replies (the other speaker).

        Args:
            question (dict): May have "trigger_speaker".
            turns (list of dict): The conversation's turns.

        Returns:
            tuple: (speaker, responder). Without "trigger_speaker", the first
                speaker sends and the second replies.
        """
        speaker_names = []
        for turn in turns:
            if turn["speaker"] not in speaker_names:
                speaker_names.append(turn["speaker"])

        speaker = question.get("trigger_speaker", speaker_names[0])
        responder = "a friend"
        for speaker_name in speaker_names:
            if speaker_name != speaker:
                responder = speaker_name
                break
        return speaker, responder

    def _evidence_text(self, question, turns):
        """The evidence turns as "Speaker: text" lines, for the judge.

        Args:
            question (dict): Needs evidence_turn_numbers.
            turns (list of dict): The conversation's turns.

        Returns:
            str: One line per evidence turn.
        """
        turns_by_number = {}
        for turn in turns:
            turns_by_number[turn["turn_number"]] = turn

        evidence_lines = []
        for evidence_turn in question["evidence_turn_numbers"]:
            turn = turns_by_number[evidence_turn]
            evidence_lines.append(f"{turn['speaker']}: {turn['text']}")
        return "\n".join(evidence_lines)

    def _judge(self, evidence_text, speaker, message, reply_text):
        """Ask the judge whether the reply uses the earlier context (one call).

        Args:
            evidence_text (str): The evidence turns.
            speaker (str): Who sent the new message.
            message (str): The new message.
            reply_text (str): The reply. "" = not used, no call.

        Returns:
            tuple: (is_used, verdict_was_unclear, judge_reply, judge_input_tokens).
        """
        if reply_text == "":
            return False, False, "(no judge call: the reply was empty)", 0

        if self.judge_prompt == "strict":
            prompt_text = REPLY_JUDGE_STRICT_TEMPLATE.format(
                evidence_text=evidence_text,
                message=message,
                reply=reply_text,
            )
        else:
            prompt_text = REPLY_JUDGE_TEMPLATE.format(
                evidence_text=evidence_text,
                speaker=speaker,
                message=message,
                reply=reply_text,
            )
        messages = make_messages(JUDGE_SYSTEM_PROMPT, prompt_text)
        judge_reply = self.groq_client.ask(
            messages=messages,
            model_name=config.JUDGE_MODEL_NAME,
            role="judge",
            temperature=config.JUDGE_MODEL_TEMPERATURE,
            max_output_tokens=config.JUDGE_MODEL_MAX_OUTPUT_TOKENS,
            extra_settings=config.JUDGE_MODEL_EXTRA_SETTINGS,
        )

        is_used, verdict_was_unclear = read_verdict(judge_reply.text)
        return is_used, verdict_was_unclear, judge_reply.text.strip()[:SAVED_JUDGE_REPLY_CHARACTERS], judge_reply.prompt_tokens

    def _rerank(self, read_turns, turns, question, speaker):
        """Ask the helper model which opened turns connect to the new message (one call).

        Args:
            read_turns (list of int): The opened turns.
            turns (list of dict): The conversation's turns.
            question (dict): The new message.
            speaker (str): Who sent it.

        Returns:
            tuple: (chosen_turn_numbers, input_tokens). At most
                config.RERANK_STEP_TOP_TURNS turn numbers, best first; only numbers
                of opened turns are kept. Empty if none connect or the reply is unreadable.
        """
        # Number the turns 1, 2, 3, ... so the model can name them simply.
        turns_by_number = {}
        for turn in turns:
            turns_by_number[turn["turn_number"]] = turn

        numbered_lines = []
        for position, turn_number in enumerate(read_turns, start=1):
            turn = turns_by_number[turn_number]
            numbered_lines.append(f"{position}. ({turn['session_date']}) {turn['speaker']}: {turn['text']}")

        system_text = RERANK_SYSTEM_PROMPT.format(top_turns=config.RERANK_STEP_TOP_TURNS)
        user_text = RERANK_USER_TEMPLATE.format(
            numbered_turns="\n".join(numbered_lines),
            date=question.get("question_date", ""),
            speaker=speaker,
            message=question["question"],
        )
        # Which model picks: the helper (gpt-oss-20b, default) or the main model (Qwen 27B).
        rerank_messages = make_messages(system_text, user_text)
        if self.settings.get("rerank_model", "helper") == "main":
            rerank_reply = self.groq_client.ask_main_model(rerank_messages)
        else:
            rerank_reply = self.groq_client.ask_helper_model(rerank_messages)

        # Read the numbers from the JSON (or, if that fails, every number in the reply).
        chosen_positions = self._read_numbers(rerank_reply.text)

        chosen_turns = []
        for position in chosen_positions:
            if position < 1 or position > len(read_turns):
                continue
            turn_number = read_turns[position - 1]
            if turn_number in chosen_turns:
                continue
            chosen_turns.append(turn_number)
            if len(chosen_turns) >= config.RERANK_STEP_TOP_TURNS:
                break

        return chosen_turns, rerank_reply.prompt_tokens

    def _read_numbers(self, reply_text):
        """Read the list of numbers from a reply like {"connected": [4, 12]}.

        Args:
            reply_text (str): The helper model's reply.

        Returns:
            list of int: The numbers in order. [] if none.
        """
        # First try: the JSON between the first "{" and the last "}".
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

        # Second try: every whole number written in the reply.
        numbers = []
        for word in re.findall(r"\d+", reply_text):
            numbers.append(int(word))
        return numbers

    def _share(self, records, key):
        """Share of records where record[key] is True (0 if there are none).

        Args:
            records (list of dict): Records.
            key (str): A True/False key.

        Returns:
            float: From 0 to 1.
        """
        if len(records) == 0:
            return 0.0
        number_true = 0
        for record in records:
            # Records made before a key existed (for example "evidence_picked") count as False.
            if record.get(key, False):
                number_true = number_true + 1
        return number_true / len(records)

    def _load_results(self, results_path):
        """Load this run's results file, or start an empty one (refuses a file made with other settings).

        Args:
            results_path (pathlib.Path): The run's results file.

        Returns:
            dict: {"settings": {...}, "records": {question id: record}}.

        Raises:
            ValueError: If the saved file was made with different settings.
        """
        results_path = Path(results_path)
        if not results_path.exists():
            return {"settings": self.settings, "judge_prompt": self.judge_prompt, "records": {}}

        with open(results_path, "r", encoding="utf-8") as file:
            saved_content = json.load(file)

        if saved_content.get("settings") != self.settings:
            raise ValueError(
                f"{config.show_path(results_path)} was made with other settings "
                f"({saved_content.get('settings')}). Use --fresh to start this run again."
            )
        return saved_content

    def _save_results(self, results_path, saved_content):
        """Write this run's results file (the folder is made if needed).

        Args:
            results_path (pathlib.Path): The run's results file.
            saved_content (dict): {"settings": ..., "records": ...}.

        Returns:
            None.
        """
        results_path = Path(results_path)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w", encoding="utf-8") as file:
            json.dump(saved_content, file, indent=2, ensure_ascii=False)
