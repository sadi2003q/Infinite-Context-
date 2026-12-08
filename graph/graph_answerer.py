"""
Phase 3, Stage 4 (try-out): answering a question from what the graph search found.

This is the last step of the reading path, used here to try the graph
memory by hand before the full Stage 6 evaluation:

    question -> GraphSearch (notes) -> TurnScorer (raw turns) -> GraphAnswerer -> answer

GraphAnswerer builds the context and asks ONE model call:
    system prompt   - how to use the memory (fixed text, MEMORY_ANSWER_SYSTEM_PROMPT)
    user message    - the picked notes (with turn, date, speaker, OLD mark),
                      the raw turns that were read, and the question

Example:
    Question: What is the name of Melanie's dog?
    Context:  - (turn 5, 20 June, 2023, Melanie, fact) Melanie adopted a puppy named Max.
              [turn 5 | 20 June, 2023 | Melanie] Big news: we adopted a puppy! His name is Max.
    Answer:   Max.

How to use it:

    from harness.groq_client import GroqClient
    from graph.graph_answerer import GraphAnswerer

    graph_answerer = GraphAnswerer(GroqClient(), verbose=True)
    answer_result = graph_answerer.answer(question_text, search_result, turn_choice, turns)
    print(answer_result["answer"])

Public functions (call these from other files):
    build_context(question_text, search_result, turn_choice, turns)
    answer(question_text, search_result, turn_choice, turns)

Private functions (start with "_"): small steps used inside the class. They can
still be called directly from graph/test.py to test one step at a time.

With verbose=True, every function prints what it received and what it returned.

All model calls go through harness/groq_client.py (automatic key switching).
"""

from tqdm import tqdm

import config
from harness.groq_client import make_messages


# ------------------------------------------------------------------
# The instructions given to the answering model
# ------------------------------------------------------------------
# The two rules from research_plan.md, section 6 ("use context only when it
# changes the answer; state assumptions"), plus how to read OLD notes.
MEMORY_ANSWER_SYSTEM_PROMPT = """You are a helpful assistant with a long-term memory of earlier conversations.

You get MEMORY found by searching a memory graph:
- NOTES: short facts taken from the conversation. Each one says its turn number,
  date and speaker. A note marked [OLD] was true once but was later replaced by
  a newer note; use it only for questions about the past.
- CONVERSATION TURNS: the exact words of some turns, for details the notes miss.

Rules:
1. Answer the question using the memory. Prefer the newest current information.
2. Use the memory only when it changes the answer.
3. If the memory does not hold the answer, say: "I don't know from the memory."
4. If you had to assume something, say so in one short sentence.
5. Keep the answer short: one or two sentences."""


class GraphAnswerer:
    """Builds the context from a graph search and asks a model to answer.

    Attributes:
        groq_client (GroqClient): The shared Groq client (all model calls go through it).
        verbose (bool): If True, every function prints what it received and returned.
        answer_model (str): "main" (Qwen 27B) or "helper" (gpt-oss-20b).

    Example:
        graph_answerer = GraphAnswerer(groq_client, answer_model="main")
    """

    def __init__(self, groq_client, verbose=False, answer_model=config.MEMORY_ANSWER_MODEL):
        """Get the answerer ready.

        Args:
            groq_client (GroqClient): The shared Groq client.
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.
            answer_model (str): "main" or "helper". Default: config.MEMORY_ANSWER_MODEL.

        Returns:
            None.

        Raises:
            ValueError: If answer_model is not "main" or "helper".

        Example:
            graph_answerer = GraphAnswerer(groq_client, verbose=True)
        """
        if answer_model not in ["main", "helper"]:
            raise ValueError(f"answer_model must be 'main' or 'helper', not '{answer_model}'")

        self.groq_client = groq_client
        self.verbose = verbose
        self.answer_model = answer_model

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def build_context(self, question_text, search_result, turn_choice, turns):
        """Build what the model will see: the system prompt and the user message.

        Steps (each one is a private function below):
            1. _format_notes  - the picked notes, best first
            2. _format_turns  - the raw turns that were read, in order
            3. put the notes, the turns and the question into one user message

        Args:
            question_text (str): The question.
            search_result (dict): From GraphSearch.search.
            turn_choice (dict): From TurnScorer.choose_turns.
            turns (list of dict): The conversation's turns (common format).

        Returns:
            tuple: (system_text, user_text), both str.

        Example:
            system_text, user_text = graph_answerer.build_context(question_text, search_result, turn_choice, turns)
        """
        notes_text = self._format_notes(search_result["picked_notes"])
        turns_text = self._format_turns(turn_choice["read_turns"], turns)

        user_lines = []
        user_lines.append("MEMORY")
        user_lines.append("")
        user_lines.append("NOTES:")
        user_lines.append(notes_text)
        user_lines.append("")
        user_lines.append("CONVERSATION TURNS:")
        user_lines.append(turns_text)
        user_lines.append("")
        user_lines.append(f"QUESTION: {question_text}")
        user_text = "\n".join(user_lines)

        self._print("build_context", f"{len(search_result['picked_notes'])} notes, {len(turn_choice['read_turns'])} turns, {len(user_text)} characters")
        return MEMORY_ANSWER_SYSTEM_PROMPT, user_text

    def answer(self, question_text, search_result, turn_choice, turns):
        """Answer one question from the search result (one model call).

        Args:
            question_text (str): The question.
            search_result (dict): From GraphSearch.search.
            turn_choice (dict): From TurnScorer.choose_turns.
            turns (list of dict): The conversation's turns (common format).

        Returns:
            dict: With the keys
                question       - the question
                answer         - the model's answer (thinking removed)
                system_text    - the system prompt sent
                user_text      - the user message sent (memory + question)
                model_name     - which model answered
                prompt_tokens, completion_tokens, seconds_taken - the call's numbers

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            answer_result = graph_answerer.answer("What is Melanie's dog called?", search_result, turn_choice, turns)
            # answer_result["answer"] -> "Max."
        """
        self._print("answer", f"received question: {question_text}")

        system_text, user_text = self.build_context(question_text, search_result, turn_choice, turns)
        model_reply = self._ask_model(system_text, user_text)

        answer_result = {
            "question": question_text,
            "answer": model_reply.text.strip(),
            "system_text": system_text,
            "user_text": user_text,
            "model_name": model_reply.model_name,
            "prompt_tokens": model_reply.prompt_tokens,
            "completion_tokens": model_reply.completion_tokens,
            "seconds_taken": model_reply.seconds_taken,
        }
        self._print("answer", f"returned: {answer_result['answer']}")
        return answer_result

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _format_notes(self, picked_notes):
        """Write the picked notes as one line each: turn, date, speaker, type, text, OLD mark.

        Args:
            picked_notes (list of dict): The notes kept by the search, best first.

        Returns:
            str: One line per note, or "(no notes found)".

        Example:
            self._format_notes(picked_notes)
            # -> "- (turn 5, 20 June, 2023, Melanie, fact) Melanie adopted a puppy named Max."
        """
        if len(picked_notes) == 0:
            return "(no notes found)"

        note_lines = []
        for picked_note in picked_notes:
            old_mark = ""
            if picked_note.get("status") == "OLD":
                old_mark = " [OLD]"

            note_lines.append(
                f"- (turn {picked_note['turn_number']}, {picked_note['date']}, {picked_note['speaker']}, "
                f"{picked_note['note_type']}) {picked_note['text']}{old_mark}"
            )
        return "\n".join(note_lines)

    def _format_turns(self, read_turn_numbers, turns):
        """Write the turns that were read, word for word, in conversation order.

        Args:
            read_turn_numbers (list of int): From TurnScorer.choose_turns (read_turns).
            turns (list of dict): The conversation's turns.

        Returns:
            str: One line per turn, or "(no turns opened)".

        Example:
            self._format_turns([5], turns)
            # -> "[turn 5 | 20 June, 2023 | Melanie] Big news: we adopted a puppy! His name is Max."
        """
        if len(read_turn_numbers) == 0:
            return "(no turns opened)"

        # Find each turn by its number.
        turns_by_number = {}
        for turn in turns:
            turns_by_number[turn["turn_number"]] = turn

        turn_lines = []
        for turn_number in read_turn_numbers:
            turn = turns_by_number[turn_number]
            turn_lines.append(f"[turn {turn_number} | {turn['session_date']} | {turn['speaker']}] {turn['text']}")
        return "\n".join(turn_lines)

    def _ask_model(self, system_text, user_text):
        """Send the context to the answering model (main or helper) through the shared client.

        Args:
            system_text (str): The system prompt.
            user_text (str): The memory and the question.

        Returns:
            ModelReply: The reply (see harness/groq_client.py).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            model_reply = self._ask_model(MEMORY_ANSWER_SYSTEM_PROMPT, user_text)
        """
        messages = make_messages(system_text, user_text)

        if self.answer_model == "main":
            model_reply = self.groq_client.ask_main_model(messages)
        else:
            model_reply = self.groq_client.ask_helper_model(messages)

        self._print("_ask_model", f"{model_reply.model_name}: {model_reply.prompt_tokens} tokens in, {model_reply.completion_tokens} out")
        return model_reply

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.

        Example:
            self._print("answer", "returned: Max.")
            # prints:  [GraphAnswerer.answer] returned: Max.
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[GraphAnswerer.{function_name}] {message}")
