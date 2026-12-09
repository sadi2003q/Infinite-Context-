"""
Graph version 2: the answer check. Can a model ANSWER from the small memory the search gives it?

The age, probe and budget checks only test whether the right memory is FOUND.
This file tests whether a model then answers correctly when it reads ONLY that
memory, inside a small token budget (for example 300 tokens):

    1. The search (AnytimeSearch.build_context) builds the memory text for the
       question within the budget, oldest piece first.
    2. Each answer model reads only that memory and answers in a few words:
         small - a small model (config.ANSWER_CHECK_SMALL_MODEL_NAME, about 8 billion parameters)
         main  - Qwen 27B (config.MAIN_MODEL_NAME)
    3. The judge model (gpt-oss-120b, harness/judge_model.py) decides whether the
       answer matches LoCoMo's correct answer.

If the small model scores close to the big one, the search is what matters, not
the size of the model. Results are split by memory age, like the other checks.

Every answer and verdict is saved right away, so a stopped run (for example all
Groq keys used up for today) continues where it stopped; finished answers cost
nothing on the next run.

How to use it (anytime_search.py --mode answer-check does all of this):

    from graph.answer_checker import AnswerChecker

    answer_checker = AnswerChecker(groq_client, anytime_search, judge_model, model_names, budget=300)
    records = answer_checker.check_all(questions, ["all"], save_path)
    summary = answer_checker.summarize(records)
    answer_checker.show_summary(summary)

Public functions (call these from other files):
    check_all(questions, search_kinds, save_path), summarize(records), show_summary(summary)

Private functions (start with "_"): small steps used inside the class.
"""

import json

from tqdm import tqdm

import config
from harness.groq_client import make_messages


# The instructions for every answer model (the same for all, so the comparison is fair).
ANSWER_SYSTEM_PROMPT = """You answer questions about a long chat between two friends.

You only get MEMORY: a few short pieces of the chat history, found by a search, oldest first.
Each piece starts with its date.

Rules:
1. Answer using only the memory. Read every piece: the answer is often spread
   over several pieces, and a piece may answer the question in other words.
2. Answer in a few words or one short sentence. No explanation.
3. "Which", "what kinds", "what things" questions: list EVERY matching item you
   find in any piece, not just the first one.
4. "How many times" / "how many" questions: count the separate matching events
   or items in the memory and answer with the number.
5. "Might", "would", "likely" questions: give the most likely answer that
   follows from the facts in the memory (a sensible guess is better than nothing).
6. Dates in square brackets are the day that part of the chat happened.
   For "when" questions, give the date of the event itself:
   - if the message names no other time, answer with the date in brackets;
   - if it says "last Friday", "last Monday" and so on, do NOT work out the calendar
     date; answer in this exact form: "the Friday before 23 January 2022";
   - "yesterday" -> "the day before 23 January 2022"; "last week" -> "the week
     before 23 January 2022"; "last weekend" -> "the weekend before 23 January 2022";
     "last month" -> "the month before January 2022";
   - "X years ago" -> the year (for example "3 years ago" in 2022 -> 2019).
7. Only if NO piece is about the question at all, reply exactly: I don't know"""

# With config.ANSWER_CHECK_THINK_FIRST the model first writes down the facts it
# uses (this model on Groq does no hidden thinking of its own), then the answer.
# Only the text after "FINAL ANSWER:" is judged.
THINK_FIRST_RULES = """

How to reply:
FACTS: every fact from the memory that helps answer the question, one short line
each, with its date in brackets. The question may use other words than the chat
("tresses" = hair, "shelled companions" = turtles, "the writer" = Joanna): match the meaning.
FINAL ANSWER: the answer, following the rules above (a few words)."""

FINAL_ANSWER_MARKER = "FINAL ANSWER:"

# The three age groups, oldest first (the same names as in anytime_search.py).
AGE_GROUP_NAMES = ["oldest third", "middle third", "newest third"]


class AnswerChecker:
    """Answers every question from a small searched memory with several models, and judges the answers.

    Attributes:
        groq_client (GroqClient): The shared Groq client (key switching included).
        anytime_search (AnytimeSearch): Builds the memory for each question.
        judge_model (JudgeModel): Decides whether an answer is correct.
        model_names (dict): {model label: Groq model name}, for example
            {"small": "llama-3.1-8b-instant", "main": "qwen/qwen3.8-27b"}.
        budget (int): The memory token budget.
        verbose (bool): If True, every function prints what it received and returned.
        number_of_new_answers (int): Answers made in this run (saved ones are free).

    Example:
        answer_checker = AnswerChecker(groq_client, anytime_search, judge_model,
                                       {"small": "llama-3.1-8b-instant"}, budget=300)
    """

    def __init__(self, groq_client, anytime_search, judge_model, model_names, budget=config.ANSWER_CHECK_TOKEN_BUDGET, verbose=False):
        """Get ready. No model call is made here.

        Args:
            groq_client (GroqClient): The shared Groq client.
            anytime_search (AnytimeSearch): A ready search (with notes added if
                "notes" or "all" will be used).
            judge_model (JudgeModel): The judge.
            model_names (dict): {model label: Groq model name}. Must not be empty.
            budget (int): More than 0. Default: config.ANSWER_CHECK_TOKEN_BUDGET.
            verbose (bool): Default: False.

        Returns:
            None.

        Raises:
            ValueError: If model_names is empty or budget is 0 or less.

        Example:
            AnswerChecker(groq_client, anytime_search, judge_model, {"main": config.MAIN_MODEL_NAME})
        """
        if len(model_names) == 0:
            raise ValueError("model_names must name at least one answer model.")
        if budget <= 0:
            raise ValueError(f"budget must be more than 0, not {budget}")

        self.groq_client = groq_client
        self.anytime_search = anytime_search
        self.judge_model = judge_model
        self.model_names = model_names
        self.budget = budget
        self.verbose = verbose
        self.number_of_new_answers = 0

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def check_all(self, questions, search_kinds, save_path):
        """Answer and judge every question, for every search kind and every model, saving after each one.

        Each question needs: question_id, question (the text the search and the
        models see), judge_question (the text the judge sees), answer (the correct
        answer), question_type, evidence_turn_numbers.

        Args:
            questions (list of dict): The questions (abstention questions should be left out).
            search_kinds (list of str): For example ["all"] or ["all", "meaning"].
            save_path (pathlib.Path): The JSON file for the records (resumed if it exists).

        Returns:
            list of dict: One record per (question, search kind, model): question_id,
                search_kind, model_label, model_name, question, correct_answer,
                model_answer, is_correct, evidence_in_memory, memory_tokens,
                age_group, question_type, judge_reply.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today (records
                so far are saved; run the same command tomorrow).

        Example:
            records = answer_checker.check_all(reworded_questions, ["all"], save_path)
        """
        self._print("check_all", f"received {len(questions)} questions, kinds {search_kinds}, models {list(self.model_names)}")

        # Step 1: the records saved earlier.
        record_by_key = self._load_records(save_path)

        # Step 2: every (question, kind, model) not done yet.
        total_jobs = len(questions) * len(search_kinds) * len(self.model_names)
        tqdm.write(
            f"Answer check: {total_jobs} answers in total, {len(record_by_key)} saved "
            f"(each new one = 1 answer call + 1 judge call)"
        )

        progress_bar = tqdm(total=total_jobs, desc="Answering", unit="answer")
        for question in questions:
            for search_kind in search_kinds:

                # The memory is the same for every model, so it is built once.
                memory = None

                for model_label in self.model_names:
                    record_key = self._make_record_key(question["question_id"], search_kind, model_label)
                    if record_key in record_by_key:
                        progress_bar.update(1)
                        continue

                    if memory is None:
                        memory = self.anytime_search.build_context(question["question"], search_kind, self.budget)

                    record = self._answer_and_judge(question, search_kind, model_label, memory)
                    record_by_key[record_key] = record
                    self._save_records(record_by_key, save_path)
                    progress_bar.update(1)

        progress_bar.close()

        # Step 3: the records of these questions, kinds and models, in order.
        records = []
        for question in questions:
            for search_kind in search_kinds:
                for model_label in self.model_names:
                    records.append(record_by_key[self._make_record_key(question["question_id"], search_kind, model_label)])
        return records

    def summarize(self, records):
        """Accuracy per (search kind, model): overall, per age group, age gap, and how often the evidence was in memory.

        Args:
            records (list of dict): From check_all.

        Returns:
            dict: {"<search kind> / <model label>": {
                "questions": int, "accuracy": percent, "evidence_in_memory": percent,
                "accuracy_when_evidence_in_memory": percent,
                "age_groups": {group: {"questions": int, "accuracy": percent}},
                "age_gap": newest minus oldest accuracy (points) or None }}

        Example:
            summary = answer_checker.summarize(records)
            summary["all / small"]["accuracy"]  # -> 61.3
        """
        # Step 1: put the records into groups by (search kind, model).
        records_by_line = {}
        for record in records:
            line_name = f"{record['search_kind']} / {record['model_label']}"
            if line_name not in records_by_line:
                records_by_line[line_name] = []
            records_by_line[line_name].append(record)

        # Step 2: count each group.
        summary = {}
        for line_name in records_by_line:
            summary[line_name] = self._summarize_line(records_by_line[line_name])
        return summary

    def show_summary(self, summary):
        """Print the answer check table.

        Args:
            summary (dict): From summarize().

        Returns:
            None. The table is printed.

        Example:
            answer_checker.show_summary(summary)
        """
        print()
        print(f"Answer check: models read ONLY the searched memory ({self.budget} tokens); judged by {self.judge_model.model_name}")
        print("-" * 104)
        print(
            f"{'Search / model':<22}{'Questions':>10}{'Correct':>10}{'Oldest':>9}{'Middle':>9}{'Newest':>9}"
            f"{'Age gap':>9}{'Evidence in memory':>20}{'Correct if in':>15}"
        )
        for line_name in summary:
            line = summary[line_name]
            age_groups = line["age_groups"]
            age_gap_text = "n/a"
            if line["age_gap"] is not None:
                age_gap_text = f"{line['age_gap']:+.1f}"
            print(
                f"{line_name:<22}{line['questions']:>10}{line['accuracy']:>9.1f}%"
                f"{age_groups['oldest third']['accuracy']:>8.1f}%{age_groups['middle third']['accuracy']:>8.1f}%"
                f"{age_groups['newest third']['accuracy']:>8.1f}%{age_gap_text:>9}"
                f"{line['evidence_in_memory']:>19.1f}%{line['accuracy_when_evidence_in_memory']:>14.1f}%"
            )
        print("-" * 104)
        print("Evidence in memory = the search put an evidence turn (or its note) inside the budget.")
        print("Correct if in = accuracy on those questions only (how well the model uses good memory).")
        for line_name in summary:
            line = summary[line_name]
            print(
                f"{line_name}: ALL evidence turns in memory for {line['all_evidence_in_memory']:.1f}% of questions; "
                f"correct on those: {line['accuracy_when_all_evidence_in_memory']:.1f}% "
                f"(a multi-hop answer needs every evidence turn, not just one)"
            )
        model_parts = []
        for model_label in self.model_names:
            model_parts.append(f"{model_label} = {self.model_names[model_label]}")
        print("Models: " + ", ".join(model_parts))

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _answer_and_judge(self, question, search_kind, model_label, memory):
        """Ask one model to answer from the memory, then ask the judge.

        Args:
            question (dict): One question (see check_all).
            search_kind (str): The search kind that built the memory.
            model_label (str): For example "small".
            memory (dict): From AnytimeSearch.build_context.

        Returns:
            dict: One record (see check_all).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            self._answer_and_judge(question, "all", "small", memory)
        """
        model_answer = self._ask_answer_model(model_label, question["question"], memory["context_text"])

        verdict = self.judge_model.judge(
            question["judge_question"],
            question["answer"],
            model_answer,
            question["question_type"],
            False,
        )
        self.number_of_new_answers = self.number_of_new_answers + 1

        record = {
            "question_id": question["question_id"],
            "search_kind": search_kind,
            "model_label": model_label,
            "model_name": self.model_names[model_label],
            "question": question["question"],
            "correct_answer": question["answer"],
            "model_answer": model_answer,
            "is_correct": verdict.is_correct,
            "judge_reply": verdict.judge_reply,
            "evidence_in_memory": self.anytime_search.evidence_is_inside(question["evidence_turn_numbers"], memory["turn_numbers"]),
            "all_evidence_in_memory": set(question["evidence_turn_numbers"]).issubset(set(memory["turn_numbers"])),
            "memory_tokens": memory["used_tokens"],
            "age_group": self.anytime_search.find_memory_age_group(question["evidence_turn_numbers"]),
            "question_type": question["question_type"],
        }
        self._print(
            "_answer_and_judge",
            f"{question['question_id']} [{search_kind} / {model_label}] {model_answer!r} -> "
            f"{'correct' if verdict.is_correct else 'wrong'} (correct: {question['answer']!r})",
        )
        return record

    def _ask_answer_model(self, model_label, question_text, context_text):
        """Ask one answer model, giving it only the memory and the question.

        The main model uses its own settings from config.py; every other model
        uses the answer-check settings (temperature 0, short answers).

        Args:
            model_label (str): A key of self.model_names.
            question_text (str): The question.
            context_text (str): The memory text ("" if nothing fitted).

        Returns:
            str: The answer (thinking removed by groq_client), stripped.

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for this model.

        Example:
            self._ask_answer_model("small", "How many turtles does Nate have?", memory_text)
            # -> "Three"
        """
        memory_text = context_text
        if memory_text.strip() == "":
            memory_text = "(nothing found)"

        system_prompt = ANSWER_SYSTEM_PROMPT
        user_text = f"MEMORY:\n{memory_text}\n\nQUESTION: {question_text}\nANSWER:"
        if config.ANSWER_CHECK_THINK_FIRST:
            system_prompt = ANSWER_SYSTEM_PROMPT + THINK_FIRST_RULES
            user_text = f"MEMORY:\n{memory_text}\n\nQUESTION: {question_text}\nFACTS:"
        messages = make_messages(system_prompt, user_text)
        model_name = self.model_names[model_label]

        # The main model keeps its usual settings; others use the short-answer settings.
        if model_name == config.MAIN_MODEL_NAME:
            reply = self.groq_client.ask_main_model(messages)
        else:
            reply = self.groq_client.ask(
                messages=messages,
                model_name=model_name,
                role=f"answer_{model_label}",
                temperature=config.ANSWER_CHECK_TEMPERATURE,
                max_output_tokens=config.ANSWER_CHECK_MAX_OUTPUT_TOKENS,
                extra_settings={},
            )
        return self._take_final_answer(reply.text.strip())

    def _take_final_answer(self, reply_text):
        """The part of a reply that is judged: the text after "FINAL ANSWER:" (the whole reply if it has none).

        Args:
            reply_text (str): The model's reply.

        Returns:
            str: The answer, stripped.

        Example:
            self._take_final_answer("- Nate won [10 July 2022]\\nFINAL ANSWER: four")  # -> "four"
        """
        marker_position = reply_text.upper().rfind(FINAL_ANSWER_MARKER)
        if marker_position == -1:
            return reply_text.strip()
        return reply_text[marker_position + len(FINAL_ANSWER_MARKER):].strip()

    def _summarize_line(self, line_records):
        """Count one (search kind, model) line: accuracy overall, per age group, and with evidence in memory.

        Args:
            line_records (list of dict): Records of one search kind and one model.

        Returns:
            dict: See summarize().

        Example:
            self._summarize_line(records_of_all_small)["accuracy"]  # -> 61.3
        """
        correct_count = 0
        evidence_count = 0
        correct_with_evidence_count = 0
        records_with_all_field = 0
        all_evidence_count = 0
        correct_with_all_evidence_count = 0

        group_questions = {}
        group_correct = {}
        for group_name in AGE_GROUP_NAMES:
            group_questions[group_name] = 0
            group_correct[group_name] = 0

        for record in line_records:
            group_questions[record["age_group"]] = group_questions[record["age_group"]] + 1
            if record["is_correct"]:
                correct_count = correct_count + 1
                group_correct[record["age_group"]] = group_correct[record["age_group"]] + 1
            if record["evidence_in_memory"]:
                evidence_count = evidence_count + 1
                if record["is_correct"]:
                    correct_with_evidence_count = correct_with_evidence_count + 1

            # Records saved before this field existed are not counted here.
            if "all_evidence_in_memory" in record:
                records_with_all_field = records_with_all_field + 1
                if record["all_evidence_in_memory"]:
                    all_evidence_count = all_evidence_count + 1
                    if record["is_correct"]:
                        correct_with_all_evidence_count = correct_with_all_evidence_count + 1

        age_groups = {}
        for group_name in AGE_GROUP_NAMES:
            age_groups[group_name] = {
                "questions": group_questions[group_name],
                "accuracy": self._percent(group_correct[group_name], group_questions[group_name]),
            }

        age_gap = None
        if group_questions["oldest third"] > 0 and group_questions["newest third"] > 0:
            age_gap = age_groups["newest third"]["accuracy"] - age_groups["oldest third"]["accuracy"]

        line_summary = {
            "questions": len(line_records),
            "accuracy": self._percent(correct_count, len(line_records)),
            "evidence_in_memory": self._percent(evidence_count, len(line_records)),
            "accuracy_when_evidence_in_memory": self._percent(correct_with_evidence_count, evidence_count),
            "all_evidence_in_memory": self._percent(all_evidence_count, records_with_all_field),
            "accuracy_when_all_evidence_in_memory": self._percent(correct_with_all_evidence_count, all_evidence_count),
            "age_groups": age_groups,
            "age_gap": age_gap,
        }
        return line_summary

    def _make_record_key(self, question_id, search_kind, model_label):
        """The name one record is saved under.

        Args:
            question_id (str), search_kind (str), model_label (str).

        Returns:
            str: For example "conv-42_q3 | all | small".

        Example:
            self._make_record_key("conv-42_q3", "all", "small")  # -> "conv-42_q3 | all | small"
        """
        return f"{question_id} | {search_kind} | {model_label}"

    def _percent(self, part, whole):
        """part / whole in percent (0 when whole is 0).

        Args:
            part (int), whole (int).

        Returns:
            float.

        Example:
            self._percent(3, 4)  # -> 75.0
        """
        if whole == 0:
            return 0.0
        return 100.0 * part / whole

    def _load_records(self, save_path):
        """Load the records saved earlier ({} if there are none).

        Args:
            save_path (pathlib.Path): The records file.

        Returns:
            dict: {record key: record}.

        Example:
            self._load_records(save_path)  # -> {"conv-42_q3 | all | small": {...}, ...}
        """
        if not save_path.exists():
            return {}

        with open(save_path, "r", encoding="utf-8") as saved_file:
            saved_records = json.load(saved_file)

        record_by_key = {}
        for record in saved_records:
            record_key = self._make_record_key(record["question_id"], record["search_kind"], record["model_label"])
            record_by_key[record_key] = record

        tqdm.write(f"Loaded {len(record_by_key)} saved answers from {config.show_path(save_path)}")
        return record_by_key

    def _save_records(self, record_by_key, save_path):
        """Save every record made so far (called after each new answer).

        Args:
            record_by_key (dict): {record key: record}.
            save_path (pathlib.Path): The records file.

        Returns:
            None.

        Example:
            self._save_records(record_by_key, save_path)
        """
        records = []
        for record_key in record_by_key:
            records.append(record_by_key[record_key])

        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as save_file:
            json.dump(records, save_file, indent=2, ensure_ascii=False)

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"[AnswerChecker.{function_name}] {message}")
