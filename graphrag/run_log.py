"""
Graph RAG: the run log. Everything that happens AFTER the search, for one method.

The running file only does:

    graph_log = RunLog(run_name, "graph", judge_model)
    ...
    graph_log.add(question, search_fact, context, answer)
    ...
    graph_log.finish()

For every add(), this file:
    1. asks the judge: does the CONTEXT hold the correct answer?   (the search)
    2. asks the judge: is the ANSWER correct?                      (skipped when answer is None)
    3. gives the question its result:
         correct       the answer was right
         answer_miss   the context held the answer, but the model got it wrong
         search_miss   the context did NOT hold the answer (fix these first)
         found         (no answer given) the context held the answer
         not_checked   abstention questions: there is no answer to find
    4. saves it at once in records.jsonl (a stopped run continues from there)

finish() writes, in results/runs/<run name>/<method>/:
    contexts.txt        every question: question, search facts, context, answers
    search_misses.txt   only the search misses
    answer_misses.txt   only the answer misses
    tables.txt          the numbers (also printed)
"""

import json
import shutil

import config


# Every possible result, in the order the table shows them.
RESULT_NAMES = ["correct", "found", "answer_miss", "search_miss", "not_checked"]


class RunLog:
    """Checks, saves and reports the results of one method in one run.

    Attributes:
        method (str): "graph" or "plain".
        judge_model (JudgeModel): The judge.
        folder (pathlib.Path): results/runs/<run name>/<method>/.
        records (list of dict): Every result so far (loaded from records.jsonl on start).
        done_question_ids (set of str): Questions already in records.

    Example:
        graph_log = RunLog("dmr_dev_q0_k5_r1_m200_pk4_helper", "graph", judge_model)
        graph_log.add(question, result["found"], result["context"], result["answer"])
        graph_log.finish()
    """

    def __init__(self, run_name, method, judge_model, fresh=False):
        """Make (or reopen) this method's folder and load the results saved before.

        Args:
            run_name (str): The run's name (holds its settings).
            method (str): "graph" or "plain".
            judge_model (JudgeModel): The judge.
            fresh (bool): True = delete the saved results and start again.
        """
        self.method = method
        self.judge_model = judge_model
        self.folder = config.RUNS_FOLDER / run_name / method

        if fresh and self.folder.exists():
            shutil.rmtree(self.folder)
        self.folder.mkdir(parents=True, exist_ok=True)

        self.records = self._load_records()
        self.done_question_ids = set()
        for record in self.records:
            self.done_question_ids.add(record["question_id"])

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def is_done(self, question):
        """True if this question already has a saved result (used to continue a stopped run).

        Args:
            question (dict): A question.

        Returns:
            bool: True if done.
        """
        return question["question_id"] in self.done_question_ids

    def add(self, question, search_fact, context, answer=None):
        """Check one question's context (and answer), and save the result.

        Args:
            question (dict): The question (with "question", "answer", "question_type",
                "is_abstention", "question_id").
            search_fact (list): Where the search started: facts (dicts) for graph RAG,
                line numbers (int) for plain RAG.
            context (str): The context the search found.
            answer (str or None): The model's answer, or None when no answer was made.

        Returns:
            dict: The saved record.

        Raises:
            AllKeysUsedUpError: If every key is used up for the judge model.
        """
        # Step 1: does the context hold the correct answer? (abstention: nothing to find)
        answer_in_context = None
        if not question.get("is_abstention", False):
            verdict = self.judge_model.context_has_answer(question["question"], question["answer"], context)
            answer_in_context = verdict.is_correct

        # Step 2: is the answer correct?
        is_correct = None
        if answer is not None:
            verdict = self.judge_model.judge(
                question_text=question["question"],
                correct_answer=question["answer"],
                model_answer=answer,
                question_type=question["question_type"],
                is_abstention=question.get("is_abstention", False),
            )
            is_correct = verdict.is_correct

        # Step 3: the record, saved at once.
        record = {
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "question": question["question"],
            "correct_answer": question["answer"],
            "model_answer": answer,
            "answer_in_context": answer_in_context,
            "is_correct": is_correct,
            "result": self._name_the_result(answer_in_context, is_correct, answer is None),
            "search_fact": self._write_search_fact(search_fact),
            "context": context,
        }
        with open(self.folder / "records.jsonl", "a", encoding="utf-8") as records_file:
            records_file.write(json.dumps(record, ensure_ascii=False) + "\n")

        self.records.append(record)
        self.done_question_ids.add(record["question_id"])
        return record

    def finish(self):
        """Write the readable files and the table, and print the table.

        Returns:
            None.
        """
        self._write_readable_file("contexts.txt", None)
        self._write_readable_file("search_misses.txt", "search_miss")
        self._write_readable_file("answer_misses.txt", "answer_miss")

        table_text = self._make_table()
        with open(self.folder / "tables.txt", "w", encoding="utf-8") as table_file:
            table_file.write(table_text + "\n")
        print(table_text)
        print(f"  saved in {config.show_path(self.folder)}/")

    # ==================================================================
    # PRIVATE FUNCTIONS
    # ==================================================================
    def _load_records(self):
        """Load the results saved before (broken lines are skipped).

        Returns:
            list of dict: The saved records.
        """
        records = []
        records_path = self.folder / "records.jsonl"
        if not records_path.exists():
            return records
        with open(records_path, "r", encoding="utf-8") as records_file:
            for line in records_file:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return records

    def _name_the_result(self, answer_in_context, is_correct, no_answer):
        """Give one question its result (see the top of this file).

        Args:
            answer_in_context (bool or None): Did the context hold the answer?
            is_correct (bool or None): Was the answer right?
            no_answer (bool): True if no answer was made.

        Returns:
            str: One of RESULT_NAMES.
        """
        if is_correct:
            return "correct"
        if answer_in_context is None:
            return "not_checked"
        if answer_in_context and no_answer:
            return "found"
        if answer_in_context:
            return "answer_miss"
        return "search_miss"

    def _write_search_fact(self, search_fact):
        """Turn the search facts into short texts for saving.

        Args:
            search_fact (list): Facts (dicts) or line numbers (int).

        Returns:
            list of str: For example ["karim | allergic to | peanuts (line 4)"] or ["line 4"].
        """
        texts = []
        for item in search_fact:
            if isinstance(item, dict):
                texts.append(f"{item['subject']} | {item['relation']} | {item['object']} (line {item['line']})")
            else:
                texts.append(f"line {item}")
        return texts

    def _write_readable_file(self, file_name, wanted_result):
        """Write one readable file: every record, or only those with one result.

        Args:
            file_name (str): For example "search_misses.txt".
            wanted_result (str or None): Only this result, or None for every record.

        Returns:
            None.
        """
        with open(self.folder / file_name, "w", encoding="utf-8") as output_file:
            for record in self.records:
                if wanted_result is not None and record["result"] != wanted_result:
                    continue
                output_file.write("=" * 70 + "\n")
                output_file.write(f"QUESTION: {record['question']}   [{record['question_id']} | {record['result'].upper()}]\n")
                output_file.write(f"SEARCH FACT: {'; '.join(record['search_fact'])}\n")
                output_file.write("CONTEXT:\n")
                output_file.write(record["context"].rstrip("\n") + "\n")
                output_file.write(f"ANSWER IN CONTEXT: {record['answer_in_context']}\n")
                if record["model_answer"] is not None:
                    output_file.write(f"MODEL ANSWER:   {record['model_answer']}\n")
                output_file.write(f"CORRECT ANSWER: {record['correct_answer']}\n")

    def _make_table(self):
        """Count the results: answer in context, correct, and how many of each result.

        Returns:
            str: The table text.
        """
        checked = 0
        in_context = 0
        answered = 0
        correct = 0
        result_counts = {}
        for result_name in RESULT_NAMES:
            result_counts[result_name] = 0

        for record in self.records:
            result_counts[record["result"]] = result_counts[record["result"]] + 1
            if record["answer_in_context"] is not None:
                checked = checked + 1
                if record["answer_in_context"]:
                    in_context = in_context + 1
            if record["is_correct"] is not None:
                answered = answered + 1
                if record["is_correct"]:
                    correct = correct + 1

        lines = []
        lines.append(f"[{self.method}] {len(self.records)} questions | "
                     f"answer in context: {self._percent(in_context, checked)} | "
                     f"correct: {self._percent(correct, answered)}")
        result_texts = []
        for result_name in RESULT_NAMES:
            if result_counts[result_name] > 0:
                result_texts.append(f"{result_name} {result_counts[result_name]}")
        lines.append("  " + " | ".join(result_texts))
        return "\n".join(lines)

    def _percent(self, part, whole):
        """part/whole as a percentage with one decimal, or "-" when whole is 0.

        Args:
            part (int): Count of hits.
            whole (int): Count of all.

        Returns:
            str: For example "73.0%".
        """
        if whole == 0:
            return "-"
        return f"{100.0 * part / whole:.1f}%"
