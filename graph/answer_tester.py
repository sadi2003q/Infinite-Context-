"""
Phase 3, Stage 6: the answer test - does the graph memory give correct answers?

For every benchmark question:
    1. the search (graph, keyword or hybrid, settings["search"]) picks the notes,
       TurnScorer chooses the raw turns (no model calls)
    2. GraphAnswerer: the main model (Qwen 27B) answers from them (1 call)
    3. JudgeModel: the judge (gpt-oss-120b) says correct or not (1 call),
       with the same judge and prompts as the Phase 1 baseline, so the two
       accuracies can be compared
    4. the result is saved at once (one record per question)

Stopping and resuming: every finished question is saved straight away in the
run's results file. If the run stops (Ctrl+C, or all Groq keys used up for
today), the same command continues from the first unfinished question.

Example record:
    {"question_id": "conv-42_q5", "question_type": "multi_hop",
     "question": "What are Joanna's hobbies?",
     "correct_answer": "Writing, watching movies, ...",
     "model_answer": "Joanna enjoys writing, movies and hiking.",
     "is_correct": true, "evidence_read": true, ...}

How to use it:

    from graph.answer_tester import AnswerTester

    answer_tester = AnswerTester(groq_client, graph, turns, settings)
    records = answer_tester.answer_all(questions, results_path)
    summary = answer_tester.summarize(records)

Public functions (call these from other files):
    answer_all(questions, results_path)
    answer_one(question)
    summarize(records)

Private functions (start with "_"): small steps used inside the class.

All model calls go through harness/groq_client.py (automatic key switching).
"""

import json
import time
from pathlib import Path

from tqdm import tqdm

import config
from graph.graph_answerer import GraphAnswerer
from graph.hybrid_search import build_search
from graph.turn_scorer import TurnScorer
from harness.judge_model import JudgeModel


class AnswerTester:
    """Answers and judges every benchmark question with the graph memory, saving as it goes.

    Attributes:
        graph (dict): The saved graph.
        turns (list of dict): The conversation's turns.
        settings (dict): The search settings (search, note_scoring, turn_choice,
            window, max_opened_turns, use_link_weights, answer_model).
        speaker_names (list of str): The speakers (for the search's fallback).
        search_object (GraphSearch, FlatSearch or HybridSearch): Ready to search.
        turn_scorer (TurnScorer): Ready to choose turns.
        graph_answerer (GraphAnswerer): Asks the answering model.
        judge_model (JudgeModel): Asks the judge.
        verbose (bool): If True, the classes print what every function does.

    Example:
        answer_tester = AnswerTester(groq_client, graph, turns, settings)
    """

    def __init__(self, groq_client, graph, turns, settings, verbose=False):
        """Get every part ready once.

        Args:
            groq_client (GroqClient): The shared Groq client.
            graph (dict): The saved graph.
            turns (list of dict): The turns the graph was built from.
            settings (dict): With the keys search, note_scoring, turn_choice,
                window, max_opened_turns, use_link_weights and answer_model.
            verbose (bool): If True, every class prints what it receives and
                returns. Default: False.

        Returns:
            None.

        Example:
            settings = {"search": "hybrid_merged", "note_scoring": "lift", "turn_choice": "note_order", "window": 5,
                        "max_opened_turns": 5, "use_link_weights": True, "answer_model": "main"}
            answer_tester = AnswerTester(groq_client, graph, turns, settings)
        """
        self.graph = graph
        self.turns = turns
        self.settings = settings
        self.verbose = verbose

        # The speakers, in the order they first speak.
        self.speaker_names = []
        for turn in turns:
            if turn["speaker"] not in self.speaker_names:
                self.speaker_names.append(turn["speaker"])

        self.search_object = build_search(
            graph,
            settings["search"],
            note_scoring=settings["note_scoring"],
            use_link_weights=settings["use_link_weights"],
            verbose=verbose,
        )
        self.turn_scorer = TurnScorer(
            graph["notes"],
            turns,
            verbose=verbose,
            mode=settings["turn_choice"],
            max_opened_turns=settings["max_opened_turns"],
            window_size=settings["window"],
        )
        self.graph_answerer = GraphAnswerer(groq_client, verbose=verbose, answer_model=settings["answer_model"])
        self.judge_model = JudgeModel(groq_client)

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def answer_all(self, questions, results_path):
        """Answer and judge every question, skipping the ones already saved in results_path.

        Args:
            questions (list of dict): The questions (common format).
            results_path (pathlib.Path): The run's results file (made if missing).

        Returns:
            list of dict: One record per question, in the order of questions
                (only finished questions, if the run stopped early).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today (every
                finished question is already saved; rerun to continue).

        Example:
            records = answer_tester.answer_all(questions, Path("results/graph/answers_run1.json"))
        """
        saved_content = self._load_results(results_path)
        saved_records = saved_content["records"]

        # The questions still to do.
        questions_to_do = []
        for question in questions:
            if question["question_id"] not in saved_records:
                questions_to_do.append(question)

        print(f"  {len(saved_records)} already saved, {len(questions_to_do)} to do")

        # Running numbers for the progress bar.
        number_done = len(saved_records)
        number_correct = 0
        for question_id in saved_records:
            if saved_records[question_id]["is_correct"]:
                number_correct = number_correct + 1

        progress_bar = tqdm(questions_to_do, desc="  Answering", unit="question")
        for question in progress_bar:
            record = self.answer_one(question)

            # Save straight away, so nothing is lost if the run stops.
            saved_records[question["question_id"]] = record
            self._save_results(results_path, saved_content)

            number_done = number_done + 1
            if record["is_correct"]:
                number_correct = number_correct + 1
            progress_bar.set_postfix(accuracy=f"{100 * number_correct / number_done:.1f}%")

        # Return the records in question order.
        records = []
        for question in questions:
            if question["question_id"] in saved_records:
                records.append(saved_records[question["question_id"]])
        return records

    def answer_one(self, question):
        """Search, answer and judge one question.

        Args:
            question (dict): One question (common format).

        Returns:
            dict: The record (see the top of this file).

        Raises:
            AllKeysUsedUpError: If every Groq key is used up for today.

        Example:
            record = answer_tester.answer_one(question)
            # record["is_correct"] -> True
        """
        start_time = time.time()

        # Step 1: search and choose turns (no model calls).
        search_result = self.search_object.search(question["question"], self.speaker_names)
        turn_choice = self.turn_scorer.choose_turns(search_result["picked_notes"])
        evidence_read, evidence_in_notes = self._check_evidence(question, search_result, turn_choice)

        # Step 2: answer (one call to the answering model).
        answer_result = self.graph_answerer.answer(question["question"], search_result, turn_choice, self.turns)

        # Step 3: judge (one call to the judge, skipped for an empty answer).
        verdict = self.judge_model.judge(
            question["question"],
            str(question["answer"]),
            answer_result["answer"],
            question["question_type"],
            question["is_abstention"],
        )

        record = {
            "question_id": question["question_id"],
            "question_type": question["question_type"],
            "question": question["question"],
            "correct_answer": str(question["answer"]),
            "model_answer": answer_result["answer"],
            "is_correct": verdict.is_correct,
            "judge_reply": verdict.judge_reply,
            "verdict_was_unclear": verdict.verdict_was_unclear,
            "evidence_turns": question["evidence_turn_numbers"],
            "evidence_in_notes": evidence_in_notes,
            "evidence_read": evidence_read,
            "picked_notes": len(search_result["picked_notes"]),
            "read_turns": turn_choice["read_turns"],
            "answer_input_tokens": answer_result["prompt_tokens"],
            "answer_output_tokens": answer_result["completion_tokens"],
            "judge_input_tokens": verdict.prompt_tokens,
            "seconds_taken": round(time.time() - start_time, 2),
        }
        return record

    def summarize(self, records):
        """Count accuracy overall, by question type, and with or without the evidence read.

        Args:
            records (list of dict): Records from answer_all (one run).

        Returns:
            dict: With the keys
                number_of_questions, accuracy (0 to 1),
                by_type             - {type: {"questions": n, "accuracy": a}}
                with_evidence_read  - {"questions": n, "accuracy": a}
                without_evidence_read - {"questions": n, "accuracy": a}
                average_input_tokens, average_seconds, unclear_verdicts

        Example:
            summary = answer_tester.summarize(records)
            # summary["accuracy"] -> 0.61
        """
        summary = {
            "number_of_questions": len(records),
            "accuracy": self._accuracy(records),
            "by_type": {},
            "with_evidence_read": {},
            "without_evidence_read": {},
            "average_input_tokens": 0.0,
            "average_seconds": 0.0,
            "unclear_verdicts": 0,
        }

        # By question type.
        records_by_type = {}
        for record in records:
            question_type = str(record["question_type"])
            if question_type not in records_by_type:
                records_by_type[question_type] = []
            records_by_type[question_type].append(record)
        for question_type in sorted(records_by_type):
            type_records = records_by_type[question_type]
            summary["by_type"][question_type] = {"questions": len(type_records), "accuracy": self._accuracy(type_records)}

        # With and without the evidence turns read (shows how much the search matters).
        records_with_evidence = []
        records_without_evidence = []
        for record in records:
            if record["evidence_read"]:
                records_with_evidence.append(record)
            else:
                records_without_evidence.append(record)
        summary["with_evidence_read"] = {"questions": len(records_with_evidence), "accuracy": self._accuracy(records_with_evidence)}
        summary["without_evidence_read"] = {"questions": len(records_without_evidence), "accuracy": self._accuracy(records_without_evidence)}

        # Averages.
        if len(records) > 0:
            total_tokens = 0
            total_seconds = 0.0
            for record in records:
                total_tokens = total_tokens + record["answer_input_tokens"]
                total_seconds = total_seconds + record["seconds_taken"]
                if record["verdict_was_unclear"]:
                    summary["unclear_verdicts"] = summary["unclear_verdicts"] + 1
            summary["average_input_tokens"] = total_tokens / len(records)
            summary["average_seconds"] = total_seconds / len(records)

        return summary

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _check_evidence(self, question, search_result, turn_choice):
        """Did the search reach the evidence turns?

        Args:
            question (dict): The question (needs evidence_turn_numbers).
            search_result (dict): From GraphSearch.search.
            turn_choice (dict): From TurnScorer.choose_turns.

        Returns:
            tuple: (evidence_read, evidence_in_notes), both bool. Both False when
                the question has no evidence turns.

        Example:
            self._check_evidence(question, search_result, turn_choice)  # -> (True, True)
        """
        note_turns = []
        for picked_note in search_result["picked_notes"]:
            note_turns.append(picked_note["turn_number"])

        evidence_read = False
        evidence_in_notes = False
        for evidence_turn in question["evidence_turn_numbers"]:
            if evidence_turn in turn_choice["read_turns"]:
                evidence_read = True
            if evidence_turn in note_turns:
                evidence_in_notes = True
        return evidence_read, evidence_in_notes

    def _accuracy(self, records):
        """Share of records judged correct (0 if there are none).

        Args:
            records (list of dict): Records.

        Returns:
            float: From 0 to 1.

        Example:
            self._accuracy(records)  # -> 0.61
        """
        if len(records) == 0:
            return 0.0
        number_correct = 0
        for record in records:
            if record["is_correct"]:
                number_correct = number_correct + 1
        return number_correct / len(records)

    def _load_results(self, results_path):
        """Load the run's results file, or start an empty one.

        The settings are saved in the file too. If the file was made with other
        settings, it is not reused (that would mix two different systems).

        Args:
            results_path (pathlib.Path): The run's results file.

        Returns:
            dict: {"settings": {...}, "records": {question id: record}}.

        Raises:
            ValueError: If the saved file was made with different settings.

        Example:
            saved_content = self._load_results(results_path)
        """
        results_path = Path(results_path)
        if not results_path.exists():
            return {"settings": self.settings, "records": {}}

        with open(results_path, "r", encoding="utf-8") as file:
            saved_content = json.load(file)

        if saved_content.get("settings") != self.settings:
            raise ValueError(
                f"{config.show_path(results_path)} was made with other settings "
                f"({saved_content.get('settings')}). Use --fresh to start this run again."
            )
        return saved_content

    def _save_results(self, results_path, saved_content):
        """Write the run's results file (the folder is made if needed).

        Args:
            results_path (pathlib.Path): The run's results file.
            saved_content (dict): {"settings": ..., "records": ...}.

        Returns:
            None.

        Example:
            self._save_results(results_path, saved_content)
        """
        results_path = Path(results_path)
        results_path.parent.mkdir(parents=True, exist_ok=True)
        with open(results_path, "w", encoding="utf-8") as file:
            json.dump(saved_content, file, indent=2, ensure_ascii=False)
