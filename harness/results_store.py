"""
Saves results one question at a time, so a stopped run can continue (Phase 1, Stage 5).

The problem it solves:
    A run on many questions can stop halfway: every Groq key runs out for the day,
    you press Ctrl+C, the laptop sleeps, or the network drops. Without resume
    support, all finished questions would be lost and paid for again.

How it works:
    - After EVERY finished question, its record is added as one new line to the
      answers file (JSON Lines: one JSON record per line). Finished work is on disk
      at once.
    - When the same command is run again, the answers file is read first, and every
      question already in it is skipped. So the run continues where it stopped.
    - If the run stopped while a line was being written, that one broken line is
      skipped (that question is simply answered again).
    - The run's settings (models, limits, questions) are saved next to the answers.
      If you rerun with DIFFERENT settings, the run refuses to mix old and new
      answers and tells you to use --fresh, because mixed answers cannot be compared.

The files of one run (all in results/):
    <run name>_settings.json   the settings the answers were made with
    <run name>_answers.jsonl   one record per finished question (all six measurements)
    <run name>_summary.json    the averaged measurements, written at the end
    <run name>_table.txt       the readable results tables, written at the end

Example:
    results_store = ResultsStore("phase1_stage5_longmemeval_s_run1", settings)
    finished_records = results_store.prepare(start_fresh=False)
    ...answer one question...
    results_store.add_record(record)
"""

import json
import os

import config


class SettingsChangedError(Exception):
    """Raised when saved answers were made with other settings than the current command.

    Example:
        Saved answers used max_loops 20, and the new command says --max-loops 10.
        Rerun with --fresh to start again, or use the old settings to continue.
    """


class ResultsStore:
    """Keeps the saved answers of one run, and adds one answer at a time.

    Attributes:
        run_name (str): The run's name, for example "phase1_stage5_longmemeval_s_run1".
        settings (dict): The settings of the current command. Must hold only text,
            numbers, True/False, lists and dictionaries (so it can be saved as JSON).
        settings_path (Path): results/<run name>_settings.json
        answers_path (Path): results/<run name>_answers.jsonl
        summary_path (Path): results/<run name>_summary.json
        table_path (Path): results/<run name>_table.txt

    Example:
        results_store = ResultsStore("my_run", {"main_model": "qwen/qwen3.8-27b", "max_loops": 20})
        finished_records = results_store.prepare(start_fresh=False)
    """

    def __init__(self, run_name, settings, results_folder=config.RESULTS_FOLDER):
        """Choose the run's file names. Nothing is read or written yet.

        Args:
            run_name (str): The run's name, used at the start of every file name.
            settings (dict): The settings of the current command (see the class docstring).
            results_folder (Path): Where the files go. Default: config.RESULTS_FOLDER (results/).

        Example:
            ResultsStore("phase1_stage5_locomo_run1", settings).answers_path
            ->  <project>/results/phase1_stage5_locomo_run1_answers.jsonl
        """
        self.run_name = run_name
        self.settings = settings
        self.results_folder = results_folder
        self.settings_path = results_folder / f"{run_name}_settings.json"
        self.answers_path = results_folder / f"{run_name}_answers.jsonl"
        self.summary_path = results_folder / f"{run_name}_summary.json"
        self.table_path = results_folder / f"{run_name}_table.txt"

    # -------------------------------------------------- starting a run
    def prepare(self, start_fresh):
        """Get the run ready: start fresh, or load the answers saved earlier.

        Args:
            start_fresh (bool): If True, delete the saved answers of this run and start
                again. If False, continue from the saved answers.

        Returns:
            list of dict: The records finished earlier (empty when starting fresh or
                when nothing was saved yet).

        Raises:
            SettingsChangedError: If saved answers exist but were made with other
                settings, and start_fresh is False.

        Example:
            finished_records = results_store.prepare(start_fresh=False)
            len(finished_records)  ->  25   (after a stop halfway through 50 questions)
        """
        self.results_folder.mkdir(parents=True, exist_ok=True)

        # Starting fresh: remove the old answers, summary and table of this run.
        if start_fresh:
            for old_path in [self.answers_path, self.summary_path, self.table_path]:
                if old_path.exists():
                    old_path.unlink()
            self.save_settings()
            return []

        # Nothing saved yet: a brand-new run.
        if not self.answers_path.exists():
            self.save_settings()
            return []

        # Saved answers exist: they must have been made with the same settings.
        saved_settings = self.load_saved_settings()
        if saved_settings != self.settings:
            changed_names = self.find_changed_setting_names(saved_settings)
            raise SettingsChangedError(
                f"The saved answers in {config.show_path(self.answers_path)} were made with "
                f"other settings (changed: {', '.join(changed_names)}). "
                f"Use the same settings to continue, or add --fresh to start again."
            )

        return self.load_finished_records()

    def save_settings(self):
        """Save the current settings next to the answers.

        Args:
            None.

        Returns:
            None. results/<run name>_settings.json is written.
        """
        with open(self.settings_path, "w", encoding="utf-8") as settings_file:
            json.dump(self.settings, settings_file, indent=2, ensure_ascii=False)

    def load_saved_settings(self):
        """Read the settings the saved answers were made with.

        Args:
            None.

        Returns:
            dict: The saved settings, or {} if the settings file is missing.
        """
        if not self.settings_path.exists():
            return {}
        with open(self.settings_path, "r", encoding="utf-8") as settings_file:
            return json.load(settings_file)

    def find_changed_setting_names(self, saved_settings):
        """List the names of the settings that differ between the saved run and this command.

        Args:
            saved_settings (dict): The settings of the saved answers.

        Returns:
            list of str: The setting names that differ, sorted. ["(settings file missing)"]
                if nothing was saved.

        Example:
            saved {"max_loops": 20, "seed": 42}, current {"max_loops": 10, "seed": 42}
            ->  ["max_loops"]
        """
        if len(saved_settings) == 0:
            return ["(settings file missing)"]

        all_names = set(saved_settings.keys())
        all_names.update(self.settings.keys())

        changed_names = []
        for name in sorted(all_names):
            if saved_settings.get(name) != self.settings.get(name):
                changed_names.append(name)
        return changed_names

    def load_finished_records(self):
        """Read every finished record from the answers file.

        A line that cannot be read (the run stopped while writing it) is skipped,
        so that question is answered again. If a question appears twice, the last
        record is kept.

        Args:
            None.

        Returns:
            list of dict: The finished records, in the order they were saved.

        Example:
            records = results_store.load_finished_records()
            records[0]["question_id"]  ->  "gpt4_2655b836"
        """
        record_per_question_id = {}
        number_of_broken_lines = 0

        with open(self.answers_path, "r", encoding="utf-8") as answers_file:
            for line in answers_file:
                line = line.strip()
                if line == "":
                    continue

                # A broken line means the run stopped while writing it: skip it.
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    number_of_broken_lines = number_of_broken_lines + 1
                    continue

                record_per_question_id[record["question_id"]] = record

        if number_of_broken_lines > 0:
            print(f"  Skipped {number_of_broken_lines} broken line(s) in {config.show_path(self.answers_path)}; "
                  f"those questions will be answered again.")

        return list(record_per_question_id.values())

    # -------------------------------------------------- saving as the run goes
    def add_record(self, record):
        """Add one finished question's record to the answers file, at once.

        The line is flushed and forced onto the disk, so it survives even if the
        program is stopped right after.

        Args:
            record (dict): One question record (see harness.measurements.build_question_record).
                Must hold only values that can be saved as JSON.

        Returns:
            None.

        Example:
            results_store.add_record({"question_id": "q1", "is_correct": True, ...})
        """
        line = json.dumps(record, ensure_ascii=False)
        with open(self.answers_path, "a", encoding="utf-8") as answers_file:
            answers_file.write(line + "\n")
            answers_file.flush()
            os.fsync(answers_file.fileno())

    # -------------------------------------------------- the end of a run
    def save_summary(self, summaries, tables_text, extra_information):
        """Save the averaged measurements (JSON) and the readable tables (text).

        Args:
            summaries (dict): Row name -> group summary (from
                harness.measurements.summarise_records).
            tables_text (str): The readable tables (from harness.measurements.build_results_tables).
            extra_information (dict): Anything else worth keeping with the summary, for
                example {"questions_planned": 50, "questions_done": 50}.

        Returns:
            None. results/<run name>_summary.json and results/<run name>_table.txt are written.

        Example:
            results_store.save_summary(summaries, tables_text, {"questions_done": 50})
        """
        summary_content = {
            "run_name": self.run_name,
            "settings": self.settings,
            "extra_information": extra_information,
            "summaries": summaries,
        }
        with open(self.summary_path, "w", encoding="utf-8") as summary_file:
            json.dump(summary_content, summary_file, indent=2, ensure_ascii=False)

        with open(self.table_path, "w", encoding="utf-8") as table_file:
            table_file.write(f"Run: {self.run_name}\n\n")
            table_file.write(tables_text)
            table_file.write("\n")
