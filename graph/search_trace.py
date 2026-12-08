"""
Phase 3, Stage 4: saving the trace of every graph search.

A trace shows, step by step, how one question went through the graph:
starting nodes -> best nodes after PageRank -> picked notes -> turn scores ->
opened turns -> turns read with the window -> did it find the evidence?

Each search is saved twice, in results/logs/<run name>/:
    <question id>_graph_trace.txt   easy to read in any text editor
    <question id>_graph_trace.json  everything, for the Obsidian-style replay later

No model calls are made here.

How to use it:

    from graph.search_trace import SearchTrace

    search_trace = SearchTrace("phase3_stage4_locomo_conversation1")
    search_trace.save_trace(question, search_result, turn_choice, evidence_check)

Public functions (call these from other files):
    save_trace(question, search_result, turn_choice, evidence_check)

Private functions (start with "_"): small steps used inside the class.
"""

import json
from pathlib import Path

from tqdm import tqdm

import config


class SearchTrace:
    """Writes one readable text file and one JSON file for every graph search.

    Attributes:
        run_folder (pathlib.Path): results/logs/<run name>/ (made if needed).
        verbose (bool): If True, every function prints what it received and returned.

    Example:
        search_trace = SearchTrace("phase3_stage4_locomo_conversation1_turn_scoring_window1")
    """

    def __init__(self, run_name, verbose=False):
        """Get the run folder ready.

        Args:
            run_name (str): The name of this run, used as the folder name inside
                config.LOGS_FOLDER. Must not be empty.
            verbose (bool): If True, every function prints what it received and
                what it returned. Default: False.

        Returns:
            None.

        Raises:
            ValueError: If run_name is empty.

        Example:
            search_trace = SearchTrace("phase3_stage4_test")
        """
        if str(run_name).strip() == "":
            raise ValueError("run_name must not be empty")

        self.verbose = verbose
        self.run_folder = Path(config.LOGS_FOLDER) / run_name
        self.run_folder.mkdir(parents=True, exist_ok=True)

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def save_trace(self, question, search_result, turn_choice, evidence_check):
        """Save the trace of one search as a .txt and a .json file.

        Args:
            question (dict): The question (common format). Needs question_id,
                question and answer; question_type is shown if present.
            search_result (dict): From GraphSearch.search.
            turn_choice (dict): From TurnScorer.choose_turns.
            evidence_check (dict or None): Did the search find the evidence turns?
                Keys: evidence_turns, note_turns_hit, any_hit, hit_share.
                None = no evidence known.

        Returns:
            tuple: (text_path, json_path), the two files written.

        Example:
            text_path, json_path = search_trace.save_trace(question, search_result, turn_choice, evidence_check)
        """
        question_id = question["question_id"]
        text_path = self.run_folder / f"{question_id}_graph_trace.txt"
        json_path = self.run_folder / f"{question_id}_graph_trace.json"

        # The readable file.
        trace_lines = self._make_text_lines(question, search_result, turn_choice, evidence_check)
        with open(text_path, "w", encoding="utf-8") as file:
            file.write("\n".join(trace_lines) + "\n")

        # The full JSON file.
        trace_content = {
            "question": question,
            "search_result": search_result,
            "turn_choice": turn_choice,
            "evidence_check": evidence_check,
        }
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(trace_content, file, indent=2, ensure_ascii=False)

        self._print("save_trace", f"saved {config.show_path(text_path)} and .json")
        return text_path, json_path

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _make_text_lines(self, question, search_result, turn_choice, evidence_check):
        """Write the trace as readable lines, one step after the other.

        Args:
            question (dict): The question (common format).
            search_result (dict): From GraphSearch.search.
            turn_choice (dict): From TurnScorer.choose_turns.
            evidence_check (dict or None): See save_trace.

        Returns:
            list of str: The lines of the text file.

        Example:
            lines = self._make_text_lines(question, search_result, turn_choice, None)
            # lines[0] -> "Question conv-26_q3 (temporal)"
        """
        lines = []

        # The question.
        lines.append(f"Question {question['question_id']} ({question.get('question_type', '')})")
        lines.append(f"  {question['question']}")
        lines.append(f"  Correct answer: {question.get('answer', '')}")
        lines.append("")

        # Step 1: starting nodes.
        if search_result["used_fallback"]:
            lines.append("Step 1. Starting nodes (no node matched the question; fallback used):")
        else:
            lines.append("Step 1. Starting nodes (node words found in the question):")
        for node_key in search_result["start_nodes"]:
            lines.append(f"  {node_key}  (weight {search_result['start_nodes'][node_key]})")
        lines.append("")

        # Step 2: best nodes after PageRank.
        note_scoring = search_result.get("note_scoring", "sum")
        if note_scoring == "lift":
            lines.append("Step 2. Best nodes after Personalized PageRank (lift = score / usual score):")
        else:
            lines.append("Step 2. Best nodes after Personalized PageRank:")
        for node_key, node_score in search_result["top_nodes"]:
            start_mark = ""
            if node_key in search_result["start_nodes"]:
                start_mark = "  <- start"
            lines.append(f"  {node_score:.4f}  {node_key}{start_mark}")
        lines.append("")

        # Step 3: picked notes (and which nodes were left out of their scores).
        lines.append(f"Note scoring: {note_scoring}")
        if len(search_result.get("skipped_node_keys", [])) > 0:
            lines.append(f"  Not counted in note scores: {', '.join(search_result['skipped_node_keys'])}")
        lines.append(f"Step 3. Picked notes ({len(search_result['picked_notes'])}, about {search_result['picked_tokens']} tokens):")
        for picked_note in search_result["picked_notes"]:
            old_mark = ""
            if picked_note.get("status") == "OLD":
                old_mark = " [OLD]"
            lines.append(
                f"  #{picked_note['rank']:<3} {picked_note['score']:.4f}  turn {picked_note['turn_number']:<5}"
                f"{picked_note['text']}{old_mark}"
            )
        lines.append("")

        # Step 4: turn scores (borrowed idea 1) and opened turns.
        lines.append(f"Step 4. Turns opened (mode {turn_choice['mode']}):")
        if len(turn_choice["turn_scores"]) > 0:
            lines.append("  Turn scores (turn, score, picked notes / all notes):")
            for turn_number, turn_score, number_picked, number_in_turn in turn_choice["turn_scores"]:
                lines.append(f"    turn {turn_number:<5} {turn_score:.4f}  {number_picked}/{number_in_turn}")
        lines.append(f"  Opened: {turn_choice['opened_turns']}")
        lines.append("")

        # Step 5: window.
        lines.append(f"Step 5. Turns read with window {turn_choice['window_size']}: {turn_choice['read_turns']}")
        lines.append(f"  About {turn_choice['read_tokens']} tokens")
        lines.append("")

        # Step 6: evidence.
        if evidence_check is None:
            lines.append("Step 6. Evidence: not known for this question.")
        else:
            lines.append(f"Step 6. Evidence turns: {evidence_check['evidence_turns']}")
            lines.append(f"  Found by a picked note's pointer: {evidence_check['note_turns_hit']}")
            lines.append(f"  Found in the turns read: {evidence_check['any_hit']} (share {evidence_check['hit_share']:.2f})")

        return lines

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print. Cut to config.GRAPH_PRINT_MAX_CHARACTERS.

        Returns:
            None.

        Example:
            self._print("save_trace", "saved results/logs/run/q1_graph_trace.txt")
        """
        if not self.verbose:
            return

        if len(message) > config.GRAPH_PRINT_MAX_CHARACTERS:
            message = message[:config.GRAPH_PRINT_MAX_CHARACTERS] + "..."
        tqdm.write(f"[SearchTrace.{function_name}] {message}")
