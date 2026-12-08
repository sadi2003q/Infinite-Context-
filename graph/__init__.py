"""
The graph memory (Phase 3): typed notes and the weighted graph built from them.

One file for one job:
    note_extractor.py         - Stage 1: turns -> typed notes (class NoteExtractor)
    outdated_note_checker.py  - Stage 2: marks replaced notes as OLD (class OutdatedNoteChecker)
    graph_builder.py          - Stage 3: notes -> weighted graph, no model calls (class GraphBuilder)
    relation_labeler.py       - Stage 3: a label on every link, e.g. Melanie -> owns -> Max (class RelationLabeler)
    graph_picture.py          - Stage 3: Obsidian-style HTML picture of the graph (class GraphPicture)
    graph_search.py           - Stage 4: question -> starting nodes -> Personalized PageRank -> best notes (class GraphSearch)
    turn_scorer.py            - Stage 4: which raw turns to open (borrowed idea 1) + surrounding-turns window (class TurnScorer)
    search_trace.py           - Stage 4: a .txt and .json trace of every search (class SearchTrace)
    flat_search.py            - Stage 5: keyword search (BM25) over the notes, the ladder's first rung (class FlatSearch)
    hybrid_search.py          - Stage 5: keyword search seeds the graph search, optional merged lists (class HybridSearch, build_search)
    answer_tester.py          - Stage 6: answer and judge every question, resumable (class AnswerTester)
    graph_answerer.py         - Stage 4 try-out: search result -> context -> answer from the main model (class GraphAnswerer)
    answer_path_picture.py    - Stage 4: HTML picture of one answer's path through the graph (class AnswerPathPicture)
    test.py                   - runs the pipeline: notes -> new or old fact -> graph -> labels -> picture -> search -> ask -> ladder -> answer

Run the test from the project folder:
    python -m graph.test --source sample
"""
