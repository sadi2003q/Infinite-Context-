"""
The graph memory (Phase 3): typed notes and the weighted graph built from them.

One file for one job:
    note_extractor.py         - Stage 1: turns -> typed notes (class NoteExtractor)
    outdated_note_checker.py  - Stage 2: marks replaced notes as OLD (class OutdatedNoteChecker)
    graph_builder.py          - Stage 3: notes -> weighted graph, no model calls (class GraphBuilder)
    relation_labeler.py       - Stage 3: a label on every link, e.g. Melanie -> owns -> Max (class RelationLabeler)
    graph_picture.py          - Stage 3: Obsidian-style HTML picture of the graph (class GraphPicture)
    test.py                   - runs the pipeline: notes -> new or old fact -> graph -> labels -> picture

Run the test from the project folder:
    python -m graph.test --source sample
"""
