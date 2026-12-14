"""
Graph RAG, part 4: the graph searcher (the notebook's search_fact and expend cells).

    search_fact: the k facts closest to the question by meaning.
    expend:      from their nodes, walk `radius` steps and add every link of each
                 reached node (the "region"). Speaker nodes are skipped, like
                 frontier.discard("user") in the notebook. If the region has more
                 than max_fact facts, keep the ones closest to the question.

How to use it:

    from graphrag.graph_search import search_fact, expend

    found = search_fact(question, facts, fact_vector, k=5)
    subgraph = expend(found, question, g, skip_nodes={"user"}, radius=1, max_fact=200)
"""

from graphrag.embedding import cos_sim
from graphrag.embedding import embed

sub = "subject"
object = "object"


def search_fact(question, facts, fact_vector, k=3):
    """The k facts closest to the question by meaning (the notebook's search_fact).

    Args:
        question (str): The question.
        facts (list of dict): The cleaned facts.
        fact_vector (numpy.ndarray): One vector per fact, embed(fact_texts).
        k (int): How many facts to return.

    Returns:
        list of dict: The k closest facts, closest first.

    Example:
        search_fact("When is the dinner?", facts, fact_vector, k=2)
        ->  [{"subject": "dinner", "relation": "moved to", "object": "saturday", "line": 9}, ...]
    """
    question_vector = embed(question)
    score = cos_sim(question_vector, fact_vector)
    best = score.argsort(descending=True)[:k]
    return [facts[int(i)] for i in best]


def expend(found, question, g, skip_nodes, radius=1, max_fact=200):
    """The region around the found facts (the notebook's expend).

    Args:
        found (list of dict): The start facts, from search_fact.
        question (str): The question (used only when the region is too big).
        g (networkx.MultiDiGraph): The graph.
        skip_nodes (set of str): Nodes the walk never goes through (the speakers,
            the notebook's "user").
        radius (int): How many steps to walk.
        max_fact (int): The most facts the region may keep.

    Returns:
        list of dict: The region: the start facts first, then the walked facts.

    Example:
        expend(found, "Is my dinner plan safe for my guest?", g, {"user"}, radius=1)
        ->  found + [{"subject": "karim", "relation": "allergic to", "object": "peanuts", "line": 4}, ...]
    """
    subgraph = list(found)

    frontier = set()
    for f in found:
        frontier.add(f[sub])
        frontier.add(f[object])
    frontier = frontier - skip_nodes

    visited = set()
    for step in range(radius):
        next_node = set()
        for node in frontier:
            visited.add(node)
            outgoing = list(g.out_edges(node, data=True))
            incoming = list(g.in_edges(node, data=True))

            edge = incoming + outgoing

            for a, b, data in edge:
                f = {"subject": a, "relation": data["relation"], "object": b, "line": data["line"]}
                if f not in subgraph:
                    subgraph.append(f)
                    next_node.add(a)
                    next_node.add(b)
        next_node = next_node - skip_nodes
        frontier = next_node - visited

    if len(subgraph) > max_fact:
        text = [f"{f['subject']} {f['relation']} {f['object']}" for f in subgraph]
        score = cos_sim(embed(question), embed(text))
        best = score.argsort(descending=True)[:max_fact]
        subgraph = [subgraph[int(i)] for i in best]
    return subgraph
