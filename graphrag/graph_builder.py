"""
Graph RAG, part 3: clean the names, build the graph, draw it (the notebook's clean, graph and drawing cells).

    facts:  karim | allergic to | peanuts      (line 4)
            user  | plans to cook | chicken satay with peanut sauce   (line 5)

    graph:  karim --allergic to--> peanuts
            user  --plans to cook--> chicken satay with peanut sauce

How to use it:

    from graphrag.graph_builder import clean_facts, build_graph, draw_graph

    clean_facts(facts)                 # changes the names inside facts
    g = build_graph(facts)
    draw_graph(g)                                     # in a notebook: shows below the cell
    draw_graph(g, "results/graph_pictures/toy.png")   # also saves the picture
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as ns

sub = "subject"
relation = "relation"
object = "object"


# The notebook's alias list: different names for the same thing become one node.
# Names are written in lower case, because clean() lowers every name first.
# "speaker1" -> "speaker 1": the model sometimes drops the space in DMR speaker names.
aliese = {
    "rahim": "user",
    "nsu": "north south university",
    "speaker1": "speaker 1",
    "speaker2": "speaker 2",
}


def clean(name):
    """Lower case, trim spaces, and replace an alias with its main name (the notebook's clean).

    Args:
        name (str): A subject or object name.

    Returns:
        str: The cleaned name.

    Example:
        clean(" Rahim ")  ->  "user"
        clean("Karim")    ->  "karim"
    """
    name = name.lower().strip()
    return aliese.get(name, name)


def clean_facts(facts):
    """Clean the subject and object of every fact, in place (the notebook's loop).

    Args:
        facts (list of dict): Facts from make_triplets.

    Returns:
        None. The facts are changed.
    """
    for fact in facts:
        fact[sub] = clean(fact[sub])
        fact[object] = clean(fact[object])


def build_graph(facts):
    """Build the graph: one link per fact, from subject to object (the notebook's MultiDiGraph cell).

    Args:
        facts (list of dict): Cleaned facts.

    Returns:
        networkx.MultiDiGraph: Each link keeps "relation" and "line".

    Example:
        g = build_graph(facts)
        print(f"Node count : {g.number_of_nodes()}")
    """
    g = ns.MultiDiGraph()
    for fact in facts:
        g.add_edge(
            fact[sub], fact[object],
            relation=fact[relation],
            line=fact["line"],
        )
    return g


def draw_graph(g, save_path=None):
    """Draw the graph (the notebook's drawing cell).

    In a notebook the picture shows below the cell, like plt.show().
    From the terminal (run.py) nothing pops up; the picture is only saved.

    Args:
        g (networkx.MultiDiGraph): The graph.
        save_path (str or pathlib.Path or None): Where to save the PNG picture, or None
            to not save it. Its folder is made if needed.

    Returns:
        None.

    Example:
        draw_graph(g)                                     # notebook: shows it
        draw_graph(g, "results/graph_pictures/toy.png")   # also saves it
    """
    plt.figure(figsize=(12, 8))
    position = ns.spring_layout(g, seed=43, k=1.5)
    ns.draw_networkx(
        g, position,
        with_labels=True,
        node_color="lightblue",
        node_size=2000,
        font_size=8
    )

    labels = {(a, b): d["relation"] for a, b, d in g.edges(data=True)}
    ns.draw_networkx_edge_labels(g, position, edge_labels=labels, font_size=8)

    # Save the picture, if a path is given.
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path)

    # In a notebook (Jupyter or VS Code), show it below the cell; from the terminal, just close it.
    if "ipykernel" in sys.modules:
        plt.show()
    else:
        plt.close()
