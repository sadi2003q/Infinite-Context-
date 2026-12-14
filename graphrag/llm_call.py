"""
Graph RAG, part 5: the LLM call (the notebook's ask_llm, graph_rag and plain_rag cells).

    graph_rag: search_fact -> expend -> context of "Fact: ... / Source: ..." -> ask_llm
    plain_rag: the k closest chat lines by meaning -> context -> ask_llm

The answer model is the main model (config.MAIN_MODEL_NAME), called through
harness/groq_client.py, so API keys switch by themselves on limits.

`memory` holds what the notebook kept in global variables, for one chat:

    memory = {
        "conversation": [...],    # the chat lines (strings), the notebook's `conversation`
        "facts": [...],           # the cleaned facts
        "fact_vector": ...,       # embed(fact_texts)
        "g": ...,                 # the graph
        "line_vectors": ...,      # embed(conversation)
        "skip_nodes": {...},      # the speakers (the notebook's "user")
    }

How to use it:

    from graphrag.llm_call import graph_rag, plain_rag

    result = graph_rag(groq_client, "Is my dinner plan safe for my guest?", memory)
    result["answer"], result["context"]
"""

import config
from harness.groq_client import RequestTooLargeError
from graphrag.embedding import cos_sim
from graphrag.embedding import embed
from graphrag.graph_search import expend
from graphrag.graph_search import search_fact


def ask_llm(groq_client, context, question):
    """Ask the main model to answer from the context only (the notebook's ask_llm).

    Args:
        groq_client (GroqClient): The shared client.
        context (str): The context found by a search.
        question (str): The question.

    Returns:
        str: The model's answer ("(no answer: ...)" if the context was too large to send).

    Example:
        ask_llm(groq_client, "Fact: dinner moved to saturday\\nSource: ...", "When is the dinner?")
        ->  "The dinner is on Saturday."
    """
    prompt = f"""Answer using only the context. If it is not enough, say so.
If two lines conflict, trust the later one.

CONTEXT:
{context}

QUESTION: {question}"""
    messages = [{"role": "user", "content": prompt}]

    # A context too big for one Groq request cannot be answered; say so instead of stopping the run.
    try:
        return groq_client.ask_main_model(messages).text
    except RequestTooLargeError:
        return "(no answer: the context was too large to send)"


def graph_rag(groq_client, question, memory, ask_model=True):
    """Graph RAG for one question (the notebook's graph_rag).

    Args:
        groq_client (GroqClient): The shared client.
        question (str): The question.
        memory (dict): One chat's memory (see the top of this file).
        ask_model (bool): False = only build the context (no model call).

    Returns:
        dict: "answer" (None when ask_model is False), "context", "found" (the start
            facts) and "subgraph" (every fact in the context).

    Example:
        graph_rag(groq_client, "Is my dinner plan safe for my guest?", memory)["answer"]
        ->  "No: Karim is allergic to peanuts and the satay has peanut sauce."
    """
    if len(memory["facts"]) == 0:
        found = []
        subgraph = []
    else:
        found = search_fact(question, memory["facts"], memory["fact_vector"], k=config.GRAPH_RAG_K)
        subgraph = expend(
            found, question, memory["g"], memory["skip_nodes"],
            radius=config.GRAPH_RAG_RADIUS,
            max_fact=config.GRAPH_RAG_MAX_FACT,
        )

    context = ""
    for f in subgraph:
        context += f"Fact: {f['subject']} {f['relation']} {f['object']}\n"
        context += f"Source: {memory['conversation'][f['line']]}\n"

    answer = None
    if ask_model:
        answer = ask_llm(groq_client, context, question)
    return {"answer": answer, "context": context, "found": found, "subgraph": subgraph}


def plain_rag(groq_client, question, memory, ask_model=True):
    """Plain RAG for one question: the k closest chat lines (the notebook's plain_rag).

    Args:
        groq_client (GroqClient): The shared client.
        question (str): The question.
        memory (dict): One chat's memory (see the top of this file).
        ask_model (bool): False = only build the context (no model call).

    Returns:
        dict: "answer" (None when ask_model is False), "context" and "best" (the line numbers).

    Example:
        plain_rag(groq_client, "Where do I study?", memory)["best"]  ->  [0, 2, 7, 9]
    """
    k = config.PLAIN_RAG_K
    scores = cos_sim(embed(question), memory["line_vectors"])
    best = sorted(int(i) for i in scores.argsort(descending=True)[:k])
    context = "\n".join(memory["conversation"][i] for i in best)

    answer = None
    if ask_model:
        answer = ask_llm(groq_client, context, question)
    return {"answer": answer, "context": context, "best": best}
