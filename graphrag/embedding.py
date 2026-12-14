"""
Graph RAG, part 2: the embedding model (the notebook's SentenceTransformer cells).

An embedding model turns a text into a list of numbers (a "vector"). Texts with
similar meaning get similar vectors, so a question can find the facts and lines
closest to it in meaning. The model runs on this computer: no Groq calls.

    vectors = embed(["karim allergic to peanuts", "user lives in bashundhara"])
    scores = cos_sim(embed("Is my dinner plan safe for my guest?"), vectors)
    scores  ->  tensor([0.41, 0.07])     (1 = same meaning, about 0 = unrelated)

How to use it:

    from graphrag.embedding import embed, cos_sim
"""

from sentence_transformers import SentenceTransformer
from sentence_transformers import util

import config


# The model is loaded once, the first time embed() is called.
EMBEDDER = None


def embed(texts):
    """Turn one text or a list of texts into vectors (the notebook's embedder.encode).

    Args:
        texts (str or list of str): One text, or many texts.

    Returns:
        numpy.ndarray: One vector for one text, or one row per text for a list.

    Example:
        embed(["hello", "hi there"]).shape  ->  (2, 384)
    """
    global EMBEDDER
    if EMBEDDER is None:
        print(f"Loading the embedding model {config.EMBEDDING_MODEL_NAME} ...")
        EMBEDDER = SentenceTransformer(config.EMBEDDING_MODEL_NAME)

    return EMBEDDER.encode(texts)


def cos_sim(question_vector, vectors):
    """How close each vector is to the question vector in meaning (the notebook's util.cos_sim(...)[0]).

    Args:
        question_vector (numpy.ndarray): One vector, from embed(question).
        vectors (numpy.ndarray): Many vectors, from embed(list of texts).

    Returns:
        torch.Tensor: One score per vector, from -1 to 1.

    Example:
        cos_sim(embed("When is the dinner?"), fact_vector)  ->  tensor([0.12, 0.58, ...])
    """
    return util.cos_sim(question_vector, vectors)[0]
