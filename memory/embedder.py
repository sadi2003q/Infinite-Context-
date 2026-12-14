"""
Turns texts into meaning vectors (embeddings), shared by every search.

An embedding model reads a text and gives back a list of numbers (a "vector",
768 numbers for bge-base). Texts with similar MEANING get similar vectors,
even when they share no words:

    "karim allergic to peanuts"         -> [0.02, -0.11, 0.07, ...]
    "Is my dinner plan safe for my guest?" -> [0.04, -0.09, 0.05, ...]
    similarity = 0.55   (related)

Similarity is "cosine similarity", from -1 to 1 (1 = same meaning, about 0 =
unrelated). Every vector has length 1, so the similarity of two vectors is
their dot product, and the similarities of one question to ALL texts are one
matrix product (fast, even for 100,000 texts).

Scaling:
- The model is loaded once per run.
- Each text is turned into a vector only once per run (kept in memory, keyed by
  a short fingerprint of the text, stored as float16 = half the memory).
  LongMemEval repeats sessions across questions, so this saves a lot of time.

No Groq calls: the model runs on this computer (CPU, Apple GPU or CUDA GPU).

How to use it:

    from memory.embedder import embed_texts

    vectors = embed_texts(["karim allergic to peanuts", "user lives in bashundhara"])
    question_vector = embed_texts(["Where do I live?"])[0]
    similarities = vectors @ question_vector
"""

import hashlib

import numpy
from tqdm import tqdm

import config


# The loaded models ({model name: model}) and the vectors made so far
# ({fingerprint: vector}). Shared by every search in the run.
LOADED_MODELS = {}
VECTOR_CACHE = {}

# Show the embedding progress bar when more than this many new texts are encoded.
PROGRESS_BAR_MIN_TEXTS = 500


def load_embedding_model(model_name=config.EMBEDDING_MODEL_NAME):
    """Load a sentence-transformers model once and keep it for the whole run.

    The library is imported here (not at the top), so files that only import
    this module still load fast.

    Args:
        model_name (str): A sentence-transformers model name. Default: config.EMBEDDING_MODEL_NAME.

    Returns:
        SentenceTransformer: The loaded model (on CUDA GPU, Apple GPU or CPU).

    Example:
        model = load_embedding_model("BAAI/bge-base-en-v1.5")
    """
    if model_name not in LOADED_MODELS:
        from sentence_transformers import SentenceTransformer

        tqdm.write(f"Loading the embedding model {model_name} (downloaded once on first use)...")
        LOADED_MODELS[model_name] = SentenceTransformer(model_name)
    return LOADED_MODELS[model_name]


def embed_texts(texts, model_name=config.EMBEDDING_MODEL_NAME):
    """Turn texts into meaning vectors of length 1, reusing vectors made earlier in this run.

    Args:
        texts (list of str): Any texts. Repeats are fine. May be empty.
        model_name (str): A sentence-transformers model name. Default: config.EMBEDDING_MODEL_NAME.

    Returns:
        numpy.ndarray: Shape (number of texts, vector size), float32, one row per
            text, in the same order. Shape (0, 0) when texts is empty.

    Example:
        vectors = embed_texts(["karim allergic to peanuts", "user lives in bashundhara"])
        vectors.shape  ->  (2, 768)
    """
    if len(texts) == 0:
        return numpy.zeros((0, 0), dtype=numpy.float32)

    # Step 1: a fingerprint for every text, and the list of texts with no vector yet.
    fingerprints = []
    new_texts = []
    new_fingerprints = set()
    new_fingerprint_list = []
    for text in texts:
        fingerprint = make_fingerprint(text, model_name)
        fingerprints.append(fingerprint)
        if fingerprint not in VECTOR_CACHE and fingerprint not in new_fingerprints:
            new_fingerprints.add(fingerprint)
            new_fingerprint_list.append(fingerprint)
            new_texts.append(text)

    # Step 2: make the missing vectors, in batches.
    if len(new_texts) > 0:
        model = load_embedding_model(model_name)
        new_vectors = model.encode(
            new_texts,
            batch_size=config.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=len(new_texts) > PROGRESS_BAR_MIN_TEXTS,
            convert_to_numpy=True,
        )
        for fingerprint, vector in zip(new_fingerprint_list, new_vectors):
            VECTOR_CACHE[fingerprint] = vector.astype(numpy.float16)

    # Step 3: every vector, in the order of the texts.
    rows = []
    for fingerprint in fingerprints:
        rows.append(VECTOR_CACHE[fingerprint])
    return numpy.vstack(rows).astype(numpy.float32)


def make_fingerprint(text, model_name):
    """Make a short fixed-length name for a text (so long texts are not kept as cache keys).

    Args:
        text (str): Any text.
        model_name (str): The embedding model (different models give different vectors).

    Returns:
        str: For example "BAAI/bge-base-en-v1.5|3f2a9c...".

    Example:
        make_fingerprint("hello", "BAAI/bge-base-en-v1.5")  ->  "BAAI/bge-base-en-v1.5|aaf4c6..."
    """
    text_fingerprint = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return f"{model_name}|{text_fingerprint}"
