"""
Phase 3, Stage 5b: turning texts into numbers that capture their meaning (embeddings).

Word matching links two texts only when they share words. An embedding model
reads a text and gives back a list of numbers (a "vector", here 384 numbers).
Texts with similar MEANING get similar vectors, even with no shared words.

    "I'm totally overwhelmed by that project"     -> [0.02, -0.11, 0.07, ...]
    "Nate learned to say no to extra work"        -> [0.04, -0.09, 0.05, ...]
    similarity = 0.41   (related)
    "Joanna's dog likes the beach"                -> similarity 0.05 (unrelated)

Similarity here is "cosine similarity", from -1 to 1: 1 = same meaning,
0 = unrelated. The vectors are made with length 1, so the similarity is just
the sum of the products of their numbers (the "dot product").

No model calls to Groq: the model (config.EMBEDDING_MODEL_NAME) runs on this
computer (CPU, Apple GPU or CUDA GPU), so it costs no API keys.

Saving work: every text's vector is kept in a cache file
(config.EMBEDDING_CACHE_FOLDER). The same note or node name is never turned
into numbers twice, across questions, samples and runs.

How to use it:

    from graph.text_embedder import get_text_embedder

    text_embedder = get_text_embedder()
    vectors = text_embedder.embed_texts(["I'm overwhelmed", "Nate says no to extra work"])
    print(text_embedder.similarity(vectors[0], vectors[1]))

get_text_embedder() always returns the SAME embedder, so the model is loaded
only once even when many searches use it.

Public functions (call these from other files):
    get_text_embedder(), embed_texts(texts), embed_text(text), similarity(a, b), save_cache()

Private functions (start with "_"): small steps used inside the class.
"""

import pickle

import numpy
from tqdm import tqdm

import config


# The one shared embedder (made the first time get_text_embedder is called).
SHARED_TEXT_EMBEDDER = None


def get_text_embedder(verbose=False):
    """Return the one shared TextEmbedder, making it the first time.

    Args:
        verbose (bool): If True, the embedder prints what it does. Only used the
            first time (when the embedder is made). Default: False.

    Returns:
        TextEmbedder: The shared embedder.

    Example:
        text_embedder = get_text_embedder()
    """
    global SHARED_TEXT_EMBEDDER

    # config.EMBEDDING_MODEL_NAME is read now (not when this file was loaded), so a
    # terminal option (--embedding-model) that changes it is used.
    if SHARED_TEXT_EMBEDDER is None:
        SHARED_TEXT_EMBEDDER = TextEmbedder(model_name=config.EMBEDDING_MODEL_NAME, verbose=verbose)
    return SHARED_TEXT_EMBEDDER


class TextEmbedder:
    """Turns texts into meaning vectors with a small local model, with a cache.

    Attributes:
        model_name (str): The embedding model (config.EMBEDDING_MODEL_NAME).
        batch_size (int): How many texts the model reads at once.
        verbose (bool): If True, every function prints what it is doing.
        cache_path (pathlib.Path): The cache file for this model.
        vector_by_text (dict): {text: numpy vector of length 1}.
        model (SentenceTransformer or None): Loaded the first time it is needed.
        number_of_new_texts (int): Texts turned into vectors in this run (not from the cache).

    Example:
        text_embedder = TextEmbedder()
        vector = text_embedder.embed_text("Nate adopted a turtle.")
    """

    def __init__(self, model_name=config.EMBEDDING_MODEL_NAME, batch_size=config.EMBEDDING_BATCH_SIZE, verbose=False):
        """Get ready and load the cache. The model itself is loaded only when needed.

        Args:
            model_name (str): A sentence-transformers model name.
                Default: config.EMBEDDING_MODEL_NAME.
            batch_size (int): At least 1. Default: config.EMBEDDING_BATCH_SIZE.
            verbose (bool): Default: False.

        Returns:
            None.
        """
        self.model_name = model_name
        self.batch_size = batch_size
        self.verbose = verbose
        self.model = None
        self.number_of_new_texts = 0

        # One cache file per model ("sentence-transformers/all-MiniLM-L6-v2" ->
        # "sentence-transformers__all-MiniLM-L6-v2.pkl").
        safe_model_name = model_name.replace("/", "__")
        self.cache_path = config.EMBEDDING_CACHE_FOLDER / f"{safe_model_name}.pkl"
        self.vector_by_text = self._load_cache()

    # ==================================================================
    # PUBLIC FUNCTIONS
    # ==================================================================
    def embed_texts(self, texts):
        """Return the meaning vector of every text (from the cache when possible).

        Texts not in the cache are turned into vectors together (faster), then
        the cache file is saved.

        Args:
            texts (list of str): Any texts. Repeats are fine.

        Returns:
            list of numpy.ndarray: One vector per text, in the same order. Every
                vector has length 1.

        Example:
            vectors = text_embedder.embed_texts(["hello", "hi there"])
        """
        # Step 1: which texts are new (not in the cache yet).
        new_texts = []
        for text in texts:
            text_key = str(text)
            if text_key not in self.vector_by_text and text_key not in new_texts:
                new_texts.append(text_key)

        # Step 2: turn the new texts into vectors, then save the cache.
        if len(new_texts) > 0:
            self._encode_and_store(new_texts)
            self.save_cache()

        # Step 3: every vector, in order.
        vectors = []
        for text in texts:
            vectors.append(self.vector_by_text[str(text)])
        return vectors

    def embed_text(self, text):
        """Return the meaning vector of one text.

        Args:
            text (str): Any text.

        Returns:
            numpy.ndarray: The vector (length 1).
        """
        return self.embed_texts([text])[0]

    def similarity(self, first_vector, second_vector):
        """How similar in meaning two texts are (cosine similarity, -1 to 1).

        Args:
            first_vector (numpy.ndarray): A vector from embed_texts.
            second_vector (numpy.ndarray): Another vector from embed_texts.

        Returns:
            float: 1 = same meaning, about 0 = unrelated.
        """
        # Both vectors have length 1, so the dot product is the cosine similarity.
        return float(numpy.dot(first_vector, second_vector))

    def save_cache(self):
        """Save every vector made so far to the cache file.

        Args:
            None.

        Returns:
            None.
        """
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "wb") as cache_file:
            pickle.dump(self.vector_by_text, cache_file)

    # ==================================================================
    # PRIVATE FUNCTIONS (small steps used inside the class)
    # ==================================================================
    def _load_cache(self):
        """Load the saved vectors of this model ({} if none are saved yet).

        Returns:
            dict: {text: numpy vector}.
        """
        if not self.cache_path.exists():
            return {}

        with open(self.cache_path, "rb") as cache_file:
            vector_by_text = pickle.load(cache_file)

        self._print("_load_cache", f"{len(vector_by_text)} saved vectors loaded from {config.show_path(self.cache_path)}")
        return vector_by_text

    def _load_model(self):
        """Load the embedding model (downloaded from Hugging Face the first time).

        The library is imported here, not at the top of the file, so the rest of
        the project still runs on a machine without sentence-transformers as
        long as no meaning-based search is used.

        Returns:
            None. Sets self.model.
        """
        from sentence_transformers import SentenceTransformer

        tqdm.write(f"Loading the embedding model {self.model_name} (downloaded once on first use)...")
        self.model = SentenceTransformer(self.model_name)

    def _encode_and_store(self, new_texts):
        """Turn new texts into vectors with the model and put them in the cache.

        Args:
            new_texts (list of str): Texts not in the cache yet (no repeats).

        Returns:
            None.
        """
        if self.model is None:
            self._load_model()

        # normalize_embeddings=True gives every vector length 1 (see similarity).
        show_progress = len(new_texts) > self.batch_size
        new_vectors = self.model.encode(
            new_texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )

        for text, vector in zip(new_texts, new_vectors):
            self.vector_by_text[text] = vector

        self.number_of_new_texts = self.number_of_new_texts + len(new_texts)
        self._print("_encode_and_store", f"{len(new_texts)} new texts turned into vectors")

    def _print(self, function_name, message):
        """Print one line saying which function is speaking, only when verbose is on.

        Args:
            function_name (str): The function's name, shown in square brackets.
            message (str): What to print.

        Returns:
            None.
        """
        if self.verbose:
            tqdm.write(f"[TextEmbedder.{function_name}] {message}")
