import hashlib
import os

import numpy as np

from app.config import MODEL_CACHE_DIR

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# The saved vectors live next to this file, inside the Thema folder, and the
# model lives in the project's model_cache folder. Both are full paths, so they
# are found whatever folder the program is started from, here or in the cloud.
VECTORS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "thema_vectors.npz")
MODEL_DIR = str(MODEL_CACHE_DIR / "all-MiniLM-L6-v2")


class ThemaVectorIndex:
    """
    Finds which THEMA categories a piece of text is about, by MEANING
    (not by exact words), and returns them ranked by similarity.

    How it works, in plain words:
      - Every category in the tree has a name (its heading).
      - A computer model turns each name into a list of numbers that describes
        its meaning. This list is called a "vector". Two texts with a similar
        meaning get similar vectors.
      - To compare a user's text with a category, we compare their two vectors.
        The result is a score: close to 1 = same meaning, close to 0 = unrelated.

    The vectors of all categories are built once, when this object is created.
    Answers are remembered, so the same text is never calculated twice.
    """

    # Sets up the index and builds (or loads) the vectors of all categories.
    def __init__(self, tree, encoder=None, max_results=3, window=0.3,
                 min_score=0.3, cache_file=VECTORS_FILE,
                 model_dir=MODEL_DIR):
        self.tree = tree
        self.cache_file = cache_file
        self.model_dir = model_dir
        self.encoder = encoder or self.default_encoder()
        self.max_results = max_results
        self.window = window
        self.min_score = min_score

        self.codes = list(tree.nodes)
        self.code_to_id = {code: i for i, code in enumerate(self.codes)}

        self.cache = {}
        self.term_vectors = {}

        headings = [tree.nodes[code]["heading"] for code in self.codes]
        self.vectors = self.load_or_build_vectors(headings)

    # Loads the text-to-vector model from the model folder (downloads it once).
    def default_encoder(self):
        from huggingface_hub import try_to_load_from_cache
        from sentence_transformers import SentenceTransformer

        # A folder on its own is not enough: a save that stopped half way, or a
        # folder someone emptied, leaves one behind with no model in it.
        saved_here = os.path.exists(os.path.join(self.model_dir, "modules.json"))

        if saved_here:
            model = SentenceTransformer(self.model_dir)
        else:
            already_downloaded = isinstance(
                try_to_load_from_cache(MODEL_NAME, "modules.json"), str
            )
            # token=False: never send a saved login token. An expired one makes
            # the download fail with "Repository Not Found".
            model = SentenceTransformer(
                MODEL_NAME, local_files_only=already_downloaded, token=False)
            model.save(self.model_dir)

        return lambda texts: model.encode(texts, show_progress_bar=False)

    # Returns the category vectors: loaded from the saved file, or built and saved.
    def load_or_build_vectors(self, headings):
        if not headings:
            return None

        fingerprint = hashlib.md5("\n".join(headings).encode("utf-8")).hexdigest()

        if self.cache_file and os.path.exists(self.cache_file):
            saved = np.load(self.cache_file)
            if str(saved["fingerprint"]) == fingerprint:
                print(f"Loaded saved THEMA vectors from {self.cache_file}")
                return saved["vectors"]

        vectors = self.encode_with_progress(headings, label="Encoding THEMA")

        if self.cache_file:
            np.savez(self.cache_file, vectors=vectors, fingerprint=fingerprint)

        return vectors

    # Turns texts into vectors in batches and prints the percent done.
    def encode_with_progress(self, texts, batch_size=256, label="Encoding"):
        parts = []
        for start in range(0, len(texts), batch_size):
            parts.append(self.encode(texts[start:start + batch_size]))
            done = min(start + batch_size, len(texts))
            print(f"\r{label}: {done / len(texts) * 100:5.1f}%", end="", flush=True)
        print()
        return np.vstack(parts)

    # Encodes many texts at once and remembers their vectors (faster than one by one).
    def prepare(self, terms):
        terms = [t for t in dict.fromkeys(self.clean(t) for t in terms)
                 if t and t not in self.term_vectors]
        if terms:
            vectors = self.encode_with_progress(terms, label="Encoding tags")
            self.term_vectors.update(zip(terms, vectors))

    # Returns the vector of a text, encoding it only if it is not remembered yet.
    def term_vector(self, term):
        if term not in self.term_vectors:
            self.term_vectors[term] = self.encode([term])[0]
        return self.term_vectors[term]

    # Turns texts into vectors of length 1, so similarity is a simple multiplication.
    def encode(self, texts):
        vectors = np.asarray(self.encoder(list(texts)), dtype=np.float32)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(lengths == 0, 1, lengths)

    # Lowercases a text and removes extra spaces.
    def clean(self, term):
        return " ".join(str(term or "").lower().split())

    # Lists categories with their scores, best first, with a rank number.
    def to_results(self, codes, scores):
        order = np.argsort(scores)[::-1]
        return [
            {
                "rank": rank,
                "code": codes[i],
                "heading": self.tree.nodes[codes[i]]["heading"],
                "score": round(float(scores[i]), 3),
            }
            for rank, i in enumerate(order, start=1)
        ]

    # Scores only the given categories against the text, best first.
    def similarity(self, term, nodes):
        codes = [n["code"] if isinstance(n, dict) else n for n in nodes]
        term = self.clean(term)
        if not term or not codes:
            return []

        key = (term, tuple(codes))
        if key not in self.cache:
            query = self.term_vector(term)
            rows = self.vectors[[self.code_to_id[c] for c in codes]]
            self.cache[key] = self.to_results(codes, rows @ query)
        return self.cache[key]

    # Scores all categories against the text and returns the closest top_k.
    def nearest(self, term, top_k):
        term = self.clean(term)
        if not term or not self.codes:
            return []

        key = (term, top_k)
        if key not in self.cache:
            scores = self.vectors @ self.term_vector(term)
            best = np.argsort(scores)[::-1][:top_k]
            self.cache[key] = self.to_results([self.codes[i] for i in best], scores[best])
        return self.cache[key]

    # Keeps results from the best one down, until one is too weak or too far from the best.
    def keep_best(self, results):
        kept = []
        for item in results:
            if item["score"] < results[0]["score"] * (1 - self.window):
                break
            if item["score"] < self.min_score:
                break
            kept.append(item)
        return kept

    # Returns the categories closest in meaning to the text, at most max_results.
    def match(self, term):
        return self.keep_best(self.nearest(term, self.max_results))

    # Finds the categories of many texts: by words in the tree first, else by meaning.
    def find_many(self, terms):
        keys = sorted({self.clean(term) for term in terms})
        self.prepare(keys)

        found = {}
        in_tree = 0
        for key in keys:
            nodes = self.tree.find_thema_matches(key)
            if nodes:
                found[key] = self.similarity(key, nodes)[:self.max_results]
                in_tree += 1
            else:
                found[key] = self.match(key)

        print(f"Unique tags: {len(keys):,} | in tree: {in_tree:,} | "
              f"without a match: {sum(1 for r in found.values() if not r):,}")
        return found

    # Lets you type a text and see its matching categories. Type 'exit' to stop.
    def interactive_search(self):
        print(f"{len(self.codes)} categories loaded. Type a text, or 'exit'.")
        while True:
            try:
                term = input("thema> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if term.lower() in {"exit", "quit"}:
                break
            if not term:
                continue

            results = self.match(term)
            if not results:
                print("No results\n")
                continue

            for item in results:
                print(f"  {item['rank']}. {item['code']:8} {item['heading'][:45]:45} {item['score']:>6}")
            print()