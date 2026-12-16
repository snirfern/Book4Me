import hashlib
import os

import numpy as np

from app.config import MODEL_CACHE_DIR
from app.utils.text_utils import normalize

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
    The vector of a text is remembered, so a text is never encoded twice.

    Finding the closest categories (ANN):
      - Comparing a text with EVERY category is slow when there are many.
      - So the category vectors are also put in an HNSW graph (from the faiss
        library). It links each category to its close neighbours, and a search
        walks the graph toward the text, looking at only a small part of it.
        This is called "approximate nearest neighbour" search (ANN).
      - "Approximate" means it can, rarely, miss one of the true closest
        categories. `search_width` trades speed for accuracy: higher finds
        the true closest more often, but looks at more of the graph.
      - With use_ann=False, or if faiss is not installed, every category is
        compared, as before.
    """

    # Sets up the index and builds (or loads) the vectors of all categories.
    def __init__(self, tree, encoder=None, max_results=3, window=0.3,
                 min_score=0.3, cache_file=VECTORS_FILE,
                 model_dir=MODEL_DIR, use_ann=True, links=32,
                 build_width=200, search_width=256):
        self.tree = tree
        self.cache_file = cache_file
        self.model_dir = model_dir
        self.encoder = encoder or self.default_encoder()
        self.max_results = max_results
        self.window = window
        self.min_score = min_score

        self.codes = list(tree.nodes)
        self.code_to_id = {code: i for i, code in enumerate(self.codes)}

        self.term_vectors = {}

        headings = [tree.nodes[code]["heading"] for code in self.codes]
        self.vectors = self.load_or_build_vectors(headings)
        self.ann = (self.build_ann(links, build_width, search_width)
                    if use_ann else None)

    # Puts the category vectors in an HNSW graph, for fast nearest search.
    def build_ann(self, links, build_width, search_width):
        if self.vectors is None:
            return None
        try:
            import faiss
        except ImportError:
            print("faiss is not installed: comparing every category instead "
                  "(pip install faiss-cpu)")
            return None

        # Inner product: the vectors have length 1, so it is the same score
        # as the full comparison (cosine similarity).
        index = faiss.IndexHNSWFlat(self.vectors.shape[1], links,
                                    faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = build_width
        index.hnsw.efSearch = search_width
        index.add(np.ascontiguousarray(self.vectors, dtype=np.float32))
        print(f"Built ANN index of {index.ntotal:,} THEMA categories")
        return index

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
        terms = [t for t in dict.fromkeys(terms)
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
        if not term or not codes:
            return []

        query = self.term_vector(term)
        rows = self.vectors[[self.code_to_id[c] for c in codes]]
        return self.to_results(codes, rows @ query)

    # Returns the closest top_k categories of each vector: (indexes, scores).
    def search(self, queries, top_k):
        queries = np.ascontiguousarray(queries, dtype=np.float32)
        top_k = min(top_k, len(self.codes))

        if self.ann is not None:
            scores, best = self.ann.search(queries, top_k)
            return best, scores

        # No ANN: compare with every category, a chunk of queries at a time,
        # so the scores table (queries x categories) never fills the memory.
        bests, scores = [], []
        for start in range(0, len(queries), 1024):
            chunk = queries[start:start + 1024] @ self.vectors.T
            best = np.argsort(chunk, axis=1)[:, ::-1][:, :top_k]
            bests.append(best)
            scores.append(np.take_along_axis(chunk, best, axis=1))
        return np.vstack(bests), np.vstack(scores)

    # Turns one row of a search into a list of results.
    def row_results(self, best, scores):
        found = best >= 0                    # ANN marks missing places with -1
        best, scores = best[found], scores[found]
        return self.to_results([self.codes[i] for i in best], scores)

    # Returns the closest top_k categories to the text.
    def nearest(self, term, top_k):
        return self.nearest_many([term], top_k).get(term, [])

    # Finds the closest top_k categories of many texts in one search (faster).
    # Returns {text: its results}.
    def nearest_many(self, terms, top_k):
        terms = [t for t in dict.fromkeys(terms) if t]
        if not terms or not self.codes:
            return {}
        queries = np.vstack([self.term_vector(t) for t in terms])
        best, scores = self.search(queries, top_k)
        return {term: self.row_results(row_best, row_scores)
                for term, row_best, row_scores in zip(terms, best, scores)}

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

    # Picks the one category for a text out of the categories found by words.
    # One found: it is the match, no meaning check is needed.
    # More found: the one closest in meaning to the text is the match.
    def closest(self, term, nodes):
        if len(nodes) == 1:
            node = nodes[0]
            return [{"rank": 1, "code": node["code"], "heading": node["heading"],
                     "score": None}]          # None: not compared, found by words
        return self.similarity(term, nodes)[:1]

    # Finds the categories of many texts: by words in the tree first, else by meaning.
    # The texts must already be clean (data preparation cleans the tags).
    def find_many(self, terms):
        keys = sorted(set(terms))
        in_tree = {key: self.tree.find_thema_matches(key) for key in keys}

        # Only texts with no word match, or with more than one, need a vector.
        self.prepare([key for key in keys if len(in_tree[key]) != 1])

        # The texts with no word match are searched by meaning, all together.
        by_meaning = self.nearest_many(
            [key for key in keys if not in_tree[key]], self.max_results)

        found = {}
        for key in keys:
            if in_tree[key]:
                found[key] = self.closest(key, in_tree[key])
            else:
                found[key] = self.keep_best(by_meaning.get(key, []))

        single = sum(1 for nodes in in_tree.values() if len(nodes) == 1)
        several = sum(1 for nodes in in_tree.values() if len(nodes) > 1)
        print(f"Unique tags: {len(keys):,} | in tree: {single:,} single, "
              f"{several:,} several (closest kept) | "
              f"without a match: {sum(1 for r in found.values() if not r):,}")
        return found

    # Lets you type a text and see its matching categories. Type 'exit' to stop.
    def interactive_search(self):
        print(f"{len(self.codes)} categories loaded. Type a text, or 'exit'.")
        while True:
            try:
                term = normalize(input("thema> "))
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if term in {"exit", "quit"}:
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