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
    Finds the THEMA categories closest in MEANING to a text (not by its words).

      - A model turns every category heading into a "vector": a list of numbers
        that describes its meaning. Similar meanings get similar vectors.
      - A text is turned into a vector the same way and compared with them.
        The score is close to 1 for the same meaning, close to 0 for unrelated.
      - The category vectors are built once and saved to a file.

    Finding the closest categories (ANN):
      - The category vectors are put in an HNSW graph (faiss library). A search
        walks the graph toward the text and looks at only a small part of it:
        "approximate nearest neighbour" search (ANN). `search_width` trades
        speed for accuracy.
      - With use_ann=False, or if faiss is not installed, every category is compared.
    """

    # Builds (or loads) the vectors of all THEMA categories, and the ANN graph.
    def __init__(self, tree, encoder=None, max_results=3, window=0.3,
                 min_score=0.3, cache_file=VECTORS_FILE,
                 model_dir=MODEL_DIR, use_ann=True, links=32,
                 build_width=200, search_width=256):
        self.cache_file = cache_file
        self.model_dir = model_dir
        self.encoder = encoder or self.default_encoder()
        self.max_results = max_results
        self.window = window
        self.min_score = min_score

        self.codes = list(tree.nodes)
        self.headings = [tree.nodes[code]["heading"] for code in self.codes]
        self.code_to_id = {code: i for i, code in enumerate(self.codes)}
        self.vectors = self.load_or_build_vectors(self.headings)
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

        vectors = self.encode(headings, label="Encoding THEMA")

        if self.cache_file:
            np.savez(self.cache_file, vectors=vectors, fingerprint=fingerprint)

        return vectors

    # Turns texts into vectors of length 1, in batches, printing the percent done
    # when a label is given.
    def encode(self, texts, label=None, batch_size=256):
        parts = []
        for start in range(0, len(texts), batch_size):
            parts.append(np.asarray(self.encoder(list(texts[start:start + batch_size])),
                                    dtype=np.float32))
            if label:
                done = min(start + batch_size, len(texts))
                print(f"\r{label}: {done / len(texts) * 100:5.1f}%", end="", flush=True)
        if label:
            print()
        vectors = np.vstack(parts)
        lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(lengths == 0, 1, lengths)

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

    # Finds the categories closest in meaning to each text, at most max_results, that pass keep_best. Returns {text:
    # [{"code", "heading", "score"}, ...]}. Gets batch of terms , it collects all distinguished tags and sends them
    # together and stores those on found, which uses kind of cache mechanizem , than iterates entire books list again
    # and pulls current records tag from this cache this cache stores the new terms based on code of the tag in Thema
    # tree.
    def find_many(self, terms, label="Encoding tags"):
        terms = sorted({term for term in terms if term})
        if not terms or self.vectors is None:
            return {term: [] for term in terms}

        best, scores = self.search(self.encode(terms, label=label), self.max_results)
        found = {}
        for term, row_best, row_scores in zip(terms, best, scores):
            results = [{"code": self.codes[i], "heading": self.headings[i],
                        "score": round(float(score), 3)}
                       for i, score in zip(row_best, row_scores)
                       if i >= 0]                 # ANN marks missing places with -1
            found[term] = self.keep_best(results)
        return found

    # The tree matches a tag to a "/" part of a heading, and one part can be in several headings. This picks the one
    # closest in meaning, by the same vector multiplication as the ANN, with two differences: - it compares only with
    # the categories the tree found, not all 9,448 - it keeps the best one even below the threshold (the tree already
    # matched it) "drama" -> tree: DDA "Classic plays / drama" 0.60, DDC "Modern and contemporary plays / drama" 0.40
    # -> closest: DDA        (the ANN alone: nothing, as 0.60 < 0.70) {text: [codes]} -> {text: code} the difference
    # between this search and regular search is that it checks only , form example 5 terms it found, in this search
    # we make dot product against only the 5 terms to see who has to match while  in regular tag we need to check
    # against all the tree hence we use ann to shortcut the process
    def closest(self, candidates):
        terms = list(candidates)
        if not terms:
            return {}
        picked = {}
        for term, query in zip(terms, self.encode(terms)):
            codes = candidates[term]
            scores = self.vectors[[self.code_to_id[code] for code in codes]] @ query
            picked[term] = codes[int(np.argsort(scores)[::-1][0])]
        return picked

    # Lets you type a text and see its closest categories. Type 'exit' to stop.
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

            results = self.find_many([term], label=None)[term]
            if not results:
                print("No results\n")
                continue

            for rank, item in enumerate(results, start=1):
                print(f"  {rank}. {item['code']:8} {item['heading'][:45]:45} {item['score']:>6}")
            print()
