import json
import re
from collections import defaultdict

from app.config import THEMA_FILE
from app.preparation.data_loader import download_thema


class ThemaTree:
    """
    The THEMA categories, searchable by text.
    A node is one category: {"code": "FMB", "heading": "Epic fantasy / high fantasy"}.
    A concept is a part of a heading between "/": "epic fantasy", "high fantasy".
    """

    def __init__(self):
        self.nodes = {}                          # code -> node
        self.inverted_index = defaultdict(set)   # concept -> codes  ("high fantasy" -> {"FMB"})
        self.exact_index = defaultdict(set)      # whole heading -> codes

        thema_file = download_thema(THEMA_FILE)
        self.load_thema(thema_file)

    # --------------------------------
    # Text
    # --------------------------------

    # Lower-case words only: "Sci-Fi!" -> ["sci", "fi"]
    def tokenize(self, text):
        return re.findall(r"[a-z0-9]+", str(text or "").lower())

    # The text as a search key: "Manga: Kodomo (kids)" -> "manga kodomo kids"
    def heading_key(self, text):
        return " ".join(self.tokenize(text))

    # Splits a heading on "/" only:
    # "Epic fantasy / high fantasy" -> ["epic fantasy", "high fantasy"]
    def concepts(self, heading):
        result = []

        for part in str(heading or "").split("/"):
            concept = self.heading_key(part)
            if concept and concept not in result:
                result.append(concept)

        return result

    # --------------------------------
    # Load and build
    # --------------------------------

    # Reads the THEMA json file and builds the nodes and the indexes.
    def load_thema(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            raw = json.load(file)

        if isinstance(raw, dict):
            raw = raw["CodeList"]["ThemaCodes"]["Code"]

        self.build_nodes(raw)
        self.build_indexes()

    # One node per THEMA entry: code, heading and its concepts.
    def build_nodes(self, entries):
        for item in entries:
            code = str(item["CodeValue"]).strip()
            heading = str(item.get("CodeDescription", "")).strip()

            self.nodes[code] = {
                "code": code,
                "heading": heading,
                "concepts": self.concepts(heading),
            }

    # Fills exact_index with whole headings, and inverted_index with every
    # concept and the whole heading.
    def build_indexes(self):
        for node in self.nodes.values():
            key = self.heading_key(node["heading"])

            self.exact_index[key].add(node["code"])
            self.inverted_index[key].add(node["code"])

            for concept in node["concepts"]:
                self.inverted_index[concept].add(node["code"])

    # --------------------------------
    # Search
    # --------------------------------

    # Nodes that have the term as a whole concept: "high fantasy" -> [FMB].
    # "fantasy" -> [FM] only, not FMB ("fantasy" is just a word there).
    def find_thema_matches(self, term):
        return [
            self.nodes[code]
            for code in sorted(self.inverted_index.get(self.heading_key(term), ()))
        ]

    # Nodes whose whole heading is the term: "high fantasy" -> [].
    def find_exact_match(self, term):
        return [
            self.nodes[code]
            for code in sorted(self.exact_index.get(self.heading_key(term), ()))
        ]

    # Keeps the rows of tags_df whose "tag" matches a concept.
    def filter_tags_by_thema(self, tags_df):
        result = tags_df.copy()
        result["thema_matches"] = result["tag"].apply(self.find_thema_matches)
        result = result[result["thema_matches"].apply(bool)]
        print(f"Matched {len(result)} of {len(tags_df)} tags")
        return result.reset_index(drop=True)

    # Type a term, see its matching nodes. "exit" to stop.
    def interactive_search(self):
        print("Enter a search term, or 'exit' to quit.")
        while True:
            term = input("thema> ").strip()
            if term.lower() in {"exit", "quit"}:
                break
            matches = self.find_thema_matches(term)
            if not matches:
                print("No results")
                continue
            for node in matches:
                print(f"{node['code']}: {node['heading']}")
