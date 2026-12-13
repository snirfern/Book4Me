import json
import re
from collections import defaultdict

from app.config import THEMA_FILE
from app.preparation.data_loader import download_thema


class ThemaTree:

    def __init__(self):
        self.nodes = {}                          # code -> node
        self.inverted_index = defaultdict(set)   # concept -> codes holding it
        self.exact_index = defaultdict(set)      # whole heading -> codes with it

        thema_file = download_thema(THEMA_FILE)
        self.load_thema(thema_file)

    # --------------------------------
    # Text
    # --------------------------------

    def tokenize(self, text):
        return re.findall(r"[a-z0-9]+", str(text or "").lower())

    def heading_key(self, text):
        """The words of a text: 'Manga: Kodomo (kids)' -> 'manga kodomo kids'."""
        return " ".join(self.tokenize(text))

    def concepts(self, heading):
        """
        Split a heading into the concepts it holds, on the slashes.

        Nothing is thrown away: with no slash the heading is one concept, as
        it is written.

            "Fiction / Literature / Comics / Graphic novels: narrative themes"
                -> fiction | literature | comics
                   | graphic novels narrative themes
            "Manga: bara (gay manga / gei komi)"
                -> manga bara gay manga | gei komi
            "Narrative theme: books and the world of books"
                -> narrative theme books and the world of books
        """
        result = []

        for part in str(heading or "").split("/"):
            concept = self.heading_key(part)
            if concept and concept not in result:
                result.append(concept)

        return result

    # --------------------------------
    # Load and build
    # --------------------------------

    def load_thema(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            raw = json.load(file)

        if isinstance(raw, dict):
            raw = raw["CodeList"]["ThemaCodes"]["Code"]

        self.build_nodes(raw)
        self.build_indexes()

    def build_nodes(self, entries):
        for item in entries:
            code = str(item["CodeValue"]).strip()
            heading = str(item.get("CodeDescription", "")).strip()

            self.nodes[code] = {
                "code": code,
                "heading": heading,
                "concepts": self.concepts(heading),
            }

    def build_indexes(self):
        """
            inverted_index  one concept       -> the nodes that hold it
            exact_index     the whole heading -> the nodes with that heading

        The whole heading goes into inverted_index as well, so searching the
        heading as it is written finds the node: "Narrative theme: books and
        the world of books" holds the concept "books and the world of books",
        and the heading itself is a way to ask for that node too.
        """
        for node in self.nodes.values():
            key = self.heading_key(node["heading"])

            self.exact_index[key].add(node["code"])
            self.inverted_index[key].add(node["code"])

            for concept in node["concepts"]:
                self.inverted_index[concept].add(node["code"])

    # --------------------------------
    # Search
    # --------------------------------

    def find_thema_matches(self, term):
        """
        Return the nodes that hold the term as one of their concepts.

        The term has to be a whole concept, not a word inside one: "manga" is
        a concept of "Graphic novels, Comic books, Manga, Cartoons", while
        "Graphic novel and manga artwork" is one concept of its own and only
        mentions manga, so it is not a match. Returns [] when no node holds it.
        """
        return [
            self.nodes[code]
            for code in sorted(self.inverted_index.get(self.heading_key(term), ()))
        ]

    def find_exact_match(self, term):
        """
        Return the nodes whose WHOLE heading is the term.

        The whole heading is the name of the node, commas included, so no node
        is called just "manga". Returns [] when no heading is the term.
        """
        return [
            self.nodes[code]
            for code in sorted(self.exact_index.get(self.heading_key(term), ()))
        ]

    def filter_tags_by_thema(self, tags_df):
        result = tags_df.copy()
        result["thema_matches"] = result["tag"].apply(self.find_thema_matches)
        result = result[result["thema_matches"].apply(bool)]
        print(f"Matched {len(result)} of {len(tags_df)} tags")
        return result.reset_index(drop=True)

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