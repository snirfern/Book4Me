import copy
from typing import Any

from app.Thema import ThemaTree
from app.Thema.thema_vector_index import ThemaVectorIndex
from app.config import (
    GOODREADS_FILE,
    MAX_RECORDS,
    MAX_TAGS,
    SAMPLE_SIZE,
    SEMANTIC_THRESHOLD,
)
from app.preparation.base_data_preparation import BaseDataPreparation
from app.preparation.data_loader import download_goodreads, load_goodreads_sample
from app.datasets.goodreads import GoodreadsDataset
from app.utils.text_utils import normalize


class GoodreadsDataPreparation(BaseDataPreparation):
    """
    Gets the Goodreads books ready: loads and cleans them, replaces the tags
    the users wrote with THEMA categories, and builds the examples.

    The THEMA categories, and the numbers that describe their meaning, are
    prepared once, when this object is created.

    Everything you may want to change is an argument, so it can be set from
    outside without touching this file. Left out, each one takes its value
    from config.py:
        sample_size - how many books are read from the file
        max_records - how many of them get THEMA tags (None = all of them)
        max_tags    - how many THEMA tags one book can end up with
        threshold   - how close in meaning a tag and a category must be
    """

    def __init__(self, sample_size=SAMPLE_SIZE, max_records=MAX_RECORDS,
                 max_tags=MAX_TAGS, threshold=SEMANTIC_THRESHOLD):
        self.sample_size = sample_size
        self.max_records = max_records

        self.dataset = GoodreadsDataset()
        self.min_count = 2   # a book tagged this many times or less is dropped
        self.thema = ThemaTree()
        self.index = ThemaVectorIndex(
            self.thema, min_score=threshold, max_results=max_tags)
        print(f"Loaded THEMA: {len(self.thema.nodes):,} entries")

    # Downloads the Goodreads file if needed and reads a sample of it, as it is.
    def load_records(self) -> list[Any]:
        download_goodreads(GOODREADS_FILE)
        records = load_goodreads_sample(GOODREADS_FILE, sample_size=self.sample_size)

        records = self.dataset.convert(records)
        if not records:
            raise ValueError(
                f"No books could be read from {GOODREADS_FILE}. The file is "
                f"missing, empty or only partly downloaded: delete it and run again."
            )
        return records

    # Step 2: cleans the books: merges their tags, then drops the books with nothing to learn from.
    def clean_records(self, records: list[Any]) -> list[Any]:
        total = len(records)
        records = self.drop_empty(records, ["description", "tags"])
        records = self.merge_tags(records)
        print(f"Cleaning kept {len(records):,} of {total:,} books")
        return records

    # Normalizes the tag names and merges the same ones: "Sci-Fi" (1 user) and "sci_fi"
    # (1 user) both become "sci fi" (2 users). Names that are only a number are dropped.
    # Then drops the books tagged min_count (2) times or less in all, and keeps only the tag names.
    def merge_tags(self, records: list[Any]) -> list[Any]:
        for record in records:
            merged = {}
            for tag in record.tags:
                name = normalize(tag["name"])
                if name and not name.isdigit():
                    merged[name] = merged.get(name, 0) + tag["count"]
            record.tags = [{"name": name, "count": count} for name, count in merged.items()]

        records = [r for r in records if sum(t["count"] for t in r.tags) > self.min_count]
        for record in records:
            record.tags = [{"name": tag["name"]} for tag in record.tags]
        return records

    # Drops the records that are empty in one of the given fields, e.g. ["description", "tags"].
    def drop_empty(self, records: list[Any], fields: list[str]) -> list[Any]:
        return [r for r in records if all(getattr(r, field) for field in fields)]

    def build_records(self, records: list[Any]) -> list[Any]:
        """
        Replaces the tags of the books with THEMA categories, one record per tag.
        Returns NEW records. The given books are not changed.

        Every tag a user gave a book becomes its own record: the same book,
        with the THEMA categories of that one tag. So a book with 3 tags
        appears 3 times. Tags with no THEMA category are left out.

        Every tag is replaced by the THEMA categories most similar to it,
        at most `max_results` (3):
          - exactly the name of a category: that category
          - found by words in the tree: the closest of those categories
          - found in none: the closest categories by meaning (vector index),
            above the threshold

        It runs in 4 steps:
          1. Every tag name that is exactly a THEMA heading gets its code.
          2. Every other tag name found by words in the tree gets that code
             (several found: the closest in meaning).
          3. The rest are sent to the vector index together, by meaning.
          4. Every (book, tag) becomes a record whose tags are the headings of
             that tag's codes. "source" keeps the tag the user wrote.

        Example:
            In:   BookRecord(title="The Hobbit",
                             tags=[{"name": "fantasy"},
                                   {"name": "high fantasy"},
                                   {"name": "to read"}])

            1.    "fantasy" is exactly the heading "Fantasy":
                  codes_of = {"fantasy": ["FM"]}
            2.    "high fantasy" is a "/" part of FMB's heading:
                  codes_of = {"fantasy": ["FM"], "high fantasy": ["FMB"]}
            3.    "to read" goes to the vector index, nothing close enough:
                  codes_of = {..., "to read": []}
            4.    one record per tag that has codes:

            Out:  BookRecord(title="The Hobbit",
                             tags=[{"name": "Fantasy", "source": "fantasy"}])
                  BookRecord(title="The Hobbit",
                             tags=[{"name": "Epic fantasy / high fantasy",
                                    "source": "high fantasy"}])
        """
        records = records[:self.max_records]
        print(f"Giving THEMA tags to {len(records):,} books")

        # 1. Exact matches in the THEMA tree: final, the index is not used.
        # → [{"code": "FL", "heading": "Science fiction", "concepts": ["science fiction"]}]
        names = {tag["name"] for record in records for tag in record.tags}
        codes_of = {}
        for name in names:
            exact = self.thema.find_exact_match(name)
            if exact:
                codes_of[name] = [exact[0]["code"]]

        # 2. Words in the THEMA tree: "high fantasy" -> [FMB]. When the words lead
        # to several categories, the one closest in meaning is kept.
        several = {}
        for name in names - codes_of.keys():
            in_tree = [node["code"] for node in self.thema.find_thema_matches(name)]
            if len(in_tree) == 1:
                codes_of[name] = in_tree
            elif in_tree:
                several[name] = in_tree
        for name, code in self.index.closest(several).items():
            codes_of[name] = [code]

        # 3. The rest are searched by meaning (vectors + ANN).
        rest = names - codes_of.keys()
        by_meaning = self.index.find_many(rest)
        for name in rest:
            codes_of[name] = [item["code"] for item in by_meaning[name]]
        print(f"Unique tags: {len(names):,} | by words: {len(names) - len(rest):,} | "
              f"by meaning: {len(rest):,} | without a match: "
              f"{sum(1 for codes in codes_of.values() if not codes):,}")

        # 4. One record per (book, tag): the book with that tag's categories.
        thema_records = []
        for record in records:
            for tag in record.tags:
                codes = codes_of[tag["name"]]
                if not codes:                 # no THEMA category: left out
                    continue
                new_record = copy.copy(record)
                new_record.tags = [
                    {"name": self.thema.nodes[code]["heading"], "source": tag["name"]}
                    for code in codes
                ]
                thema_records.append(new_record)
        print(f"{len(thema_records):,} records: one per (book, tag)")

        return thema_records

    def build_dataset(self, records: list[Any]) -> list[tuple[str, list[str]]]:
        """
        Turns every record into a pair: (its description, the list of its tags).
        A book with several tags gives several pairs. For example:
            ("A picture book about a dog...", ["Fiction", "Children's"])
        Books with no description or no tags are left out.
        """
        dataset = []
        for record in records:
            description = (getattr(record, "description", None) or "").strip()
            tags = [tag["name"] for tag in record.tags]
            if description and tags:
                dataset.append((description, tags))
        return dataset
