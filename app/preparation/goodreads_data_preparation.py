import copy
from typing import Any

from app.Thema import ThemaTree
from app.Thema.thema_vector_index import ThemaVectorIndex
from app.config import (
    DATA_DIR,
    GOODREADS_FILE,
    MAX_RECORDS,
    MAX_TAGS,
    SAMPLE_SIZE,
    SEMANTIC_THRESHOLD,
)
from app.data_exploration.data_exploration import DataExploration
from app.preparation.base_data_preparation import BaseDataPreparation
from app.preparation.data_loader import download_goodreads, load_goodreads_sample
from app.datasets.goodreads import GoodreadsDataset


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

        self.dataset = GoodreadsDataset(min_count=2)
        self.thema = ThemaTree()
        self.index = ThemaVectorIndex(
            self.thema, min_score=threshold, max_results=max_tags)
        print(f"Loaded THEMA: {len(self.thema.nodes):,} entries")

    # Downloads the Goodreads file if needed, reads a sample of it and cleans it.
    def load_records(self) -> list[Any]:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        download_goodreads(GOODREADS_FILE)
        records = load_goodreads_sample(GOODREADS_FILE, sample_size=self.sample_size)

        records = self.dataset.convert(records)
        if not records:
            raise ValueError(
                f"No books could be read from {GOODREADS_FILE}. The file is "
                f"missing, empty or only partly downloaded: delete it and run again."
            )
        self.explore(records)

        total_before = len(records)
        records = self.dataset.clean(records)
        dropped = total_before - len(records)
        print(f"Dropped: {dropped:,} ({dropped / total_before * 100:.2f}%)")
        self.explore(records)
        return records

    # Prints basic facts about the books.
    def explore(self, records: list[Any], top: int = 50) -> None:
        eda = DataExploration(self.dataset, records)
        print(f"Total records: {len(records):,}")
        print(f"Missing values:\n{eda.missing_values()}")
        for name, freq in eda.frequencies().items():
            print(f"{name}: {len(freq):,} unique\n{freq.head(top)}")

    def build_records(self, records: list[Any]) -> list[Any]:
        """
        Replaces the tags of the books with THEMA categories.
        Returns NEW books whose tags are THEMA categories, at most
        `max_results` (3) per book. The given books are not changed.

        A tag that is exactly the name of a THEMA category becomes that
        category. Every other tag is sent to the index, which finds the
        closest categories by meaning. The counts of tags that lead to the
        same category are added up, and the most common categories are kept.
        """
        if self.max_records:
            records = records[:self.max_records]
            print(f"Giving THEMA tags to {len(records):,} books")

        no_exact = {
            tag["name"]
            for record in records
            for tag in record.tags
            if not self.thema.find_exact_match(tag["name"])
        }
        by_meaning = self.index.find_many(no_exact)

        thema_records = []
        for record in records:
            counts: dict[str, int] = {}     # THEMA code -> number of users
            for tag in record.tags:
                exact = self.thema.find_exact_match(tag["name"])
                if exact:
                    codes = [exact[0]["code"]]
                else:
                    codes = [item["code"]
                             for item in by_meaning[self.index.clean(tag["name"])]]
                for code in codes:
                    counts[code] = counts.get(code, 0) + tag["count"]

            most_common = sorted(counts.items(), key=lambda item: -item[1])
            new_record = copy.copy(record)
            new_record.tags = [
                {"name": self.thema.nodes[code]["heading"], "count": count}
                for code, count in most_common[:self.index.max_results]
            ]
            thema_records.append(new_record)

        return thema_records

    def build_dataset(self, records: list[Any]) -> list[tuple[str, list[str]]]:
        """
        Turns every book into a pair: (its description, the list of its tags).
        For example:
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