from dataclasses import asdict

import pandas as pd

from app.data_exploration.data_eda import DataEDA


# One row per record: the title, the tag the user wrote, how many THEMA
# categories it got, and those categories.
def tags_dataframe(records):
    return pd.DataFrame([
        {
            "title": r.title,
            "tag": r.tags[0].get("source", "") if r.tags else "",
            "n": len(r.tags),
            "tags": " | ".join(t["name"] for t in r.tags),
        }
        for r in records
    ])


# Prints the first n books: title, has a description, first tags.
def show_books(title, records, n=5):
    print(f"\n{title} ({len(records):,} books):")
    print(f"{'BOOK':35} | {'DESC':4} | TAGS")
    print("-" * 90)
    for r in records[:n]:
        tags = ", ".join(t["name"] for t in r.tags[:6]) or "-"
        print(f"{str(r.title or '')[:35]:35} | {'yes' if r.description else '-':4} | {tags}")


class DataExploration:

    def __init__(self, dataset, records):
        self.dataset = dataset
        self.records = records
        df = pd.DataFrame([asdict(r) for r in records]).replace("", pd.NA)
        self.df = df.apply(lambda col: col.map(
            lambda v: pd.NA if isinstance(v, list) and not v else v
        ))

    def missing_values(self):
        return pd.DataFrame({
            "missing": self.df.isna().sum(),
            "missing_%": (self.df.isna().mean() * 100).round(2),
        })

    def frequencies(self):
        return self.dataset.frequencies(self.records)

    # Prints basic facts about the books: how many, missing values, top tags.
    def report(self, top=50):
        print(f"Total records: {len(self.records):,}")
        print(f"Missing values:\n{self.missing_values()}")
        for name, freq in self.frequencies().items():
            print(f"{name}: {len(freq):,} unique\n{freq.head(top)}")

    # Shows the tag tables and graphs of DataEDA. It needs the "count" of the
    # tags, so it is meant for the records before cleaning (load_records).
    def show_graphs(self, top_n=20):
        shelves = [{"popular_shelves": r.tags} for r in self.records]
        return DataEDA().run(shelves, top_n)
