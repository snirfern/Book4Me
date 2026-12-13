import pandas as pd
import matplotlib.pyplot as plt


class DataEDA:

    def __init__(self):

        self.results = pd.DataFrame()

    # --------------------------------
    # Extract tags and calculate statistics
    # --------------------------------

    def extract_tags(self, records):

        # One row per (book, tag) pair
        rows = pd.DataFrame(
            [
                {
                    "book": book,
                    "tag": shelf.get("name"),
                    "frequency": shelf.get("count", 1),
                }
                for book, record in enumerate(records)
                for shelf in (record.get("popular_shelves") or [])
            ],
            columns=["book", "tag", "frequency"],
        )

        # Clean: tags as lowercase text, frequencies as positive numbers
        rows = rows[rows["tag"].notna()]
        rows["tag"] = rows["tag"].astype(str).str.strip().str.lower()
        rows["frequency"] = pd.to_numeric(rows["frequency"], errors="coerce")
        rows = rows[(rows["tag"] != "") & (rows["frequency"] > 0)]

        # Per tag: total frequency, and in how many different books it appears
        self.results = (
            rows.groupby("tag")
            .agg(
                frequency=("frequency", "sum"),
                book_count=("book", "nunique"),
            )
            .reset_index()
            .sort_values("frequency", ascending=False)
            .reset_index(drop=True)
        )

        return self.results

    # --------------------------------
    # Summary
    # --------------------------------

    def get_summary(self):

        print("\n========== DATA SUMMARY ==========")

        print(f"Unique tags: {len(self.results)}")
        print(f"Total frequency: {self.results['frequency'].sum()}")

        print("\nTop 20 tags:")
        print(
            self.results[
                ["tag", "frequency", "book_count"]
            ].head(20).to_string(index=False)
        )

        print("\nHow many tags appear in N books:")
        print(
            self.results["book_count"]
            .value_counts()
            .sort_index()
            .head(20)
        )

    # --------------------------------
    # Graphs
    # --------------------------------

    def show_graphs(self, top_n=20):

        fig, axes = plt.subplots(1, 3, figsize=(21, 9))

        # Top tags by frequency
        top_tags = self.results.nlargest(top_n, "frequency")

        axes[0].barh(top_tags["tag"], top_tags["frequency"])
        axes[0].set_title("Top Tags by Frequency")
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Frequency")

        # Top tags by number of books
        top_books = self.results.nlargest(top_n, "book_count")

        axes[1].barh(top_books["tag"], top_books["book_count"])
        axes[1].set_title("Top Tags by Number of Books")
        axes[1].invert_yaxis()
        axes[1].set_xlabel("Number of Books")

        # How many tags appear in 1, 2, 3... books
        scale = (
            self.results["book_count"]
            .value_counts()
            .sort_index()
            .head(top_n)
        )

        axes[2].bar(scale.index.astype(str), scale.values)
        axes[2].set_title("Number of Tags by Books per Tag")
        axes[2].set_xlabel("Number of Books a Tag Appears In")
        axes[2].set_ylabel("Number of Tags")

        plt.tight_layout()
        plt.show()

    # --------------------------------
    # Run EDA
    # --------------------------------

    def run(self, records, top_n=20):

        print(f"\nEDA on {len(records)} sampled books")

        self.extract_tags(records)

        self.get_summary()

        self.show_graphs(top_n)

        return self.results