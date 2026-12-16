from dataclasses import dataclass, field

import pandas as pd

from app.datasets.base import BaseDataset


@dataclass
class BookRecord:
    isbn: str
    title: str | None = None
    description: str | None = None
    tags: list = field(default_factory=list)  # [{"name": "fiction", "count": 160}, ...]


class GoodreadsDataset(BaseDataset):

    def to_record(self, raw):
        tags = []
        for s in raw.get("popular_shelves") or []:
            try:
                tags.append({"name": s["name"], "count": int(s["count"])})
            except (KeyError, ValueError, TypeError):
                continue

        return BookRecord(
            isbn=raw.get("isbn13", ""),
            title=raw.get("title"),
            description=raw.get("description"),
            tags=tags,
        )

    def frequencies(self, records):
        names = [t["name"] for r in records for t in r.tags]
        return {"tags": pd.Series(names, dtype="object").value_counts()}