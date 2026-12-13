from dataclasses import dataclass, field

import pandas as pd

from app.datasets.base import BaseDataset
from app.utils.text_utils import normalize


@dataclass
class BookRecord:
    isbn: str
    title: str | None = None
    description: str | None = None
    tags: list = field(default_factory=list)  # [{"name": ..., "count": ...}]


class GoodreadsDataset(BaseDataset):

    def __init__(self, min_count=2):
        self.min_count = min_count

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

    def clean(self, records):
        for r in records:
            merged = {}
            for t in r.tags:
                name = normalize(t["name"])
                if name and not name.isdigit():
                    merged[name] = merged.get(name, 0) + t["count"]
            r.tags = [
                {"name": k, "count": v}
                for k, v in merged.items() if v >= self.min_count
            ]
        return [r for r in records if r.tags]

    def frequencies(self, records):
        names = [t["name"] for r in records for t in r.tags]
        return {"tags": pd.Series(names, dtype="object").value_counts()}