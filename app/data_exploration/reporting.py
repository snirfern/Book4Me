"""Turns the records into a table and saves it."""
from pathlib import Path
from typing import Any

import pandas as pd


def tags_dataframe(records: list[Any]) -> pd.DataFrame:
    """One row per book: its title, how many tags it has, and the tags."""
    return pd.DataFrame([
        {
            "title": r.title,
            "n": len(r.tags),
            "tags": " | ".join(
                t["name"] for t in sorted(r.tags, key=lambda t: -t["count"])
            ),
        }
        for r in records
    ])


def save_tags_csv(df: pd.DataFrame, path: Path) -> Path:
    """Save as CSV that Excel on Windows opens with the right characters."""
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path
