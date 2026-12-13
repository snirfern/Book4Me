from abc import ABC, abstractmethod


class BaseDataset(ABC):

    @abstractmethod
    def to_record(self, raw: dict):
        """Convert one raw row into this dataset's own record."""

    @abstractmethod
    def clean(self, records: list) -> list:
        """Clean and normalize records, return the ones to keep."""

    @abstractmethod
    def frequencies(self, records: list) -> dict:
        """Return {name: pandas Series} of whatever this dataset wants profiled."""

    def convert(self, raw_records):
        records = []
        for r in raw_records:
            try:
                records.append(self.to_record(r))
            except (KeyError, TypeError):
                continue
        print(f"Converted {len(records):,} / {len(raw_records):,} records")
        return records