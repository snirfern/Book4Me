from dataclasses import asdict

import pandas as pd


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