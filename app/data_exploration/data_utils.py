import json
from dataclasses import asdict

from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle


# Mixes the examples and cuts them into three groups: train, validation, test.
def split_data(examples: list, limit: int | None = None,
               validation: float = 0.1, test: float = 0.1, seed: int = 42):
    examples = shuffle(examples, random_state=seed)[:limit]

    train_set, rest = train_test_split(examples, test_size=validation + test, random_state=seed)
    validation_set, test_set = train_test_split(
        rest, test_size=test / (validation + test), random_state=seed)
    return train_set, validation_set, test_set


def save_jsonl(records: list, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
    print(f"Saved {len(records):,} records to {path}")


def load_jsonl(path, record_class) -> list:
    with open(path, encoding="utf-8") as file:
        return [record_class(**json.loads(line)) for line in file if line.strip()]


def save_csv(df, path, **params):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, **params)
    return path
