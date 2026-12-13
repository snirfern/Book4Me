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