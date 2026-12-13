from app.config import (
    DATA_DIR,
    EPOCHS,
    MAX_INPUT,
    MAX_RECORDS,
    MAX_TAGS,
    SAMPLE_SIZE,
    SEMANTIC_THRESHOLD,
    TAGGER_MODEL,
    TRAIN_LIMIT,
)
from app.data_exploration.reporting import save_tags_csv, tags_dataframe
from app.models.tagger import Tagger
from app.preparation.goodreads_data_preparation import GoodreadsDataPreparation
from app.utils.data_utils import split_data


def main(sample_size=SAMPLE_SIZE, max_records=MAX_RECORDS, max_tags=MAX_TAGS,
         threshold=SEMANTIC_THRESHOLD, model_name=TAGGER_MODEL,
         max_input=MAX_INPUT, train_limit=TRAIN_LIMIT, epochs=EPOCHS):
    """
    Runs everything: reads the books, gives them THEMA tags, saves the report,
    then teaches the model and tests it.

    Every setting is an argument, so it can be changed from outside without
    touching any file. Left out, each one takes its value from config.py:
        sample_size - how many books are read from the file
        max_records - how many of them get THEMA tags (None = all of them)
        max_tags    - how many THEMA tags one book can end up with
        threshold   - how close in meaning a tag and a category must be
        model_name  - which model to teach
        max_input   - how much of the text it reads, in tokens
        train_limit - how many books the model uses (None = all of them)
        epochs      - how many times the model goes over the training books

    For a quick try:  main(sample_size=200, epochs=1)
    """
    preparation = GoodreadsDataPreparation(
        sample_size=sample_size,
        max_records=max_records,
        max_tags=max_tags,
        threshold=threshold,
    )
    records, examples = preparation.prepare_data()

    df = tags_dataframe(records)
    print(f"Most tags on one book: {df['n'].max()} (should be {max_tags} or less)")
    print("First rows:\n" + df.head(20).to_string())

    path = save_tags_csv(df, DATA_DIR / "thema_tags.csv")
    print(f"Saved {len(df):,} rows to {path}")

    # examples: for every book, (its description, the list of its THEMA tags)
    train, validation, test = split_data(examples, limit=train_limit)
    print(f"Books: {len(train):,} train | {len(validation):,} validation | {len(test):,} test")

    tagger = Tagger(model_name, max_input=max_input)
    tagger.train(train, validation, epochs=epochs)

    allowed = {node["heading"] for node in preparation.thema.nodes.values()}
    results = tagger.evaluate(test, allowed=allowed)

    return tagger, results


if __name__ == "__main__":
    main()