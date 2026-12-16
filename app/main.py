from app.config import (
    CLEAN_BOOKS_FILE,
    EPOCHS,
    MAX_INPUT,
    MAX_RECORDS,
    MAX_TAGS,
    SAMPLE_SIZE,
    SEMANTIC_THRESHOLD,
    TAGGER_MODEL,
    THEMA_BOOKS_FILE,
    THEMA_TAGS_CSV,
    TRAIN_LIMIT,
)
from app.data_exploration.data_exploration import show_books, tags_dataframe
from app.Thema import ThemaTree
from app.Thema.thema_vector_index import ThemaVectorIndex
from app.models.tagger import Tagger
from app.preparation.goodreads_data_preparation import GoodreadsDataPreparation
from app.data_exploration.data_utils import save_csv, save_jsonl, split_data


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

    # Every step runs once, and gets the output of the step before it.
    # The data after steps 2 and 3 is saved to data/interim and data/processed.
    records = preparation.load_records()                    # 1. read the books
    show_books("Before cleaning", records)    # before step 2: it changes the records
    records = preparation.clean_records(records)            # 2. clean them
    show_books("After cleaning", records)
    save_jsonl(records, CLEAN_BOOKS_FILE)
    records = preparation.build_records(records)            # 3. THEMA tags
    save_jsonl(records, THEMA_BOOKS_FILE)
    examples = preparation.build_dataset(records)           # 4. (description, tags)

    df = tags_dataframe(records)
    # The first 5 records, then 20 random ones: book, the user's tag, its THEMA categories
    for name, rows in [("First rows", df.head(5)),
                       ("Random rows", df.sample(min(20, len(df)), random_state=0))]:
        print(f"\n{name}:")
        print(f"{'BOOK':40} | {'USER TAG':25} -> THEMA CATEGORIES")
        print("-" * 90)
        for row in rows.itertuples():
            print(f"{str(row.title or '')[:40]:40} | {row.tag[:25]:25} -> {row.tags}")

    path = save_csv(df, THEMA_TAGS_CSV, index=False, encoding="utf-8-sig")
    print(f"Saved {len(df):,} rows to {path}")

    train, validation, test = split_data(examples, limit=train_limit)
    print(f"Books: {len(train):,} train | {len(validation):,} validation | {len(test):,} test")

    tagger = Tagger(model_name, max_input=max_input)
    tagger.train(train, validation, epochs=epochs)

    allowed = {node["heading"] for node in preparation.thema.nodes.values()}
    results = tagger.evaluate(test, allowed=allowed)

    return tagger, results


def thema_vectors_tree_interactive_mode(threshold=SEMANTIC_THRESHOLD, max_results=MAX_TAGS):
    index = ThemaVectorIndex(ThemaTree(), min_score=threshold, max_results=max_results)
    index.interactive_search()
    return index


def thema_tree_interactive_mode():
    tree = ThemaTree()
    tree.interactive_search()
    return tree


if __name__ == "__main__":
    import sys

    # python -m app.main
    # python -m app.main thema_vectors_interactive_mode
    # python -m app.main thema_tree_interactive_mode
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    if mode == "thema_vectors_interactive_mode":
        thema_vectors_tree_interactive_mode()
    elif mode == "thema_tree_interactive_mode ":
        thema_tree_interactive_mode()
    else:
        main()
