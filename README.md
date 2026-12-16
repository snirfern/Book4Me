# Book4Me

Book4Me reads a book's description and suggests **THEMA** categories for it.
THEMA is the standard subject list that publishers use.

**Idea:** Goodreads users tag books with free text, such as "to-read",
"ya-fantasy" or "manga". We turn those messy tags into clean THEMA categories,
then use them to teach a model to tag books from their description alone.

## Useful links

**THEMA**
- 🌳 **[Interactive THEMA tree](https://ns.editeur.org/thema/en)**: browse and search every category. Start here.
  Each category has its own page, for example [`FBA`](https://ns.editeur.org/thema/en/FBA), which shows its parents and children.
- [THEMA v1.7 as JSON](https://www.editeur.org/files/Thema/1.7/en/20261020_Thema_v1.7_en.json) (the file we download) and [as Excel](https://www.editeur.org/files/Thema/1.7/en/20261020_Thema_v1.7_en.xlsx), which is easier to read.

**Data and models**
- [Goodreads Book Graph datasets (UCSD)](https://cseweb.ucsd.edu/~jmcauley/datasets/goodreads.html): where the book data comes from. For academic use only.
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2): the model we use to match tags by meaning (Stage 3).
- [KamilAin/bart-base-booksum](https://huggingface.co/KamilAin/bart-base-booksum): the model we train to write tags (Part 2).

The README has two parts:
- **Part 1: The data.** What the data looks like after each stage, with real examples.
- **Part 2: Machine learning.** How the model learns and how we measure it.

```
1. Get data → 2. Clean → 3. Map tags to THEMA → 4. Build examples → 5. Split → 6. Train → 7. Test
└──────────────────── Part 1: Data ────────────────────┘   └────── Part 2: ML ──────┘
```

---

# Part 1: The data

The examples below are real. We follow one book, *Good Harbor*, through every stage.

## Stage 1: Raw data

**THEMA:** 9,448 categories arranged as a tree. Each one has a code and a heading.
A longer code is a narrower category: [`F`](https://ns.editeur.org/thema/en/F) Fiction → [`FB`](https://ns.editeur.org/thema/en/FB) Fiction: literary / general → [`FBA`](https://ns.editeur.org/thema/en/FBA) Modern and contemporary fiction.
Headings with a `/` are split into separate "concepts":

```python
{"code": "F",   "heading": "Fiction"}
{"code": "FBA", "heading": "Modern and contemporary fiction: literary and general"}
{"code": "FX",  "heading": "Fiction / Literature / Comics / Graphic novels: narrative themes",
 "concepts": ["fiction", "literature", "comics", "graphic novels narrative themes"]}
```

**Goodreads:** one JSON line per book, with about 30 fields. We read the first `SAMPLE_SIZE` (5,000) lines.
`popular_shelves` holds the tags users gave the book and how many users gave each tag:

```json
{
  "isbn13": "9780743509985",
  "title": "Good Harbor",
  "description": "Anita Diamant's international bestseller \"The Red Tent\" brilliantly re-created ...",
  "popular_shelves": [
    {"count": "2634", "name": "to-read"},
    {"count": "160",  "name": "fiction"},
    {"count": "92",   "name": "currently-reading"},
    {"count": "25",   "name": "contemporary-fiction"},
    {"count": "17",   "name": "chick-lit"},
    {"count": "16",   "name": "friendship"},
    ...
  ],
  "average_rating": "...", "authors": [...], "publisher": "...", ...   ← not used
}
```

Code: `app/preparation/data_loader.py`

## Stage 2: Clean

Each line becomes a `BookRecord`. We keep only 4 fields. Tags are cleaned:
- Lowercase, with punctuation turned into spaces (`"contemporary-fiction"` → `"contemporary fiction"`).
- Tags that become the same name are merged and their counts added together.
- Tags that are only numbers, or given by fewer than 2 users (`min_count`), are dropped. One user's tag is not enough to learn from.
- After this filter the count is not needed anymore, so each tag keeps only its name.
- Books left with no tags are dropped.

```python
BookRecord(
    isbn="9780743509985",
    title="Good Harbor",
    description="Anita Diamant's international bestseller ...",
    tags=[{"name": "to read"},
          {"name": "fiction"},
          {"name": "contemporary fiction"},
          {"name": "chick lit"}, ...]
)
```

**Size:** 5,000 books in, 4,647 books out. Saved to `data/interim/clean_books.jsonl`.

Code: `app/datasets/goodreads.py`, `app/utils/text_utils.py`

## Stage 3: Map user tags to THEMA

### Two trees: one for words, one for meaning

THEMA is loaded once, and two structures are built over the same 9,448 categories:

```
                     THEMA JSON (9,448 categories)
                    /                            \
     ① THEMA tree (words)                 ② Vector tree (meaning)
     app/Thema/thema_tree.py              app/Thema/thema_vector_index.py

     code → heading → concepts            code → vector (384 numbers)
     "FBA" → "Modern and contemporary     "FBA" → [0.02, -0.11, 0.07, ...]
             fiction: literary and
             general"
     + exact_index:    heading → codes    all vectors in one 9,448 × 384 table
     + inverted_index: concept → codes    (same code order as tree ①)
```

**① The THEMA tree: stay with the official categories.**
- Every answer we give must be a **real THEMA category**, with an official code and heading. We never make up categories like "chick lit".
- It finds a tag by its **words**, which is fast and certain:
  - `exact_index`: the whole heading → codes. `"fiction"` → `F`.
  - `inverted_index`: each concept (a heading part between `/`) → the codes that hold it. `"comics"` → `FX`, `FY` and `YFZ` (for example *Fiction / Literature / Comics / …*).
- Its weakness: users don't write official headings. `"contemporary fiction"`, `"sci fi"` and `"ya fantasy"` are not found by words.

**② The vector tree: find the closest official category by meaning.**
- The sentence model `all-MiniLM-L6-v2` turns every THEMA heading into a vector of 384 numbers. Texts with a similar meaning get similar vectors.
- A user tag is turned into a vector the same way and compared with the categories (cosine similarity, from 0 = unrelated to 1 = same meaning).
- To find the closest categories fast, the vectors are also put in an **ANN** index (HNSW graph, from the `faiss` library). A search walks the graph toward the tag and looks at only a small part of the 9,448 categories. If `faiss` is not installed, the tag is compared with every category instead (one matrix multiplication), with the same results.
- It finds categories that tree ① can't, like `"contemporary fiction"` → `FBA` (0.82). Its answers are still nodes of tree ①, because each vector belongs to a THEMA code.
- Its weakness: it can be confidently wrong (for example *Songbooks* and *Chickasaw* for "best friends forever"). That's why we use the word tree first, and use meaning only when words fail.

**In short:** tree ① makes sure we only use **official THEMA categories**, and tree ② makes sure we can **understand the free text** users write.

### How a tag is matched

Each tag goes through these steps, and stops at the first one that works:

1. **Exact heading** (tree ①): the tag is a full heading → that category. `"fiction"` → `F Fiction`. The vectors are not used.
2. **Concept in the tree** (tree ①): the tag is a concept of some categories:
   - one category → that category.
   - several → the one closest to the tag in meaning (tree ② picks one).
3. **By meaning only** (tree ②): find the closest 3 of all 9,448 categories (ANN), but keep a match only if:
   - its score is **≥ 0.70** (`SEMANTIC_THRESHOLD`), and
   - it's within 30% of the best score (so weak runners-up are dropped).
4. **Nothing found:** the tag is dropped (`"to read"`, `"owned"`).

What happened to some of the *Good Harbor* tags (from a real run):

| User tag | Result |
|---|---|
| `to read` | no match, dropped (it isn't a subject) |
| `fiction` | exact heading → **[Fiction](https://ns.editeur.org/thema/en/F)** (`F`) |
| `historical fiction` | exact heading → **Historical fiction** |
| `contemporary fiction` | by meaning → **[Modern and contemporary fiction](https://ns.editeur.org/thema/en/FBA)** (`FBA`), **[Contemporary lifestyle fiction](https://ns.editeur.org/thema/en/FQ)** (`FQ`), Fiction |
| `jewish` | by meaning → Judaism, Jewish philosophy, Orthodox Judaism |
| `audio book` | by meaning → Songbooks ← a bad match |
| `adult fiction` | by meaning → Children's / Teenage fiction ← a bad match |

### One record for every tag of a book

Different users tag the same book differently, and every tag is a fair view of the book.
So the book is **not** squeezed into one list. Every (book, tag) becomes its own record, with the THEMA categories of that one tag.
A book with 20 matched tags appears 20 times. Tags with no category are left out.

```python
BookRecord(title="Good Harbor", tags=[{"name": "Fiction", "source": "fiction"}])
BookRecord(title="Good Harbor", tags=[{"name": "Modern and contemporary fiction: literary and general",
                                       "source": "contemporary fiction"},
                                      {"name": "Contemporary lifestyle fiction", "source": "contemporary fiction"},
                                      {"name": "Fiction", "source": "contemporary fiction"}])
```

`source` keeps the tag the user wrote. The records are saved to `data/processed/thema_books.jsonl`, and as a table to `data/processed/thema_tags.csv`:

```
title,tag,n,tags
Good Harbor,fiction,1,Fiction
Good Harbor,contemporary fiction,3,Modern and contemporary fiction: literary and general | Contemporary lifestyle fiction | Fiction
Good Harbor,jewish,3,Judaism | Jewish philosophy | Orthodox Judaism
Good Harbor,audio book,1,Songbooks     ← a bad match: noise from matching by meaning
```

**Size:** the 4,647 books gave **49,089 records**, from 3,520 books (1,127 books got no category at all).
Of 15,521 different tags, 3,935 got a category. 30,199 records have 1 category, 6,790 have 2 and 12,100 have 3.

Code: `app/Thema/thema_tree.py`, `app/Thema/thema_vector_index.py`

### Cache: don't compute the same thing twice

Turning text into vectors and downloading files are the slowest parts of a run. Each one is saved the first time and reused after that:

| What | Saved where | First run | Next runs |
|---|---|---|---|
| THEMA and Goodreads files | `data/raw/` | Downloaded (Goodreads is about 2 GB) | The file exists, so the download is skipped |
| Sentence model (`all-MiniLM-L6-v2`) | `model_cache/all-MiniLM-L6-v2/` | Downloaded from Hugging Face | Loaded from disk, no internet needed |
| **Vectors of all 9,448 THEMA headings** | `app/Thema/thema_vectors.npz` | Encoded and saved (about 14 MB) | Loaded instantly, with no encoding |
| Vectors of user tags | Memory (`term_vectors`) | Each **unique** tag is encoded once, in batches of 256 | Reused for every book that has the same tag |
| Trained tagger | `model_cache/bart-base-booksum-thema/` | Downloaded, trained and saved | Loaded from the folder instead of the original model |

How the code makes sure a cache is safe to use:
- **THEMA vectors carry a fingerprint:** an MD5 hash of all the headings is saved next to the vectors. If THEMA changes (for example a new version with new headings), the fingerprint doesn't match, so the vectors are rebuilt automatically.
- **Unique tags first:** thousands of books share tags like `fiction`. `build_records()` collects the unique tags from all books, and `find_many()` encodes and searches them all in one batch, so every tag is matched once, not once per book. That is why match results don't need to be saved.
- **Half-saved folders are ignored:** a model folder is used only if its main file is there (`modules.json` or `config.json`). A download that stopped half way doesn't break the next run.

To force a rebuild, delete the file or folder. For example, delete `thema_vectors.npz` to encode THEMA again, or `model_cache/bart-base-booksum-thema/` to train from the original model.

## Stage 4: Build examples

Each record becomes a pair: **(description, list of THEMA tags)**. A book with several tags gives several pairs. Records with no description are skipped.

```python
("Anita Diamant's international bestseller ...", ["Fiction"])
("Anita Diamant's international bestseller ...",
 ["Modern and contemporary fiction: literary and general",
  "Contemporary lifestyle fiction",
  "Fiction"])
```

**Size:** 45,839 examples (the 49,089 records minus those with no description).

Code: `build_dataset()` in `app/preparation/goodreads_data_preparation.py`

---

# Part 2: Machine learning

## The task

| | |
|---|---|
| **Type** | Multi-label classification, done as **text generation** (seq2seq) |
| **Input (X)** | Book description |
| **Output (y)** | 1–3 THEMA headings (the categories of one user tag) |
| **Labels from** | Our own mapping in Part 1 (weak labels, not checked by people) |
| **Model** | BART encoder-decoder, `KamilAin/bart-base-booksum` (already trained on book text) |

We don't train a classifier with 9,448 outputs. The model **writes the tags as text**, separated by ` | `.
That way it can use the meaning of the words in the headings.

## The flow

```
 examples (description, [tags])
        │
        ▼
 ┌──────────────── Split (shuffle, seed 42) ────────────────┐
 │   80% train          10% validation         10% test     │
 └──────┬──────────────────────┬─────────────────────┬──────┘
        ▼                      ▼                     │
   Train (learn)   →   Validation loss each epoch    │
        │                                            │
        ▼                                            ▼
   Save model  ───────────────────────────────►  Predict + Evaluate
   (model_cache/bart-base-booksum-thema)        (precision, recall, F1, made-up)
```

## Step 1: Split

`app/data_exploration/data_utils.py`: the examples are shuffled and split **80 / 10 / 10**.
- **Train:** the model learns from these.
- **Validation:** checked after each epoch, to see whether the model is still improving or starting to memorize.
- **Test:** used only once, at the end, for the final score.

⚠️ The split is by example, and one book now gives many examples. The same description can end up in both train and test, which makes the test score look better than it is. Splitting by book would fix this.

## Step 2: Turn text into numbers (tokenize)

The input and the target are both broken into tokens:

```
Input  (max 256 tokens):  "Anita Diamant's international bestseller ..."
Target (max 64 tokens):   "Fiction | Modern and contemporary fiction: literary and general | Contemporary lifestyle fiction"
```

Padding tokens in the target are set to `-100`, so they don't count as mistakes.

## Step 3: Train

`Tagger.train()` in `app/models/tagger.py`:

| Setting | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Batch size | 8 |
| Epochs | 3 (`EPOCHS`) |
| Loss | Cross-entropy on each token of the target (built into BART) |

For each batch, the model predicts the target one token at a time. The loss measures how wrong it was, and the weights are adjusted (backpropagation).
After each epoch the program prints:

```
Epoch 1/3: train loss 1.234 | validation loss 1.456
```

- Both losses going down → the model is learning.
- Train loss going down while validation loss goes up → **overfitting** (the model is memorizing).

At the end, the model is saved to `model_cache/`.

## Step 4: Predict

`Tagger.predict()`: the model writes text using beam search (4 beams), and we split the text on `|`:

```
"Fiction | Contemporary lifestyle fiction"  →  ["Fiction", "Contemporary lifestyle fiction"]
```

## Step 5: Evaluate

`BaseModel.evaluate()` in `app/models/base_model.py` compares the predicted tags with the correct tags on the **test** set.
Each tag becomes a 0/1 column (one-hot encoding with `MultiLabelBinarizer`), and the scores are averaged over books:

Example: correct = `[Fiction, Fantasy]`, predicted = `[Fiction, Romance]`

| Metric | Question it answers | Example |
|---|---|---|
| **Precision** | Of the tags we predicted, how many were right? | 1 of 2 = 0.50 |
| **Recall** | Of the right tags, how many did we find? | 1 of 2 = 0.50 |
| **F1** | One score that combines both | 0.50 |
| **Confusion matrix** | Counts of true yes / false yes / false no / true no | |
| **Made-up rate** | How many predicted tags aren't real THEMA headings? | `Romance` is a real heading → 0 |

## Known limits

- **Noisy labels:** the labels come from automatic matching, so some are wrong. For example `audio book` → *Songbooks*, `adult fiction` → *Children's / Teenage fiction*, `chicklit` → *Chickasaw*, `books` → *Baby books*. The model learns these mistakes too.
- **Same input, different answers:** every tag of a book is its own example, so the model sees the same description with different targets. It learns which categories are likely for a book, not one single answer.
- **Common tags dominate:** broad tags like *Fiction* appear on most books, so the model can score well just by guessing them.
- **Small data:** a few thousand books on CPU. This is enough to test the pipeline, but not enough for a strong model.

---

## Project layout

```
app/
  main.py            runs all the stages, and the interactive searches
  config.py          all settings in one place
  preparation/       download, load, clean and tag the books (one method per step)
  datasets/          Goodreads record and cleaning
  data_exploration/  stats, charts, the tags table, and file helpers (save, split)
  Thema/             THEMA tree (words) and vector index with ANN (meaning)
  models/            base model and BART tagger
  utils/             text helpers
data/raw/            downloaded files, never changed (not in git)
data/interim/        the books after cleaning (not in git)
data/processed/      the books with THEMA tags and thema_tags.csv (not in git)
models/, model_cache/  sentence model and trained tagger (not in git)
```

## How to run

From the project folder, with the `.venv` active:

```powershell
pip install -r requirements.txt
```

```powershell
python -m app.main
```

`main()` runs every step once and passes its output to the next one:

```python
records  = preparation.load_records()          # 1. read the books        (data/raw)
records  = preparation.clean_records(records)  # 2. clean them            → data/interim/clean_books.jsonl
records  = preparation.build_records(records)  # 3. THEMA, one per tag    → data/processed/thema_books.jsonl
examples = preparation.build_dataset(records)  # 4. (description, tags)
```

It also prints 5 records and 20 random ones, and saves `data/processed/thema_tags.csv`.

**Try the matching by hand:**

```powershell
python -m app.main search   # by meaning (vectors): type a tag, see its THEMA categories and scores
python -m app.main tree     # by words (THEMA tree): type a tag, see every category that has it
```

Type `exit` to stop. In a notebook, call `search()` or `tree_search()` from `app.main` instead.

For a quick try, run with smaller numbers:

```powershell
python -c "from app.main import main; main(sample_size=200, epochs=1)"
```

## Settings (`app/config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `SAMPLE_SIZE` | 5000 | Books read from Goodreads |
| `MAX_RECORDS` | 5000 | How many of them get THEMA tags (None = all) |
| `SEMANTIC_THRESHOLD` | 0.70 | How close in meaning a tag must be to a THEMA category |
| `MAX_TAGS` | 3 | Maximum number of THEMA categories for one user tag |
| `TAGGER_MODEL` | `KamilAin/bart-base-booksum` | Model to train |
| `EPOCHS` | 3 | Number of training passes |
| `TRAIN_LIMIT` | None | Limit the number of training books (None = use all) |
