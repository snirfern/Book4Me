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
- Tags that are only numbers, or used fewer than 2 times, are dropped.
- Books left with no tags are dropped.

```python
BookRecord(
    isbn="9780743509985",
    title="Good Harbor",
    description="Anita Diamant's international bestseller ...",
    tags=[{"name": "to read", "count": 2634},
          {"name": "fiction", "count": 160},
          {"name": "contemporary fiction", "count": 25},
          {"name": "chick lit", "count": 17}, ...]
)
```

**Size:** 5,000 books in, about 4,650 books out.

Code: `app/datasets/goodreads.py`, `app/utils/text_utils.py`

## Stage 3: Map user tags to THEMA

Each tag is looked up in two steps:
1. **Exact:** is the tag the full heading of a THEMA category? (`"fiction"` → `F Fiction`)
2. **By meaning:** if there's no exact match, a sentence model (`all-MiniLM-L6-v2`) turns the tag and every THEMA heading into vectors and compares them. Matches that score **≥ 0.70** are kept, up to 3 per tag.

What happened to the *Good Harbor* tags:

| User tag | Count | Result |
|---|---:|---|
| `to read` | 2634 | no match, dropped (it isn't a subject) |
| `fiction` | 160 | exact match → **[Fiction](https://ns.editeur.org/thema/en/F)** (`F`) |
| `contemporary fiction` | 25 | by meaning → **[Modern and contemporary fiction](https://ns.editeur.org/thema/en/FBA)** (`FBA`, 0.82), **[Contemporary lifestyle fiction](https://ns.editeur.org/thema/en/FQ)** (`FQ`, 0.79), Fiction (0.77) |
| `chick lit`, `friendship`, `book club` | … | no match above 0.70, dropped |

The counts behind each category are added up, and the book keeps its **top 3** categories (`MAX_TAGS`).
The result is saved to `data/thema_tags.csv`:

```
title,n,tags
Good Harbor,3,Fiction | Modern and contemporary fiction: literary and general | Contemporary lifestyle fiction
The Unschooled Wizard (Sun Wolf and Starhawk, #1-2),2,Fantasy | Fiction
W.C. Fields: A Life on Film,0,
Best Friends Forever,3,Fiction | Songbooks | Chickasaw     ← a bad match: noise from matching by meaning
```

**Size:** of 4,647 books, 2,996 got 3 tags, 222 got 2, 328 got 1, and 1,101 got none.

Code: `app/Thema/thema_tree.py`, `app/Thema/thema_vector_index.py`
(The THEMA vectors are computed once and saved in `thema_vectors.npz`.)

## Stage 4: Build examples

Each book becomes a pair: **(description, list of THEMA tags)**. Books with no description or no tags are skipped.

```python
("Anita Diamant's international bestseller \"The Red Tent\" brilliantly re-created ...",
 ["Fiction",
  "Modern and contemporary fiction: literary and general",
  "Contemporary lifestyle fiction"])
```

**Size:** at most about 3,500 examples, since the 1,101 books with no tags are skipped.

Code: `build_dataset()` in `app/preparation/goodreads_data_preparation.py`

---

# Part 2: Machine learning

## The task

| | |
|---|---|
| **Type** | Multi-label classification, done as **text generation** (seq2seq) |
| **Input (X)** | Book description |
| **Output (y)** | 1–3 THEMA headings |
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

`app/utils/data_utils.py`: the examples are shuffled and split **80 / 10 / 10**.
- **Train:** the model learns from these.
- **Validation:** checked after each epoch, to see whether the model is still improving or starting to memorize.
- **Test:** used only once, at the end, for the final score.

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

- **Noisy labels:** the labels come from automatic matching, so some are wrong (for example *Songbooks* and *Chickasaw* for *Best Friends Forever*). The model learns these mistakes too.
- **Common tags dominate:** broad tags like *Fiction* appear on most books, so the model can score well just by guessing them.
- **Small data:** a few thousand books on CPU. This is enough to test the pipeline, but not enough for a strong model.

---

## Project layout

```
app/
  main.py            runs all the stages
  config.py          all settings in one place
  preparation/       download, load and prepare data
  datasets/          Goodreads record and cleaning
  data_exploration/  stats, charts and CSV report
  Thema/             THEMA tree and meaning-based search
  models/            base model and BART tagger
  utils/             data split and text helpers
data/                downloaded files and thema_tags.csv (not in git)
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

For a quick try, run with smaller numbers:

```powershell
python -c "from app.main import main; main(sample_size=200, epochs=1)"
```

## Settings (`app/config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `SAMPLE_SIZE` | 5000 | Books read from Goodreads |
| `SEMANTIC_THRESHOLD` | 0.70 | How close in meaning a tag must be to a THEMA category |
| `MAX_TAGS` | 3 | Maximum number of THEMA tags per book |
| `TAGGER_MODEL` | `KamilAin/bart-base-booksum` | Model to train |
| `EPOCHS` | 3 | Number of training passes |
| `TRAIN_LIMIT` | None | Limit the number of training books (None = use all) |
