from pathlib import Path

# Folders
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
MODEL_CACHE_DIR = PROJECT_ROOT / "model_cache"

# Where the data is downloaded from
THEMA_JSON_URL = (
    "https://www.editeur.org/files/Thema/1.7/en/"
    "20261020_Thema_v1.7_en.json"
)
GOODREADS_DATA_URL = (
    "https://mcauleylab.ucsd.edu/public_datasets/gdrive/goodreads/"
    "goodreads_books.json.gz"
)

# Where the data is saved
THEMA_FILE = DATA_DIR / "Thema_Toxonomity.json"
GOODREADS_FILE = DATA_DIR / "goodreads_books.json.gz"

# Data
SAMPLE_SIZE = 5000          # how many books are read from the file
MAX_RECORDS = None          # how many of them get THEMA tags (None = all of them)
SEED = 42                   # makes random choices the same on every run

# Matching a user's tag to a THEMA category by meaning
SEMANTIC_THRESHOLD = 0.70   # how close the meaning must be (0 to 1, higher = stricter)
MAX_TAGS = 3                # how many THEMA tags one book can end up with

# Training
TAGGER_MODEL = "KamilAin/bart-base-booksum"
TRAIN_LIMIT = None          # how many books are used for the model (None = all)
EPOCHS = 3                  # how many times the model goes over the training books
MAX_INPUT = 512             # how much of the text the model reads, in tokens