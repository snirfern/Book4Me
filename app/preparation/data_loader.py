import gzip
import json

import urllib.request

from app.config import GOODREADS_DATA_URL, THEMA_JSON_URL

opener = urllib.request.build_opener()
opener.addheaders = [("User-Agent", "Mozilla/5.0")]
urllib.request.install_opener(opener)

BAR_WIDTH = 30       # how many characters wide the progress bar is
last_shown = -1      # the last percent printed, so the same line is not printed twice


def show_progress(block_number, block_size, total_size):
    """
    Draws a bar that fills up as the file arrives, on one line that keeps
    updating:  Downloading: [########------------]  42%  (840 of 2,010 MB)

    urllib calls this after every small piece it receives, which is far too
    often for a file of a few GB, so the line is redrawn only when the whole
    percent changes.
    """
    global last_shown

    received = block_number * block_size
    if total_size <= 0:                 # some servers do not say how big the file is
        megabytes = int(received / 1e6)
        if megabytes == last_shown:
            return
        last_shown = megabytes
        print(f"\rDownloading: {megabytes:,} MB", end="", flush=True)
        return

    percent = int(min(received / total_size * 100, 100))
    if percent == last_shown:
        return
    last_shown = percent

    filled = percent * BAR_WIDTH // 100
    bar = "#" * filled + "-" * (BAR_WIDTH - filled)
    print(f"\rDownloading: [{bar}] {percent:3d}%  "
          f"({received / 1e6:,.0f} of {total_size / 1e6:,.0f} MB)",
          end="", flush=True)


def download_thema(destination):
    if destination.exists():
        print("THEMA file already exists.")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading THEMA taxonomy...")

    urllib.request.urlretrieve(
        THEMA_JSON_URL,
        destination,
        reporthook=show_progress,
    )

    print("\nTHEMA download completed.")

    return destination


def load_goodreads_sample(dataset_path, sample_size=5000):
    records = []

    with gzip.open(dataset_path, "rt", encoding="utf-8") as file:
        for line in file:

            if not line.strip():
                continue

            records.append(json.loads(line))

            if len(records) >= sample_size:
                break

    print(f"Sampled records: {len(records)}")
    return records


def download_goodreads(destination):
    if destination.exists():
        print("Goodreads dataset already exists.")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)

    print("Downloading Goodreads dataset...")

    urllib.request.urlretrieve(
        GOODREADS_DATA_URL,
        destination,
        reporthook=show_progress,
    )

    print("\nDownload completed.")

    return destination