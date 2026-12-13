import re


def normalize(text):
    text = re.sub(r"[^\w\s]|_", " ", str(text or "").casefold())
    return re.sub(r"\s+", " ", text).strip()