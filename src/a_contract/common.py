"""Shared normalization + matching utilities (TriviaQA official-style)."""
import re, string

ARTICLES = {"a", "an", "the"}
_PUNCT = str.maketrans("", "", string.punctuation)

def normalize(s):
    """Lowercase, strip punctuation, drop articles, collapse whitespace."""
    if s is None:
        return ""
    s = str(s).lower().replace("’", "'").replace("‘", "'")
    s = s.replace("“", '"').replace("”", '"').replace("–", "-").replace("—", "-")
    s = s.translate(_PUNCT)
    toks = [t for t in s.split() if t not in ARTICLES]
    return " ".join(toks)

def norm_set(items):
    return {n for n in (normalize(i) for i in items) if n}

def words(s):
    return len(str(s).split())


# --- loaders for the split hand-off files ------------------------------------
import json as _json, os as _os

_HERE = _os.path.dirname(_os.path.abspath(__file__))
FINAL_DIR = _os.environ.get("SEAL_FINAL_DIR") or _os.path.join(_os.path.dirname(_HERE), "data", "final")
DATASETS = ("triviaqa", "sealqa")

def _read(path):
    if not _os.path.exists(path):
        return []
    with open(path) as f:
        return [_json.loads(l) for l in f if l.strip()]

def load_items(kind="items"):
    """Read one split file per dataset and concatenate.
    kind: 'items' | 'items_reserve' | 'items_excluded'."""
    out = []
    for ds in DATASETS:
        out.extend(_read(f"{FINAL_DIR}/{ds}/{kind}.jsonl"))
    return out
