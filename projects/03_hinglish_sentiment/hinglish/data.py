"""SentiMix (SemEval-2020 Task 9) Hinglish data: download and CoNLL parsing.

Each tweet in the CoNLL files looks like:

    meta\t<uid>\t<sentiment>
    <token>\t<lang>        # lang is Hin / Eng / O (other: punctuation, mentions, emoji, ...)
    ...
    <blank line>

Patwa et al. (2020), "SemEval-2020 Task 9: Overview of Sentiment Analysis of Code-Mixed Tweets".
Data: https://zenodo.org/records/3974927
"""
from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

ZENODO_URL = "https://zenodo.org/records/3974927/files/Semeval_2020_task9_data.zip?download=1"
LABELS = ("negative", "neutral", "positive")
LANG_MAP = {"hin": "HI", "eng": "EN"}  # everything else -> "O"


@dataclass
class Tweet:
    uid: str
    label: str
    tokens: list[str] = field(default_factory=list)
    langs: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return " ".join(self.tokens)


def norm_lang(tag: str) -> str:
    return LANG_MAP.get(tag.strip().lower(), "O")


def parse_conll(path: str | Path) -> list[Tweet]:
    tweets: list[Tweet] = []
    cur: Tweet | None = None
    for raw in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.rstrip("\n\r")
        if not line.strip():
            continue
        parts = line.split("\t")
        if parts[0] == "meta" and len(parts) >= 2:
            if cur is not None and cur.tokens:
                tweets.append(cur)
            label = parts[2].strip().lower() if len(parts) >= 3 else ""
            cur = Tweet(uid=parts[1].strip(), label=label)
            continue
        if cur is None:
            continue
        tok = parts[0]
        lang = parts[1] if len(parts) >= 2 else "O"
        cur.tokens.append(tok)
        cur.langs.append(norm_lang(lang))
    if cur is not None and cur.tokens:
        tweets.append(cur)
    return tweets


def download_sentimix(dest: str | Path = "data") -> Path:
    """Download and unzip the official data (≈3 MB). Returns the folder it was extracted to."""
    dest = Path(dest)
    marker = dest / ".sentimix_ok"
    if marker.exists():
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    print(f"downloading SentiMix from {ZENODO_URL}")
    with urllib.request.urlopen(ZENODO_URL, timeout=120) as r:
        blob = r.read()

    def unzip(data: bytes, into: Path) -> None:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for name in z.namelist():
                if name.endswith(".zip"):  # nested archives
                    unzip(z.read(name), into)
                elif not name.endswith("/"):
                    target = into / Path(name).name
                    target.write_bytes(z.read(name))

    unzip(blob, dest)
    marker.touch()
    return dest


def find_split(folder: str | Path, split: str) -> Path:
    """Locate the Hinglish train or dev CoNLL file inside the extracted data."""
    folder = Path(folder)
    hits = sorted(p for p in folder.rglob("*") if p.is_file()
                  and "hinglish" in p.name.lower() and split in p.name.lower()
                  and "conll" in p.name.lower())
    if not hits:
        raise FileNotFoundError(f"No Hinglish '{split}' CoNLL file under {folder}. "
                                f"Files found: {[p.name for p in folder.rglob('*') if p.is_file()][:20]}")
    return hits[0]


def load_splits(folder: str | Path) -> dict[str, list[Tweet]]:
    """Official train (≈14k) and dev (≈3k). Dev is used as our held-out TEST set,
    since the official test labels were released separately."""
    out = {}
    for split, key in (("train", "train"), ("dev", "test")):
        tweets = [t for t in parse_conll(find_split(folder, split)) if t.label in LABELS]
        if not tweets:
            raise ValueError(f"No labelled tweets parsed from the {split} file")
        out[key] = tweets
    return out
