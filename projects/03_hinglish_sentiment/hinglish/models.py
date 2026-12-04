"""Sentiment classifiers and a word-level Hindi/English language identifier."""
from __future__ import annotations

import re

from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

_URL = re.compile(r"https?\s*:?\s*/\s*/\S*|https?\S+|www\.\S+")
_MENTION = re.compile(r"@\s*\w+")
_REPEAT = re.compile(r"(.)\1{2,}")
_NONWORD = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    """Lower-case, drop links and @mentions, keep hashtag words, squash stretched letters
    (yaaarrr -> yaarr) and punctuation. Stopwords are kept: words like 'nahi'/'not' carry sentiment."""
    t = text.lower()
    t = _URL.sub(" ", t)
    t = _MENTION.sub(" ", t)
    t = t.replace("#", " ")
    t = _REPEAT.sub(r"\1\1", t)
    t = _NONWORD.sub(" ", t)
    return " ".join(t.split())


def _features(max_word: int = 50000, max_char: int = 100000) -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2), min_df=2,
                                 max_features=max_word, sublinear_tf=True)),
        # char n-grams absorb spelling variants: bahut / bohot / bhot
        ("char", TfidfVectorizer(preprocessor=normalize, analyzer="char_wb", ngram_range=(2, 5), min_df=2,
                                 max_features=max_char, sublinear_tf=True)),
    ])


def sentiment_model(kind: str = "logreg", C: float = 1.0, min_df: int = 2) -> Pipeline:
    feats = _features()
    for _, v in feats.transformer_list:
        v.set_params(min_df=min_df)
    if kind == "logreg":
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
    elif kind == "svm":
        clf = CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=3)
    else:
        raise ValueError(kind)
    return Pipeline([("features", feats), ("clf", clf)])


def _is_word(tok: str) -> bool:
    return any(ch.isalpha() for ch in tok) and not tok.startswith(("@", "http", "#"))


class LanguageTagger:
    """Tags each token HI / EN / O with a character n-gram logistic regression trained on
    the word-level labels in SentiMix. Non-words (punctuation, mentions, links, emoji) are O."""

    def __init__(self, C: float = 4.0):
        self.pipe = Pipeline([
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), lowercase=True, sublinear_tf=True)),
            ("clf", LogisticRegression(C=C, max_iter=2000)),
        ])

    def fit(self, tokens: list[str], langs: list[str]) -> "LanguageTagger":
        pairs = [(t, l) for t, l in zip(tokens, langs) if _is_word(t) and l in ("HI", "EN")]
        self.pipe.fit([_REPEAT.sub(r"\1\1", t.lower()) for t, _ in pairs], [l for _, l in pairs])
        return self

    def tag(self, tokens: list[str]) -> list[str]:
        idx = [i for i, t in enumerate(tokens) if _is_word(t)]
        out = ["O"] * len(tokens)
        if idx:
            preds = self.pipe.predict([_REPEAT.sub(r"\1\1", tokens[i].lower()) for i in idx])
            for i, p in zip(idx, preds):
                out[i] = p
        return out

    def mix(self, tokens: list[str]) -> dict[str, int]:
        tags = [t for t in self.tag(tokens) if t != "O"]
        n = len(tags) or 1
        hi = round(100 * tags.count("HI") / n)
        return {"hindi": hi if tags else 0, "english": (100 - hi) if tags else 0}


def tokenize(text: str) -> list[str]:
    return re.findall(r"https?\S+|@\w+|#\w+|\w+|[^\w\s]", text)
