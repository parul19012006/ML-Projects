"""Offline tests: CoNLL parsing, training end to end on a synthetic SentiMix-format file, and the web API."""
import importlib
import json

import pytest

from hinglish.data import load_splits, parse_conll
from hinglish.demo_data import DEMO_DATA
from hinglish.models import LanguageTagger, normalize, tokenize

HI = {"yaar", "ye", "bahut", "hi", "thi", "hai", "aaj", "ka", "din", "raha", "sab", "kuch", "bhai", "ki", "mein",
      "ho", "gaya", "bohot", "khush", "hoon", "kal", "se", "ke", "nahi", "aa", "ne", "kar", "diya", "pe", "laga"}


def _conll_block(uid, label, text):
    lines = [f"meta\t{uid}\t{label}"]
    for tok in tokenize(text):
        lang = "O" if not tok[0].isalnum() else ("Hin" if tok.lower() in HI else "Eng")
        lines.append(f"{tok}\t{lang}")
    return "\n".join(lines) + "\n\n"


@pytest.fixture(scope="module")
def sentimix_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("sentimix")
    pairs = list(zip(DEMO_DATA["text"], DEMO_DATA["sentiment"]))
    train = "".join(_conll_block(i, l, f"{t} @user{i % 3} #tag") for r in range(6) for i, (t, l) in enumerate(pairs))
    dev = "".join(_conll_block(1000 + i, l, t) for i, (t, l) in enumerate(pairs))
    (d / "Hinglish_train_14k_split_conll.txt").write_text(train)
    (d / "Hinglish_dev_3k_split_conll.txt").write_text(dev)
    return d


def test_parse_conll(sentimix_dir):
    tweets = parse_conll(sentimix_dir / "Hinglish_dev_3k_split_conll.txt")
    assert len(tweets) == 45
    t = tweets[0]
    assert t.label == "positive" and t.tokens[0] == "Yaar" and t.langs[0] == "HI"
    assert set(l for tw in tweets for l in tw.langs) <= {"HI", "EN", "O"}
    assert len(t.tokens) == len(t.langs)


def test_load_splits(sentimix_dir):
    s = load_splits(sentimix_dir)
    assert len(s["train"]) == 270 and len(s["test"]) == 45


def test_normalize():
    assert normalize("Yaaaarrr check https://t.co/x @bob #Awesome!!") == "yaarr check awesome"


def test_language_tagger_learns():
    toks = ["yaar", "bahut", "khush", "hoon", "accha", "nahi", "movie", "amazing", "happy", "office", "meeting", "great"]
    tagger = LanguageTagger().fit(toks * 5, (["HI"] * 6 + ["EN"] * 6) * 5)
    assert tagger.tag(["yaar", "!", "@x", "meeting"]) == ["HI", "O", "O", "EN"]
    assert tagger.mix(["yaar", "meeting"]) == {"hindi": 50, "english": 50}


def test_train_end_to_end(sentimix_dir, tmp_path):
    import train

    out, models = tmp_path / "results", tmp_path / "models"
    s = train.main(["--data_dir", str(sentimix_dir), "--out", str(out), "--model_dir", str(models), "--min_df", "1"])
    r = s["results"]
    assert {"majority_baseline", "logreg", "svm", "language_id"} <= set(r)
    assert r["logreg"]["accuracy"] > r["majority_baseline"]["accuracy"]  # learns more than the base rate
    assert r["language_id"]["token_accuracy"] > 0.8
    for f in ("metrics.json", "RESULTS.md", "confusion_matrix_logreg.png", "confusion_matrix_svm.png"):
        assert (out / f).exists()
    for f in ("sentiment_logreg.joblib", "sentiment_svm.joblib", "language_tagger.joblib"):
        assert (models / f).exists()


def test_web_app_demo_mode(monkeypatch, tmp_path):
    import app as app_module

    monkeypatch.setattr(app_module, "MODEL_DIR", tmp_path)  # no trained models -> demo fallback
    models, tagger, source = app_module.load_models()
    assert source.startswith("demo")
    client = app_module.app.test_client()
    r = client.post("/predict", json={"text": "Yaar ye movie bahut amazing thi!", "model": "svm"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["sentiment"] in {"positive", "negative", "neutral"}
    assert abs(sum(body["scores"].values()) - 1) < 0.01
    assert set(body["lang_mix"]) == {"hindi", "english"}
    assert client.post("/predict", json={"text": "  "}).status_code == 400
    assert client.get("/model_info").status_code == 200
