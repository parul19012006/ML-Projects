"""Hinglish Sentiment & Language-Mix Analyzer - web app.

    python train.py --download   # once: trains on SentiMix and saves models/ (recommended)
    python app.py                # open http://127.0.0.1:5000

If models/ is missing, the app falls back to a tiny demo model trained on 45 example
sentences so it still starts offline (accuracy will be poor - train first).
"""
from __future__ import annotations

from pathlib import Path

import joblib
from flask import Flask, jsonify, request, send_from_directory

from hinglish.demo_data import DEMO_DATA
from hinglish.models import LanguageTagger, sentiment_model, tokenize

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"


def load_models():
    paths = {k: MODEL_DIR / f"sentiment_{k}.joblib" for k in ("logreg", "svm")}
    tagger_path = MODEL_DIR / "language_tagger.joblib"
    if all(p.exists() for p in paths.values()) and tagger_path.exists():
        return {k: joblib.load(p) for k, p in paths.items()}, joblib.load(tagger_path), "SentiMix (trained)"
    X, y = DEMO_DATA["text"], DEMO_DATA["sentiment"]
    models = {"logreg": sentiment_model("logreg", min_df=1).fit(X, y),
              "svm": sentiment_model("svm", min_df=1).fit(X, y)}
    hi = {"yaar", "bhai", "bahut", "bohot", "hai", "hain", "tha", "thi", "mein", "kya", "nahi", "aaj", "kal",
          "ghar", "khana", "accha", "achha", "dost", "kuch", "bhi", "raha", "gaya", "ho", "ka", "ki", "ke"}
    en = {"movie", "amazing", "must", "watch", "the", "is", "so", "best", "feeling", "time", "office",
          "meeting", "phone", "job", "offer", "happy", "bad", "good", "very", "this", "today", "price"}
    toks = sorted(hi) + sorted(en)
    tagger = LanguageTagger().fit(toks, ["HI"] * len(hi) + ["EN"] * len(en))
    return models, tagger, "demo (45 sentences - run train.py for the real model)"


MODELS, TAGGER, SOURCE = load_models()
app = Flask(__name__, static_folder=None)


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.post("/predict")
def predict():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    kind = "logreg" if body.get("model", "lr") in ("lr", "logreg") else "svm"
    model = MODELS[kind]
    proba = model.predict_proba([text])[0]
    classes = list(model.classes_)
    best = int(proba.argmax())
    tokens = tokenize(text)
    tags = TAGGER.tag(tokens)
    return jsonify({
        "sentiment": classes[best],
        "confidence": round(float(proba[best]), 3),
        "scores": {c: round(float(p), 3) for c, p in zip(classes, proba)},
        "word_tags": [{"word": w, "lang": t} for w, t in zip(tokens, tags)],
        "lang_mix": TAGGER.mix(tokens),
        "model_used": "Logistic Regression" if kind == "logreg" else "Linear SVM",
    })


@app.get("/model_info")
def model_info():
    import json

    info = {"source": SOURCE, "classes": list(MODELS["logreg"].classes_)}
    metrics = HERE / "results" / "metrics.json"
    if metrics.exists() and SOURCE.startswith("SentiMix"):
        m = json.loads(metrics.read_text())
        info["test_metrics"] = {k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]}
                                for k, v in m["results"].items() if k in ("logreg", "svm")}
        info["language_id_accuracy"] = m["results"]["language_id"]["token_accuracy"]
        info["sizes"] = m["run"]["sizes"]
    return jsonify(info)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
