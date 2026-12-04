"""Train and evaluate Hinglish sentiment + language-ID models on SentiMix (SemEval-2020 Task 9).

    python train.py --download          # fetch the ~3 MB dataset from Zenodo, then train (CPU, ~2-4 min)
    python train.py --data_dir data     # data already downloaded / unzipped

Writes results/metrics.json, results/RESULTS.md, results/confusion_matrix.png and models/*.joblib
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from hinglish.data import LABELS, download_sentimix, load_splits
from hinglish.models import LanguageTagger, sentiment_model

HERE = Path(__file__).resolve().parent
C_GRID = (0.25, 0.5, 1.0, 2.0, 4.0)


def sentiment_scores(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "per_class": classification_report(y_true, y_pred, labels=list(LABELS), output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(LABELS)).tolist(),
    }


def plot_cm(cm, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cm = np.asarray(cm)
    norm = cm / cm.sum(1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "#1d2433")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--download", action="store_true")
    src.add_argument("--data_dir")
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--model_dir", default=str(HERE / "models"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_df", type=int, default=2)
    args = ap.parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)

    folder = download_sentimix(HERE / "data") if args.download else Path(args.data_dir)
    splits = load_splits(folder)
    train_all, test = splits["train"], splits["test"]
    X_all, y_all = [t.text for t in train_all], [t.label for t in train_all]
    X_te, y_te = [t.text for t in test], [t.label for t in test]
    X_tr, X_va, y_tr, y_va = train_test_split(X_all, y_all, test_size=0.15, stratify=y_all, random_state=args.seed)
    sizes = {"train": len(X_tr), "val": len(X_va), "test": len(X_te)}
    print(f"tweets: {sizes}")

    out, mdir = Path(args.out), Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    results = {"majority_baseline": sentiment_scores(
        y_te, DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr).predict(X_te))}
    results["majority_baseline"]["C"] = None
    for kind in ("logreg", "svm"):
        # choose C on the validation split, then refit on train + val
        val_f1 = {}
        for C in C_GRID:
            m = sentiment_model(kind, C, args.min_df).fit(X_tr, y_tr)
            val_f1[C] = float(f1_score(y_va, m.predict(X_va), average="macro"))
        best_C = max(val_f1, key=val_f1.get)
        t0 = time.perf_counter()
        model = sentiment_model(kind, best_C, args.min_df).fit(X_all, y_all)
        fit_s = time.perf_counter() - t0
        res = sentiment_scores(y_te, model.predict(X_te))
        res.update({"C": best_C, "val_macro_f1_by_C": val_f1, "fit_seconds": fit_s})
        results[kind] = res
        joblib.dump(model, mdir / f"sentiment_{kind}.joblib")
        print(f"{kind:7s} C={best_C:<5} test acc {res['accuracy']:.4f}  macro-F1 {res['macro_f1']:.4f}")
        plot_cm(res["confusion_matrix"], f"{'Logistic Regression' if kind == 'logreg' else 'Linear SVM'} - "
                f"macro-F1 {res['macro_f1']:.3f}", out / f"confusion_matrix_{kind}.png")

    # word-level language identification
    tr_tok = [w for t in train_all for w in t.tokens]
    tr_lang = [l for t in train_all for l in t.langs]
    tagger = LanguageTagger().fit(tr_tok, tr_lang)
    gold, pred = [], []
    for t in test:
        p = tagger.tag(t.tokens)
        for g, q in zip(t.langs, p):
            if g in ("HI", "EN"):
                gold.append(g)
                pred.append(q)
    lid = {"token_accuracy": float(accuracy_score(gold, pred)),
           "macro_f1": float(f1_score(gold, pred, average="macro", labels=["HI", "EN"])),
           "n_tokens": len(gold),
           "hindi_share_of_words": float(np.mean([g == "HI" for g in gold])) if gold else 0.0}
    results["language_id"] = lid
    joblib.dump(tagger, mdir / "language_tagger.joblib")
    print(f"language ID: token accuracy {lid['token_accuracy']:.4f} on {lid['n_tokens']:,} words")

    summary = {"run": {"timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                       "sklearn": sklearn.__version__, "python": platform.python_version(),
                       "seed": args.seed, "sizes": sizes,
                       "label_counts_test": {l: y_te.count(l) for l in LABELS}},
               "results": results}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    rows = ["| Model | Test accuracy | Macro F1 | Weighted F1 |", "|---|---:|---:|---:|"]
    names = {"majority_baseline": "Majority-class baseline", "logreg": "TF-IDF (word + char) + Logistic Regression",
             "svm": "TF-IDF (word + char) + Linear SVM"}
    for k, n in names.items():
        r = results[k]
        rows.append(f"| {n} | {r['accuracy']:.2%} | {r['macro_f1']:.3f} | {r['weighted_f1']:.3f} |")
    md = "\n".join(["# Results (generated by train.py - do not edit by hand)", "",
                    f"Run {summary['run']['timestamp']} · SentiMix Hinglish · {sizes['train']:,} train / "
                    f"{sizes['val']:,} val / {sizes['test']:,} test tweets", "", *rows, "",
                    f"Word-level language ID (HI vs EN): **{lid['token_accuracy']:.2%}** accuracy, "
                    f"macro F1 {lid['macro_f1']:.3f} on {lid['n_tokens']:,} test words.", ""])
    (out / "RESULTS.md").write_text(md)
    print("\n" + md)
    return summary


if __name__ == "__main__":
    main()
