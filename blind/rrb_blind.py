"""Blind baselines on RoboRewardBench (test split), no video: instruction text (TsT), dataset ID, and both.
Fit on the train split, score on test. Usage: python blind/rrb_blind.py [extra_features.jsonl]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parent.parent / "data" / "roborewardbench"


def load(split: str) -> list[dict]:
    rows = [json.loads(line) for line in (ROOT / split / "metadata.jsonl").open()]
    for r in rows:
        r["dataset"] = r["file_name"].split("/")[0]
        name = r["file_name"].rsplit("/", 1)[-1]
        # verified on test: *_attempt_N_score_S = temporal clip (shorter as S falls); *_index_N_M = relabeled instruction
        r["construction"] = ("clipped" if "_attempt_" in name else "relabeled" if "_index_" in name and
                             name.split("_index_")[1].count("_") else "original")
        stem = name.removesuffix(".mp4")
        r["source"] = (stem.split("_attempt_")[0] if r["construction"] == "clipped" else stem.rsplit("_", 1)[0]
                       if r["construction"] == "relabeled" else stem if "_index_" in name else stem.rsplit("_", 2)[0])
    return rows


def report(name: str, y: np.ndarray, proba: np.ndarray, classes: np.ndarray, mask: np.ndarray | None = None) -> None:
    m = np.ones(len(y), bool) if mask is None else mask
    expected = proba[m] @ classes
    pred = classes[(proba[m].cumsum(1) >= 0.5).argmax(1)]  # median: the MAE-optimal point prediction
    succ = y[m] == 5
    auc = roc_auc_score(succ, expected) if 0 < succ.sum() < m.sum() else float("nan")
    print(f"  {name:28s} n={m.sum():4d}  acc={np.mean(pred == y[m]):.3f}  MAE(median)={mean_absolute_error(y[m], pred):.3f}  "
          f"MAE(E)={mean_absolute_error(y[m], expected):.3f}  rho={spearmanr(expected, y[m]).statistic:+.3f}  "
          f"AUROC(5 vs <5)={auc:.3f}")


def paper_mae(name: str, y: np.ndarray, proba: np.ndarray, classes: np.ndarray, rows: list[dict]) -> None:
    """Table 1 layout of arXiv 2601.00675. Overall is the unweighted mean of the 23 subset MAEs (RoboArena + 22 OXE),
    which reproduces every Overall in their Table 10; OXE subsets is the mean over the 22 OXE subset MAEs."""
    err = np.abs(classes[(proba.cumsum(1) >= 0.5).argmax(1)] - y)
    ds = np.array([r["dataset"] for r in rows])
    subset_mae = {d: err[ds == d].mean() for d in sorted(set(ds))}
    oxe = np.mean([m for d, m in subset_mae.items() if d != "robo_arena"])
    print(f"  {name:28s} Overall={np.mean(list(subset_mae.values())):.3f}  RoboArena={subset_mae['robo_arena']:.3f}  "
          f"OXE subsets={oxe:.3f}")


def main() -> None:
    train, test = load("train"), load("test")
    y_tr, y_te = np.array([r["reward"] for r in train]), np.array([r["reward"] for r in test])
    text = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["task"] for r in train])
    ds = OneHotEncoder(handle_unknown="ignore").fit([[r["dataset"]] for r in train])
    feats = {
        "text (TsT)": lambda rows: text.transform([r["task"] for r in rows]),
        "dataset ID": lambda rows: ds.transform([[r["dataset"]] for r in rows]),
        "text + dataset ID": lambda rows: hstack([text.transform([r["task"] for r in rows]),
                                                  ds.transform([[r["dataset"]] for r in rows])]).tocsr(),
    }
    prior = np.bincount(y_tr, minlength=6)[1:] / len(y_tr)
    classes = np.arange(1, 6)
    print(f"train n={len(train)}, test n={len(test)}; test label counts {np.bincount(y_te)[1:].tolist()}")
    report("majority/prior", y_te, np.tile(prior, (len(test), 1)), classes)
    paper_mae("prior, paper layout", y_te, np.tile(prior, (len(test), 1)), classes, test)
    groups = {"all": None, "robo_arena": np.array([r["dataset"] == "robo_arena" for r in test]),
              "OXE": np.array([r["dataset"] != "robo_arena" for r in test])}
    groups |= {f"OXE {c}": np.array([r["dataset"] != "robo_arena" and r["construction"] == c for r in test])
               for c in ("original", "relabeled", "clipped")}
    for name, f in feats.items():
        clf = LogisticRegression(C=1.0, max_iter=3000).fit(f(train), y_tr)
        proba = clf.predict_proba(f(test))
        print(name)
        paper_mae("paper layout", y_te, proba, clf.classes_, test)
        for g, m in groups.items():
            report(g, y_te, proba, clf.classes_, m)




def tst_cv() -> None:
    """TsT proper: 5-fold CV on the test split itself, so the blind model learns the benchmark's own label-text statistics."""
    test = load("test")
    y = np.array([r["reward"] for r in test])
    x = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform([r["task"] for r in test])
    groups = [r["source"] for r in test]  # all items cut or relabeled from one rollout stay in one fold
    proba = cross_val_predict(LogisticRegression(C=1.0, max_iter=3000), x, y, groups=groups,
                              cv=StratifiedGroupKFold(5, shuffle=True, random_state=0), method="predict_proba")
    print("text (TsT, 5-fold CV on test, grouped by source rollout)")
    paper_mae("paper layout", y, proba, np.arange(1, 6), test)
    report("all", y, proba, np.arange(1, 6))


if __name__ == "__main__":
    main()
    tst_cv()
