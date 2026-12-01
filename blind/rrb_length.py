"""Clip-length baselines on RoboRewardBench test: length alone, dataset ID, length x dataset, + text. No pixels.
Two protocols: 5-fold CV on test grouped by source rollout (TsT), and held out (fit on val, score on test; the paper
says task descriptions are disjoint across splits). Reads container metadata only (no decoding).
Usage: python -I blind/rrb_length.py [cv|heldout]"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import av
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run with -I, which drops the script dir
from rrb_blind import ROOT, load, paper_mae, report  # noqa: E402

CLASSES = np.arange(1, 6)


def lengths(split: str, rows: list[dict]) -> np.ndarray:
    cache = Path(__file__).resolve().parent / f"rrb_{split}_lengths.json"
    if not cache.exists():
        out = {}
        for r in rows:
            with av.open(str(ROOT / split / r["file_name"])) as c:
                s = c.streams.video[0]
                out[r["file_name"]] = float(s.duration * s.time_base) if s.duration else float(c.duration / 1e6)
        cache.write_text(json.dumps(out))
    sec = json.loads(cache.read_text())
    return np.array([sec[r["file_name"]] for r in rows])


def rel_length(rows: list[dict], sec: np.ndarray) -> np.ndarray:
    """log(length / median length of that dataset's videos in the same split): unlabeled, so usable at test time."""
    ds = np.array([r["dataset"] for r in rows])
    med = {d: np.median(sec[ds == d]) for d in set(ds)}
    return np.log(sec / np.array([med[d] for d in ds]))


def featurize(fit: list[dict], fit_sec: np.ndarray, rows: list[dict], sec: np.ndarray) -> dict[str, csr_matrix]:
    text = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([r["task"] for r in fit])
    ds = OneHotEncoder(handle_unknown="ignore").fit([[r["dataset"]] for r in fit])

    def build(rs: list[dict], s: np.ndarray) -> dict[str, csr_matrix]:
        t, d = text.transform([r["task"] for r in rs]), ds.transform([[r["dataset"]] for r in rs])
        log_s, rel = csr_matrix(np.log(s)[:, None]), csr_matrix(rel_length(rs, s)[:, None])
        return {"length (log s)": log_s, "length rel. to dataset median": rel,
                "dataset ID + length + rel. length": hstack([d, log_s, rel]).tocsr(),
                "text + dataset ID + lengths": hstack([t, d, log_s, rel]).tocsr()}

    return build(fit, fit_sec) | {f"{k}@eval": v for k, v in build(rows, sec).items()}


def main(protocol: str) -> None:
    test = load("test")
    y = np.array([r["reward"] for r in test])
    sec = lengths("test", test)
    groups = {"all": None, "robo_arena": np.array([r["dataset"] == "robo_arena" for r in test])}
    groups |= {f"OXE {c}": np.array([r["dataset"] != "robo_arena" and r["construction"] == c for r in test])
               for c in ("original", "relabeled", "clipped")}
    if protocol == "cv":
        feats = featurize(test, sec, test, sec)
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=0)
        src = [r["source"] for r in test]  # all items cut or relabeled from one rollout stay in one fold
        print(f"5-fold CV on test grouped by source rollout; test n={len(test)}")
    else:
        val = load("val")
        y_val, val_sec = np.array([r["reward"] for r in val]), lengths("val", val)
        feats = featurize(val, val_sec, test, sec)
        unseen = sorted({r["dataset"] for r in test} - {r["dataset"] for r in val})
        print(f"held out: fit on val (n={len(val)}), score on test (n={len(test)}); test datasets absent from val: {unseen}")
    for name in [k for k in feats if not k.endswith("@eval")]:
        if protocol == "cv":
            proba = cross_val_predict(LogisticRegression(C=1.0, max_iter=5000), feats[name], y, groups=src, cv=cv,
                                      method="predict_proba")
        else:
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(feats[name], y_val)
            proba = clf.predict_proba(feats[f"{name}@eval"])
        print(name)
        paper_mae("paper layout", y, proba, CLASSES, test)
        for g, m in groups.items():
            report(g, y, proba, CLASSES, m)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cv")
