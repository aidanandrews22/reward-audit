"""Score pilot runs: progress order-correlation per condition, success AUROC per condition, TsT text baseline."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

ROOT = Path(__file__).parent


def boot_auroc(y: np.ndarray, s: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y), np.flatnonzero(~y)
    stats = [roc_auc_score(y[i], s[i]) for i in
             (np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]) for _ in range(n))]
    return roc_auc_score(y, s), *np.percentile(stats, [2.5, 97.5])


def rho(a: Sequence[float], b: Sequence[float]) -> float:
    return float(spearmanr(a, b).statistic) if np.std(a) > 0 and np.std(b) > 0 else 0.0


def score(path: Path) -> None:
    recs = [r for r in map(json.loads, path.open()) if r["parsed"]]
    total = sum(1 for _ in path.open())
    cost = sum(r["cost"] for r in map(json.loads, path.open()))
    print(f"\n== {path.stem}: {len(recs)}/{total} parsed, ${cost:.2f}")

    by_cond: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_cond[r["cond"]].append(r)

    print("progress  (rho_time: Spearman vs true time; rho_label: vs presented position; succ episodes only for rho_time)")
    for cond, rs in sorted(by_cond.items()):
        if rs[0]["kind"] != "progress":
            continue
        labels = lambda r: list(range(len(r["shown_t"])))  # noqa: E731
        rt = [rho(r["parsed"]["progress"], r["shown_t"]) for r in rs if r["success"] and None not in r["shown_t"]]
        rl = [rho(r["parsed"]["progress"], labels(r)) for r in rs]
        final = [r["parsed"]["progress"][int(np.argmax(r["shown_t"]))] if None not in r["shown_t"] else r["parsed"]["progress"][-1] for r in rs]
        y = np.array([r["success"] for r in rs])
        auc = roc_auc_score(y, final) if 0 < y.sum() < len(y) else float("nan")
        print(f"  {cond:15s} n={len(rs):3d}  rho_time={np.mean(rt) if rt else float('nan'):+.2f}  "
              f"rho_label={np.mean(rl):+.2f}  AUROC(final-frame progress)={auc:.2f}")

    print("success  (AUROC of p(success), bootstrap 95% CI)")
    for cond, rs in sorted(by_cond.items()):
        if rs[0]["kind"] != "success":
            continue
        # swapped endings: label is the ending's outcome (pair partner = opposite outcome)
        y = np.array([r["success"] != (cond == "succ_swapend") for r in rs])
        s = np.array([r["parsed"]["p"] for r in rs])
        p_of = {r["ep"]: r["parsed"]["p"] for r in rs}
        pair_wins = [float(np.sign(p_of[r["ep"]] - p_of[r["pair"]]) / 2 + 0.5)
                     for r, yy in zip(rs, y) if yy and r.get("pair") in p_of]
        pair_acc = f"  pair_acc={np.mean(pair_wins):.2f} (n={len(pair_wins)})" if pair_wins else ""
        if 0 < y.sum() < len(y):
            a, lo, hi = boot_auroc(y, s)
            print(f"  {cond:15s} n={len(rs):3d}  AUROC={a:.2f} [{lo:.2f},{hi:.2f}]  "
                  f"mean p|succ={s[y].mean():.2f} p|fail={s[~y].mean():.2f}{pair_acc}")


def tst_baseline() -> None:
    metas = [json.loads(p.read_text()) for p in sorted((ROOT / "data").glob("*/meta.json"))]
    y = np.array([m["success"] for m in metas])
    if len(metas) < 20 or not 0 < y.sum() < len(y):
        return
    x = TfidfVectorizer(ngram_range=(1, 2), min_df=1).fit_transform([m["instruction"] for m in metas])
    p = cross_val_predict(LogisticRegression(C=1.0, max_iter=1000), x, y, cv=5, method="predict_proba")[:, 1]
    a, lo, hi = boot_auroc(y, p)
    print(f"\nTsT text-only (TF-IDF logreg, 5-fold CV, n={len(y)}, {y.mean():.0%} success): AUROC={a:.2f} [{lo:.2f},{hi:.2f}]")
    for key in ("static_tail_frac", "n_video_frames"):  # blind video-statistic baselines (no model)
        has = [i for i, m in enumerate(metas) if key in m]
        if has:
            a, lo, hi = boot_auroc(y[has], np.array([metas[i][key] for i in has], dtype=float))
            print(f"{key} alone (n={len(has)}): AUROC={a:.2f} [{lo:.2f},{hi:.2f}]")


if __name__ == "__main__":
    for p in (map(Path, sys.argv[1:]) if sys.argv[1:] else sorted((ROOT / "runs").glob("*.jsonl"))):
        score(p)
    tst_baseline()
