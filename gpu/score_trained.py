"""Score trained reward-model runs (gpu/runs/*.jsonl) on the same metrics as pilot/score.py."""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pilot"))
from score import boot_auroc, rho  # noqa: E402


def curve(r: dict) -> tuple[list[float], list[int]]:
    """Progress values and the presented position (0-based) each one ends at."""
    pos = [n - 1 for n in r["prefix_lengths"]] if "prefix_lengths" in r else list(range(len(r["progress"])))
    return r["progress"], pos


OVERLAP = json.loads((Path(__file__).resolve().parent.parent / "blind" / "roboreward_overlap.json").read_text())


def score(path: Path, unseen_only: bool = False) -> None:
    """unseen_only: drop episodes whose video is in any RoboReward split (see blind/overlap.py)."""
    rs = [r for r in map(json.loads, path.open()) if not (unseen_only and OVERLAP.get(r["ep"]))]
    print(f"\n== {path.stem}{' (episodes not in RoboReward data)' if unseen_only else ''}: {len(rs)} records")
    by: dict[str, list[dict]] = defaultdict(list)
    for r in rs:
        by[r["cond"]].append(r)
    print("  cond          n   rho_time rho_label  rise(last-first)  AUROC_succ [95% CI]  pair_acc  AUROC_finalprog  order/pixels(rev,succ)")
    for cond, group in sorted(by.items()):
        y = np.array([r["success"] != (cond == "swapend") for r in group])
        s = np.array([r["success_score"] for r in group])
        a, lo, hi = boot_auroc(y, s)
        by_ep = {r["ep"]: r["success_score"] for r in group}
        wins = [np.sign(by_ep[r["ep"]] - by_ep[r["pair"]]) / 2 + 0.5 for r, yy in zip(group, y) if yy and r["pair"] in by_ep]
        line = f"  {cond:12s} {len(group):3d}"
        if group[0]["progress"]:
            curves = [curve(r) for r in group]
            rt = [rho(p, [r["shown_t"][i] for i in pos]) for r, (p, pos) in zip(group, curves)
                  if r["success"] and None not in r["shown_t"]]
            rl = [rho(p, pos) for p, pos in curves]
            rise = np.mean([p[-1] - p[0] for p, _ in curves])
            fin = roc_auc_score(y, np.array([p[-1] for p, _ in curves]))
            line += f"   {np.mean(rt) if rt else float('nan'):+.2f}    {np.mean(rl):+.2f}       {rise:+.3f}       "
        else:
            line += "     --       --          --         "
            fin = float("nan")
        line += f"  {a:.2f} [{lo:.2f},{hi:.2f}]     {np.mean(wins):.2f}      {fin:.2f}"
        if cond == "reversed":
            rl_s = np.array([rho(*curve(r)) for r in group if r["success"]])
            line += f"           {np.mean(rl_s > 0.3):.0%}/{np.mean(rl_s < -0.3):.0%}"
        print(line)


if __name__ == "__main__":
    for p in (map(Path, sys.argv[1:]) if sys.argv[1:] else sorted((Path(__file__).parent / "runs").glob("*.jsonl"))):
        score(p)
        score(p, unseen_only=True)
