"""Frame-sequence conditions for trained reward models (numpy only; imported by every model runner)."""
from __future__ import annotations

import json
import random
import zlib
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent.parent / "pilot" / "data"
CONDITIONS = ["ordered", "shuffled", "reversed", "frozen_first", "frozen_last", "black", "swapend", "active"]


def frames_for(cond: str, ep: str, seed: int = 0) -> tuple[np.ndarray, Sequence[int | None]]:
    """Return (frames, true time index per shown frame; None for black frames)."""
    if cond == "active":  # sampled up to the last motion: the static-tail control
        frames = np.load(DATA / ep / "frames_active.npy")
        return frames, list(range(len(frames)))
    frames = np.load(DATA / ep / "frames.npy")
    k = len(frames)
    if cond == "ordered":
        t = list(range(k))
    elif cond == "shuffled":  # same permutation as the API pilot's prog_shuffled
        rest = list(range(1, k))
        random.Random(zlib.crc32(f"{ep}/{seed}".encode())).shuffle(rest)
        t = [0, *rest]
    elif cond == "reversed":
        t = list(range(k))[::-1]
    elif cond == "frozen_first":
        t = [0] * k
    elif cond == "frozen_last":
        t = [k - 1] * k
    elif cond == "black":
        return np.zeros_like(frames), [None] * k
    elif cond == "swapend":
        partner = json.loads((DATA / ep / "meta.json").read_text())["pair"]
        half = k // 2
        return np.concatenate([frames[:half], np.load(DATA / partner / "frames.npy")[half:]]), list(range(k))
    else:
        raise ValueError(cond)
    return frames[t], t


STATIC_TAIL_EPS = set((DATA.parent / "static_tail_eps.txt").read_text().split())  # where "active" differs from "ordered"


def jobs(done: set[tuple[str, str]], conditions: list[str] = CONDITIONS) -> Iterator[tuple[str, str, dict]]:
    """Yield (episode, condition, meta) not yet in `done`."""
    for d in sorted(p for p in DATA.iterdir() if p.is_dir()):
        meta = json.loads((d / "meta.json").read_text())
        for cond in conditions:
            if (d.name, cond) not in done and (cond != "active" or d.name in STATIC_TAIL_EPS):
                yield d.name, cond, meta


def record(ep: str, cond: str, meta: dict, shown_t: Sequence[int | None], progress: list[float], success_score: float,
           **extra: object) -> str:
    return json.dumps({"ep": ep, "cond": cond, "success": meta["success"], "pair": meta["pair"],
                       "shown_t": list(shown_t), "progress": progress, "success_score": success_score, **extra})


def load_done(path: Path) -> set[tuple[str, str]]:
    return {(r["ep"], r["cond"]) for r in map(json.loads, path.open())} if path.exists() else set()
