"""Build pilot episodes from RoboArena sessions that contain one success and one failure (shared scene + instruction)."""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import numpy as np
import yaml
from huggingface_hub import hf_hub_download

REPO = "RoboArena/DataDump_07-17-2026"
ROOT = Path(__file__).parent
RAW, DATA = ROOT / "raw" / "roboarena", ROOT / "data"
K = 8


def get(path: str) -> Path:
    return Path(hf_hub_download(REPO, path, repo_type="dataset", local_dir=RAW))


def sample(frames: list[np.ndarray], last: int, k: int = K) -> np.ndarray:
    return np.stack([frames[i] for i in np.linspace(0, last, k).round().astype(int)])


def active_end(frames: list[np.ndarray], fps: float) -> int:
    """Last frame with robot-scale motion: 1 s-smoothed mean |frame diff| above 20% of its 95th percentile.
    A heuristic for the static-tail control (successful rollouts may sit still at the end)."""
    gray = np.stack([f[::4, ::4].mean(-1) for f in frames])
    motion = np.abs(np.diff(gray, axis=0)).mean((1, 2))
    w = max(1, round(fps))
    smooth = np.convolve(motion, np.ones(w) / w, mode="same")
    moving = np.flatnonzero(smooth > 0.2 * np.percentile(smooth, 95))
    return int(moving[-1]) + 1 if len(moving) else len(frames) - 1


def main(n_pairs: int, seed: int = 0) -> None:
    files = (ROOT / "raw" / "roboarena_files.txt").read_text().split()
    videos: dict[str, dict[str, dict[str, str]]] = defaultdict(lambda: defaultdict(dict))  # sess -> policy letter -> cam -> path
    for f in files:
        parts = f.split("/")
        if f.endswith(".mp4") and len(parts) == 4:
            cam = f.rsplit("_video_", 1)[-1].removesuffix(".mp4")
            videos[parts[1]][parts[2].split("_", 1)[0]][cam] = f
    sessions = sorted(videos)
    random.Random(seed).shuffle(sessions)

    with ThreadPoolExecutor(16) as pool:
        metas = list(pool.map(lambda s: (s, yaml.safe_load(get(f"evaluation_sessions/{s}/metadata.yaml").read_text())),
                              sessions[: n_pairs * 8]))

    picked = []
    for sess, m in metas:
        pol = m.get("policies") or {}
        wins = sorted(p for p, v in pol.items() if v.get("binary_success") == 1)
        losses = sorted(p for p, v in pol.items() if v.get("binary_success") == 0)
        if not (wins and losses):
            continue
        s, f = wins[0], losses[0]
        cam = next((c for c in ("left", "right") if c in videos[sess][s] and c in videos[sess][f]), None)
        if cam:
            picked.append((sess, m, s, f, cam))
        if len(picked) == n_pairs:
            break
    print(f"scanned {len(metas)} sessions, picked {len(picked)} success/failure pairs", file=sys.stderr)

    def build(item: tuple) -> None:
        sess, m, s, f, cam = item
        ids = {p: f"ra_{sess[:8]}_{p}" for p in (s, f)}
        for p, partner in ((s, f), (f, s)):
            d = DATA / ids[p]
            if (d / "frames_active.npy").exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            with av.open(str(get(videos[sess][p][cam]))) as c:
                fps = float(c.streams.video[0].average_rate or 15)
                decoded = [fr.to_ndarray(format="rgb24") for fr in c.decode(video=0)]
            end = active_end(decoded, fps)
            np.save(d / "frames.npy", sample(decoded, len(decoded) - 1))
            pv = m["policies"][p]
            (d / "meta.json").write_text(json.dumps({
                "instruction": m["language_instruction"], "success": pv["binary_success"] == 1,
                "partial_success": pv.get("partial_success"), "policy": pv.get("policy_name"),
                "source": f"{REPO}/evaluation_sessions/{sess}", "camera": cam, "pair": ids[partner],
                "n_video_frames": len(decoded), "fps": fps, "active_end": end,
                "static_tail_frac": (len(decoded) - 1 - end) / len(decoded)}))
            np.save(d / "frames_active.npy", sample(decoded, end))  # written last: marks the episode complete

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(build, picked))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 50)
