"""Which of our RoboArena pilot episodes appear in RoboReward's train/val/test splits (same session, policy letter)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
seen: dict[tuple[str, str], set[str]] = {}
for split in ("train", "val", "test"):
    for line in (ROOT / "data/roborewardbench" / split / "metadata.jsonl").open():
        name = json.loads(line)["file_name"]
        if name.startswith("robo_arena/"):
            sess, letter, _ = name.removeprefix("robo_arena/").removesuffix(".mp4").rsplit("_", 2)
            seen.setdefault((sess, letter), set()).add(split)
eps = sorted((ROOT / "pilot/data").glob("*/meta.json"))
hits: dict[str, int] = {}
per_ep: dict[str, list[str]] = {}
sessions_hit = set()
for m in eps:
    meta = json.loads(m.read_text())
    sess, letter = meta["source"].rsplit("/", 1)[-1], m.parent.name.rsplit("_", 1)[-1]
    per_ep[m.parent.name] = sorted(seen.get((sess, letter), ()))
    for split in seen.get((sess, letter), ()):
        hits[split] = hits.get(split, 0) + 1
    if any(s == sess for s, _ in seen):
        sessions_hit.add(sess)
print(f"{len(eps)} pilot episodes; episodes in RoboReward splits: {hits}; sessions with any RoboReward video: {len(sessions_hit)}")
(ROOT / "blind/roboreward_overlap.json").write_text(json.dumps(per_ep, indent=0))
