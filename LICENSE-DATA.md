# License for data and documents

The code (`pilot/`, `gpu/`, `blind/` and `paper/scripts/`) is under the MIT License (`LICENSE`).

Everything else in this repository and in the OSF project (model outputs, run logs, episode metadata, derived clip lengths and the paper source) is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

Copyright (c) 2026 Aidan Andrews.

Source data keeps its own terms. No video or frame is included.
- RoboArena (MIT): `data/episodes.jsonl` holds each episode's instruction, success label, policy name and session path from the public data dump.
- RoboReward / RoboRewardBench (CC BY 4.0): `blind/rrb_*_lengths.json` holds clip lengths computed from its videos, keyed by its file names.
