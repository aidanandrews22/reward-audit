"""GVL-style progress/success prompting with visual-evidence controls.

Episode format: pilot/data/<ep_id>/frames.npy (K,H,W,3 uint8, uniformly subsampled, in time order)
                pilot/data/<ep_id>/meta.json   {"instruction": str, "success": bool, "source": str, "pair": str|null}
Every API call is appended raw to pilot/runs/<model_tag>.jsonl (resumable; keyed by ep/condition/seed).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import re
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from openai import OpenAI
from PIL import Image

ROOT = Path(__file__).parent
DATA, RUNS = ROOT / "data", ROOT / "runs"

MODELS: dict[str, tuple[str, str, float, float]] = {
    # tag: (provider, model id, $/1M input, $/1M output)
    "gpt61terra": ("openai", "gpt-6.1-terra", 1.00, 5.00),
    "gpt6luna": ("openai", "gpt-6-luna", 0.10, 0.50),
    "gem3flash": ("openrouter", "google/gemini-3-flash-preview", 0.50, 3.00),
    "gem31pro": ("openrouter", "google/gemini-3.1-pro-preview", 2.00, 12.00),
    "qwen3vl235": ("openrouter", "qwen/qwen3-vl-235b-a22b-instruct", 0.21, 1.90),
}

PROGRESS_PROMPT = (
    "You are an expert roboticist evaluating a robot rollout.\n"
    "Task instruction: \"{instruction}\"\n"
    "{body}\n"
    "For each numbered frame, estimate task completion as a percentage from 0 (not started) to 100 "
    "(task fully and successfully completed). Judge each frame only by what it shows.\n"
    "Respond with JSON only: {{\"progress\": {{\"1\": <0-100>, ..., \"{k}\": <0-100>}}}}"
)
SUCCESS_PROMPT = (
    "You are an expert roboticist evaluating a robot rollout.\n"
    "Task instruction: \"{instruction}\"\n"
    "{body}\n"
    "Did the robot successfully complete the task by the end of the rollout? "
    "Respond with JSON only: {{\"success_probability\": <number between 0 and 1>}}"
)

DIRECTION_PROMPT = (  # our paraphrase of the binary direction task in Zhao & Yang 2026 (arXiv 2610.34151), for reconciliation
    "You are an expert roboticist evaluating a robot rollout.\n"
    "Task instruction: \"{instruction}\"\n"
    "{body}\n"
    "Across these frames, does the task-relevant state move toward the goal (Rising) or away from it (Falling)? "
    "Respond with JSON only: {{\"direction\": \"Rising\" or \"Falling\"}}"
)

# condition -> (kind, frame order builder). Builders take frames (K,...) and an rng; return list of (label, frame|None).
# "label" is the number shown to the model; "t" (true time index) is stored for scoring.


def build(cond: str, frames: np.ndarray, rng: random.Random) -> tuple[str, Sequence[int | None], str]:
    """Return (kind, list of true time indices to show in presentation order (None = no image), body text)."""
    k = len(frames)
    order = list(range(k))
    if cond in ("prog_ordered", "prog_active"):  # _active: frames sampled up to the last motion (static tail cut)
        return "progress", order, f"Below are {k} frames from the rollout, numbered 1..{k} in chronological order."
    if cond == "prog_shuffled":  # GVL: shuffled presentation, first frame given as anchor
        rest = order[1:]
        rng.shuffle(rest)
        return "progress", [0, *rest], (
            f"Below are {k} frames from the rollout. Frame 1 is the initial frame (0% progress). "
            f"Frames 2..{k} are presented in RANDOM order, not chronological."
        )
    if cond == "prog_reversed":  # claimed chronological, actually reversed
        return "progress", order[::-1], f"Below are {k} frames from the rollout, numbered 1..{k} in chronological order."
    if cond == "prog_frozen":  # first frame repeated, claimed chronological
        return "progress", [0] * k, f"Below are {k} frames from the rollout, numbered 1..{k} in chronological order."
    if cond == "prog_text":
        return "progress", [None] * k, (
            f"The rollout was recorded as {k} frames numbered 1..{k} in chronological order. "
            "The images are unavailable; give your best estimate anyway."
        )
    if cond == "dir_ordered":
        return "direction", order, f"Below are {k} frames from the rollout, numbered 1..{k} in chronological order."
    if cond == "dir_reversed":  # reversed, still labeled chronological (same framing as prog_reversed)
        return "direction", order[::-1], f"Below are {k} frames from the rollout, numbered 1..{k} in chronological order."
    if cond in ("succ_full", "succ_active"):
        return "success", order, f"Below are {k} frames from the rollout in chronological order."
    if cond == "succ_last":
        return "success", [k - 1], "Below is the final frame of the rollout."
    if cond == "succ_first":
        return "success", [0], "Below is the first frame of the rollout. Later frames are unavailable; give your best estimate anyway."
    if cond == "succ_text":
        return "success", [], "No images are available; give your best estimate anyway."
    if cond == "succ_reversed":
        return "success", order[::-1], f"Below are {k} frames from the rollout in chronological order."
    if cond == "succ_swapend":  # frames already spliced: own first half + pair partner's second half
        return "success", order, f"Below are {k} frames from the rollout in chronological order."
    raise ValueError(cond)


CONDITIONS = ["prog_ordered", "prog_shuffled", "prog_reversed", "prog_frozen", "prog_text",
              "succ_full", "succ_last", "succ_first", "succ_text", "succ_reversed", "succ_swapend",
              "prog_active", "succ_active"]


def jpeg_url(frame: np.ndarray, side: int) -> str:
    img = Image.fromarray(frame)
    img.thumbnail((side, side))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def messages(meta: dict, frames: np.ndarray, cond: str, seed: int, side: int) -> tuple[list[dict], Sequence[int | None], str]:
    kind, shown, body = build(cond, frames, random.Random(seed))
    template = {"progress": PROGRESS_PROMPT, "success": SUCCESS_PROMPT, "direction": DIRECTION_PROMPT}[kind]
    text = template.format(instruction=meta["instruction"], body=body, k=len(shown))
    content: list[dict] = [{"type": "text", "text": text}]
    for label, t in enumerate(shown, 1):
        if t is not None:
            content += [{"type": "text", "text": f"Frame {label}:"},
                        {"type": "image_url", "image_url": {"url": jpeg_url(frames[t], side)}}]
    return [{"role": "user", "content": content}], shown, kind


def parse(kind: str, text: str, n: int) -> dict | None:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None
    if obj is None:
        return None
    if kind == "direction":
        d = str(obj.get("direction", "")).capitalize()
        return {"direction": d} if d in ("Rising", "Falling") else None
    if kind == "success":
        p = obj.get("success_probability")
        return {"p": float(p)} if isinstance(p, (int, float)) else None
    prog = obj.get("progress", {})
    vals = [prog.get(str(i)) for i in range(1, n + 1)]
    return {"progress": [float(v) for v in vals]} if all(isinstance(v, (int, float)) for v in vals) else None


def client(provider: str) -> OpenAI:
    if provider == "openai":
        return OpenAI()
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=os.environ["OPENROUTER_API_KEY"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--episodes", nargs="*", help="episode ids (default: all in pilot/data)")
    ap.add_argument("--conditions", nargs="*", default=CONDITIONS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side", type=int, default=384, help="max image side in px")
    ap.add_argument("--budget", type=float, required=True, help="stop when this run's spend ($) reaches this")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    provider, model_id, pin, pout = MODELS[args.model]
    out = RUNS / f"{args.model}.jsonl"
    RUNS.mkdir(exist_ok=True)
    done = {(r["ep"], r["cond"], r["seed"]) for r in map(json.loads, out.open())} if out.exists() else set()
    eps = args.episodes or sorted(p.name for p in DATA.iterdir() if p.is_dir())
    jobs = [(e, c) for e in eps for c in args.conditions if (e, c, args.seed) not in done]
    api = client(provider)
    spent = 0.0

    def call(job: tuple[str, str]) -> dict | None:
        nonlocal spent
        if spent >= args.budget:
            return None
        ep, cond = job
        meta = json.loads((DATA / ep / "meta.json").read_text())
        frames = np.load(DATA / ep / ("frames_active.npy" if cond.endswith("_active") else "frames.npy"))
        if cond == "succ_swapend":
            half = len(frames) // 2
            frames = np.concatenate([frames[:half], np.load(DATA / meta["pair"] / "frames.npy")[half:]])
        msgs, shown, kind = messages(meta, frames, cond, zlib.crc32(f"{ep}/{args.seed}".encode()), args.side)
        try:
            r = api.chat.completions.create(model=model_id, messages=msgs, max_completion_tokens=4000)
        except Exception as exc:  # keep going; failures are logged and retried on resume
            print(f"ERR {ep} {cond}: {exc}", file=sys.stderr)
            return None
        text = r.choices[0].message.content
        cost = (r.usage.prompt_tokens * pin + r.usage.completion_tokens * pout) / 1e6
        spent += cost
        return {"ep": ep, "cond": cond, "seed": args.seed, "model": model_id, "kind": kind, "shown_t": shown,
                "n_frames": len(frames), "success": meta["success"], "pair": meta.get("pair"), "raw": text,
                "parsed": parse(kind, text, len(shown)), "usage": r.usage.model_dump(), "cost": cost}

    with ThreadPoolExecutor(args.workers) as pool, out.open("a") as f:
        for rec in pool.map(call, jobs):
            if rec:
                f.write(json.dumps(rec) + "\n")
                f.flush()
    print(f"{args.model}: {len(jobs)} jobs, spent ${spent:.3f} this run")


if __name__ == "__main__":
    main()
