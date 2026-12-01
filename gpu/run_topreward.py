"""TOPReward (Qwen3-VL-8B, repo's QwenClient) under the audit conditions. Run inside gpu/ext/TOPReward's env."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditions import frames_for, jobs, load_done, record  # noqa: E402
import topreward.clients.qwen as topreward_qwen  # noqa: E402
from qwen_video import vision_inputs  # noqa: E402

ASIS = "--asis" in sys.argv  # repo preprocessing untouched (processor drops 8 -> 4 frames); else all 8 frames reach the model
OUT = Path(__file__).resolve().parent / "runs" / f"topreward_qwen3vl8b{'_asis' if ASIS else ''}.jsonl"


def fix_video_inputs(client: topreward_qwen.QwenClient) -> None:
    """Route the repo client's video preprocessing through qwen_video.vision_inputs, without editing the repo."""
    video_kw: dict = {}

    def process_vision_info(msgs: list[dict]) -> tuple:
        images, videos, kw = vision_inputs(msgs)
        video_kw.clear()
        video_kw.update(kw)
        return images, videos

    processor = client.processor

    class Processor:
        def __call__(self, **kw: object) -> object:
            return processor(**kw, **video_kw)

        def __getattr__(self, name: str) -> object:
            return getattr(processor, name)

    topreward_qwen.process_vision_info = process_vision_info
    client.processor = Processor()


def main(limit: int | None = None) -> None:
    client = topreward_qwen.QwenClient(model_name="Qwen/Qwen3-VL-8B-Instruct")
    if not ASIS:
        fix_video_inputs(client)
    OUT.parent.mkdir(exist_ok=True)
    todo = list(jobs(load_done(OUT)))[:limit]
    with OUT.open("a") as f:
        for i, (ep, cond, meta) in enumerate(todo):
            frames, shown_t = frames_for(cond, ep)
            # README's Qwen example uses add_chat_template=true; prefixes 1..8 frames give the progress curve
            r = client.compute_instruction_rewards_for_prefixes(list(frames), meta["instruction"], num_samples=len(frames),
                                                                add_chat_template=True)
            f.write(record(ep, cond, meta, shown_t, r.normalized_prefix_rewards, r.reward,
                           prefix_lengths=r.prefix_lengths, prefix_rewards=r.prefix_rewards) + "\n")
            f.flush()
            print(f"{i + 1}/{len(todo)} {ep} {cond} reward={r.reward:.3f}", flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--asis"]
    main(int(args[0]) if args else None)
