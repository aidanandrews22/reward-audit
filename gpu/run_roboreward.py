"""RoboReward-8B under the audit conditions, plus a true text-only call. Run inside gpu/ext/TOPReward's env
(plain Qwen3-VL; prompt verbatim from the model card). Score = E[score] over next-token probs of '1'..'5' after 'ANSWER: '."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditions import CONDITIONS, frames_for, jobs, load_done, record  # noqa: E402
from qwen_video import vision_inputs  # noqa: E402

OUT = Path(__file__).resolve().parent / "runs" / "roboreward8b.jsonl"
MODEL = "teetone/RoboReward-8B"
PROMPT = """Given the task, assign a discrete progress score reward (1,2,3,4,5) for the robot in the video in the format: ANSWER: <score>
Rubric for end-of-episode progress (judge only the final state without time limits):
1 - No Success: Final state shows no goal-relevant change for the command.
2 - Minimal Progress: Final state shows a small but insufficient change toward the goal.
3 - Partial Completion: The final state shows good progress toward the goal but violates more than one requirement or a major requirement.
4 - Near Completion: Final state is correct in region and intent but misses a single minor requirement.
5 - Perfect Completion: Final state satisfies all requirements.
Task: {task}"""
FPS = 2.0


def main(limit: int | None = None) -> None:
    model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, torch_dtype="auto", device_map="cuda",
                                                            attn_implementation="flash_attention_2").eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    digits = [proc.tokenizer.convert_tokens_to_ids(str(d)) for d in range(1, 6)]

    def expected_score(frames: list | None, task: str) -> tuple[float, list[float]]:
        content = ([{"type": "video", "video": frames, "fps": FPS}] if frames else []) + \
                  [{"type": "text", "text": PROMPT.format(task=task)}]
        msgs = [{"role": "user", "content": content}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + "ANSWER: "
        images, videos, video_kw = vision_inputs(msgs)
        inputs = proc(text=[text], images=images, videos=videos, return_tensors="pt", **video_kw).to("cuda")
        with torch.no_grad():
            logits = model(**inputs).logits[0, -1]
        p = torch.softmax(logits[digits].float(), 0)
        return float((p * torch.arange(1, 6, device=p.device)).sum()), p.tolist()

    OUT.parent.mkdir(exist_ok=True)
    todo = list(jobs(load_done(OUT), CONDITIONS + ["text"]))[:limit]
    with OUT.open("a") as f:
        for i, (ep, cond, meta) in enumerate(todo):
            if cond == "text":
                score, probs = expected_score(None, meta["instruction"])
                line = record(ep, cond, meta, [], [], score, digit_probs=probs)
            else:
                frames, shown_t = frames_for(cond, ep)
                pil = [[Image.fromarray(x) for x in frames[:n]] for n in range(2, len(frames) + 1)]  # prefixes of >=2 frames
                scores = [expected_score(p, meta["instruction"]) for p in pil]
                line = record(ep, cond, meta, shown_t, [s for s, _ in scores], scores[-1][0], digit_probs=scores[-1][1],
                              prefix_lengths=list(range(2, len(frames) + 1)))
            f.write(line + "\n")
            f.flush()
            print(f"{i + 1}/{len(todo)} {ep} {cond}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
