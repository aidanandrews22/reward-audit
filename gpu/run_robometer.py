"""Robometer-4B under the audit conditions. Run inside gpu/ext/robometer's env (see gpu/README.md)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conditions import frames_for, jobs, load_done, record  # noqa: E402
from robometer.data.dataset_types import ProgressSample, Trajectory  # noqa: E402
from robometer.evals.eval_server import compute_batch_outputs  # noqa: E402
from robometer.utils.save import load_model_from_hf  # noqa: E402
from robometer.utils.setup_utils import setup_batch_collator  # noqa: E402

OUT = Path(__file__).resolve().parent / "runs" / "robometer4b.jsonl"


def main(limit: int | None = None) -> None:
    device = torch.device("cuda")
    cfg, tokenizer, processor, model = load_model_from_hf(model_path="robometer/Robometer-4B", device=device)
    # Checkpoint config says torch_dtype=bfloat16; unsloth leaves only the norm weights in fp32, which breaks the forward
    model = model.to(torch.bfloat16).eval()
    collate = setup_batch_collator(processor, tokenizer, cfg, is_eval=True)
    loss_cfg = getattr(cfg, "loss", None)
    discrete = bool(loss_cfg) and getattr(loss_cfg, "progress_loss_type", "l2").lower() == "discrete"
    bins = getattr(loss_cfg, "progress_discrete_bins", None) or getattr(cfg.model, "progress_discrete_bins", 10)

    OUT.parent.mkdir(exist_ok=True)
    todo = list(jobs(load_done(OUT)))[:limit]
    with OUT.open("a") as f:
        for i, (ep, cond, meta) in enumerate(todo):
            frames, shown_t = frames_for(cond, ep)
            traj = Trajectory(frames=frames, frames_shape=tuple(frames.shape), task=meta["instruction"], id=ep,
                              metadata={"subsequence_length": len(frames)}, video_embeddings=None)
            inputs = collate([ProgressSample(trajectory=traj, sample_type="progress")])["progress_inputs"]
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.no_grad():
                out = compute_batch_outputs(model, tokenizer, inputs, sample_type="progress",
                                            is_discrete_mode=discrete, num_bins=bins)
            progress = np.asarray(out["progress_pred"][0], dtype=float).tolist()
            succ = np.asarray(out["outputs_success"]["success_probs"][0], dtype=float).tolist()
            f.write(record(ep, cond, meta, shown_t, progress, succ[-1], success_per_frame=succ) + "\n")
            f.flush()
            print(f"{i + 1}/{len(todo)} {ep} {cond} final_prog={progress[-1]:.3f} p_succ={succ[-1]:.3f}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
