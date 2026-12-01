"""Feed pre-sampled frames to Qwen3-VL as-is. By default the processor re-samples 8 frames down to 4 and stamps them
at 24 fps, and qwen_vl_utils resizes on Qwen2.5-VL's 14 px patch grid (checked 2026-11-12, see STATUS.md)."""
from __future__ import annotations

from qwen_vl_utils import process_vision_info

PATCH = 16  # Qwen3-VL patch size


def vision_inputs(msgs: list[dict]) -> tuple[list | None, list | None, dict]:
    """Return (images, videos, processor kwargs) with each video's true fps and frame indices."""
    images, videos, _ = process_vision_info(msgs, return_video_kwargs=True, return_video_metadata=True,
                                            image_patch_size=PATCH)
    if not videos:
        return images, None, {}
    tensors, metadata = zip(*videos)
    return images, list(tensors), {"video_metadata": list(metadata), "do_sample_frames": False}
