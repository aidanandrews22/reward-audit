# Progress Rewards Read the Clock

Code, model outputs and scoring scripts for *Progress Rewards Read the Clock: A Counterfactual Audit of VLM Reward Models for Robotics* (Aidan Andrews, 2026). Paper: arXiv link to follow. Model outputs: the `records-v1` release of this repository (an OSF mirror will follow).

We change only the frames a reward model sees (reversed, shuffled, frozen, black, absent, swapped ending, static tail cut) and hold the instruction and prompt fixed, on 300 success/failure pairs from RoboArena. Dense progress estimates mostly follow presented frame order; binary success detection follows the frames.

## Layout

| Path | What |
|---|---|
| `pilot/audit.py` | Zero-shot VLM calls (GPT-6.1-terra, Gemini 3 Flash, Qwen3-VL-235B); `run_phase1.sh` is the launcher as run |
| `pilot/fetch_roboarena.py` | Builds the 300 pairs from the RoboArena data dump and samples 8 frames per episode |
| `gpu/run_*.py` | Robometer-4B, TOPReward and RoboReward-8B; `run_all.sh` is the launcher |
| `gpu/qwen_video.py` | The Qwen3-VL frame fix (pass frame metadata, disable re-sampling, 16 px patches) |
| `blind/` | RoboRewardBench blind and length baselines; RoboReward training-overlap check |
| `pilot/runs/`, `gpu/runs/` | Raw model outputs, one JSON record per call |
| `data/episodes.jsonl` | Metadata for the 600 episodes (no frames) |
| `paper/` | Paper source; `paper/scripts/make_results.py` writes every number and the figure from the raw outputs |

## Reproduce the paper's numbers

```bash
uv sync
uv run --with matplotlib python paper/scripts/make_results.py   # writes paper/generated/ and paper/figures/
```

The blind baselines need RoboRewardBench (`teetone/RoboReward` on the Hugging Face Hub) under `data/roborewardbench/`; clip lengths are cached in `blind/`.

## Re-run the models

- Frames: `python pilot/fetch_roboarena.py` downloads the RoboArena sessions and writes `pilot/data/<episode>/frames.npy`.
- Zero-shot: `pilot/audit.py --model <tag> --budget <usd>` reads `OPENAI_API_KEY` and `OPENROUTER_API_KEY` from the environment. It is resumable and appends to `pilot/runs/<tag>.jsonl`.
- Trained models: Robometer at commit 352d160 and TOPReward at commit 4877a0e, each in its own environment. Robometer needed `unsloth==2026.8.15`, `unsloth-zoo==2026.8.10`, `torchao==0.13.0`, and a cast of its fp32 norm weights to bf16.

## Cite

```bibtex
BibTeX to follow with the arXiv ID.
```

## License

Code: MIT (`LICENSE`). Data, outputs and paper source: CC BY 4.0 (`LICENSE-DATA.md`).
