"""Every number, table and figure in the paper, computed from raw runs.
Reads pilot/runs/*.jsonl (API models), gpu/runs/*.jsonl (trained reward models), blind/*.txt (RoboRewardBench).
Writes paper/generated/{numbers,tab_success,tab_progress,tab_blind}.tex and paper/figures/reversed.pdf.
Run from reward-audit/: uv run --with matplotlib python paper/scripts/make_results.py"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pilot"))
from score import boot_auroc, rho  # noqa: E402

GEN, FIG = ROOT / "paper" / "generated", ROOT / "paper" / "figures"
OVERLAP = json.loads((ROOT / "blind" / "roboreward_overlap.json").read_text())
API = {"gpt61terra": "GPT-6.1-terra", "gem3flash": "Gemini 3 Flash", "qwen3vl235": "Qwen3-VL-235B"}
TRAINED = {"robometer4b": "Robometer-4B", "topreward_qwen3vl8b": "TOPReward", "roboreward8b": "RoboReward-8B"}
API_COND = {"prog_ordered": "ordered", "prog_shuffled": "shuffled", "prog_reversed": "reversed", "prog_frozen": "frozen_first",
            "prog_text": "text", "prog_active": "active", "succ_full": "ordered", "succ_swapend": "swapend",
            "succ_reversed": "reversed", "succ_last": "last", "succ_first": "frozen_first", "succ_text": "text",
            "succ_active": "active"}
SCALE = {"roboreward8b": (1.0, 4.0)}  # (offset, span) mapping a model's progress scale onto [0, 1]; API uses 0-100


def load_api(tag: str) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Seed-0 parsed records, split into progress and success calls, keyed by unified condition name.
    Only episodes with all 11 main conditions are kept, so every condition covers the same episodes."""
    recs = [r for r in map(json.loads, (ROOT / "pilot" / "runs" / f"{tag}.jsonl").open())
            if r["seed"] == 0 and r["parsed"] and not r["cond"].startswith("dir_")]
    main = defaultdict(set)
    for r in recs:
        if not r["cond"].endswith("_active"):
            main[r["ep"]].add(r["cond"])
    complete = {e for e, c in main.items() if len(c) == 11}
    complete = {e for e in complete if json.loads((ROOT / "pilot" / "data" / e / "meta.json").read_text())["pair"] in complete}
    prog, succ = defaultdict(list), defaultdict(list)
    for r in recs:
        if r["ep"] not in complete and not r["cond"].endswith("_active"):
            continue
        cond = API_COND[r["cond"]]
        if r["kind"] == "progress":
            prog[cond].append({**r, "progress": [v / 100 for v in r["parsed"]["progress"]], "pos": list(range(len(r["shown_t"])))})
        else:
            succ[cond].append({**r, "score": r["parsed"]["p"]})
    return prog, succ


def load_trained(tag: str, unseen: bool = False) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    off, span = SCALE.get(tag, (0.0, 1.0))
    prog, succ = defaultdict(list), defaultdict(list)
    for r in map(json.loads, (ROOT / "gpu" / "runs" / f"{tag}.jsonl").open()):
        if unseen and OVERLAP.get(r["ep"]):
            continue
        succ[r["cond"]].append({**r, "score": r["success_score"]})
        if r["progress"]:
            pos = [n - 1 for n in r["prefix_lengths"]] if "prefix_lengths" in r else list(range(len(r["progress"])))
            prog[r["cond"]].append({**r, "progress": [(v - off) / span for v in r["progress"]], "pos": pos})
    return prog, succ


def success_auroc(rs: list[dict], cond: str) -> tuple[float, float, float] | None:
    if not rs:
        return None
    y = np.array([r["success"] != (cond == "swapend") for r in rs])  # swapped endings: labeled by the ending
    return boot_auroc(y, np.array([r["score"] for r in rs], dtype=float))


def progress_stats(rs: list[dict]) -> dict[str, float]:
    if not rs:
        return {}
    shown = [[r["shown_t"][i] for i in r["pos"]] for r in rs]
    succ = [r["success"] for r in rs]
    rt = [rho(r["progress"], t) for r, t, s in zip(rs, shown, succ) if s and None not in t]
    rl = np.array([rho(r["progress"], r["pos"]) for r in rs])
    rl_s = np.array([x for x, s in zip(rl, succ) if s])
    return {"rho_time": float(np.mean(rt)) if rt else float("nan"), "rho_label": float(rl.mean()),
            "rise": float(np.mean([r["progress"][-1] - r["progress"][0] for r in rs])),
            "follows_order": float(np.mean(rl_s > 0.3)), "follows_pixels": float(np.mean(rl_s < -0.3)),
            "n": len(rs), "n_pairs": len(rs) // 2}


def fmt(x: float | None, d: int = 2, sign: bool = False) -> str:
    if x is None or x != x:
        return "--"
    x = round(x, d) + 0.0  # no "-0.00"
    return f"{x:+.{d}f}".replace("-", "$-$") if sign else f"{x:.{d}f}"


def main() -> None:
    GEN.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    models: dict[str, tuple[dict, dict]] = {name: load_api(tag) for tag, name in API.items()}
    models |= {name: load_trained(tag) for tag, name in TRAINED.items()}
    models["RoboReward-8B (unseen)"] = load_trained("roboreward8b", unseen=True)
    seen = [r for r in load_trained("roboreward8b")[1]["ordered"] if "train" in OVERLAP.get(r["ep"], [])]
    names = list(models)
    macros: dict[str, str] = {}

    def macro(key: str, value: str) -> None:
        macros[re.sub(r"[^A-Za-z]", "", key)] = value

    # coverage
    for name, (_, succ) in models.items():
        macro(f"npairs{name}", str(len(succ["ordered"]) // 2))
    # success table
    rows = [("ordered", "Full clip, chronological"), ("swapend", "Swapped ending"),
            ("reversed", "Reversed, labeled chronological"), ("active", "Static tail cut (92 pairs)"),
            ("last", "Last frame only"), ("frozen_last", "Last frame $\\times 8$"),
            ("frozen_first", "First frame only / $\\times 8$"), ("black", "Black frames"), ("text", "No video (text only)")]
    lines = []
    for cond, label in rows:
        cells = []
        for name in names:
            a = success_auroc(models[name][1].get(cond, []), cond)
            cells.append("--" if a is None else f"{a[0]:.2f}")
            if a:
                macro(f"auc{cond}{name}", f"{a[0]:.2f}")
                macro(f"auclo{cond}{name}", f"{a[1]:.2f}")
                macro(f"auchi{cond}{name}", f"{a[2]:.2f}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
        if cond == "ordered":  # 95% bootstrap CI on its own row keeps the table within the text width
            cis = [success_auroc(models[n][1].get(cond, []), cond) for n in names]
            lines.append(r"\quad {\scriptsize 95\% CI} & " + " & ".join(
                f"{{\\scriptsize[{c[1]:.2f}, {c[2]:.2f}]}}" for c in cis) + r" \\")
    (GEN / "tab_success.tex").write_text("\n".join(lines) + "\n")

    # progress table
    prog_rows = [("ordered", "rho_time", "Chronological: $\\rho_\\text{time}$", True),
                 ("shuffled", "rho_time", "Shuffled: $\\rho_\\text{time}$", True),
                 ("shuffled", "rho_label", "Shuffled: $\\rho_\\text{position}$", True),
                 ("reversed", "rho_time", "Reversed: $\\rho_\\text{time}$", True),
                 ("reversed", "follows_order", "Reversed succ.: rises with position", False),
                 ("reversed", "follows_pixels", "Reversed succ.: rises with time", False),
                 ("reversed", "rise", "Reversed: rise (last $-$ first)", True),
                 ("frozen_first", "rise", "First frame $\\times 8$: rise", True),
                 ("black", "rise", "Black frames: rise", True),
                 ("text", "rise", "No images: rise", True)]
    stats = {name: {c: progress_stats(rs) for c, rs in models[name][0].items()} for name in names}
    lines = []
    for cond, key, label, sign in prog_rows:
        cells = []
        for name in names:
            v = stats[name].get(cond, {}).get(key)
            pct = key.startswith("follows")
            cells.append("--" if v is None else (f"{100 * v:.0f}\\%" if pct else fmt(v, 2, sign)))
            if v is not None:
                macro(f"{key}{cond}{name}", f"{100 * v:.0f}\\%" if pct else fmt(v, 2, sign))
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    (GEN / "tab_progress.tex").write_text("\n".join(lines) + "\n")

    # blind RoboRewardBench table, parsed from the raw outputs of blind/rrb_*.py
    def paper_rows(path: Path) -> dict[str, tuple[str, str, str]]:
        out, current = {}, None
        for line in path.read_text().splitlines():
            if not line.startswith(" "):
                current = line.strip()
            m = re.search(r"Overall=([\d.]+)\s+RoboArena=([\d.]+)\s+OXE subsets=([\d.]+)", line)
            if m and current:
                out[current if "prior" not in line else "prior"] = m.groups()
        return out

    blind_rows = [("prior", paper_rows(ROOT / "blind" / "rrb_blind.txt"), "Label prior (train split)"),
                  ("text (TsT)", paper_rows(ROOT / "blind" / "rrb_blind.txt"), "Instruction text (fit on train)"),
                  ("length rel. to dataset median", paper_rows(ROOT / "blind" / "rrb_length_heldout.txt"), "Relative clip length"),
                  ("dataset ID + length + rel. length", paper_rows(ROOT / "blind" / "rrb_length_heldout.txt"), "Dataset ID + clip length"),
                  ("text + dataset ID + lengths", paper_rows(ROOT / "blind" / "rrb_length_heldout.txt"), "Text + dataset ID + clip length"),
                  ("text + dataset ID + lengths", paper_rows(ROOT / "blind" / "rrb_length.txt"), "\\quad same, CV within test (optimistic)")]
    lines = [f"{label} & " + " & ".join(rows_[key]) + r" \\" for key, rows_, label in blind_rows]
    (GEN / "tab_blind.tex").write_text("\n".join(lines) + "\n")
    held = paper_rows(ROOT / "blind" / "rrb_length_heldout.txt")["text + dataset ID + lengths"]
    macro("blindOverall", held[0])
    macro("blindOXE", held[2])
    macro("blindRA", held[1])

    a = success_auroc(seen, "ordered")
    macro("aucorderedRoboRewardTrainSeen", f"{a[0]:.2f}")
    macro("aucorderedRoboRewardTrainSeenCI", f"[{a[1]:.2f}, {a[2]:.2f}]")
    macro("npairsRoboRewardTrainSeen", str(len(seen) // 2))

    # shuffle-seed agreement: per-episode rho_time on success episodes, seed 0 vs seed 1
    for tag, name in API.items():
        by: dict[str, dict[int, float]] = defaultdict(dict)
        for r in map(json.loads, (ROOT / "pilot" / "runs" / f"{tag}.jsonl").open()):
            if r["cond"] == "prog_shuffled" and r["parsed"] and r["success"]:
                by[r["ep"]][r["seed"]] = rho(r["parsed"]["progress"], r["shown_t"])
        both = np.array([(v[0], v[1]) for v in by.values() if 0 in v and 1 in v])
        if len(both) >= 20:
            macro(f"seedN{name}", str(len(both)))
            macro(f"seedMeans{name}", f"{both[:, 0].mean():.2f} and {both[:, 1].mean():.2f}")
            macro(f"seedR{name}", f"{np.corrcoef(both.T)[0, 1]:.2f}")

    # reconciliation with Zhao & Yang (2610.34151): binary direction question on our success episodes, both orders
    for tag, name in API.items():
        d: dict[str, dict[str, str]] = defaultdict(dict)
        for r in map(json.loads, (ROOT / "pilot" / "runs" / f"{tag}.jsonl").open()):
            if r["cond"].startswith("dir_") and r["parsed"]:
                d[r["ep"]][r["cond"]] = r["parsed"]["direction"]
        both = [v for v in d.values() if len(v) == 2]
        if len(both) >= 20:
            fwd = np.mean([v["dir_ordered"] == "Rising" for v in both])
            rev = np.mean([v["dir_reversed"] == "Falling" for v in both])
            cons = np.mean([v["dir_ordered"] == "Rising" and v["dir_reversed"] == "Falling" for v in both])
            # the progress readout on the same episodes: share of reversed success episodes whose progress rises with true time
            prog = {r["ep"]: rho(r["progress"], r["pos"]) for r in models[name][0].get("reversed", []) if r["success"]}
            shared = [e for e, v in d.items() if len(v) == 2 and e in prog]
            macro(f"dirN{name}", str(len(both)))
            macro(f"dirFwd{name}", f"{100 * fwd:.0f}\\%")
            macro(f"dirRev{name}", f"{100 * rev:.0f}\\%")
            macro(f"dirCons{name}", f"{100 * cons:.0f}\\%")
            if shared:
                macro(f"dirProgPixels{name}", f"{100 * np.mean([prog[e] < -0.3 for e in shared]):.0f}\\%")
                macro(f"dirRevGivenProgOrder{name}", f"{100 * np.mean([d[e]['dir_reversed'] == 'Falling' for e in shared if prog[e] > 0.3]):.0f}\\%")

    # Qwen3-VL frame-drop: TOPReward as shipped vs fixed, on the 50 pilot pairs where both ran
    asis = load_trained("topreward_qwen3vl8b_asis")[1]["ordered"]
    eps = {r["ep"] for r in asis}
    fixed = [r for r in models["TOPReward"][1]["ordered"] if r["ep"] in eps]
    for key, rs in (("toprewardAsis", asis), ("toprewardFixedFifty", fixed)):
        a = success_auroc(rs, "ordered")
        macro(key, f"{a[0]:.2f}")
        macro(key + "CI", f"[{a[1]:.2f}, {a[2]:.2f}]")
    macro("toprewardAsisPairs", str(len(asis) // 2))

    (GEN / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
    figure(models)
    print(f"wrote {len(macros)} macros; coverage (pairs):",
          {n: len(models[n][1]["ordered"]) // 2 for n in names})


def figure(models: dict[str, tuple[dict, dict]]) -> None:
    """Mean progress vs presented position on success episodes: chronological vs reversed (labeled chronological)."""
    panel = ["Gemini 3 Flash", "Qwen3-VL-235B", "GPT-6.1-terra", "RoboReward-8B (unseen)", "Robometer-4B", "TOPReward"]
    colors = {"ordered": "#2a78d6", "reversed": "#eb6834"}
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888888",
                         "xtick.color": "#555555", "ytick.color": "#555555"})
    fig, axes = plt.subplots(1, len(panel), figsize=(7.0, 1.75), sharey=True)
    for ax, name in zip(axes, panel):
        for cond, marker in (("ordered", "o"), ("reversed", "s")):
            rs = [r for r in models[name][0].get(cond, []) if r["success"]]
            curves = np.array([r["progress"] for r in rs])
            x = np.array(rs[0]["pos"]) + 1
            m = curves.mean(0)
            ax.plot(x, m, color=colors[cond], lw=1.5, marker=marker, ms=3.5, markeredgecolor="white", markeredgewidth=0.6,
                    label="chronological" if cond == "ordered" else "reversed, labeled chronological")
        ax.set_title(name.replace(" (unseen)", "\n(unseen episodes)"), fontsize=7.5)
        ax.set_xticks([1, 8])
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        ax.set_xlabel("presented frame", fontsize=7)
    axes[0].set_ylabel("mean progress (0–1)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.9))
    fig.savefig(FIG / "reversed.pdf")


if __name__ == "__main__":
    main()
