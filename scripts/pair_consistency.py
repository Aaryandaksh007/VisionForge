"""Pair-consistency analysis for minimal-pair twins.

Raw accuracy hides shortcut behaviour.  For each twin pair we report whether the
model answered both boards correctly (consistent), only the original (prior
bias: the twin broke the cue it was relying on), only the twin, or neither.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict[str, dict]:
    return {row["task_id"]: row for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def main() -> None:
    index = json.loads((ROOT / "tasks-pairs" / "index.json").read_text())["tasks"]
    models = sorted(
        {p.name[len("results_"):-len(".jsonl")] for p in (ROOT / "evaluation" / "results-pairs").glob("results_*.jsonl")}
    )

    out = ROOT / "docs" / "report"
    out.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    for model in models:
        rows = load(ROOT / "evaluation" / "results-pairs" / f"results_{model}.jsonl")
        pairs = defaultdict(dict)
        for entry in index:
            pair_id = entry.get("pair_id")
            if not pair_id:
                continue
            row = rows.get(entry["task_id"])
            if row is None or row.get("error"):
                continue
            pairs[pair_id][entry["twin_role"]] = bool(row["checks"].get("answer"))

        complete = {k: v for k, v in pairs.items() if set(v) == {"a", "b"}}
        both = sum(1 for v in complete.values() if v["a"] and v["b"])
        original_only = sum(1 for v in complete.values() if v["a"] and not v["b"])
        twin_only = sum(1 for v in complete.values() if not v["a"] and v["b"])
        neither = sum(1 for v in complete.values() if not v["a"] and not v["b"])

        by_family: dict[str, dict[str, int]] = defaultdict(lambda: {"both": 0, "one": 0, "none": 0})
        for pair_id, v in complete.items():
            family = next(e["family"] for e in index if e["task_id"] == pair_id)
            if v["a"] and v["b"]:
                by_family[family]["both"] += 1
            elif v["a"] or v["b"]:
                by_family[family]["one"] += 1
            else:
                by_family[family]["none"] += 1

        summary[model] = {
            "pairs_evaluated": len(complete),
            "both_correct": both,
            "original_only": original_only,
            "twin_only": twin_only,
            "neither": neither,
            "pair_consistency": round(both / len(complete), 4) if complete else 0.0,
            "raw_accuracy": round(
                (sum(1 for v in complete.values() if v["a"]) + sum(1 for v in complete.values() if v["b"]))
                / (2 * len(complete)),
                4,
            )
            if complete
            else 0.0,
            "by_family": {k: dict(v) for k, v in by_family.items()},
        }

    (out / "pair_consistency.json").write_text(json.dumps(summary, indent=2) + "\n")

    if models:
        fig, ax = plt.subplots(figsize=(7.4, 3.8), constrained_layout=True)
        labels = ["raw accuracy", "pair consistency"]
        width = 0.8 / len(models)
        for i, model in enumerate(models):
            values = [summary[model]["raw_accuracy"], summary[model]["pair_consistency"]]
            ax.bar([x + i * width for x in range(2)], values, width * 0.92, label=model, color=["#0b6e4f", "#f2a541"][i % 2])
        ax.set_xticks([x + width * (len(models) - 1) / 2 for x in range(2)])
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.0)
        ax.set_ylabel("Rate")
        ax.set_title("Minimal pairs expose prior-driven answers")
        for i, model in enumerate(models):
            for x, value in enumerate([summary[model]["raw_accuracy"], summary[model]["pair_consistency"]]):
                ax.annotate(f"{value:.2f}", (x + i * width, value), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=8)
        ax.legend(fontsize=8)
        fig.savefig(out / "figures" / "pair_consistency.png")
        plt.close(fig)

    print(json.dumps({k: {"pairs": v["pairs_evaluated"], "consistency": v["pair_consistency"]} for k, v in summary.items()}))


if __name__ == "__main__":
    main()
