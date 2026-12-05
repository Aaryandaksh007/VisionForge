"""Compare unrotated and rotated boards for the same seeds.

The rotation set is generated with ``--rotation 90`` and ``--per-cell 1``, so
each rotated task has an unrotated counterpart with the same family, difficulty
and seed in the main task set.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict[str, dict]:
    return {row["task_id"]: row for row in (json.loads(line) for line in path.read_text().splitlines() if line.strip())}


def main() -> None:
    base = load(ROOT / "evaluation/results/results_glm-4.6v.jsonl")
    rotated = load(ROOT / "evaluation/results-rotation/results_glm-4.6v.jsonl")

    pairs = []
    skipped_errors = 0
    for task_id, row in rotated.items():
        if task_id.endswith("-rot90"):
            unrotated_id = task_id[: -len("-rot90")]
        else:
            continue
        if row.get("error"):
            skipped_errors += 1
            continue
        if unrotated_id in base and not base[unrotated_id].get("error"):
            pairs.append(
                {
                    "family": row["family"],
                    "unrotated": 1.0 if base[unrotated_id]["checks"].get("answer") else 0.0,
                    "rotated": 1.0 if row["checks"].get("answer") else 0.0,
                }
            )

    out = ROOT / "docs/report"
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "pairs": len(pairs),
        "skipped_api_errors": skipped_errors,
        "unrotated_accuracy": round(sum(p["unrotated"] for p in pairs) / max(len(pairs), 1), 4),
        "rotated_accuracy": round(sum(p["rotated"] for p in pairs) / max(len(pairs), 1), 4),
        "detail": pairs,
    }
    (out / "rotation_ablation.json").write_text(json.dumps(summary, indent=2) + "\n")

    if pairs:
        fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
        index = range(len(pairs))
        width = 0.38
        ax.bar([i - width / 2 for i in index], [p["unrotated"] for p in pairs], width, label="0 deg", color="#0b6e4f")
        ax.bar([i + width / 2 for i in index], [p["rotated"] for p in pairs], width, label="90 deg", color="#f2a541")
        ax.set_xticks(list(index))
        ax.set_xticklabels([p["family"].replace("_", "\n") for p in pairs], fontsize=7)
        ax.set_ylim(0, 1.2)
        ax.set_ylabel("Answer correct")
        ax.set_title("Rotation ablation (glm-4.6v, medium)")
        ax.legend(fontsize=8)
        fig.savefig(out / "figures" / "rotation_ablation.png")
        plt.close(fig)

    print(json.dumps({k: summary[k] for k in ("pairs", "unrotated_accuracy", "rotated_accuracy")}))


if __name__ == "__main__":
    main()
