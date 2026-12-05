"""Aggregate evaluation results into metrics, charts and tables."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ..config import FAMILY_TITLES  # noqa: E402

COLORS = ["#0b6e4f", "#1f8a70", "#4aa8a0", "#a7c957", "#f2a541", "#d95d39", "#7a5195"]

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.axisbelow": True,
    }
)


def _load(results_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(results_dir.glob("results_*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _label(row: dict[str, Any]) -> str:
    name = row["model"] + ("+thinking" if row.get("thinking") else "")
    return f"{name} ({row['tag']})" if row.get("tag") else name


def _wilson(successes: int, total: int, z: float = 1.96) -> list[float] | None:
    """Wilson score interval for a binomial proportion."""

    if total == 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return [round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)]


def _mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 4) if values else 0.0


def build_report(results_dir: Path, out_dir: Path) -> dict[str, Any]:
    rows = _load(results_dir)
    if not rows:
        raise SystemExit(f"no results_*.jsonl files in {results_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    models = sorted({_label(row) for row in rows})

    # Compare models on the tasks every model actually answered, so a model
    # with more API errors is not scored on an easier subset.
    if len(models) > 1:
        ids_per_model = [
            {row["task_id"] for row in rows if _label(row) == model and not row.get("error")}
            for model in models
        ]
        common = set.intersection(*ids_per_model) if ids_per_model else set()
        rows = [row for row in rows if row["task_id"] in common]

    metrics: dict[str, Any] = {
        "models": models,
        "tasks": len({row["task_id"] for row in rows}),
        "comparison_subset": len(models) > 1,
        "per_model": {},
        "per_family": {},
        "per_difficulty": {},
        "checks": {},
        "confusion": {},
        "hallucination": {},
        "identification_split": {},
        "confidence_intervals": {},
        "taxonomy": {},
    }

    # -- per model -------------------------------------------------------
    for model in models:
        subset = [r for r in rows if _label(r) == model]
        metrics["per_model"][model] = {
            "tasks": len(subset),
            "mean_reward": _mean([r["reward"] for r in subset]),
            "answer_accuracy": _mean([1.0 if r["checks"].get("answer") else 0.0 for r in subset]),
            "schema_rate": _mean([1.0 if r["checks"].get("schema") else 0.0 for r in subset]),
            "errors": sum(1 for r in subset if r.get("error")),
        }

    # -- per family x model ---------------------------------------------
    for family in FAMILY_TITLES:
        metrics["per_family"][family] = {}
        for model in models:
            subset = [r for r in rows if r["family"] == family and _label(r) == model]
            if subset:
                metrics["per_family"][family][model] = {
                    "n": len(subset),
                    "mean_reward": _mean([r["reward"] for r in subset]),
                    "answer_accuracy": _mean([1.0 if r["checks"].get("answer") else 0.0 for r in subset]),
                }

    # -- per difficulty --------------------------------------------------
    for difficulty in ("easy", "medium", "hard"):
        metrics["per_difficulty"][difficulty] = {}
        for model in models:
            subset = [r for r in rows if r["difficulty"] == difficulty and _label(r) == model]
            if subset:
                metrics["per_difficulty"][difficulty][model] = {
                    "n": len(subset),
                    "mean_reward": _mean([r["reward"] for r in subset]),
                    "answer_accuracy": _mean([1.0 if r["checks"].get("answer") else 0.0 for r in subset]),
                }

    # -- check-level pass rates -----------------------------------------
    for check in ("schema", "answer", "bbox", "defect_type", "evidence"):
        metrics["checks"][check] = {}
        for model in models:
            subset = [r for r in rows if _label(r) == model and check in r["checks"]]
            if subset:
                metrics["checks"][check][model] = _mean([1.0 if r["checks"][check] else 0.0 for r in subset])

    # -- hallucination on defect-free boards ----------------------------
    for model in models:
        golden = [
            r
            for r in rows
            if _label(r) == model
            and r["family"] == "defect_identification"
            and r["expected"]["answer"] == "NONE"
        ]
        if golden:
            false_positive = sum(1 for r in golden if r["checks"].get("answer") is False)
            metrics["hallucination"][model] = {
                "n": len(golden),
                "false_positive_rate": round(false_positive / len(golden), 4),
            }

    # -- identification: clean vs defective boards ----------------------
    for model in models:
        subset = [r for r in rows if _label(r) == model and r["family"] == "defect_identification"]
        clean = [r for r in subset if r["expected"]["answer"] == "NONE"]
        defective = [r for r in subset if r["expected"]["answer"] != "NONE"]
        metrics["identification_split"][model] = {
            "clean_boards": {
                "n": len(clean),
                "false_positive_rate": _mean([0.0 if r["checks"].get("answer") else 1.0 for r in clean]),
            },
            "defective_boards": {
                "n": len(defective),
                "answer_accuracy": _mean([1.0 if r["checks"].get("answer") else 0.0 for r in defective]),
            },
        }

    # -- Wilson 95% intervals for answer accuracy -----------------------
    for model in models:
        subset = [r for r in rows if _label(r) == model]
        metrics["confidence_intervals"][model] = {
            family: _wilson(
                sum(1 for r in subset if r["family"] == family and r["checks"].get("answer")),
                sum(1 for r in subset if r["family"] == family),
            )
            for family in FAMILY_TITLES
        }

    # -- failure taxonomy -------------------------------------------------
    for model in models:
        counts: dict[str, int] = defaultdict(int)
        for row in rows:
            if _label(row) != model:
                continue
            checks = row.get("checks") or {}
            if not checks.get("schema"):
                counts["schema_format"] += 1
                continue
            if checks.get("answer") and checks.get("bbox", True) and checks.get("defect_type", True):
                continue
            family = row["family"]
            if family == "defect_identification" and row["expected"]["answer"] == "NONE":
                category = "abstention_false_positive"
            elif family == "defect_identification":
                category = "defect_detection_miss"
            elif family in {"spatial_relation", "multi_hop_spatial"}:
                category = "spatial_topological"
            elif family == "defect_classification":
                category = "defect_classification"
            elif family == "reference_comparison":
                category = "reference_comparison"
            elif family == "orientation_check":
                category = "orientation_reasoning"
            elif family == "component_counting":
                category = "counting"
            elif family == "defect_localization":
                category = "bbox_localization"
            else:
                category = "other"
            counts[category] += 1
        metrics["taxonomy"][model] = dict(counts)

    # -- defect classification confusion --------------------------------
    for model in models:
        subset = [r for r in rows if _label(r) == model and r["family"] == "defect_classification"]
        pairs: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        for row in subset:
            predicted = str((row.get("answer") or {}).get("answer", "")).strip().lower()
            pairs[row["expected"]["answer"]][predicted] += 1
        metrics["confusion"][model] = {k: dict(v) for k, v in pairs.items()}

    human_path = results_dir / "human_baseline.json"
    if human_path.is_file():
        try:
            metrics["human_baseline"] = json.loads(human_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

    # -- charts ----------------------------------------------------------
    _chart_family(metrics, out_dir)
    _chart_difficulty(metrics, out_dir)
    _chart_checks(metrics, out_dir)
    _chart_reward_distribution(rows, out_dir)

    # -- tables ----------------------------------------------------------
    _write_tables(metrics, out_dir)
    _write_summary(metrics, out_dir)

    # -- interactive showcase --------------------------------------------
    repo_root = next(
        (cand for cand in (out_dir.resolve().parents[1] if len(out_dir.resolve().parents) >= 2 else out_dir.resolve(), Path.cwd()) if (cand / "tasks" / "index.json").is_file()),
        None,
    )
    if repo_root is not None:
        from .showcase import build_showcase

        build_showcase(repo_root, out_dir)
    return metrics


def _chart_family(metrics: dict[str, Any], out_dir: Path) -> None:
    models = metrics["models"]
    families = list(FAMILY_TITLES)
    fig, ax = plt.subplots(figsize=(9, 4.2), constrained_layout=True)
    width = 0.8 / max(len(models), 1)
    for index, model in enumerate(models):
        values = [
            metrics["per_family"][family].get(model, {}).get("answer_accuracy", 0.0)
            for family in families
        ]
        positions = [i + index * width for i in range(len(families))]
        ax.bar(positions, values, width=width * 0.92, label=model, color=COLORS[index % len(COLORS)])
    ax.set_xticks([i + width * (len(models) - 1) / 2 for i in range(len(families))])
    ax.set_xticklabels([FAMILY_TITLES[f].replace(" ", "\n") for f in families], fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Answer accuracy")
    ax.set_title("Answer accuracy by question family")
    ax.legend(fontsize=8, ncol=min(len(models), 3))
    fig.savefig(out_dir / "figures" / "accuracy_by_family.png")
    plt.close(fig)


def _chart_difficulty(metrics: dict[str, Any], out_dir: Path) -> None:
    models = metrics["models"]
    levels = ["easy", "medium", "hard"]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    for index, model in enumerate(models):
        values = [metrics["per_difficulty"][level].get(model, {}).get("answer_accuracy", 0.0) for level in levels]
        ax.plot(levels, values, marker="o", linewidth=2, label=model, color=COLORS[index % len(COLORS)])
        for x, y in zip(levels, values):
            ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Answer accuracy")
    ax.set_title("Accuracy degrades with visual complexity")
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "figures" / "accuracy_by_difficulty.png")
    plt.close(fig)


def _chart_checks(metrics: dict[str, Any], out_dir: Path) -> None:
    models = metrics["models"]
    checks = [c for c in ("schema", "answer", "bbox", "defect_type", "evidence") if metrics["checks"][c]]
    fig, ax = plt.subplots(figsize=(7.2, 3.8), constrained_layout=True)
    width = 0.8 / max(len(models), 1)
    for index, model in enumerate(models):
        values = [metrics["checks"][check].get(model, 0.0) for check in checks]
        positions = [i + index * width for i in range(len(checks))]
        ax.bar(positions, values, width=width * 0.92, label=model, color=COLORS[index % len(COLORS)])
    ax.set_xticks([i + width * (len(models) - 1) / 2 for i in range(len(checks))])
    ax.set_xticklabels(checks, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Pass rate")
    ax.set_title("Which part of the answer fails")
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "figures" / "check_pass_rates.png")
    plt.close(fig)


def _chart_reward_distribution(rows: list[dict[str, Any]], out_dir: Path) -> None:
    models = sorted({_label(row) for row in rows})
    fig, ax = plt.subplots(figsize=(6.4, 3.8), constrained_layout=True)
    for index, model in enumerate(models):
        rewards = [row["reward"] for row in rows if _label(row) == model]
        ax.hist(rewards, bins=[0, 0.05, 0.15, 0.25, 0.5, 0.75, 0.95, 1.01], alpha=0.65, label=model, color=COLORS[index % len(COLORS)])
    ax.set_xlabel("Weighted reward")
    ax.set_ylabel("Tasks")
    ax.set_title("Reward distribution")
    ax.legend(fontsize=8)
    fig.savefig(out_dir / "figures" / "reward_distribution.png")
    plt.close(fig)


def _write_tables(metrics: dict[str, Any], out_dir: Path) -> None:
    lines = ["| Model | Tasks | Mean reward | Answer accuracy | Schema | Hallucination (clean boards) |", "|---|---|---|---|---|---|"]
    for model, values in metrics["per_model"].items():
        hallucination = metrics["hallucination"].get(model, {}).get("false_positive_rate")
        lines.append(
            f"| {model} | {values['tasks']} | {values['mean_reward']:.3f} | "
            f"{values['answer_accuracy']:.3f} | {values['schema_rate']:.3f} | "
            f"{'n/a' if hallucination is None else f'{hallucination:.2f}'} |"
        )
    if "human_baseline" in metrics:
        hb = metrics["human_baseline"]
        fp = hb.get("clean_board_fp")
        lines.append(
            f"| Human baseline | {hb.get('tasks', 0)} | {hb.get('mean_reward', 0.0):.3f} | "
            f"{hb.get('answer_accuracy', 0.0):.3f} | 1.000 | "
            f"{'n/a' if fp is None else f'{fp:.2f}'} |"
        )
    (out_dir / "leaderboard.md").write_text("\n".join(lines) + "\n")

    rows = ["| Family | " + " | ".join(metrics["models"]) + " |", "|---|" + "---|" * len(metrics["models"])]
    for family, by_model in metrics["per_family"].items():
        cells = []
        for model in metrics["models"]:
            entry = by_model.get(model)
            cells.append("-" if not entry else f"{entry['answer_accuracy']:.2f} (n={entry['n']})")
        rows.append(f"| {FAMILY_TITLES[family]} | " + " | ".join(cells) + " |")
    (out_dir / "by_family.md").write_text("\n".join(rows) + "\n")


def _write_summary(metrics: dict[str, Any], out_dir: Path) -> None:
    best = max(metrics["per_model"].items(), key=lambda item: item[1]["answer_accuracy"])
    lines = [
        "# VisionForge QA — evaluation summary",
        "",
        f"- Tasks evaluated: {metrics['tasks']}",
        f"- Models: {', '.join(metrics['models'])}",
        f"- Best answer accuracy: {best[0]} ({best[1]['answer_accuracy']:.3f})",
        "",
        "## Per model",
        "",
    ]
    for model, values in metrics["per_model"].items():
        lines.append(
            f"- **{model}** — reward {values['mean_reward']:.3f}, answer accuracy "
            f"{values['answer_accuracy']:.3f}, schema compliance {values['schema_rate']:.3f}"
        )
    lines += ["", "## Failure taxonomy", ""]
    for model, counts in metrics["taxonomy"].items():
        total = sum(counts.values()) or 1
        parts = ", ".join(f"{k} {v} ({v / total:.0%})" for k, v in sorted(counts.items(), key=lambda kv: -kv[1]))
        lines.append(f"- {model}: {parts}")
    lines += ["", "## Hallucination on defect-free boards", ""]
    for model, values in metrics["hallucination"].items():
        lines.append(f"- {model}: {values['false_positive_rate']:.2f} false-positive rate (n={values['n']})")
    lines += ["", "## Defect identification: clean vs defective boards", ""]
    for model, values in metrics["identification_split"].items():
        lines.append(
            f"- {model}: clean-board false positives {values['clean_boards']['false_positive_rate']:.2f} "
            f"(n={values['clean_boards']['n']}), defective-board accuracy "
            f"{values['defective_boards']['answer_accuracy']:.2f} (n={values['defective_boards']['n']})"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
