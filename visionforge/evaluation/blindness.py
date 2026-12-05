"""Text-only blindness gate.

A visual question is only useful if it cannot be answered from the question
text alone.  The gate sends each question to a text-only model with no image,
scores the answer against the same reference key, and compares the observed
accuracy with the chance baseline for that answer type.

Chance baselines:

* reference designator -- 1 / 20 (the average number of labelled parts);
* defect enum -- 1 / 7;
* integer count -- 1 / 7 (counts range from two to eight);
* yes/no -- the share of the majority class in the evaluated set.

A family is flagged when text-only accuracy exceeds its baseline by more than
``MARGIN``.  Flagged families indicate language-prior leakage, not vision.
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from .runner import extract_json
from ..scoring import normalise_bool, normalise_enum, normalise_refdes, score_answer

MARGIN = 0.15
BRIDGE = Path(__file__).resolve().parents[2] / "evaluation" / "text_bridge.mjs"

PROMPT = """You are answering a question about a printed circuit board photograph.
The photograph is NOT available to you. Answer from the question text alone.

Question: {question}

Return only a JSON object: {{"answer": <value>, "confidence": 0.0}}.
If the question cannot be answered without the image, give your best guess anyway.
"""


def _baseline(entries: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Uniform chance and the majority-class baseline for each answer type.

    The majority-class baseline is the accuracy of the best constant guess, which
    is the honest bar for a text-only model: beating uniform chance is trivial
    when one answer is common, but beating the best constant strategy is not.
    """

    baselines: dict[str, dict[str, float]] = {}
    for kind in {entry["answer_type"] for entry in entries}:
        answers = [str(e["expected"]["answer"]).lower() for e in entries if e["answer_type"] == kind]
        counts = Counter(answers)
        uniform = {"refdes": 1 / 20, "enum": 1 / 7, "int": 1 / 7, "bool": 0.5, "compare": 1 / 20, "bbox": 1 / 20}.get(kind, 0.5)
        baselines[kind] = {
            "uniform": round(uniform, 4),
            "majority": round(counts.most_common(1)[0][1] / len(answers), 4),
            "n": len(answers),
        }
    return baselines


def run_blindness(entries: list[dict[str, Any]], out_dir: Path, model: str = "glm-5.3-flash", baseline_entries: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    request = {
        "model": model,
        "items": [
            {
                "task_id": entry["task_id"],
                "prompt": PROMPT.format(question=entry["question"]),
            }
            for entry in entries
        ],
    }
    request_path = out_dir / "blindness_request.json"
    response_path = out_dir / "blindness_response.jsonl"
    request_path.write_text(json.dumps(request, indent=2))

    subprocess.run(
        ["node", str(BRIDGE), str(request_path), str(response_path)],
        check=True,
        capture_output=True,
        text=True,
    )

    records: dict[str, dict] = {}
    for line in response_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        previous = records.get(record["task_id"])
        if previous is None or (previous.get("error") and not record.get("error")):
            records[record["task_id"]] = record

    by_type: dict[str, list[bool]] = {}
    by_family: dict[str, list[bool]] = {}
    rows = []
    for entry in entries:
        record = records.get(entry["task_id"])
        if record is None:
            continue
        answer = extract_json(record.get("raw")) or {}
        expected = {
            "answer_type": entry["answer_type"],
            "expected": entry["expected"],
            "checks": entry["checks"],
        }
        scored = score_answer(answer, expected)
        correct = bool(scored["checks"].get("answer"))
        by_type.setdefault(entry["answer_type"], []).append(correct)
        by_family.setdefault(entry["family"], []).append(correct)
        rows.append(
            {
                "task_id": entry["task_id"],
                "family": entry["family"],
                "answer_type": entry["answer_type"],
                "text_only_answer": answer.get("answer"),
                "expected": entry["expected"]["answer"],
                "correct": correct,
            }
        )

    baselines = _baseline(baseline_entries or entries)
    summary = {
        "model": model,
        "tasks": len(rows),
        "margin": MARGIN,
        "by_answer_type": {},
        "by_family": {},
        "flagged": [],
        "rows": rows,
    }
    for kind, values in by_type.items():
        accuracy = sum(values) / len(values)
        baseline = baselines.get(kind, {"uniform": 0.5, "majority": 0.5})
        leak = accuracy > baseline["majority"] + MARGIN
        summary["by_answer_type"][kind] = {
            "n": len(values),
            "accuracy": round(accuracy, 4),
            "uniform_chance": baseline["uniform"],
            "majority_baseline": baseline["majority"],
            "leak": leak,
        }
        if leak:
            summary["flagged"].append(kind)
    for family, values in by_family.items():
        summary["by_family"][family] = {
            "n": len(values),
            "accuracy": round(sum(values) / len(values), 4),
        }

    (out_dir / "blindness.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
