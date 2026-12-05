"""Re-score cached model responses without calling the API.

Useful when a run was interrupted by rate limiting: the response cache holds
every completed call, and scoring is deterministic.  This writes the same
`results_<model>.jsonl` file the runner would have produced.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionforge.evaluation.runner import _expected_from_entry, extract_json  # noqa: E402
from visionforge.scoring import score_answer  # noqa: E402


def rescore(index_path: Path, response_path: Path, out_path: Path, model: str, tag: str = "") -> None:
    entries = json.loads(index_path.read_text())["tasks"]
    by_id = {entry["task_id"]: entry for entry in entries}

    records: dict[str, dict] = {}
    for line in response_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        previous = records.get(record["task_id"])
        if previous is None or (previous.get("error") and not record.get("error")):
            records[record["task_id"]] = record

    results = []
    for task_id, record in records.items():
        entry = by_id.get(task_id)
        if entry is None:
            continue
        answer = extract_json(record.get("raw"))
        if answer is None:
            scored = {"checks": {c["id"]: False for c in entry["checks"]}, "reward": 0.0}
        else:
            scored = score_answer(answer, _expected_from_entry(entry))
        results.append(
            {
                "task_id": task_id,
                "family": entry["family"],
                "difficulty": entry["difficulty"],
                "model": model,
                "thinking": False,
                "tag": tag,
                "expected": entry["expected"],
                "answer": answer,
                "raw": record.get("raw"),
                "error": record.get("error"),
                "checks": scored["checks"],
                "reward": scored["reward"],
            }
        )

    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    mean = sum(r["reward"] for r in results) / max(len(results), 1)
    print(json.dumps({"model": model, "tasks": len(results), "mean_reward": round(mean, 4), "out": str(out_path)}))


if __name__ == "__main__":
    rescore(
        Path(sys.argv[1]),
        Path(sys.argv[2]),
        Path(sys.argv[3]),
        sys.argv[4],
        sys.argv[5] if len(sys.argv) > 5 else "",
    )
