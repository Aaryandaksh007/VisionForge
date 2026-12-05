"""Diagnostic crop ablation.

If a model fails on the full board but succeeds on a zoomed crop of the very
component it was asked about, the bottleneck is perceptual resolution.  If it
fails on both, the bottleneck is reasoning or knowledge.  The ablation re-asks
the same classification question with a crop of the named component and reports
the accuracy change.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from .runner import build_prompt, extract_json
from ..scoring import score_answer

BRIDGE = Path(__file__).resolve().parents[2] / "evaluation" / "vision_bridge.mjs"


def _crop(entry: dict[str, Any], image_path: Path, out_path: Path, margin: int = 26) -> None:
    import re

    refdes = entry.get("params", {}).get("refdes")
    if refdes is None:
        match = re.search(r"Component\s+([A-Z]+\d+)", entry.get("question", ""))
        refdes = match.group(1) if match else None
    component = next((c for c in entry["scene"]["components"] + entry["scene"].get("extras", []) if c["refdes"] == refdes), None)
    if component is None:
        raise ValueError(f"component {refdes} not found")
    width, height = component["w"], component["h"]
    rotation = component.get("rotation", 0)
    if rotation % 180:
        width, height = height, width
    x, y = component["x"], component["y"]
    box = (
        max(0, x - width // 2 - margin),
        max(0, y - height // 2 - margin),
        min(1024, x + width // 2 + margin),
        min(1024, y + height // 2 + margin),
    )
    Image.open(image_path).crop(box).resize((512, 512), Image.LANCZOS).save(out_path)


def run_ablation(
    entries: list[dict[str, Any]],
    tasks_root: Path,
    out_dir: Path,
    model: str,
    full_results: dict[str, dict],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    crops = out_dir / "crops"
    crops.mkdir(exist_ok=True)

    items = []
    for entry in entries:
        task_dir = tasks_root / Path(entry["task_dir"]).name
        image = task_dir / "environment" / "assets" / "board.png"
        crop_path = crops / f"{entry['task_id']}.png"
        _crop(entry, image, crop_path)
        instruction = (task_dir / "instruction.md").read_text()
        prompt = (
            "The image is a close-up crop of one component on a PCB.\n\n"
            + instruction.strip()
            + "\n\nReturn only the JSON object."
        )
        items.append({"task_id": entry["task_id"], "images": [str(crop_path)], "prompt": prompt})

    request = {"model": model, "thinking": False, "delayMs": 1500, "items": items}
    request_path = out_dir / f"ablation_request_{model}.json"
    response_path = out_dir / f"ablation_response_{model}.jsonl"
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

    rows = []
    for entry in entries:
        record = records.get(entry["task_id"])
        if record is None or record.get("error"):
            continue
        answer = extract_json(record.get("raw")) or {}
        scored = score_answer(
            answer,
            {
                "answer_type": entry["answer_type"],
                "expected": entry["expected"],
                "checks": entry["checks"],
            },
        )
        full = full_results.get(entry["task_id"])
        rows.append(
            {
                "task_id": entry["task_id"],
                "family": entry["family"],
                "full_image_correct": bool(full and full["checks"].get("answer")),
                "crop_correct": bool(scored["checks"].get("answer")),
                "expected": entry["expected"]["answer"],
                "full_answer": (full or {}).get("answer"),
                "crop_answer": answer.get("answer"),
            }
        )

    summary = {
        "model": model,
        "tasks": len(rows),
        "full_image_accuracy": round(sum(1 for r in rows if r["full_image_correct"]) / max(len(rows), 1), 4),
        "crop_accuracy": round(sum(1 for r in rows if r["crop_correct"]) / max(len(rows), 1), 4),
        "recovered_by_crop": sum(1 for r in rows if r["crop_correct"] and not r["full_image_correct"]),
        "lost_by_crop": sum(1 for r in rows if r["full_image_correct"] and not r["crop_correct"]),
        "rows": rows,
    }
    (out_dir / f"ablation_{model}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary
