#!/usr/bin/env python3
"""Harbor verifier for VisionForge PCB tasks.

Reward rule (mirrors the hackathon validation matrix):

* any regression failure  -> 0.0
* all feature checks pass -> 1.0
* otherwise               -> weighted share of passing feature checks

Scoring lives in vf_scoring.py so that the packaged verifier and the offline
evaluation harness can never drift apart.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vf_scoring import score_answer  # noqa: E402

APP = Path(os.environ.get("VF_APP", "/app"))
TESTS = Path(os.environ.get("VF_TESTS", "/tests"))
LOGS = Path(os.environ.get("VF_LOGS", "/logs/verifier"))


PNG_SIGNATURE = bytes([137, 80, 78, 71, 13, 10, 26, 10])


def png_dimensions(path: Path) -> tuple[int, int] | None:
    try:
        header = path.read_bytes()[:33]
    except OSError:
        return None
    if header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", header[16:24])


def load_answer():
    path = APP / "answer.json"
    if not path.is_file():
        return None, "answer.json is missing"
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return None, f"answer.json is not valid JSON: {exc}"
    if not isinstance(data, dict):
        return None, "answer.json must be a JSON object"
    return data, None


def regression_checks(expected: dict) -> dict[str, bool]:
    two_boards = expected.get("scene_b") is not None or expected.get("family") == "reference_comparison"
    names = ("board_a.png", "board_b.png") if two_boards else ("board.png",)
    paths = [APP / name for name in names]
    checks = {
        "board_image_present": all(p.is_file() and png_dimensions(p) == (1024, 1024) for p in paths),
        "board_image_nontrivial": all(p.is_file() and p.stat().st_size > 20_000 for p in paths),
    }
    leaks = [
        p.name
        for p in APP.iterdir()
        if p.name in {"scene.json", "expected_answer.json", "scene.sealed"}
    ]
    checks["no_ground_truth_in_app"] = not leaks
    return checks


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    expected = json.loads((TESTS / "expected_answer.json").read_text())

    regression = regression_checks(expected)
    answer, error = load_answer()

    if answer is None:
        features = {check["id"]: False for check in expected["checks"]}
        reward = 0.0
        detail = error
    else:
        result = score_answer(answer, expected)
        features = result["checks"]
        reward = result["reward"]
        detail = "scored"

    if not all(regression.values()):
        reward = 0.0

    (LOGS / "reward.txt").write_text(f"{reward}\n")
    (LOGS / "rewards.json").write_text(
        json.dumps(
            {
                "reward": reward,
                "regression": regression,
                "features": features,
                "detail": detail,
                "task_id": expected["task_id"],
            },
            indent=2,
        )
        + "\n"
    )
    print(json.dumps({"reward": reward, "regression": regression, "features": features}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
