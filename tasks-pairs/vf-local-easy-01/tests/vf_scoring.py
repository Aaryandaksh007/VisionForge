"""Answer scoring shared by the Harbor verifier and the evaluation harness.

Standard library only: this file is copied into every task's ``tests/``
directory, so it must run in a bare ``python:3.12-slim`` container.

Scoring is deliberately strict about the field that carries the visual
decision and deliberately lenient about formatting (``"Component R14"`` still
counts as ``R14``).  Free-text evidence is required by the schema but is never
used to award correctness credit.
"""

from __future__ import annotations

import re
from typing import Any

REFDES_RE = re.compile(r"(?:LED|[RCLDUJX])\d{1,3}", re.IGNORECASE)


def normalise_refdes(value: Any) -> str:
    text = str(value).strip().upper().replace(" ", "")
    if "NONE" in text:
        return "NONE"
    match = REFDES_RE.search(text)
    return match.group(0).upper() if match else text


def normalise_enum(value: Any) -> str:
    return str(value).strip().lower().replace(" ", "_").replace("-", "_")


def normalise_bool(value: Any) -> str:
    text = str(value).strip().lower()
    if text in {"yes", "y", "true", "correct"}:
        return "yes"
    if text in {"no", "n", "false", "incorrect"}:
        return "no"
    return text


def normalise_int(value: Any) -> int | None:
    try:
        return int(float(str(value).strip()))
    except (TypeError, ValueError):
        return None


def iou(a: Any, b: Any) -> float:
    try:
        ax1, ay1, ax2, ay2 = [float(v) for v in a]
        bx1, by1, bx2, by2 = [float(v) for v in b]
    except (TypeError, ValueError):
        return 0.0
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    intersection = (ix2 - ix1) * (iy2 - iy1)
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - intersection
    return intersection / union if union > 0 else 0.0


def answer_correct(given: Any, want: Any, answer_type: str) -> bool:
    if answer_type == "int":
        return normalise_int(given) == int(want)
    if answer_type == "bool":
        return normalise_bool(given) == str(want).lower()
    if answer_type == "enum":
        return normalise_enum(given) == normalise_enum(want)
    return normalise_refdes(given) == normalise_refdes(want)


def score_answer(answer: Any, expected: dict[str, Any]) -> dict[str, Any]:
    """Return per-check booleans and the weighted reward for one answer."""

    checks = expected["checks"]
    features: dict[str, bool] = {}

    features["schema"] = bool(
        isinstance(answer, dict)
        and "answer" in answer
        and isinstance(answer.get("confidence", 0), (int, float))
    )
    features["evidence"] = bool(
        isinstance(answer, dict)
        and isinstance(answer.get("evidence"), str)
        and len(answer["evidence"].strip()) >= 5
    )
    features["answer"] = bool(
        isinstance(answer, dict)
        and answer_correct(answer.get("answer"), expected["expected"]["answer"], expected["answer_type"])
    )

    if "bounding_box" in expected["expected"]:
        features["bbox"] = bool(
            isinstance(answer, dict)
            and isinstance(answer.get("bounding_box"), list)
            and iou(answer["bounding_box"], expected["expected"]["bounding_box"]) >= 0.5
        )

    if "defect_type" in expected["expected"]:
        features["defect_type"] = bool(
            isinstance(answer, dict)
            and normalise_enum(answer.get("defect_type"))
            == normalise_enum(expected["expected"]["defect_type"])
        )

    total = sum(check["weight"] for check in checks)
    passed = sum(check["weight"] for check in checks if features.get(check["id"]))
    return {
        "checks": features,
        "reward": round(passed / total, 6) if total else 0.0,
        "weighted_total": total,
        "weighted_passed": passed,
    }
