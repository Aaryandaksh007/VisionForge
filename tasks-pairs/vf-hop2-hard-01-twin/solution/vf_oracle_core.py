"""Deterministic answer oracle.

The oracle is the only component allowed to turn a scene graph into a reference
answer.  It is written against plain JSON dictionaries and uses only the
standard library, so the exact same file can be copied into a Harbor task's
``solution/`` directory and executed inside the task container.

Answers are *derived*, never stored: the sealed manifest shipped with a task
contains the scene, not the answer key.
"""

from __future__ import annotations

from typing import Any

CANVAS_WIDTH = 1024
CANVAS_HEIGHT = 1024


def _rotated_size(w: int, h: int, rotation: int) -> tuple[int, int]:
    return (w, h) if rotation % 180 == 0 else (h, w)


def _body_bbox(component: dict[str, Any]) -> list[int]:
    bw, bh = _rotated_size(component["w"], component["h"], component["rotation"])
    x, y = component["x"], component["y"]
    return [x - bw // 2, y - bh // 2, x + bw // 2, y + bh // 2]


def _visible(scene: dict[str, Any]) -> list[dict[str, Any]]:
    hidden = {d["refdes"] for d in scene.get("defects", []) if d["kind"] == "missing_component"}
    return [c for c in scene["components"] if c["refdes"] not in hidden]


def _spatial(scene: dict[str, Any], refdes: str, direction: str) -> str | None:
    anchor = next((c for c in scene["components"] if c["refdes"] == refdes), None)
    if anchor is None or anchor["refdes"] in {
        d["refdes"] for d in scene.get("defects", []) if d["kind"] == "missing_component"
    }:
        return None

    candidates: list[tuple[int, dict[str, Any]]] = []
    for component in _visible(scene):
        if component["refdes"] == refdes:
            continue
        if direction == "left" and component["x"] < anchor["x"] - 20 and abs(component["y"] - anchor["y"]) <= 45:
            candidates.append((anchor["x"] - component["x"], component))
        elif direction == "right" and component["x"] > anchor["x"] + 20 and abs(component["y"] - anchor["y"]) <= 45:
            candidates.append((component["x"] - anchor["x"], component))
        elif direction == "above" and component["y"] < anchor["y"] - 20 and abs(component["x"] - anchor["x"]) <= 55:
            candidates.append((anchor["y"] - component["y"], component))
        elif direction == "below" and component["y"] > anchor["y"] + 20 and abs(component["x"] - anchor["x"]) <= 55:
            candidates.append((component["y"] - anchor["y"], component))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 12:
        return None
    return candidates[0][1]["refdes"]


def derive_answer(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute the reference answer for a task payload.

    ``payload`` has the shape::

        {"scene": {...}, "scene_b": {...} | null, "question": {...}}

    The returned dictionary always contains ``answer`` and, for localization
    questions, ``bounding_box``.
    """

    scene = payload["scene"]
    question = payload["question"]
    family = question["family"]
    params = question.get("params", {})
    defects = scene.get("defects", [])

    if family == "defect_identification":
        return {"answer": defects[0]["refdes"] if defects else "NONE"}

    if family == "defect_classification":
        refdes = params["refdes"]
        defect = next((d for d in defects if d["refdes"] == refdes), None)
        if defect is None:
            raise ValueError(f"no defect for {refdes}")
        return {"answer": defect["kind"]}

    if family == "defect_localization":
        component = next(c for c in scene["components"] if c["refdes"] == params["refdes"])
        return {"answer": component["refdes"], "bounding_box": _body_bbox(component)}

    if family == "component_counting":
        kind = params["kind"]
        return {"answer": sum(1 for c in _visible(scene) if c["kind"] == kind)}

    if family == "spatial_relation":
        answer = _spatial(scene, params["refdes"], params["direction"])
        if answer is None:
            raise ValueError("spatial relation is not uniquely answerable")
        return {"answer": answer}

    if family == "multi_hop_spatial":
        first = _spatial(scene, params["refdes"], params["first"])
        if first is None:
            raise ValueError("first hop is not uniquely answerable")
        second = _spatial(scene, first, params["second"])
        if second is None:
            raise ValueError("second hop is not uniquely answerable")
        return {"answer": second}

    if family == "reference_comparison":
        variant = payload["scene_b"]
        defect = variant["defects"][0]
        return {"answer": defect["refdes"], "defect_type": defect["kind"]}

    if family == "orientation_check":
        refdes = params["refdes"]
        component = next(c for c in scene["components"] if c["refdes"] == refdes)
        rotated = any(
            d["refdes"] == refdes and d["kind"] == "rotated_component" for d in defects
        )
        return {"answer": "no" if rotated else "yes"}

    raise ValueError(f"unknown family: {family}")
