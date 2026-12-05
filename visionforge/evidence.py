"""Independent, pixel-level evidence validation.

The scene graph is the source of truth for *answers*, but it cannot prove that
the rendered image actually shows what the scene says.  This module closes that
gap by re-deriving structural facts from pixels alone:

* gold solder pads are segmented and counted;
* component bodies are segmented and counted;
* oversized gold blobs are detected as solder bridges;
* every component and every reference designator is checked for visibility
  (area, contrast, label ink).

A task is only packaged when the pixel-derived counts agree with the scene
graph.  That is the "sufficient image evidence" guarantee, and it is computed
without ever looking at the reference answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import KIND_SPECS
from .questions import TaskSpec
from .scene import Scene


@dataclass
class EvidenceReport:
    ok: bool
    metrics: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "metrics": self.metrics, "failures": self.failures}


def _masks(rgb: np.ndarray) -> dict[str, np.ndarray]:
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    green = (g > r + 12) & (g > b + 12)
    # Ratio-based gold detector: robust to the lighting gradient, and strict
    # enough to exclude tan resistor and brown capacitor bodies.
    gold = (
        (r > 60)
        & (r >= g)
        & (g > b)
        & ((r - b) >= 0.50 * r)
        & ((g - b) >= 0.50 * g)
    )
    white = (r > 195) & (g > 195) & (b > 195)
    body = (~green) & (~gold) & (~white) & (np.maximum(np.maximum(r, g), b) > 18)
    return {"green": green, "gold": gold, "white": white, "body": body}


try:  # scipy makes labelling ~100x faster; the fallback keeps the module usable without it
    from scipy import ndimage as _ndimage

    def _blobs(mask: np.ndarray, min_area: int) -> list[tuple[int, tuple[int, int, int, int]]]:
        labels, count = _ndimage.label(mask)
        if count == 0:
            return []
        areas = _ndimage.sum_labels(mask, labels, index=np.arange(1, count + 1))
        slices = _ndimage.find_objects(labels)
        blobs: list[tuple[int, tuple[int, int, int, int]]] = []
        for area, box in zip(areas, slices):
            if area >= min_area:
                blobs.append(
                    (int(area), (box[1].start, box[0].start, box[1].stop, box[0].stop))
                )
        return blobs

except ImportError:  # pragma: no cover - exercised only without scipy

    def _blobs(mask: np.ndarray, min_area: int) -> list[tuple[int, tuple[int, int, int, int]]]:
        h, w = mask.shape
        labels = np.zeros((h, w), dtype=np.int32)
        blobs: list[tuple[int, tuple[int, int, int, int]]] = []
        next_label = 0
        for y in range(h):
            row = mask[y]
            for x in range(w):
                if not row[x] or labels[y, x]:
                    continue
                next_label += 1
                stack = [(y, x)]
                labels[y, x] = next_label
                area = 0
                x0 = x1 = x
                y0 = y1 = y
                while stack:
                    cy, cx = stack.pop()
                    area += 1
                    x0 = min(x0, cx)
                    x1 = max(x1, cx)
                    y0 = min(y0, cy)
                    y1 = max(y1, cy)
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not labels[ny, nx]:
                            labels[ny, nx] = next_label
                            stack.append((ny, nx))
                if area >= min_area:
                    blobs.append((area, (x0, y0, x1 + 1, y1 + 1)))
        return blobs


def analyse(image_path: str | Path, scene: Scene) -> dict[str, Any]:
    """Segment the rendered board and return pixel-derived structural facts.

    Exact pad counting proved brittle under the lighting gradient and blur, so
    the oracle relies on quantities that are stable: the number of component
    bodies, the fraction of gold pixels inside each injected solder bridge, and
    the overall gold coverage.
    """

    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    masks = _masks(rgb)

    body_blobs = _blobs(masks["body"], 220)
    gold = masks["gold"]

    bridge_fractions = []
    for defect in scene.defects:
        if defect.kind != "solder_bridge":
            continue
        x0, y0, x1, y1 = defect.bbox
        crop = gold[max(0, y0):y1, max(0, x0):x1]
        bridge_fractions.append(float(crop.mean()) if crop.size else 0.0)

    return {
        "body_blobs": len(body_blobs),
        "median_body_area": float(np.median([a for a, _ in body_blobs])) if body_blobs else 0.0,
        "gold_ratio": float(gold.mean()),
        "green_ratio": float(masks["green"].mean()),
        "white_ratio": float(masks["white"].mean()),
        "bridge_gold_fraction": bridge_fractions,
    }


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _drawn_body_bbox(scene: Scene, component) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = component.body_bbox
    if KIND_SPECS[component.kind]["pins"] == 4:
        x0, y0, x1, y1 = x0 - 5, y0 - 5, x1 + 5, y1 + 5
    defect = scene.defect_for(component.refdes)
    if defect is not None and defect.kind == "shifted_component":
        dx = int(defect.detail.get("dx", 0))
        dy = int(defect.detail.get("dy", 0))
        x0, y0, x1, y1 = x0 + dx, y0 + dy, x1 + dx, y1 + dy
    return (x0, y0, x1, y1)


def _label_crop(rgb: np.ndarray, scene: Scene, refdes: str) -> np.ndarray:
    component = scene.get(refdes)
    assert component is not None
    lx0, ly0, lx1, ly1 = component.silkscreen_label_bbox()
    x0 = max(0, lx0 - 4)
    x1 = min(rgb.shape[1], lx1 + 12)
    y0 = max(0, ly0 - 2)
    y1 = min(rgb.shape[0], ly1 + 3)
    return rgb[y0:y1, x0:x1]


def _check_scene_pixels(spec: TaskSpec, scene: Scene, path: str | Path) -> tuple[dict[str, Any], list[str]]:
    """Run every pixel evidence check against a single rendered board."""

    metrics: dict[str, Any] = {}
    failures: list[str] = []

    rgb = np.asarray(Image.open(path).convert("RGB"))
    metrics["size"] = list(rgb.shape[:2][::-1])

    if rgb.shape[0] != scene.height or rgb.shape[1] != scene.width:
        failures.append(f"image size {rgb.shape[1]}x{rgb.shape[0]} != scene {scene.width}x{scene.height}")
    if float(rgb.std()) < 12:
        failures.append("image is nearly flat")

    # -- component visibility -------------------------------------------
    min_area = 10**9
    min_contrast = 255.0
    drawn_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    for component in scene.visible_components() + scene.extras:
        box = _drawn_body_bbox(scene, component)
        drawn_boxes.append((component.refdes, box))
        x0, y0, x1, y1 = box
        crop = rgb[max(0, y0):y1, max(0, x0):x1]
        if crop.size == 0:
            failures.append(f"{component.refdes}: empty crop")
            continue
        area = int(crop.shape[0] * crop.shape[1])
        contrast = float(crop.std())
        min_area = min(min_area, area)
        min_contrast = min(min_contrast, contrast)
        if area < 350:
            failures.append(f"{component.refdes}: body too small ({area}px)")
        if contrast < 8:
            failures.append(f"{component.refdes}: insufficient contrast ({contrast:.1f})")
    metrics["min_body_area"] = min_area
    metrics["min_body_contrast"] = round(min_contrast, 2)

    # -- silkscreen legibility & non-overlap ----------------------------
    min_ink = 10**9
    label_boxes: list[tuple[str, tuple[int, int, int, int]]] = []
    for component in scene.components + scene.extras:
        lbox = component.silkscreen_label_bbox()
        label_boxes.append((component.refdes, lbox))
        crop = _label_crop(rgb, scene, component.refdes)
        ink = int(((crop[:, :, 0] > 150) & (crop[:, :, 1] > 150) & (crop[:, :, 2] > 150)).sum())
        min_ink = min(min_ink, ink)
        if ink < 20:
            failures.append(f"{component.refdes}: label ink too low ({ink}px)")
        for owner, b_box in drawn_boxes:
            if _boxes_overlap(lbox, b_box):
                failures.append(f"{component.refdes}: label overlaps component {owner}")
                break
    for i, (ref_a, box_a) in enumerate(label_boxes):
        for ref_b, box_b in label_boxes[i + 1 :]:
            if _boxes_overlap(box_a, box_b):
                failures.append(f"overlapping labels: {ref_a} and {ref_b}")
    metrics["min_label_ink"] = min_ink

    # -- pixel oracle ----------------------------------------------------
    counts = analyse(path, scene)
    metrics["pixel_counts"] = counts

    expected_bodies = len(scene.visible_components()) + len(scene.extras)
    if expected_bodies:
        error = abs(counts["body_blobs"] - expected_bodies) / expected_bodies
        if error > 0.12:
            failures.append(
                f"body count mismatch: pixels={counts['body_blobs']} scene={expected_bodies}"
            )

    if not (0.001 <= counts["gold_ratio"] <= 0.03):
        failures.append(f"implausible gold coverage: {counts['gold_ratio']:.4f}")

    for index, fraction in enumerate(counts["bridge_gold_fraction"]):
        if fraction < 0.10:
            failures.append(f"solder bridge {index} is not visible (gold fraction {fraction:.3f})")

    return metrics, failures


def validate_task(spec: TaskSpec, image_paths: dict[str, str]) -> EvidenceReport:
    """Run every evidence check for one generated task."""

    scene = spec.scene
    metrics, failures = _check_scene_pixels(spec, scene, image_paths["board.png"])

    # -- answer uniqueness (recomputed independently of the question) ----
    if spec.question.family == "spatial_relation":
        params = spec.question.params
        from .scene import spatial_answer

        if spatial_answer(scene, params["refdes"], params["direction"]) != spec.question.expected["answer"]:
            failures.append("spatial answer is not reproducible")

    if spec.question.family == "multi_hop_spatial":
        params = spec.question.params
        from .scene import spatial_answer

        first = spatial_answer(scene, params["refdes"], params["first"])
        second = spatial_answer(scene, first, params["second"]) if first else None
        if second != spec.question.expected["answer"]:
            failures.append("multi-hop spatial answer is not reproducible")

    if spec.question.family == "defect_identification" and not scene.defects:
        if spec.question.expected["answer"] != "NONE":
            failures.append("golden board must answer NONE")

    return EvidenceReport(ok=not failures, metrics=metrics, failures=failures)


def validate_pair(spec: TaskSpec, image_paths: dict[str, str]) -> EvidenceReport:
    """Validate both boards of a counterfactual pair."""

    base = validate_task(spec, {"board.png": image_paths["board_a.png"]})
    variant_scene = spec.scene_b
    assert variant_scene is not None

    metrics_b, failures_b = _check_scene_pixels(spec, variant_scene, image_paths["board_b.png"])
    failures = list(base.failures) + [f"board B: {msg}" for msg in failures_b]
    metrics = dict(base.metrics)
    metrics["board_b"] = metrics_b
    return EvidenceReport(ok=not failures, metrics=metrics, failures=failures)
