"""Minimal-pair twins.

For every task the factory can emit a twin board that differs by one controlled
visual change while the question text stays byte-identical.  The ground-truth
answer must flip; if a perturbation does not flip it, the twin is rejected.

Twins are what make shortcut detection possible.  A model that answers the
original correctly but the twin incorrectly is not reading the pixels the
question depends on: it is exploiting a prior.  Pair consistency (both twins
correct) is therefore reported next to raw accuracy.
"""

from __future__ import annotations

import random
from dataclasses import replace

from .config import DEFECT_TYPES, DIFFICULTY_PRESETS, KIND_SPECS
from .oracle import derive_answer
from .questions import Question, TaskSpec
from .scene import (
    Component,
    _add_extra_component,
    _apply_defect,
    clone,
    component_bboxes_do_not_overlap,
    spatial_answer,
    spatial_candidates,
)

CANVAS = 1024


def _in_bounds(bbox, margin: int = 6) -> bool:
    return bbox[0] >= margin and bbox[1] >= margin and bbox[2] <= CANVAS - margin and bbox[3] <= CANVAS - margin


def _label_free(scene, candidate: Component) -> bool:
    lbox = candidate.silkscreen_label_bbox()
    cbox = candidate.body_bbox
    for other in scene.visible_components() + scene.extras:
        obox = other.body_bbox
        olbox = other.silkscreen_label_bbox()
        # New label vs existing body, existing label vs new body, new label vs existing label
        if lbox[0] < obox[2] and obox[0] < lbox[2] and lbox[1] < obox[3] and obox[1] < lbox[3]:
            return False
        if olbox[0] < cbox[2] and cbox[0] < olbox[2] and olbox[1] < cbox[3] and cbox[1] < olbox[3]:
            return False
        if lbox[0] < olbox[2] and olbox[0] < lbox[2] and lbox[1] < olbox[3] and olbox[1] < lbox[3]:
            return False
    return True


def _free_position(scene, width: int, height: int, rng: random.Random, refdes: str = "C99", kind: str = "capacitor") -> tuple[int, int] | None:
    occupied = [c.body_bbox for c in scene.visible_components() + scene.extras]
    for _ in range(300):
        x = rng.randint(70, CANVAS - 70)
        y = rng.randint(70, CANVAS - 70)
        box = (x - width // 2, y - height // 2, x + width // 2, y + height // 2)
        if any(
            box[0] - 14 < b[2] and b[0] < box[2] + 14 and box[1] - 14 < b[3] and b[1] < box[3] + 14
            for b in occupied
        ):
            continue
        probe = Component(refdes, kind, x, y, width, height, 0, 0)
        if not _label_free(scene, probe):
            continue
        return x, y
    return None


def _retarget_defect(spec: TaskSpec, rng: random.Random):
    """Move the defect to a different component (identification twins)."""

    difficulty = DIFFICULTY_PRESETS[spec.difficulty]
    variant = clone(spec.scene)
    variant.defects.clear()
    variant.extras.clear()
    for comp in variant.components:
        comp.rotation = comp.expected_rotation
    original = spec.question.expected["answer"]
    targets = [c for c in variant.components if c.refdes != original]
    rng.shuffle(targets)
    for component in targets:
        kind = rng.choice(list(DEFECT_TYPES))
        if kind == "extra_component":
            _add_extra_component(variant, rng)
        else:
            _apply_defect(variant, component, kind, rng, difficulty)
        if variant.defects:
            return variant, None
    return None


def _change_defect_kind(spec: TaskSpec, rng: random.Random):
    """Keep the component, change the failure mode (classification twins)."""

    difficulty = DIFFICULTY_PRESETS[spec.difficulty]
    refdes = spec.question.params["refdes"]
    original = spec.question.expected["answer"]
    variant = clone(spec.scene)
    variant.defects.clear()
    variant.extras.clear()
    for comp in variant.components:
        comp.rotation = comp.expected_rotation
    component = variant.get(refdes)
    assert component is not None
    component.rotation = component.expected_rotation
    kinds = [k for k in DEFECT_TYPES if k != original]
    rng.shuffle(kinds)
    for kind in kinds:
        if kind == "extra_component":
            continue
        _apply_defect(variant, component, kind, rng, difficulty)
        return variant, None
    return None


def _shift_component(spec: TaskSpec, rng: random.Random):
    """Shift the queried part so its bounding box changes (localization twins)."""

    refdes = spec.question.params["refdes"]
    variant = clone(spec.scene)
    component = variant.get(refdes)
    assert component is not None
    for dx, dy in ((34, 0), (-34, 0), (0, 34), (0, -34), (28, 22), (-28, -22)):
        moved = clone(variant)
        target = moved.get(refdes)
        assert target is not None
        target.x += dx
        target.y += dy
        if _in_bounds(target.body_bbox) and component_bboxes_do_not_overlap(moved):
            return moved, None
    return None


def _change_count(spec: TaskSpec, rng: random.Random):
    """Add one part of the counted kind (counting twins)."""

    kind = spec.question.params["kind"]
    variant = clone(spec.scene)
    prefix = KIND_SPECS[kind]["prefix"]
    numbers = [int(c.refdes[len(prefix):]) for c in variant.components if c.refdes.startswith(prefix) and c.refdes[len(prefix):].isdigit()]
    refdes = f"{prefix}{(max(numbers) if numbers else 0) + 1}"
    w, h = KIND_SPECS[kind]["size"]
    position = _free_position(variant, w, h, rng, refdes=refdes, kind=kind)
    if position is None:
        return None
    variant.components.append(
        Component(refdes, kind, position[0], position[1], w, h, 0, 0)
    )
    return variant, None


def _answer_for(spec: TaskSpec, scene) -> dict:
    """Recompute the reference answer for a candidate scene."""

    payload = {
        "scene": scene.to_dict(),
        "scene_b": spec.scene_b.to_dict() if spec.scene_b else None,
        "question": {"family": spec.family, "params": spec.question.params},
    }
    return derive_answer(payload)


def _move_answer(spec: TaskSpec, rng: random.Random):
    """Move the current answer so a different neighbour becomes the answer."""

    params = spec.question.params
    answer = spec.question.expected["answer"]
    variant = clone(spec.scene)
    component = variant.get(answer)
    if component is None:
        return None
    anchor = variant.get(params["refdes"])
    assert anchor is not None
    dx = 48 if component.x >= anchor.x else -48
    dy = 48 if component.y >= anchor.y else -48
    for shift in ((dx, 0), (0, dy), (dx, dy), (int(dx * 1.6), 0), (0, int(dy * 1.6))):
        moved = clone(variant)
        target = moved.get(answer)
        assert target is not None
        target.x += shift[0]
        target.y += shift[1]
        if not _in_bounds(target.body_bbox) or not component_bboxes_do_not_overlap(moved):
            continue
        try:
            if _answer_for(spec, moved) != spec.question.expected:
                return moved, None
        except ValueError:
            continue
    return None


def _move_anchor(spec: TaskSpec, rng: random.Random):
    """Shift the named anchor so a different neighbour becomes nearest."""

    refdes = spec.question.params["refdes"]
    for dx, dy in ((44, 0), (-44, 0), (0, 44), (0, -44), (64, 40), (-64, -40), (40, -64)):
        moved = clone(spec.scene)
        anchor = moved.get(refdes)
        assert anchor is not None
        anchor.x += dx
        anchor.y += dy
        if not _in_bounds(anchor.body_bbox) or not component_bboxes_do_not_overlap(moved):
            continue
        try:
            if _answer_for(spec, moved) != spec.question.expected:
                return moved, None
        except ValueError:
            continue
    return None


def _move_first_hop(spec: TaskSpec, rng: random.Random):
    """Move the intermediate part of a two-hop chain."""

    params = spec.question.params
    first = params.get("first")
    if first is None:
        return None
    # Recompute the first hop on the original scene to find the intermediate part.
    from .scene import spatial_answer

    intermediate = spatial_answer(spec.scene, params["refdes"], first)
    if intermediate is None:
        return None
    variant = clone(spec.scene)
    component = variant.get(intermediate)
    assert component is not None
    for dx, dy in ((90, 0), (-90, 0), (0, 90), (0, -90)):
        moved = clone(variant)
        target = moved.get(intermediate)
        assert target is not None
        target.x += dx
        target.y += dy
        if _in_bounds(target.body_bbox) and component_bboxes_do_not_overlap(moved):
            return moved, None
    return None


def _retarget_comparison(spec: TaskSpec, rng: random.Random):
    """Make a different component the one that differs (comparison twins)."""

    difficulty = DIFFICULTY_PRESETS[spec.difficulty]
    base = clone(spec.scene)
    original = spec.question.expected["answer"]
    components = [c for c in base.components if c.refdes != original]
    rng.shuffle(components)
    kinds = [k for k in DEFECT_TYPES if k != "extra_component"]
    for component in components:
        for kind in kinds:
            variant = clone(base)
            target = variant.get(component.refdes)
            assert target is not None
            _apply_defect(variant, target, kind, rng, difficulty)
            if component_bboxes_do_not_overlap(variant):
                return base, variant
    return None


def _toggle_orientation(spec: TaskSpec, rng: random.Random):
    """Rotate or un-rotate the queried part (orientation twins)."""

    difficulty = DIFFICULTY_PRESETS[spec.difficulty]
    refdes = spec.question.params["refdes"]
    variant = clone(spec.scene)
    variant.defects.clear()
    component = variant.get(refdes)
    assert component is not None
    component.rotation = component.expected_rotation
    if spec.question.expected["answer"] == "no":
        return variant, None
    _apply_defect(variant, component, "rotated_component", rng, difficulty)
    return variant, None


def _swap_with_runner_up(spec: TaskSpec, rng: random.Random):
    """Swap the current answer with the runner-up (spatial twins)."""

    params = spec.question.params
    candidates = spatial_candidates(spec.scene, params["refdes"], params["direction"])
    if len(candidates) < 2:
        return None
    first, second = candidates[0][1], candidates[1][1]
    if first.refdes != spec.question.expected["answer"]:
        return None
    variant = clone(spec.scene)
    a = variant.get(first.refdes)
    b = variant.get(second.refdes)
    assert a is not None and b is not None
    a.x, a.y, b.x, b.y = b.x, b.y, a.x, a.y
    if not component_bboxes_do_not_overlap(variant):
        return None
    return variant, None


def _swap_second_hop(spec: TaskSpec, rng: random.Random):
    """Swap the final hop's answer with its runner-up (two-hop twins)."""

    params = spec.question.params
    intermediate = spatial_answer(spec.scene, params["refdes"], params["first"])
    if intermediate is None:
        return None
    candidates = spatial_candidates(spec.scene, intermediate, params["second"])
    if len(candidates) < 2:
        return None
    first, second = candidates[0][1], candidates[1][1]
    variant = clone(spec.scene)
    a = variant.get(first.refdes)
    b = variant.get(second.refdes)
    assert a is not None and b is not None
    a.x, a.y, b.x, b.y = b.x, b.y, a.x, a.y
    if not component_bboxes_do_not_overlap(variant):
        return None
    return variant, None


def _insert_closer(spec: TaskSpec, rng: random.Random, anchor_ref: str, direction: str, answer_ref: str):
    """Insert a new part between the anchor and the current answer.

    The new part is closer to the anchor along the queried direction, so it
    becomes the nearest neighbour and the reference answer flips.  One extra
    part is a small visual change, but it is exactly the change the question is
    about.
    """

    anchor = spec.scene.get(anchor_ref)
    answer = spec.scene.get(answer_ref)
    if anchor is None or answer is None:
        return None
    variant = clone(spec.scene)
    kind = rng.choice([k for k in KIND_SPECS if k != "ic"])
    w, h = KIND_SPECS[kind]["size"]
    for fraction in (0.45, 0.55, 0.35):
        x = int(anchor.x + (answer.x - anchor.x) * fraction)
        y = int(anchor.y + (answer.y - anchor.y) * fraction)
        for jitter in (0, 12, -12):
            px, py = x + jitter, y
            box = (px - w // 2, py - h // 2, px + w // 2, py + h // 2)
            occupied = [c.body_bbox for c in variant.visible_components() + variant.extras]
            if any(box[0] - 12 < b[2] and b[0] < box[2] + 12 and box[1] - 12 < b[3] and b[1] < box[3] + 12 for b in occupied):
                continue
            if not _in_bounds(box):
                continue
            prefix = KIND_SPECS[kind]["prefix"]
            numbers = [int(c.refdes[len(prefix):]) for c in variant.components if c.refdes.startswith(prefix) and c.refdes[len(prefix):].isdigit()]
            refdes = f"{prefix}{(max(numbers) if numbers else 0) + 1}"
            variant.components.append(Component(refdes, kind, px, py, w, h, 0, 0))
            try:
                if _answer_for(spec, variant) != spec.question.expected:
                    return variant, None
            except ValueError:
                continue
            variant.components.pop()
    return None


def _insert_for_spatial(spec: TaskSpec, rng: random.Random):
    params = spec.question.params
    return _insert_closer(spec, rng, params["refdes"], params["direction"], spec.question.expected["answer"])


def _insert_for_second_hop(spec: TaskSpec, rng: random.Random):
    params = spec.question.params
    intermediate = spatial_answer(spec.scene, params["refdes"], params["first"])
    if intermediate is None:
        return None
    return _insert_closer(spec, rng, intermediate, params["second"], spec.question.expected["answer"])


STRATEGIES = {
    "defect_identification": [_retarget_defect],
    "defect_classification": [_change_defect_kind],
    "defect_localization": [_shift_component],
    "component_counting": [_change_count],
    "spatial_relation": [_swap_with_runner_up, _insert_for_spatial, _move_answer, _move_anchor],
    "multi_hop_spatial": [_swap_second_hop, _insert_for_second_hop, _move_first_hop, _move_anchor],
    "reference_comparison": [_retarget_comparison],
    "orientation_check": [_toggle_orientation],
}


def build_twin(spec: TaskSpec, seed: int) -> TaskSpec | None:
    """Return a twin whose answer differs while the question text is identical."""

    rng = random.Random(seed)
    for strategy in STRATEGIES[spec.family]:
        result = strategy(spec, rng)
        if result is None:
            continue
        scene, scene_b = result
        question = replace(
            spec.question,
            expected={},
            text=spec.question.text,
            params=dict(spec.question.params),
        )
        candidate = TaskSpec(
            task_id=f"{spec.task_id}-twin",
            family=spec.family,
            difficulty=spec.difficulty,
            seed=seed,
            scene=scene,
            scene_b=scene_b,
            question=question,
        )
        try:
            candidate.question.expected = derive_answer(candidate.payload())
        except ValueError:
            # The perturbation made the relation ambiguous; try the next one.
            continue
        if candidate.question.expected == spec.question.expected:
            continue
        if not component_bboxes_do_not_overlap(scene):
            continue
        return candidate
    return None
