"""Question construction.

Each family is a different *kind* of visual reasoning, not a different wording
of the same question:

* defect_identification -- find the faulty part (open set, includes NONE);
* defect_classification -- name the failure mode of a named part (closed set);
* defect_localization -- return a pixel bounding box for a named part;
* component_counting -- count parts of one type;
* spatial_relation -- name the unique nearest neighbour in a direction;
* reference_comparison -- diff two boards that differ by exactly one defect;
* orientation_check -- decide whether a named part is rotated.

Every family carries an explicit scoring rule, so a model earns credit only for
the field that encodes the visual decision.  Free-text explanations are
collected but never scored.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from .config import DEFECT_TYPES, KIND_LABELS, KIND_SPECS
from .oracle import derive_answer
from .scene import Scene, component_bboxes_do_not_overlap, generate_scene, mutate, rotate_scene, spatial_answer

FAMILY_CODE = {
    "defect_identification": "ident",
    "defect_classification": "class",
    "defect_localization": "local",
    "component_counting": "count",
    "spatial_relation": "spatial",
    "multi_hop_spatial": "hop2",
    "reference_comparison": "compare",
    "orientation_check": "orient",
}

ANSWER_SCHEMA = """{
  "answer": "<string or integer>",
  "bounding_box": [x1, y1, x2, y2],
  "confidence": 0.0,
  "evidence": "<one sentence>"
}"""


class Unanswerable(Exception):
    """Raised when a generated board cannot support a unique answer."""


@dataclass
class Question:
    family: str
    text: str
    answer_type: str
    expected: dict[str, Any]
    params: dict[str, Any] = field(default_factory=dict)
    options: list[str] | None = None
    weights: dict[str, float] = field(default_factory=lambda: {"answer": 1.0})
    two_boards: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "text": self.text,
            "answer_type": self.answer_type,
            "expected": self.expected,
            "params": self.params,
            "options": self.options,
            "weights": self.weights,
            "two_boards": self.two_boards,
        }


@dataclass
class TaskSpec:
    task_id: str
    family: str
    difficulty: str
    seed: int
    scene: Scene
    scene_b: Scene | None
    question: Question

    @property
    def images(self) -> list[str]:
        names = ["board.png"] if self.scene_b is None else ["board_a.png", "board_b.png"]
        return names

    def payload(self) -> dict[str, Any]:
        return {
            "scene": self.scene.to_dict(),
            "scene_b": self.scene_b.to_dict() if self.scene_b else None,
            "question": {
                "family": self.question.family,
                "params": self.question.params,
            },
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "family": self.family,
            "difficulty": self.difficulty,
            "seed": self.seed,
            "question": self.question.to_dict(),
            "images": self.images,
            "scene": self.scene.to_dict(),
            "scene_b": self.scene_b.to_dict() if self.scene_b else None,
        }


def _question_text(family: str, params: dict[str, Any], options: list[str] | None) -> str:
    if family == "defect_identification":
        return (
            "Inspect the board and identify the defective component. "
            "Answer with its reference designator (for example R14). "
            "If the board has no defect, answer NONE."
        )
    if family == "defect_classification":
        return (
            f"Component {params['refdes']} on this board is defective. "
            "Classify the defect. Choose exactly one value from: " + ", ".join(options or []) + "."
        )
    if family == "defect_localization":
        return (
            f"Locate component {params['refdes']}. Return its bounding box as "
            "[x1, y1, x2, y2] in image pixel coordinates, where (x1, y1) is the "
            "top-left corner and (x2, y2) is the bottom-right corner."
        )
    if family == "component_counting":
        label = KIND_LABELS[params["kind"]]
        return f"How many {label} components are visible on this board? Answer with an integer."
    if family == "spatial_relation":
        return (
            f"Which component is immediately {params['direction']} of component "
            f"{params['refdes']}? Answer with its reference designator."
        )
    if family == "multi_hop_spatial":
        return (
            f"Which component is immediately {params['second']} of the component "
            f"that is immediately {params['first']} of component {params['refdes']}? "
            "Answer with its reference designator."
        )
    if family == "reference_comparison":
        return (
            "Board A is the reference. Board B is the same design with exactly one "
            "manufacturing defect. Identify which component differs between the two "
            "boards, and classify the defect."
        )
    if family == "orientation_check":
        return (
            f"Is component {params['refdes']} oriented correctly relative to its "
            "silkscreen footprint? Answer yes or no."
        )
    raise ValueError(family)


def _weights(family: str) -> dict[str, float]:
    if family == "defect_localization":
        return {"bounding_box": 0.8, "answer": 0.2}
    if family == "reference_comparison":
        return {"answer": 0.7, "defect_type": 0.3}
    return {"answer": 1.0}


def _answer_type(family: str) -> str:
    return {
        "defect_identification": "refdes",
        "defect_classification": "enum",
        "defect_localization": "bbox",
        "component_counting": "int",
        "spatial_relation": "refdes",
        "multi_hop_spatial": "refdes",
        "reference_comparison": "compare",
        "orientation_check": "bool",
    }[family]


def _finish(
    family: str,
    difficulty: str,
    seed: int,
    scene: Scene,
    scene_b: Scene | None,
    params: dict[str, Any],
    options: list[str] | None = None,
) -> TaskSpec:
    question = Question(
        family=family,
        text=_question_text(family, params, options),
        answer_type=_answer_type(family),
        expected={},
        params=params,
        options=options,
        weights=_weights(family),
        two_boards=scene_b is not None,
    )
    spec = TaskSpec(
        task_id=f"vf-{FAMILY_CODE[family]}-{difficulty}-{seed:05d}",
        family=family,
        difficulty=difficulty,
        seed=seed,
        scene=scene,
        scene_b=scene_b,
        question=question,
    )
    question.expected = derive_answer(spec.payload())
    return spec


def _try_build(family: str, difficulty: str, seed: str, force_golden: bool | None = None) -> TaskSpec:
    rng = random.Random(f"{seed}:{family}:{difficulty}")

    if family == "defect_identification":
        golden = rng.random() < 0.30
        scene = generate_scene(seed, difficulty, golden=golden, n_defects=1 if not golden else 0)
        return _finish(family, difficulty, seed, scene, None, {})

    if family == "defect_classification":
        scene = generate_scene(seed, difficulty, golden=False, n_defects=1)
        defect = scene.defects[0]
        return _finish(family, difficulty, seed, scene, None, {"refdes": defect.refdes}, list(DEFECT_TYPES))

    if family == "defect_localization":
        scene = generate_scene(seed, difficulty, golden=True)
        candidates = [c for c in scene.components if _bbox_inside(c.body_bbox, margin=8)]
        if not candidates:
            raise Unanswerable("no localizable component")
        component = rng.choice(candidates)
        return _finish(family, difficulty, seed, scene, None, {"refdes": component.refdes})

    if family == "component_counting":
        scene = generate_scene(seed, difficulty, golden=True)
        counts = {kind: scene.count_kind(kind) for kind in KIND_SPECS}
        usable = [k for k, n in counts.items() if 2 <= n <= 8]
        if not usable:
            raise Unanswerable("no countable kind")
        kind = rng.choice(usable)
        return _finish(family, difficulty, seed, scene, None, {"kind": kind})

    if family == "spatial_relation":
        scene = generate_scene(seed, difficulty, golden=True)
        combos = [(c.refdes, d) for c in scene.components for d in ("left", "right", "above", "below")]
        rng.shuffle(combos)
        for refdes, direction in combos:
            if spatial_answer(scene, refdes, direction) is not None:
                return _finish(family, difficulty, seed, scene, None, {"refdes": refdes, "direction": direction})
        raise Unanswerable("no unique spatial relation")

    if family == "multi_hop_spatial":
        scene = generate_scene(seed, difficulty, golden=True)
        combos = [
            (c.refdes, d1, d2)
            for c in scene.components
            for d1 in ("left", "right", "above", "below")
            for d2 in ("left", "right", "above", "below")
        ]
        rng.shuffle(combos)
        opposite = {"left": "right", "right": "left", "above": "below", "below": "above"}
        for refdes, first, second in combos:
            if opposite[first] == second:
                continue
            hop_one = spatial_answer(scene, refdes, first)
            if hop_one is None:
                continue
            hop_two = spatial_answer(scene, hop_one, second)
            if hop_two is None or hop_two == refdes:
                continue
            return _finish(
                family,
                difficulty,
                seed,
                scene,
                None,
                {"refdes": refdes, "first": first, "second": second},
            )
        raise Unanswerable("no unique two-hop relation")

    if family == "reference_comparison":
        base = generate_scene(seed, difficulty, golden=True)
        kinds = [k for k in DEFECT_TYPES if k != "extra_component"]
        rng.shuffle(kinds)
        for kind in kinds:
            component = rng.choice(base.components)
            variant = mutate(base, kind, component.refdes, rng)
            if component_bboxes_do_not_overlap(variant):
                return _finish(
                    family,
                    difficulty,
                    seed,
                    base,
                    variant,
                    {"refdes": component.refdes, "defect_kind": kind},
                )
        raise Unanswerable("no clean counterfactual pair")

    if family == "orientation_check":
        # Balanced classes: a text-only model must not be able to win by
        # always answering "no".
        golden = force_golden if force_golden is not None else rng.random() < 0.50
        scene = generate_scene(seed, difficulty, golden=True)
        component = rng.choice(scene.components)
        if not golden:
            scene = mutate(scene, "rotated_component", component.refdes, rng)
        return _finish(family, difficulty, seed, scene, None, {"refdes": component.refdes})

    raise ValueError(family)


def _bbox_inside(bbox: tuple[int, int, int, int], margin: int = 0) -> bool:
    return bbox[0] >= margin and bbox[1] >= margin and bbox[2] <= 1024 - margin and bbox[3] <= 1024 - margin


def build_task(
    family: str,
    difficulty: str,
    seed: int,
    *,
    attempts: int = 60,
    rotation: int = 0,
    force_golden: bool | None = None,
) -> TaskSpec:
    """Build an answerable task, retrying with derived seeds when necessary."""

    last: Exception | None = None
    for attempt in range(attempts):
        derived = seed + attempt * 1009
        try:
            spec = _try_build(family, difficulty, derived, force_golden=force_golden)
            if rotation:
                rotate_scene(spec.scene, rotation)
                if spec.scene_b is not None:
                    rotate_scene(spec.scene_b, rotation)
                # Answers are re-derived in the rotated frame.
                spec.question.expected = derive_answer(spec.payload())
            spec.task_id = f"vf-{FAMILY_CODE[family]}-{difficulty}-{seed:05d}"
            spec.seed = seed
            return spec
        except (Unanswerable, ValueError, RuntimeError) as exc:  # pragma: no cover - defensive
            last = exc
    raise RuntimeError(f"could not build {family}/{difficulty} from seed {seed}: {last}")
