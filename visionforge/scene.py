"""Ground-truth-first PCB scene model.

A scene is generated *before* any pixels exist.  Every question and every
reference answer in the benchmark is derived from this object, which is what
makes the answers independent of the model under test.

The scene keeps two representations of the board:

* ``components`` -- the expected ("golden") layout, including pads and
  silkscreen footprints that remain visible even when a part is missing;
* ``defects`` -- the controlled deviations from that layout that the renderer
  draws on top.

That split is what allows a question such as "which component is missing?" to
have a deterministic answer: the expected layout says R2 should be there, the
defect record says it is not, and the renderer leaves its pads behind.

Rotation is applied to the *layout*, not to the final photograph, so reference
designators stay upright and legible while the spatial arrangement of the board
changes.  This keeps rotation a test of spatial reasoning rather than of OCR.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from .config import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    DEFECT_TYPES,
    DIFFICULTY_PRESETS,
    GRID_COLS,
    GRID_MARGIN_X,
    GRID_MARGIN_Y,
    GRID_ROWS,
    KIND_SPECS,
    Difficulty,
)

BBox = tuple[int, int, int, int]

PAD_W = 16
PAD_H = 11
PAD_GAP = 9


def _rotated_size(w: int, h: int, rotation: int) -> tuple[int, int]:
    return (w, h) if rotation % 180 == 0 else (h, w)


def _rotate_point(x: int, y: int, angle: int) -> tuple[int, int]:
    """Rotate a point around the canvas centre by 0/90/180/270 degrees clockwise."""

    cx, cy = CANVAS_WIDTH / 2, CANVAS_HEIGHT / 2
    dx, dy = x - cx, y - cy
    if angle == 90:
        dx, dy = -dy, dx
    elif angle == 180:
        dx, dy = -dx, -dy
    elif angle == 270:
        dx, dy = dy, -dx
    return int(round(cx + dx)), int(round(cy + dy))


@dataclass
class Component:
    """A placed component in the expected layout."""

    refdes: str
    kind: str
    x: int
    y: int
    w: int
    h: int
    expected_rotation: int = 0
    rotation: int = 0
    extra: bool = False  # not part of the expected layout (spurious part)

    @property
    def cx(self) -> int:
        return self.x

    @property
    def cy(self) -> int:
        return self.y

    @property
    def body_size(self) -> tuple[int, int]:
        return _rotated_size(self.w, self.h, self.rotation)

    @property
    def body_bbox(self) -> BBox:
        bw, bh = self.body_size
        return (self.x - bw // 2, self.y - bh // 2, self.x + bw // 2, self.y + bh // 2)

    @property
    def expected_bbox(self) -> BBox:
        bw, bh = _rotated_size(self.w, self.h, self.expected_rotation)
        return (self.x - bw // 2, self.y - bh // 2, self.x + bw // 2, self.y + bh // 2)

    def pads(self) -> list[tuple[int, int, int, int]]:
        """Solder pads in the *expected* orientation (they never move)."""
        pins = KIND_SPECS[self.kind]["pins"]
        bw, bh = _rotated_size(self.w, self.h, self.expected_rotation)
        if pins == 4:
            dx, dy = bw // 2 + PAD_GAP, bh // 2 + PAD_GAP
            return [
                (self.x - dx - PAD_W // 2, self.y - dy - PAD_H // 2,
                 self.x - dx + PAD_W // 2, self.y - dy + PAD_H // 2),
                (self.x + dx - PAD_W // 2, self.y - dy - PAD_H // 2,
                 self.x + dx + PAD_W // 2, self.y - dy + PAD_H // 2),
                (self.x - dx - PAD_W // 2, self.y + dy - PAD_H // 2,
                 self.x - dx + PAD_W // 2, self.y + dy + PAD_H // 2),
                (self.x + dx - PAD_W // 2, self.y + dy - PAD_H // 2,
                 self.x + dx + PAD_W // 2, self.y + dy + PAD_H // 2),
            ]
        if self.expected_rotation % 180 == 0:
            dx = bw // 2 + PAD_GAP
            return [
                (self.x - dx - PAD_W // 2, self.y - PAD_H // 2,
                 self.x - dx + PAD_W // 2, self.y + PAD_H // 2),
                (self.x + dx - PAD_W // 2, self.y - PAD_H // 2,
                 self.x + dx + PAD_W // 2, self.y + PAD_H // 2),
            ]
        dy = bh // 2 + PAD_GAP
        return [
            (self.x - PAD_H // 2, self.y - dy - PAD_W // 2,
             self.x + PAD_H // 2, self.y - dy + PAD_W // 2),
            (self.x - PAD_H // 2, self.y + dy - PAD_W // 2,
             self.x + PAD_H // 2, self.y + dy + PAD_W // 2),
        ]

    def silkscreen_label_pos(self) -> tuple[int, int]:
        """Top-left pixel coordinate for the component's reference designator."""
        if not self.extra:
            pad_top = min((p[1] for p in self.pads()), default=self.expected_bbox[1])
            pin_margin = 6 if KIND_SPECS[self.kind]["pins"] == 4 else 2
            top_y = min(self.expected_bbox[1], self.body_bbox[1] - pin_margin, pad_top - 2)
        else:
            top_y = self.body_bbox[1] - 2
        return (max(4, self.x - 18), max(4, top_y - 20))

    def silkscreen_label_bbox(self) -> BBox:
        """Approximate bounding box of the rendered silkscreen reference designator."""
        lx, ly = self.silkscreen_label_pos()
        width = max(24, len(self.refdes) * 11 + 4)
        return (lx, ly, min(CANVAS_WIDTH, lx + width), min(CANVAS_HEIGHT, ly + 17))

    def to_dict(self) -> dict[str, Any]:
        return {
            "refdes": self.refdes,
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "w": self.w,
            "h": self.h,
            "expected_rotation": self.expected_rotation,
            "rotation": self.rotation,
            "extra": self.extra,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Component":
        return cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data})


@dataclass
class Defect:
    """A controlled deviation from the expected layout."""

    kind: str
    refdes: str
    bbox: BBox
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        # Canonical keys come last so defect detail can never overwrite them.
        return {**self.detail, "kind": self.kind, "refdes": self.refdes, "bbox": list(self.bbox)}


@dataclass
class Scene:
    scene_id: str
    seed: int
    difficulty: str
    width: int = CANVAS_WIDTH
    height: int = CANVAS_HEIGHT
    components: list[Component] = field(default_factory=list)
    extras: list[Component] = field(default_factory=list)
    defects: list[Defect] = field(default_factory=list)
    board_rotation: int = 0
    golden: bool = True

    def get(self, refdes: str) -> Component | None:
        for component in self.components + self.extras:
            if component.refdes == refdes:
                return component
        return None

    def defect_for(self, refdes: str) -> Defect | None:
        for defect in self.defects:
            if defect.refdes == refdes:
                return defect
        return None

    def visible_components(self) -> list[Component]:
        """Components whose body is actually drawn (missing parts excluded)."""
        hidden = {d.refdes for d in self.defects if d.kind == "missing_component"}
        return [c for c in self.components if c.refdes not in hidden]

    def defective_components(self) -> list[Component]:
        return [c for c in self.components if self.defect_for(c.refdes) is not None]

    def count_kind(self, kind: str) -> int:
        return sum(1 for c in self.visible_components() if c.kind == kind)

    def primary_defect(self) -> Defect | None:
        return self.defects[0] if self.defects else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "seed": self.seed,
            "difficulty": self.difficulty,
            "width": self.width,
            "height": self.height,
            "board_rotation": self.board_rotation,
            "golden": self.golden,
            "components": [c.to_dict() for c in self.components],
            "extras": [c.to_dict() for c in self.extras],
            "defects": [d.to_dict() for d in self.defects],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Scene":
        return cls(
            scene_id=data["scene_id"],
            seed=data["seed"],
            difficulty=data["difficulty"],
            width=data.get("width", CANVAS_WIDTH),
            height=data.get("height", CANVAS_HEIGHT),
            board_rotation=data.get("board_rotation", 0),
            golden=data.get("golden", True),
            components=[Component.from_dict(c) for c in data.get("components", [])],
            extras=[Component.from_dict(c) for c in data.get("extras", [])],
            defects=[
                Defect(
                    kind=d["kind"],
                    refdes=d["refdes"],
                    bbox=tuple(d["bbox"]),  # type: ignore[arg-type]
                    detail={k: v for k, v in d.items() if k not in {"kind", "refdes", "bbox"}},
                )
                for d in data.get("defects", [])
            ],
        )


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

DEFECT_WEIGHTS = {
    "missing_component": 3,
    "rotated_component": 3,
    "solder_bridge": 3,
    "wrong_component": 2,
    "polarity_reversed": 2,
    "shifted_component": 2,
    "extra_component": 1,
}


def _grid_cells(rng: random.Random) -> list[tuple[int, int]]:
    cell_w = (CANVAS_WIDTH - 2 * GRID_MARGIN_X) / GRID_COLS
    cell_h = (CANVAS_HEIGHT - 2 * GRID_MARGIN_Y) / GRID_ROWS
    cells: list[tuple[int, int]] = []
    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            x = int(GRID_MARGIN_X + cell_w * (col + 0.5) + rng.uniform(-5, 5))
            y = int(GRID_MARGIN_Y + cell_h * (row + 0.5) + rng.uniform(-5, 5))
            cells.append((x, y))
    rng.shuffle(cells)
    return cells


def _pick_kinds(rng: random.Random, n: int) -> list[str]:
    kinds = list(KIND_SPECS)
    weights = [KIND_SPECS[k]["weight"] for k in kinds]
    return rng.choices(kinds, weights=weights, k=n)


def clone(scene: Scene) -> Scene:
    """Deep copy so a counterfactual variant never mutates its base scene."""
    return Scene(
        scene_id=scene.scene_id,
        seed=scene.seed,
        difficulty=scene.difficulty,
        width=scene.width,
        height=scene.height,
        board_rotation=scene.board_rotation,
        golden=scene.golden,
        components=[
            Component(
                refdes=c.refdes,
                kind=c.kind,
                x=c.x,
                y=c.y,
                w=c.w,
                h=c.h,
                expected_rotation=c.expected_rotation,
                rotation=c.rotation,
                extra=c.extra,
            )
            for c in scene.components
        ],
        extras=[
            Component(
                refdes=c.refdes,
                kind=c.kind,
                x=c.x,
                y=c.y,
                w=c.w,
                h=c.h,
                expected_rotation=c.expected_rotation,
                rotation=c.rotation,
                extra=True,
            )
            for c in scene.extras
        ],
        defects=[
            Defect(kind=d.kind, refdes=d.refdes, bbox=d.bbox, detail=dict(d.detail))
            for d in scene.defects
        ],
    )


def _defect_bbox(component: Component, kind: str, detail: dict[str, Any]) -> BBox:
    """Bounding box of the visible evidence for a defect, in image coordinates."""

    if kind in {"missing_component", "rotated_component", "polarity_reversed"}:
        return component.expected_bbox if kind == "missing_component" else component.body_bbox

    if kind == "solder_bridge":
        pads = detail["pads"]
        xs = [p[0] for p in pads]
        ys = [p[1] for p in pads]
        return (min(xs) - 14, min(ys) - 14, max(xs) + 14, max(ys) + 14)

    if kind == "wrong_component":
        rw, rh = detail["replacement_size"]
        box = component.expected_bbox
        return (
            min(component.x - rw // 2, box[0]),
            min(component.y - rh // 2, box[1]),
            max(component.x + rw // 2, box[2]),
            max(component.y + rh // 2, box[3]),
        )

    if kind == "shifted_component":
        dx, dy = detail["dx"], detail["dy"]
        bw, bh = component.body_size
        return (
            component.x + dx - bw // 2,
            component.y + dy - bh // 2,
            component.x + dx + bw // 2,
            component.y + dy + bh // 2,
        )

    raise ValueError(f"unsupported defect kind: {kind}")


def _apply_defect(
    scene: Scene,
    component: Component,
    kind: str,
    rng: random.Random,
    difficulty: Difficulty,
) -> Defect:
    """Attach one defect to ``component`` and return its record."""

    scale = difficulty.defect_scale
    detail: dict[str, Any] = {}

    if kind == "rotated_component":
        component.rotation = (component.expected_rotation + rng.choice([90, 270])) % 360

    elif kind == "solder_bridge":
        others = [c for c in scene.visible_components() if c.refdes != component.refdes]
        nearest = min(others, key=lambda c: (c.cx - component.cx) ** 2 + (c.cy - component.cy) ** 2)
        best: tuple[float, tuple[int, int], tuple[int, int]] | None = None
        for pad in component.pads():
            for other_pad in nearest.pads():
                a = ((pad[0] + pad[2]) // 2, (pad[1] + pad[3]) // 2)
                b = ((other_pad[0] + other_pad[2]) // 2, (other_pad[1] + other_pad[3]) // 2)
                d2 = (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
                if best is None or d2 < best[0]:
                    best = (d2, a, b)
        assert best is not None
        detail = {"pads": [list(best[1]), list(best[2])]}

    elif kind == "wrong_component":
        replacement = rng.choice([k for k in KIND_SPECS if k != component.kind])
        rw, rh = KIND_SPECS[replacement]["size"]
        detail = {
            "replacement_kind": replacement,
            "replacement_size": [int(rw * scale), int(rh * scale)],
        }

    elif kind == "shifted_component":
        angle = rng.uniform(0, 2 * math.pi)
        distance = rng.uniform(14, 22) * max(scale, 0.8)
        detail = {"dx": int(distance * math.cos(angle)), "dy": int(distance * math.sin(angle))}

    defect = Defect(kind, component.refdes, (0, 0, 0, 0), detail)
    defect.bbox = _defect_bbox(component, kind, detail)
    scene.defects.append(defect)
    return defect


def _add_extra_component(scene: Scene, rng: random.Random) -> Defect:
    kind = rng.choice([k for k in KIND_SPECS if k != "ic"])
    w, h = KIND_SPECS[kind]["size"]
    refdes = f"X{len(scene.extras) + 1}"

    occupied = [c.body_bbox for c in scene.visible_components()]
    position: tuple[int, int] | None = None
    for _ in range(400):
        x = rng.randint(70, CANVAS_WIDTH - 70)
        y = rng.randint(70, CANVAS_HEIGHT - 70)
        box = (x - w // 2, y - h // 2, x + w // 2, y + h // 2)
        if any(
            box[0] - 12 < b[2] and b[0] < box[2] + 12 and box[1] - 12 < b[3] and b[1] < box[3] + 12
            for b in occupied
        ):
            continue
        position = (x, y)
        break
    if position is None:  # pragma: no cover - extremely unlikely on a 6x5 grid
        raise RuntimeError("could not place an extra component without overlap")

    extra = Component(refdes, kind, position[0], position[1], w, h, 0, 0, extra=True)
    scene.extras.append(extra)
    defect = Defect("extra_component", refdes, extra.body_bbox, {"component_kind": kind})
    scene.defects.append(defect)
    return defect


def generate_scene(
    seed: int,
    difficulty: str = "medium",
    *,
    golden: bool = False,
    n_defects: int | None = None,
    board_rotation: int = 0,
) -> Scene:
    """Generate a board layout and (optionally) inject controlled defects."""

    diff = DIFFICULTY_PRESETS[difficulty]
    # Seed on the full configuration so easy/medium/hard variants of the same
    # id do not share a prefix of components.
    rng = random.Random(f"{seed}:{difficulty}:{golden}:{n_defects}")

    n_components = min(diff.components, GRID_COLS * GRID_ROWS)
    cells = _grid_cells(rng)
    kinds = _pick_kinds(rng, n_components)

    counters: dict[str, int] = {}
    components: list[Component] = []
    for (x, y), kind in zip(cells, kinds):
        spec = KIND_SPECS[kind]
        prefix = spec["prefix"]
        counters[prefix] = counters.get(prefix, 0) + 1
        refdes = f"{prefix}{counters[prefix]}"
        w, h = spec["size"]
        rotation = 90 if rng.random() < 0.3 else 0
        components.append(Component(refdes, kind, x, y, w, h, rotation, rotation))

    scene = Scene(
        scene_id=f"PCB-{seed:05d}",
        seed=seed,
        difficulty=difficulty,
        components=components,
        golden=golden,
    )

    if not golden:
        wanted = diff.defects if n_defects is None else n_defects
        _inject_defects(scene, rng, wanted, diff)
        scene.golden = not scene.defects

    if board_rotation:
        rotate_scene(scene, board_rotation)
    return scene


def _inject_defects(scene: Scene, rng: random.Random, count: int, difficulty: Difficulty) -> None:
    kinds = list(DEFECT_WEIGHTS)
    weights = [DEFECT_WEIGHTS[k] for k in kinds]
    targets = rng.sample(scene.components, k=min(count, len(scene.components)))
    for component in targets:
        kind = rng.choices(kinds, weights=weights, k=1)[0]
        if kind == "extra_component":
            _add_extra_component(scene, rng)
        else:
            _apply_defect(scene, component, kind, rng, difficulty)


def mutate(scene: Scene, kind: str, refdes: str, rng: random.Random) -> Scene:
    """Return a copy of ``scene`` with exactly one additional defect.

    Used to build counterfactual pairs: the two boards share every component,
    pad and trace, and differ only by the injected defect.
    """

    variant = clone(scene)
    component = variant.get(refdes)
    if component is None:
        raise KeyError(refdes)
    difficulty = DIFFICULTY_PRESETS[variant.difficulty]
    if kind == "extra_component":
        _add_extra_component(variant, rng)
    else:
        _apply_defect(variant, component, kind, rng, difficulty)
    variant.golden = False
    variant.scene_id = f"{scene.scene_id}-B"
    return variant


def rotate_scene(scene: Scene, angle: int) -> Scene:
    """Rotate the whole layout clockwise by 0/90/180/270 degrees.

    Coordinates, body rotations, pads and defect geometry are all transformed,
    so every reference answer stays valid in the rotated image.  Text is drawn
    after rotation and therefore stays upright.
    """

    angle %= 360
    if angle == 0:
        return scene

    for component in scene.components + scene.extras:
        component.x, component.y = _rotate_point(component.x, component.y, angle)
        component.rotation = (component.rotation + angle) % 360
        component.expected_rotation = (component.expected_rotation + angle) % 360

    for defect in scene.defects:
        if defect.kind == "solder_bridge":
            defect.detail["pads"] = [list(_rotate_point(p[0], p[1], angle)) for p in defect.detail["pads"]]
        elif defect.kind == "shifted_component":
            dx, dy = defect.detail["dx"], defect.detail["dy"]
            if angle == 90:
                dx, dy = -dy, dx
            elif angle == 180:
                dx, dy = -dx, -dy
            elif angle == 270:
                dx, dy = dy, -dx
            defect.detail["dx"], defect.detail["dy"] = dx, dy
        component = scene.get(defect.refdes)
        assert component is not None
        defect.bbox = _defect_bbox(component, defect.kind, defect.detail)

    scene.board_rotation = (scene.board_rotation + angle) % 360
    return scene


# ---------------------------------------------------------------------------
# Answerability helpers (used by the question generator and the validator)
# ---------------------------------------------------------------------------

def spatial_candidates(scene: Scene, refdes: str, direction: str) -> list[tuple[int, "Component"]]:
    """Visible neighbours in ``direction``, nearest first."""

    anchor = scene.get(refdes)
    if anchor is None:
        return []
    hidden = {d.refdes for d in scene.defects if d.kind == "missing_component"}
    if anchor.refdes in hidden:
        return []

    candidates: list[tuple[int, Component]] = []
    for component in scene.visible_components():
        if component.refdes == refdes:
            continue
        if direction == "left":
            if component.cx < anchor.cx - 20 and abs(component.cy - anchor.cy) <= 45:
                candidates.append((anchor.cx - component.cx, component))
        elif direction == "right":
            if component.cx > anchor.cx + 20 and abs(component.cy - anchor.cy) <= 45:
                candidates.append((component.cx - anchor.cx, component))
        elif direction == "above":
            if component.cy < anchor.cy - 20 and abs(component.cx - anchor.cx) <= 55:
                candidates.append((anchor.cy - component.cy, component))
        elif direction == "below":
            if component.cy > anchor.cy + 20 and abs(component.cx - anchor.cx) <= 55:
                candidates.append((component.cy - anchor.cy, component))

    candidates.sort(key=lambda item: item[0])
    return candidates


def spatial_answer(scene: Scene, refdes: str, direction: str) -> str | None:
    """Unique nearest visible neighbour of ``refdes`` in ``direction``.

    Returns ``None`` when the relation is ambiguous (no candidate, or two
    candidates almost equidistant).  Ambiguous items are rejected at
    generation time, which is how the benchmark guarantees a single correct
    answer.
    """

    candidates = spatial_candidates(scene, refdes, direction)
    if not candidates:
        return None
    if len(candidates) > 1 and candidates[1][0] - candidates[0][0] < 12:
        return None
    return candidates[0][1].refdes


def neighbours(scene: Scene, refdes: str) -> dict[str, str | None]:
    return {direction: spatial_answer(scene, refdes, direction) for direction in ("left", "right", "above", "below")}


def component_bboxes_do_not_overlap(scene: Scene) -> bool:
    boxes = [c.body_bbox for c in scene.visible_components() + scene.extras]
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                return False
    return True
