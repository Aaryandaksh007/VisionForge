"""Static configuration for the VisionForge QA task factory.

Everything that influences task difficulty or rendering lives here so that a
generated task can be reproduced from (seed, family, difficulty) alone.
"""

from __future__ import annotations

from dataclasses import dataclass

CANVAS_WIDTH = 1024
CANVAS_HEIGHT = 1024

# 7 x 4 placement grid keeps components separated, which is what makes
# "immediately left of X" questions well defined.
GRID_COLS = 6
GRID_ROWS = 5
GRID_MARGIN_X = 46
GRID_MARGIN_Y = 54

# Solder mask / copper palette (RGB).
MASK_GREEN = (12, 92, 58)
MASK_DARK = (8, 66, 42)
POUR_GREEN = (20, 112, 70)
TRACE_GREEN = (52, 146, 104)
GOLD = (214, 176, 64)
GOLD_DARK = (150, 116, 28)
SILK_WHITE = (236, 240, 236)
SILK_SHADOW = (10, 40, 26)

DEFECT_TYPES = (
    "missing_component",
    "rotated_component",
    "solder_bridge",
    "wrong_component",
    "polarity_reversed",
    "shifted_component",
    "extra_component",
)

KIND_SPECS: dict[str, dict] = {
    # kind: footprint (w, h), body colour, pin count, refdes prefix, weight
    "resistor": {"size": (62, 26), "color": (198, 178, 128), "pins": 2, "prefix": "R", "weight": 24},
    "capacitor": {"size": (48, 34), "color": (168, 116, 70), "pins": 2, "prefix": "C", "weight": 18},
    "inductor": {"size": (56, 38), "color": (98, 102, 112), "pins": 2, "prefix": "L", "weight": 10},
    "diode": {"size": (50, 22), "color": (40, 42, 48), "pins": 2, "prefix": "D", "weight": 12},
    "led": {"size": (30, 30), "color": (186, 46, 46), "pins": 2, "prefix": "LED", "weight": 8},
    "ic": {"size": (92, 58), "color": (28, 30, 36), "pins": 4, "prefix": "U", "weight": 14},
    "connector": {"size": (72, 44), "color": (26, 28, 32), "pins": 2, "prefix": "J", "weight": 8},
}

KIND_LABELS = {
    "resistor": "resistor",
    "capacitor": "capacitor",
    "inductor": "inductor",
    "diode": "diode",
    "led": "LED",
    "ic": "integrated circuit",
    "connector": "connector",
}


@dataclass(frozen=True)
class Difficulty:
    """Knobs that control how hard a board is to inspect."""

    components: int
    defects: int
    blur_sigma: float
    noise_sigma: float
    defect_scale: float
    distractor_similarity: float  # 0..1, probability of visually similar neighbours


DIFFICULTY_PRESETS: dict[str, Difficulty] = {
    "easy": Difficulty(
        components=14,
        defects=1,
        blur_sigma=0.0,
        noise_sigma=0.0,
        defect_scale=1.0,
        distractor_similarity=0.15,
    ),
    "medium": Difficulty(
        components=20,
        defects=2,
        blur_sigma=0.55,
        noise_sigma=0.012,
        defect_scale=0.9,
        distractor_similarity=0.45,
    ),
    "hard": Difficulty(
        components=26,
        defects=3,
        blur_sigma=0.95,
        noise_sigma=0.028,
        defect_scale=0.78,
        distractor_similarity=0.75,
    ),
}

# Question families. Each family has a canonical answer type and a scoring rule.
FAMILIES = (
    "defect_identification",
    "defect_classification",
    "defect_localization",
    "component_counting",
    "spatial_relation",
    "multi_hop_spatial",
    "reference_comparison",
    "orientation_check",
)

FAMILY_TITLES = {
    "defect_identification": "Defect identification",
    "defect_classification": "Defect classification",
    "defect_localization": "Defect localization",
    "component_counting": "Component counting",
    "spatial_relation": "Spatial relation",
    "multi_hop_spatial": "Two-hop spatial relation",
    "reference_comparison": "Reference comparison",
    "orientation_check": "Orientation check",
}

DIRECTIONS = ("left", "right", "above", "below")

HARBOR_VERSION = "0.25.x"
SCHEMA_VERSION = "1.4"
