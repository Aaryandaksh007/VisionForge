"""Build the illustrative figure used in the technical report.

Left: the reference board. Right: the same board with one missing component,
whose location is outlined in red. The two panels come from the same generated
counterfactual pair, so every other pixel is identical by construction.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visionforge.questions import build_task  # noqa: E402
from visionforge.render import render  # noqa: E402


def main() -> None:
    spec = None
    for seed in range(1, 60):
        candidate = build_task("reference_comparison", "medium", seed)
        if candidate.scene_b.defects[0].kind == "missing_component":
            spec = candidate
            break
    assert spec is not None
    tmp_dir = Path(tempfile.gettempdir()) / "vf_fig"
    left = render(spec.scene, tmp_dir / "fig_a.png")
    right = render(spec.scene_b, tmp_dir / "fig_b.png")
    defect = spec.scene_b.defects[0]

    draw = ImageDraw.Draw(right)
    x0, y0, x1, y1 = defect.bbox
    for width, color in ((6, "#E23B2E"), (2, "#FFFFFF")):
        draw.rectangle([x0 - 8, y0 - 8, x1 + 8, y1 + 8], outline=color, width=width)

    width, height = left.size
    canvas = Image.new("RGB", (width * 2 + 24, height), (12, 20, 28))
    canvas.paste(left, (0, 0))
    canvas.paste(right, (width + 24, 0))

    out = Path(__file__).resolve().parents[1] / "docs" / "report" / "figures" / "example_pair.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out)
    print(out, canvas.size, defect.kind, defect.refdes)


if __name__ == "__main__":
    main()
