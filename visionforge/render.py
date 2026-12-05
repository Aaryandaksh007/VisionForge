"""Deterministic PCB renderer.

The renderer turns a :class:`~visionforge.scene.Scene` into a photograph-like
image.  It is intentionally the *only* place where pixels are produced, and it
is a pure function of the scene plus a small set of post-processing knobs, so a
scene can always be re-rendered and compared pixel-for-pixel during validation.

Visual vocabulary
-----------------
* green solder mask with copper pour and routed traces;
* gold solder pads that stay in place even when a part is missing;
* coloured component bodies with a polarity marker (band for two-pin parts,
  pin-1 dot for ICs);
* white silkscreen reference designators above every part;
* board markings (ID, revision, fiducials, mounting holes).

Defects are drawn on top of that golden image, never by removing evidence the
inspector needs.
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from .config import (
    CANVAS_HEIGHT,
    CANVAS_WIDTH,
    GOLD,
    GOLD_DARK,
    MASK_DARK,
    MASK_GREEN,
    POUR_GREEN,
    SILK_SHADOW,
    SILK_WHITE,
    TRACE_GREEN,
    KIND_SPECS,
    Difficulty,
    DIFFICULTY_PRESETS,
)
from .scene import Component, Defect, Scene

def _resolve_font(candidates: tuple[str, ...]) -> str:
    for candidate in candidates:
        if Path(candidate).is_file():
            return candidate
    try:
        import matplotlib

        mpl_ttf = Path(matplotlib.__file__).resolve().parent / "mpl-data" / "fonts" / "ttf"
        for candidate in candidates:
            bundled = mpl_ttf / Path(candidate).name
            if bundled.is_file():
                return str(bundled)
    except ImportError:
        pass
    raise FileNotFoundError(f"Could not find font in any candidate path: {candidates}")


FONT_BOLD = _resolve_font(
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
    )
)
FONT_REGULAR = _resolve_font(
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "C:/Windows/Fonts/DejaVuSans.ttf",
        "C:/Windows/Fonts/arial.ttf",
    )
)

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    key = (path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def _mix(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))  # type: ignore[return-value]


def _text_with_outline(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill: tuple[int, int, int] = SILK_WHITE,
    outline: tuple[int, int, int] = SILK_SHADOW,
) -> None:
    x, y = xy
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                draw.text((x + dx, y + dy), text, font=font, fill=outline)
    draw.text((x, y), text, font=font, fill=fill)


def _substrate(scene: Scene, rng: random.Random) -> Image.Image:
    """Green solder mask with a soft lighting gradient and copper pour."""

    w, h = scene.width, scene.height
    base = Image.new("RGB", (w, h), MASK_GREEN)
    arr = np.asarray(base).astype(np.float32)

    # Vertical lighting gradient (studio light from the top).
    gradient = np.linspace(1.10, 0.86, h, dtype=np.float32)[:, None, None]
    arr = arr * gradient

    # Radial vignette.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    radius = math.hypot(cx, cy)
    vignette = 1.0 - 0.22 * (np.hypot(xx - cx, yy - cy) / radius) ** 2.2
    arr = arr * vignette[:, :, None]

    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    # Copper pour zones: large soft rounded rectangles.
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    for _ in range(3):
        x0 = rng.randint(-80, w // 3)
        y0 = rng.randint(-60, h // 3)
        x1 = rng.randint(2 * w // 3, w + 80)
        y1 = rng.randint(2 * h // 3, h + 60)
        d.rounded_rectangle([x0, y0, x1, y1], radius=60, fill=(*POUR_GREEN, 70))
    img = Image.alpha_composite(img.convert("RGBA"), overlay)

    # Hatch pattern inside the pour.
    hatch = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hatch)
    for offset in range(-h, w, 18):
        hd.line([(offset, 0), (offset + h, h)], fill=(255, 255, 255, 8), width=1)
    return Image.alpha_composite(img, hatch)


def _draw_traces(img: Image.Image, scene: Scene, rng: random.Random) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = scene.width, scene.height

    # Long routed traces across the board.
    for _ in range(6):
        y = rng.randint(40, h - 40)
        x0 = rng.randint(20, w // 4)
        x1 = rng.randint(3 * w // 4, w - 20)
        mid = rng.randint(x0 + 40, x1 - 40)
        d.line([(x0, y), (mid, y)], fill=(*TRACE_GREEN, 210), width=3)
        d.line([(mid, y), (mid, y + rng.choice([-26, 26]))], fill=(*TRACE_GREEN, 210), width=3)
        d.line([(mid, y + rng.choice([-26, 26])), (x1, y + rng.choice([-26, 26]))], fill=(*TRACE_GREEN, 210), width=3)

    # Short stubs from every pad so the routing looks connected.
    for component in scene.components:
        for pad in component.pads():
            px = (pad[0] + pad[2]) // 2
            py = (pad[1] + pad[3]) // 2
            dx = rng.choice([-1, 1]) * rng.randint(16, 34)
            dy = rng.choice([-1, 1]) * rng.randint(16, 34)
            if rng.random() < 0.5:
                d.line([(px, py), (px + dx, py)], fill=(*TRACE_GREEN, 200), width=3)
            else:
                d.line([(px, py), (px, py + dy)], fill=(*TRACE_GREEN, 200), width=3)

    return Image.alpha_composite(img.convert("RGBA"), layer)


def _draw_pads(img: Image.Image, scene: Scene) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for component in scene.components:
        for pad in component.pads():
            d.rounded_rectangle(list(pad), radius=3, fill=(*GOLD, 255), outline=(*GOLD_DARK, 255), width=1)
            # Highlight on the upper half to suggest a metallic finish.
            d.rounded_rectangle(
                [pad[0] + 2, pad[1] + 2, pad[2] - 2, (pad[1] + pad[3]) // 2],
                radius=2,
                fill=(*_mix(GOLD, (255, 246, 150), 0.35), 120),
            )
    return Image.alpha_composite(img.convert("RGBA"), layer)


def _draw_silkscreen(img: Image.Image, scene: Scene) -> Image.Image:
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    label_font = _font(FONT_BOLD, 16)

    for component in scene.components + scene.extras:
        box = component.expected_bbox
        if not component.extra:
            # Footprint outline (spurious extra parts have no PCB footprint).
            d.rounded_rectangle(
                [box[0] - 3, box[1] - 3, box[2] + 3, box[3] + 3],
                radius=4,
                outline=(*SILK_WHITE, 120),
                width=1,
            )
        _text_with_outline(d, component.silkscreen_label_pos(), component.refdes, label_font)

    # Board identity and revision.
    small = _font(FONT_REGULAR, 12)
    _text_with_outline(d, (18, scene.height - 26), f"VF-{scene.scene_id}  REV A", small)
    _text_with_outline(d, (scene.width - 92, scene.height - 26), "LAYER 1/1", small)

    # Fiducials.
    for fx, fy in ((34, 34), (scene.width - 34, 34), (34, scene.height - 34)):
        d.ellipse([fx - 9, fy - 9, fx + 9, fy + 9], outline=(*GOLD, 255), width=2)
        d.ellipse([fx - 4, fy - 4, fx + 4, fy + 4], fill=(*SILK_SHADOW, 255))

    # Mounting holes.
    for hx, hy in (
        (18, scene.height // 2),
        (scene.width - 18, scene.height // 2),
        (scene.width // 2, 16),
        (scene.width // 2, scene.height - 16),
    ):
        d.ellipse([hx - 9, hy - 9, hx + 9, hy + 9], fill=(*MASK_DARK, 255), outline=(*GOLD_DARK, 255), width=2)

    return Image.alpha_composite(img.convert("RGBA"), layer)


def _body_palette(kind: str) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    color = KIND_SPECS[kind]["color"]
    light = _mix(color, (255, 255, 255), 0.22)
    dark = _mix(color, (0, 0, 0), 0.35)
    return light, dark


def _draw_body(
    canvas: Image.Image,
    component: Component,
    defect: Defect | None,
    *,
    polarity_flipped: bool = False,
    replacement_kind: str | None = None,
    offset: tuple[int, int] = (0, 0),
) -> Image.Image:
    """Draw one component body on its own layer, rotated, then composite."""

    kind = replacement_kind or component.kind
    spec = KIND_SPECS[kind]
    w, h = spec["size"]
    if replacement_kind:
        # Scale the stand-in body so it still fits the original footprint.
        scale = min(component.w / w, component.h / h, 1.15)
        w, h = max(18, int(w * scale)), max(14, int(h * scale))

    pad = 26
    layer = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    ox, oy = pad, pad

    light, dark = _body_palette(kind)

    # Drop shadow.
    d.rounded_rectangle([ox + 3, oy + 4, ox + w + 3, oy + h + 4], radius=5, fill=(0, 0, 0, 95))

    # Body with a vertical gradient.
    for row in range(h):
        d.line([(ox, oy + row), (ox + w, oy + row)], fill=(*_mix(light, dark, row / max(h - 1, 1)), 255))
    d.rounded_rectangle([ox, oy, ox + w, oy + h], radius=5, outline=(*dark, 255), width=1)

    # Top highlight.
    d.line([(ox + 4, oy + 2), (ox + w - 4, oy + 2)], fill=(*_mix(light, (255, 255, 255), 0.5), 160), width=1)

    if spec["pins"] == 4:
        # Silver pins on all four sides.
        pin = (168, 170, 176, 255)
        step = max(8, w // 6)
        for px in range(ox + 4, ox + w - 3, step):
            d.rectangle([px, oy - 5, px + 4, oy], fill=pin)
            d.rectangle([px, oy + h, px + 4, oy + h + 5], fill=pin)
        step_y = max(8, h // 5)
        for py in range(oy + 4, oy + h - 3, step_y):
            d.rectangle([ox - 5, py, ox, py + 4], fill=pin)
            d.rectangle([ox + w, py, ox + w + 5, py + 4], fill=pin)
        # Pin-1 marker (top-left dot).
        marker = (236, 240, 236, 255)
        mx, my = ox + 9, oy + 9
        if polarity_flipped:
            mx, my = ox + w - 9, oy + h - 9
        d.ellipse([mx - 3, my - 3, mx + 3, my + 3], fill=marker)
    else:
        # Two-pin part: polarity band near one end.
        band_x = ox + 5 if not polarity_flipped else ox + w - 9
        d.rectangle([band_x, oy + 2, band_x + 4, oy + h - 2], fill=(*SILK_WHITE, 235))

    # Slight sheen.
    d.rounded_rectangle([ox + 4, oy + 4, ox + w - 4, oy + h // 3], radius=4, fill=(255, 255, 255, 18))

    if component.rotation:
        layer = layer.rotate(-component.rotation, expand=True, resample=Image.BICUBIC)

    x = component.x - layer.width // 2 + offset[0]
    y = component.y - layer.height // 2 + offset[1]
    canvas.alpha_composite(layer, (x, y))
    return canvas


def _draw_bridge(canvas: Image.Image, defect: Defect) -> Image.Image:
    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    pads = defect.detail.get("pads") or []
    if len(pads) >= 2:
        (x1, y1), (x2, y2) = pads[0], pads[1]
        d.line([(x1, y1), (x2, y2)], fill=(*GOLD, 255), width=13)
        for px, py in ((x1, y1), (x2, y2)):
            d.ellipse([px - 11, py - 11, px + 11, py + 11], fill=(*GOLD, 255))
        # Rough solder meniscus.
        for t in (0.3, 0.5, 0.7):
            mx = int(x1 + (x2 - x1) * t)
            my = int(y1 + (y2 - y1) * t)
            d.ellipse([mx - 7, my - 7, mx + 7, my + 7], fill=(*_mix(GOLD, (255, 240, 180), 0.25), 255))
    else:  # pragma: no cover - generated defects always carry pads
        x1, y1, x2, y2 = defect.bbox
        d.ellipse([x1, y1, x2, y2], fill=(*GOLD, 255))
    return Image.alpha_composite(canvas, layer)


def render(
    scene: Scene,
    path: str | Path,
    *,
    difficulty: Difficulty | None = None,
    brightness: float = 1.0,
    contrast: float = 1.0,
    blur_sigma: float | None = None,
    noise_sigma: float | None = None,
) -> Image.Image:
    """Render ``scene`` to ``path`` and return the image."""

    diff = difficulty or DIFFICULTY_PRESETS[scene.difficulty]
    rng = random.Random(scene.seed * 7919 + 13)

    img = _substrate(scene, rng)
    img = _draw_traces(img, scene, rng)
    img = _draw_pads(img, scene)
    img = _draw_silkscreen(img, scene)

    # Component bodies, with defects applied.
    for component in scene.components:
        defect = scene.defect_for(component.refdes)
        if defect is not None and defect.kind == "missing_component":
            continue
        _draw_body(
            img,
            component,
            defect,
            polarity_flipped=bool(defect and defect.kind == "polarity_reversed"),
            replacement_kind=defect.detail.get("replacement_kind") if defect and defect.kind == "wrong_component" else None,
            offset=(defect.detail.get("dx", 0), defect.detail.get("dy", 0)) if defect and defect.kind == "shifted_component" else (0, 0),
        )

    for extra in scene.extras:
        _draw_body(img, extra, None)

    for defect in scene.defects:
        if defect.kind == "solder_bridge":
            img = _draw_bridge(img, defect)

    img = img.convert("RGB")

    # Photometric augmentation.
    if brightness != 1.0:
        from PIL import ImageEnhance

        img = ImageEnhance.Brightness(img).enhance(brightness)
    if contrast != 1.0:
        from PIL import ImageEnhance

        img = ImageEnhance.Contrast(img).enhance(contrast)

    blur = diff.blur_sigma if blur_sigma is None else blur_sigma
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))

    noise = diff.noise_sigma if noise_sigma is None else noise_sigma
    if noise > 0:
        arr = np.asarray(img).astype(np.float32)
        generator = np.random.default_rng(scene.seed)
        arr = arr + generator.normal(0.0, noise * 255.0, arr.shape)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True)
    return img
