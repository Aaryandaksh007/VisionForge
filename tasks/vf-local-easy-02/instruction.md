# PCB Visual Inspection — Defect Localization

You are an automated optical inspection (AOI) system reviewing a printed
circuit board for manufacturing defects. The board is a top-down photograph of
a single-sided assembly with silkscreen reference designators next to every
component.

## Input

- `/app/board.png` — 1024 x 1024 RGB photograph of the board (top view).

## Task

Locate component U1. Return its bounding box as [x1, y1, x2, y2] in image pixel coordinates, where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner.

## Output

Write `/app/answer.json` with exactly this structure:

```json
{
  "answer": "U1",
  "bounding_box": [x1, y1, x2, y2],
  "confidence": 0.0,
  "evidence": "one sentence naming the visual evidence"
}
```

Field requirements:

* `answer` — the reference designator "U1".
* `bounding_box` — the pixel bounding box [x1, y1, x2, y2] of the component, with (x1, y1) top-left.
* `confidence` — a number between 0.0 and 1.0.
* `evidence` — one sentence describing what in the image supports the answer.

Answer from the image only. Do not modify or delete the image.

## Grading

The verifier scores the answer field(s) independently; free text alone earns no
credit.  `bounding_box` is worth 80% of the reward, `answer` is worth 20% of the reward.
