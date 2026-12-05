# PCB Visual Inspection — Defect Classification

You are an automated optical inspection (AOI) system reviewing a printed
circuit board for manufacturing defects. The board is a top-down photograph of
a single-sided assembly with silkscreen reference designators next to every
component.

## Input

- `/app/board.png` — 1024 x 1024 RGB photograph of the board (top view).

## Task

Component R2 on this board is defective. Classify the defect. Choose exactly one value from: missing_component, rotated_component, solder_bridge, wrong_component, polarity_reversed, shifted_component, extra_component.

## Output

Write `/app/answer.json` with exactly this structure:

```json
{
  "answer": "R14",
  "bounding_box": [x1, y1, x2, y2],
  "confidence": 0.0,
  "evidence": "one sentence naming the visual evidence"
}
```

Field requirements:

* `answer` — one of: missing_component, rotated_component, solder_bridge, wrong_component, polarity_reversed, shifted_component, extra_component.
* `bounding_box` — use [0, 0, 0, 0] (this task does not ask for a box).
* `confidence` — a number between 0.0 and 1.0.
* `evidence` — one sentence describing what in the image supports the answer.

Answer from the image only. Do not modify or delete the image.

## Grading

The verifier scores the answer field(s) independently; free text alone earns no
credit.  `answer` is worth 100% of the reward.
