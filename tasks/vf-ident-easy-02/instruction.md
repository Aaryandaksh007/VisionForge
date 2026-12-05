# PCB Visual Inspection — Defect Identification

You are an automated optical inspection (AOI) system reviewing a printed
circuit board for manufacturing defects. The board is a top-down photograph of
a single-sided assembly with silkscreen reference designators next to every
component.

## Input

- `/app/board.png` — 1024 x 1024 RGB photograph of the board (top view).

## Task

Inspect the board and identify the defective component. Answer with its reference designator (for example R14). If the board has no defect, answer NONE.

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

* `answer` — the reference designator of the defective component (for example "R14"), or "NONE" if the board is defect-free.
* `bounding_box` — use [0, 0, 0, 0] (this task does not ask for a box).
* `confidence` — a number between 0.0 and 1.0.
* `evidence` — one sentence describing what in the image supports the answer.

Answer from the image only. Do not modify or delete the image.

## Grading

The verifier scores the answer field(s) independently; free text alone earns no
credit.  `answer` is worth 100% of the reward.
