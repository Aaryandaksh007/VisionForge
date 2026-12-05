"""Harbor v0.25.x task packaging.

Each generated example becomes a self-contained Harbor task directory::

    vf-<family>-<difficulty>-<seed>/
    ├── task.toml                  # schema_version 1.4, [task] + [metadata]
    ├── instruction.md             # the only document the agent sees
    ├── environment/
    │   ├── Dockerfile             # agent image: board image only, non-root user
    │   └── assets/board*.png
    ├── solution/
    │   ├── solve.sh               # reference solver (oracle run only)
    │   ├── vf_oracle.py           # stdlib-only answer derivation
    │   ├── scene.sealed           # encrypted scene graph
    │   └── oracle_key.txt         # 32-byte key, never present in the agent image
    └── tests/
        ├── test.sh                # writes /logs/verifier/reward.txt
        ├── verify.py              # stdlib-only checker
        ├── expected_answer.json   # answer key + weighted feature checks
        ├── fail_to_pass.json
        └── pass_to_pass.json

The design satisfies the Harbor validation matrix by construction:

* ``nop`` leaves no ``answer.json``, so every feature check fails and the
  reward is 0.0 while the regression checks still pass;
* ``oracle`` decrypts the scene, derives the answer and writes ``answer.json``,
  so every feature check passes and the reward is 1.0.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from .config import DEFECT_TYPES, HARBOR_VERSION, SCHEMA_VERSION
from .questions import TaskSpec
from .render import render
from .seal import new_key, seal

BASE_IMAGE = "python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64"

TASK_TOML = """schema_version = "{schema_version}"

[task]
name = "visionforge/{task_id}"
version = "1.0.0"
description = "{description}"
authors = [{{ name = "VisionForge QA" }}]
keywords = [{keywords}]

{metadata_header}
family = "{family}"
difficulty = "{difficulty}"
image_family = "pcb"
answer_type = "{answer_type}"
base_commit = "{base_commit}"
harbor_version = "{harbor_version}"
generator = "visionforge-qa 1.0.0"
dataset = "visionforge-pcb-v1"

[agent]
timeout_sec = 900.0
user = "agent"

[verifier]
timeout_sec = 300.0

[environment]
build_timeout_sec = 600.0
"""

DOCKERFILE = """FROM {base_image}

# The agent image contains the photograph and nothing else: no scene graph,
# no answer key, no sealed manifest.
RUN useradd --create-home --uid 1000 agent
WORKDIR /app
{copy_lines}
RUN chmod 0644 /app/*.png && chown -R agent:agent /app
USER agent
ENV PYTHONUNBUFFERED=1
"""

INSTRUCTION = """# PCB Visual Inspection — {title}

You are an automated optical inspection (AOI) system reviewing a printed
circuit board for manufacturing defects. The board is a top-down photograph of
a single-sided assembly with silkscreen reference designators next to every
component.

## Input

{input_block}

## Task

{question}

## Output

Write `/app/answer.json` with exactly this structure:

```json
{{
  "answer": {answer_placeholder},{extra_schema_fields}
  "bounding_box": [x1, y1, x2, y2],
  "confidence": 0.0,
  "evidence": "one sentence naming the visual evidence"
}}
```

Field requirements:

* `answer` — {answer_format}{extra_field_requirements}
* `bounding_box` — {bbox_format}
* `confidence` — a number between 0.0 and 1.0.
* `evidence` — one sentence describing what in the image supports the answer.

Answer from the image only. Do not modify or delete the image.

## Grading

The verifier scores the answer field(s) independently; free text alone earns no
credit. {grading_note}
"""

TEST_SH = """#!/bin/bash
# Harbor verifier entry point. Rewrites the reward file on every run.
set -uo pipefail

mkdir -p /logs/verifier
python3 /tests/verify.py
"""

SOLVE_SH = """#!/bin/bash
# Reference solver. Harbor copies solution/ into the container only for the
# oracle run, so the sealed scene and its key are never visible to the agent.
set -euo pipefail

python3 /solution/vf_oracle.py \\
  --payload /solution/scene.sealed \\
  --key /solution/oracle_key.txt \\
  --out /app/answer.json
"""

ORACLE_MAIN = '''#!/usr/bin/env python3
"""Reference solver entry point (copied into solution/)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vf_oracle_core import derive_answer  # noqa: E402
from vf_seal import unseal  # noqa: E402


def _main() -> int:
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="VisionForge reference solver")
    parser.add_argument("--payload", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    key = bytes.fromhex(Path(args.key).read_text().strip())
    payload = json.loads(unseal(Path(args.payload).read_bytes(), key))
    answer = derive_answer(payload)
    answer.setdefault("bounding_box", [0, 0, 0, 0])
    answer["confidence"] = 1.0
    answer["evidence"] = "Reference solver: answer derived from the sealed scene graph."
    Path(args.out).write_text(json.dumps(answer, indent=2) + "\\n")
    print(json.dumps({"answer": answer.get("answer"), "out": args.out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
'''

VERIFY_PY = '''#!/usr/bin/env python3
"""Harbor verifier for VisionForge PCB tasks.

Reward rule (mirrors the hackathon validation matrix):

* any regression failure  -> 0.0
* all feature checks pass -> 1.0
* otherwise               -> weighted share of passing feature checks

Scoring lives in vf_scoring.py so that the packaged verifier and the offline
evaluation harness can never drift apart.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vf_scoring import score_answer  # noqa: E402

APP = Path(os.environ.get("VF_APP", "/app"))
TESTS = Path(os.environ.get("VF_TESTS", "/tests"))
LOGS = Path(os.environ.get("VF_LOGS", "/logs/verifier"))


PNG_SIGNATURE = bytes([137, 80, 78, 71, 13, 10, 26, 10])


def png_dimensions(path: Path) -> tuple[int, int] | None:
    try:
        header = path.read_bytes()[:33]
    except OSError:
        return None
    if header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        return None
    return struct.unpack(">II", header[16:24])


def load_answer():
    path = APP / "answer.json"
    if not path.is_file():
        return None, "answer.json is missing"
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return None, f"answer.json is not valid JSON: {exc}"
    if not isinstance(data, dict):
        return None, "answer.json must be a JSON object"
    return data, None


def regression_checks(expected: dict) -> dict[str, bool]:
    two_boards = expected.get("scene_b") is not None or expected.get("family") == "reference_comparison"
    names = ("board_a.png", "board_b.png") if two_boards else ("board.png",)
    paths = [APP / name for name in names]
    checks = {
        "board_image_present": all(p.is_file() and png_dimensions(p) == (1024, 1024) for p in paths),
        "board_image_nontrivial": all(p.is_file() and p.stat().st_size > 20_000 for p in paths),
    }
    leaks = [
        p.name
        for p in APP.iterdir()
        if p.name in {"scene.json", "expected_answer.json", "scene.sealed"}
    ]
    checks["no_ground_truth_in_app"] = not leaks
    return checks


def main() -> int:
    LOGS.mkdir(parents=True, exist_ok=True)
    expected = json.loads((TESTS / "expected_answer.json").read_text())

    regression = regression_checks(expected)
    answer, error = load_answer()

    if answer is None:
        features = {check["id"]: False for check in expected["checks"]}
        reward = 0.0
        detail = error
    else:
        result = score_answer(answer, expected)
        features = result["checks"]
        reward = result["reward"]
        detail = "scored"

    if not all(regression.values()):
        reward = 0.0

    (LOGS / "reward.txt").write_text(f"{reward}\\n")
    (LOGS / "rewards.json").write_text(
        json.dumps(
            {
                "reward": reward,
                "regression": regression,
                "features": features,
                "detail": detail,
                "task_id": expected["task_id"],
            },
            indent=2,
        )
        + "\\n"
    )
    print(json.dumps({"reward": reward, "regression": regression, "features": features}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def _answer_placeholder(question) -> str:
    family = question.family
    if family == "component_counting":
        return "0"
    if family == "orientation_check":
        return '"yes" or "no"'
    if family == "defect_localization":
        return f'"{question.params["refdes"]}"'
    return '"R14"'


def _answer_format(question) -> str:
    family = question.family
    params = question.params
    if family == "defect_identification":
        return 'the reference designator of the defective component (for example "R14"), or "NONE" if the board is defect-free.'
    if family == "defect_classification":
        return "one of: " + ", ".join(question.options or []) + "."
    if family == "defect_localization":
        return f'the reference designator "{params["refdes"]}".'
    if family == "component_counting":
        return "an integer count."
    if family == "spatial_relation":
        return "the reference designator of the neighbouring component."
    if family == "multi_hop_spatial":
        return "the reference designator of the target component."
    if family == "reference_comparison":
        return "the reference designator of the component that differs between the boards."
    if family == "orientation_check":
        return '"yes" or "no".'
    return "a short string."


def _bbox_format(family: str) -> str:
    if family == "defect_localization":
        return "the pixel bounding box [x1, y1, x2, y2] of the component, with (x1, y1) top-left."
    return "use [0, 0, 0, 0] (this task does not ask for a box)."


def _grading_note(question) -> str:
    weights = question.weights
    parts = [f"`{name}` is worth {int(weight * 100)}% of the reward" for name, weight in weights.items()]
    return " " + ", ".join(parts) + "."


def instruction_md(spec: TaskSpec) -> str:
    if spec.scene_b is None:
        input_block = "- `/app/board.png` — 1024 x 1024 RGB photograph of the board (top view)."
    else:
        input_block = (
            "- `/app/board_a.png` — 1024 x 1024 RGB photograph of the reference board.\n"
            "- `/app/board_b.png` — 1024 x 1024 RGB photograph of the board to inspect.\n"
            "\n"
            "Both boards share the same layout, components and silkscreen labels; board B\n"
            "contains exactly one manufacturing defect."
        )
    if spec.family == "reference_comparison":
        extra_schema_fields = '\n  "defect_type": "missing_component",'
        extra_field_requirements = (
            "\n* `defect_type` — one of: " + ", ".join(DEFECT_TYPES) + "."
        )
    else:
        extra_schema_fields = ""
        extra_field_requirements = ""
    return INSTRUCTION.format(
        title=spec.family.replace("_", " ").title(),
        input_block=input_block,
        question=spec.question.text,
        answer_placeholder=_answer_placeholder(spec.question),
        extra_schema_fields=extra_schema_fields,
        answer_format=_answer_format(spec.question),
        extra_field_requirements=extra_field_requirements,
        bbox_format=_bbox_format(spec.family),
        grading_note=_grading_note(spec.question),
    )


def _check_specs(spec: TaskSpec) -> list[dict]:
    """Weighted feature checks; regression checks are handled separately."""

    if spec.family == "defect_localization":
        return [
            {"id": "schema", "weight": 0.10},
            {"id": "answer", "weight": 0.20},
            {"id": "bbox", "weight": 0.60},
            {"id": "evidence", "weight": 0.10},
        ]
    if spec.family == "reference_comparison":
        return [
            {"id": "schema", "weight": 0.10},
            {"id": "answer", "weight": 0.60},
            {"id": "defect_type", "weight": 0.20},
            {"id": "evidence", "weight": 0.10},
        ]
    return [
        {"id": "schema", "weight": 0.10},
        {"id": "answer", "weight": 0.80},
        {"id": "evidence", "weight": 0.10},
    ]


def write_task(spec: TaskSpec, root: str | Path, *, base_commit: str) -> dict:
    """Materialise one Harbor task package and return its index entry."""

    root = Path(root).resolve()
    task_dir = root / spec.task_id
    if task_dir.exists():
        shutil.rmtree(task_dir)
    (task_dir / "environment" / "assets").mkdir(parents=True)
    (task_dir / "solution").mkdir()
    (task_dir / "tests").mkdir()

    # -- images ----------------------------------------------------------
    image_paths = {}
    if spec.scene_b is None:
        render(spec.scene, task_dir / "environment" / "assets" / "board.png")
        image_paths["board.png"] = str(task_dir / "environment" / "assets" / "board.png")
        copy_lines = "COPY assets/board.png /app/board.png"
    else:
        render(spec.scene, task_dir / "environment" / "assets" / "board_a.png")
        render(spec.scene_b, task_dir / "environment" / "assets" / "board_b.png")
        image_paths["board_a.png"] = str(task_dir / "environment" / "assets" / "board_a.png")
        image_paths["board_b.png"] = str(task_dir / "environment" / "assets" / "board_b.png")
        copy_lines = (
            "COPY assets/board_a.png /app/board_a.png\n"
            "COPY assets/board_b.png /app/board_b.png"
        )

    (task_dir / "environment" / "Dockerfile").write_text(
        DOCKERFILE.format(base_image=BASE_IMAGE, copy_lines=copy_lines),
        encoding="utf-8",
        newline="\n",
    )

    # -- instruction -----------------------------------------------------
    (task_dir / "instruction.md").write_text(instruction_md(spec), encoding="utf-8", newline="\n")

    # -- task.toml -------------------------------------------------------
    keywords = ", ".join(
        f'"{kw}"'
        for kw in ("vision", "pcb", "inspection", spec.family, spec.difficulty)
    )
    (task_dir / "task.toml").write_text(
        TASK_TOML.format(
            schema_version=SCHEMA_VERSION,
            task_id=spec.task_id,
            description=f"PCB inspection task: {spec.family} ({spec.difficulty}).",
            keywords=keywords,
            family=spec.family,
            difficulty=spec.difficulty,
            answer_type=spec.question.answer_type,
            base_commit=base_commit,
            harbor_version=HARBOR_VERSION,
            metadata_header=chr(91) + "metadata]",
        ),
        encoding="utf-8",
        newline="\n",
    )

    # -- sealed scene + reference solver ---------------------------------
    key = new_key()
    payload = json.dumps(spec.payload(), sort_keys=True).encode()
    (task_dir / "solution" / "scene.sealed").write_bytes(seal(payload, key))
    (task_dir / "solution" / "oracle_key.txt").write_text(key.hex() + "\n", encoding="utf-8", newline="\n")

    # The solver is assembled from the same stdlib-only modules the generator
    # uses, so the reference answer is derived (not stored) inside the container.
    shutil.copyfile(Path(__file__).with_name("oracle.py"), task_dir / "solution" / "vf_oracle_core.py")
    shutil.copyfile(Path(__file__).with_name("seal.py"), task_dir / "solution" / "vf_seal.py")
    (task_dir / "solution" / "vf_oracle.py").write_text(ORACLE_MAIN, encoding="utf-8", newline="\n")
    solve = task_dir / "solution" / "solve.sh"
    solve.write_text(SOLVE_SH, encoding="utf-8", newline="\n")
    solve.chmod(0o755)

    # -- verifier --------------------------------------------------------
    expected = {
        "task_id": spec.task_id,
        "family": spec.family,
        "difficulty": spec.difficulty,
        "answer_type": spec.question.answer_type,
        "params": spec.question.params,
        "expected": spec.question.expected,
        "checks": _check_specs(spec),
        "weights": spec.question.weights,
        "scene": spec.scene.to_dict(),
        "scene_b": spec.scene_b.to_dict() if spec.scene_b else None,
    }
    (task_dir / "tests" / "expected_answer.json").write_text(json.dumps(expected, indent=2) + "\n", encoding="utf-8", newline="\n")
    (task_dir / "tests" / "verify.py").write_text(VERIFY_PY, encoding="utf-8", newline="\n")
    shutil.copyfile(Path(__file__).with_name("scoring.py"), task_dir / "tests" / "vf_scoring.py")
    test_sh = task_dir / "tests" / "test.sh"
    test_sh.write_text(TEST_SH, encoding="utf-8", newline="\n")
    test_sh.chmod(0o755)

    feature_ids = [check["id"] for check in _check_specs(spec)]
    (task_dir / "tests" / "fail_to_pass.json").write_text(json.dumps(feature_ids, indent=2) + "\n", encoding="utf-8", newline="\n")
    (task_dir / "tests" / "pass_to_pass.json").write_text(
        json.dumps(["board_image_present", "board_image_nontrivial", "no_ground_truth_in_app"], indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    return {
        "task_id": spec.task_id,
        "family": spec.family,
        "difficulty": spec.difficulty,
        "seed": spec.seed,
        "answer_type": spec.question.answer_type,
        "question": spec.question.text,
        "params": spec.question.params,
        "expected": spec.question.expected,
        "images": [str(Path(p).relative_to(root.parent)) for p in image_paths.values()],
        "task_dir": str(task_dir.relative_to(root.parent)),
        "checks": _check_specs(spec),
        "weights": spec.question.weights,
        "scene": spec.scene.to_dict(),
        "scene_b": spec.scene_b.to_dict() if spec.scene_b else None,
    }
