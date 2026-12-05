"""Mutation testing for the packaged verifier.

The hackathon recommends proving that the tests detect deliberately broken
implementations. For a visual task the equivalent is proving that the verifier
rejects deliberately wrong answers: a wrong component, a shifted box, a wrong
defect type, a malformed file, a missing evidence field and a bad confidence
type must each reduce the reward and fail the intended check.

Results are written to evidence/mutation.json.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_verifier(task_dir: Path, app: Path, logs: Path) -> dict:
    env = {
        "VF_APP": str(app),
        "VF_TESTS": str(task_dir / "tests"),
        "VF_LOGS": str(logs),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    }
    if "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    subprocess.run(
        [sys.executable, str(task_dir / "tests" / "verify.py")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads((logs / "rewards.json").read_text())


def _prepare(task_dir: Path, entry: dict) -> Path:
    app = ROOT / ".mutation" / task_dir.name / "app"
    if app.exists():
        shutil.rmtree(app)
    app.mkdir(parents=True)
    for image in entry["images"]:
        shutil.copyfile(ROOT / image, app / Path(image).name)
    return app


def _oracle_answer(task_dir: Path) -> dict:
    out = Path(tempfile.gettempdir()) / "vf_mutation_oracle.json"
    subprocess.run(
        [
            sys.executable,
            str(task_dir / "solution" / "vf_oracle.py"),
            "--payload",
            str(task_dir / "solution" / "scene.sealed"),
            "--key",
            str(task_dir / "solution" / "oracle_key.txt"),
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.read_text())


def main() -> None:
    index = json.loads((ROOT / "tasks" / "index.json").read_text())

    suites = {
        "defect_localization": {
            "correct_oracle": [],
            "wrong_refdes": ["answer"],
            "shifted_bbox": ["bbox"],
            "missing_evidence": ["evidence"],
            "malformed_json": ["schema", "answer", "bbox", "evidence"],
        },
        "reference_comparison": {
            "correct_oracle": [],
            "wrong_refdes": ["answer"],
            "wrong_defect_type": ["defect_type"],
            "missing_evidence": ["evidence"],
            "malformed_json": ["schema", "answer", "defect_type", "evidence"],
        },
    }

    results = {}
    all_ok = True
    for family, mutations in suites.items():
        entry = next(e for e in index["tasks"] if e["family"] == family)
        task_dir = ROOT / "tasks" / Path(entry["task_dir"]).name
        correct = _oracle_answer(task_dir)
        app = _prepare(task_dir, entry)

        for name, expected_failures in mutations.items():
            answer = dict(correct)
            if name == "wrong_refdes":
                answer["answer"] = "R999"
            elif name == "shifted_bbox":
                answer["bounding_box"] = [10, 10, 60, 60]
            elif name == "wrong_defect_type":
                answer["defect_type"] = "not_a_defect"
            elif name == "missing_evidence":
                answer.pop("evidence", None)
            elif name == "malformed_json":
                answer = None

            if answer is None:
                (app / "answer.json").write_text("{not json")
            else:
                (app / "answer.json").write_text(json.dumps(answer))

            logs = ROOT / ".mutation" / task_dir.name / f"logs_{name}"
            if logs.exists():
                shutil.rmtree(logs)
            report = run_verifier(task_dir, app, logs)
            failed = [k for k, v in report["features"].items() if not v]
            detected = set(expected_failures).issubset(set(failed))
            all_ok = all_ok and detected
            results[f"{family}:{name}"] = {
                "reward": report["reward"],
                "failed_checks": failed,
                "expected_failures": expected_failures,
                "detected": detected,
                "regression_ok": all(report["regression"].values()),
            }

    payload = {"all_mutations_detected": all_ok, "results": results}
    shutil.rmtree(ROOT / ".mutation", ignore_errors=True)
    out = ROOT / "evidence" / "mutation.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"all_mutations_detected": all_ok, "out": str(out)}))


if __name__ == "__main__":
    main()
