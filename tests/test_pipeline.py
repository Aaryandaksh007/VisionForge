"""Pipeline tests.

These tests exercise the parts that must never silently drift: scene
determinism, answer derivation, rotation invariance, sealing, scoring and the
Harbor reward matrix.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from visionforge.cli import cli
from visionforge.config import FAMILIES
from visionforge.evaluation.runner import extract_json
from visionforge.evidence import validate_task
from visionforge.oracle import derive_answer
from visionforge.package import write_task
from visionforge.questions import build_task
from visionforge.render import render
from visionforge.scoring import iou, normalise_refdes, score_answer
from visionforge.scene import Component, generate_scene, mutate, rotate_scene, spatial_answer
from visionforge.seal import new_key, seal, unseal
from visionforge.twins import build_twin

BASE_COMMIT = "cf19179e8e2fd54c601378cec9e0d21bb12b6fb1"


def test_scene_generation_is_deterministic():
    first = generate_scene(11, "medium")
    second = generate_scene(11, "medium")
    assert first.to_dict() == second.to_dict()
    assert len(first.components) == 20
    assert first.defects


def test_rotated_layout_preserves_spatial_answers():
    scene = generate_scene(5, "medium", golden=True)
    anchor = scene.components[0]
    direction = "left"
    before = spatial_answer(scene, anchor.refdes, direction)
    rotated = rotate_scene(generate_scene(5, "medium", golden=True), 90)
    # After a 90 degree clockwise rotation, "left" becomes "above".
    after = spatial_answer(rotated, anchor.refdes, "above")
    assert before == after


def test_oracle_matches_question_expected():
    for family in FAMILIES:
        spec = build_task(family, "easy", 3)
        assert derive_answer(spec.payload()) == spec.question.expected


def test_seal_roundtrip_and_tamper_detection():
    key = new_key()
    blob = seal(b'{"hello": "world"}', key)
    assert unseal(blob, key) == b'{"hello": "world"}'
    tampered = bytearray(blob)
    tampered[-1] ^= 0xFF
    with pytest.raises(ValueError):
        unseal(bytes(tampered), key)
    with pytest.raises(ValueError):
        unseal(blob, new_key())


def test_scoring_normalisation():
    assert normalise_refdes("Component R14.") == "R14"
    assert normalise_refdes("none") == "NONE"
    assert normalise_refdes("led3") == "LED3"
    assert iou([0, 0, 10, 10], [5, 5, 15, 15]) == pytest.approx(25 / 175)


def test_score_answer_partial_credit():
    expected = {
        "answer_type": "refdes",
        "expected": {"answer": "R14"},
        "checks": [
            {"id": "schema", "weight": 0.1},
            {"id": "answer", "weight": 0.8},
            {"id": "evidence", "weight": 0.1},
        ],
    }
    wrong = score_answer({"answer": "R99", "confidence": 0.5, "evidence": "looks shifted"}, expected)
    assert wrong["reward"] == pytest.approx(0.2)
    right = score_answer({"answer": "R14", "confidence": 0.9, "evidence": "pads exposed"}, expected)
    assert right["reward"] == pytest.approx(1.0)


@pytest.fixture(scope="module")
def packaged(tmp_path_factory):
    root = tmp_path_factory.mktemp("tasks")
    spec = build_task("defect_identification", "easy", 7)
    entry = write_task(spec, root, base_commit=BASE_COMMIT)
    return root, spec, entry


def test_package_layout_and_toml(packaged):
    root, spec, _ = packaged
    task_dir = root / spec.task_id
    for relative in (
        "task.toml",
        "instruction.md",
        "environment/Dockerfile",
        "environment/assets/board.png",
        "solution/solve.sh",
        "solution/scene.sealed",
        "tests/test.sh",
        "tests/verify.py",
        "tests/expected_answer.json",
        "tests/fail_to_pass.json",
        "tests/pass_to_pass.json",
    ):
        assert (task_dir / relative).exists(), relative
    for unix_text in ("environment/Dockerfile", "solution/solve.sh", "solution/vf_oracle.py", "tests/test.sh", "tests/verify.py", "task.toml"):
        assert b"\r" not in (task_dir / unix_text).read_bytes(), f"CRLF in {unix_text}"

    import tomllib

    config = tomllib.loads((task_dir / "task.toml").read_text())
    assert config["schema_version"] == "1.4"
    assert config["task"]["name"] == f"visionforge/{spec.task_id}"
    assert config["metadata"]["base_commit"] == BASE_COMMIT
    assert config["agent"]["user"] == "agent"


def test_reward_matrix(packaged, tmp_path):
    root, spec, _ = packaged
    task_dir = root / spec.task_id
    app = tmp_path / "app"
    app.mkdir()
    (app / "board.png").write_bytes((task_dir / "environment/assets/board.png").read_bytes())
    env = {"VF_APP": str(app), "VF_TESTS": str(task_dir / "tests"), "VF_LOGS": str(tmp_path / "logs")}

    nop = subprocess.run([sys.executable, str(task_dir / "tests/verify.py")], env=env, capture_output=True, text=True)
    assert json.loads(nop.stdout)["reward"] == 0.0

    subprocess.run(
        [
            sys.executable,
            str(task_dir / "solution/vf_oracle.py"),
            "--payload",
            str(task_dir / "solution/scene.sealed"),
            "--key",
            str(task_dir / "solution/oracle_key.txt"),
            "--out",
            str(app / "answer.json"),
        ],
        check=True,
        capture_output=True,
    )
    oracle = subprocess.run([sys.executable, str(task_dir / "tests/verify.py")], env=env, capture_output=True, text=True)
    assert json.loads(oracle.stdout)["reward"] == 1.0


def test_evidence_validation_accepts_a_clean_render(tmp_path):
    spec = build_task("component_counting", "medium", 9)
    path = tmp_path / "board.png"
    render(spec.scene, path)
    report = validate_task(spec, {"board.png": str(path)})
    assert report.ok, report.failures


def test_rotated_4pin_ic_pads_match_body():
    comp = Component("U1", "ic", 500, 500, 92, 58, expected_rotation=90, rotation=90)
    pads = comp.pads()
    xs = [p[0] for p in pads] + [p[2] for p in pads]
    ys = [p[1] for p in pads] + [p[3] for p in pads]
    # Rotated IC is 58 wide x 92 tall, so vertical pad span must exceed horizontal span.
    assert (max(ys) - min(ys)) > (max(xs) - min(xs))


def test_rotated_component_never_180_ambiguous():
    import random

    base = generate_scene(42, "medium", golden=True)
    for idx, comp in enumerate(base.components[:6]):
        mutated = mutate(base, "rotated_component", comp.refdes, random.Random(idx))
        target = mutated.get(comp.refdes)
        assert target is not None
        assert (target.rotation - target.expected_rotation) % 360 in {90, 270}


def test_reference_comparison_verifier_without_board_png(tmp_path):
    tasks_root = tmp_path / "tasks"
    spec = build_task("reference_comparison", "easy", 11)
    write_task(spec, tasks_root, base_commit=BASE_COMMIT)
    task_dir = tasks_root / spec.task_id
    instruction = (task_dir / "instruction.md").read_text()
    assert '"defect_type"' in instruction

    app = tmp_path / "app"
    app.mkdir()
    (app / "board_a.png").write_bytes((task_dir / "environment/assets/board_a.png").read_bytes())
    (app / "board_b.png").write_bytes((task_dir / "environment/assets/board_b.png").read_bytes())
    env = {"VF_APP": str(app), "VF_TESTS": str(task_dir / "tests"), "VF_LOGS": str(tmp_path / "logs")}

    nop = subprocess.run([sys.executable, str(task_dir / "tests/verify.py")], env=env, capture_output=True, text=True)
    assert json.loads(nop.stdout)["reward"] == 0.0

    subprocess.run(
        [
            sys.executable,
            str(task_dir / "solution/vf_oracle.py"),
            "--payload",
            str(task_dir / "solution/scene.sealed"),
            "--key",
            str(task_dir / "solution/oracle_key.txt"),
            "--out",
            str(app / "answer.json"),
        ],
        check=True,
        capture_output=True,
    )
    oracle = subprocess.run([sys.executable, str(task_dir / "tests/verify.py")], env=env, capture_output=True, text=True)
    result = json.loads(oracle.stdout)
    assert result["reward"] == 1.0
    assert all(result["regression"].values())


def test_twins_reset_rotations_and_change_pixels(tmp_path):
    import numpy as np
    from PIL import Image

    for seed, force_golden in ((1, False), (2, True)):
        spec = build_task("orientation_check", "medium", seed, force_golden=force_golden)
        twin = build_twin(spec, seed + 100)
        assert twin is not None
        assert twin.question.expected != spec.question.expected
        for c in twin.scene.components:
            defect = twin.scene.defect_for(c.refdes)
            if defect is None or defect.kind != "rotated_component":
                assert c.rotation == c.expected_rotation
        p1 = tmp_path / f"orig_{seed}.png"
        p2 = tmp_path / f"twin_{seed}.png"
        render(spec.scene, p1)
        render(twin.scene, p2)
        assert not np.array_equal(np.asarray(Image.open(p1)), np.asarray(Image.open(p2)))


def test_evidence_rejects_overlapping_labels(tmp_path):
    spec = build_task("component_counting", "easy", 4)
    # Move component[1] directly onto component[0]'s label box.
    lx, ly = spec.scene.components[0].silkscreen_label_pos()
    spec.scene.components[1].x = lx + 15
    spec.scene.components[1].y = ly + 5
    path = tmp_path / "overlap.png"
    render(spec.scene, path)
    report = validate_task(spec, {"board.png": str(path)})
    assert not report.ok
    assert any("overlap" in msg for msg in report.failures)


def test_cli_generate_and_validate_spatial_roundtrip(tmp_path):
    from click.testing import CliRunner

    runner = CliRunner()
    out_dir = tmp_path / "cli_tasks"
    gen = runner.invoke(
        cli,
        ["generate", "--out", str(out_dir), "--per-cell", "1", "--families", "spatial_relation,multi_hop_spatial", "--difficulties", "easy", "--twins"],
    )
    assert gen.exit_code == 0, gen.output
    manifest = json.loads((out_dir / "index.json").read_text())
    assert "funnel" in manifest
    assert manifest["funnel"]["verified_tasks"] == manifest["task_count"]
    val = runner.invoke(cli, ["validate", "--tasks", str(out_dir)])
    assert val.exit_code == 0, val.output


def test_extract_json_handles_multiple_blocks():
    raw = '{"answer": "C7", "evidence": "draft"}\nWait — let me recheck.\n{"answer": "U2", "confidence": 0.9, "evidence": "corrected"}'
    parsed = extract_json(raw)
    assert parsed is not None
    assert parsed["answer"] == "U2"


def test_dry_run_evaluate_and_showcase(tmp_path):
    from click.testing import CliRunner
    from visionforge.evaluation.showcase import build_showcase

    runner = CliRunner()
    tasks_dir = tmp_path / "tasks"
    gen = runner.invoke(
        cli,
        ["generate", "--out", str(tasks_dir), "--per-cell", "1", "--families", "defect_identification,defect_localization", "--difficulties", "easy"],
    )
    assert gen.exit_code == 0, gen.output

    eval_dir = tmp_path / "eval"
    ev = runner.invoke(
        cli,
        ["evaluate", "--tasks", str(tasks_dir), "--provider", "dry-run", "--model", "dry-run-oracle", "--out", str(eval_dir)],
    )
    assert ev.exit_code == 0, ev.output
    summary = json.loads((eval_dir / "summary_dry-run-oracle.json").read_text())
    assert summary["mean_reward"] == 1.0

    rep_dir = tmp_path / "report"
    rep = runner.invoke(cli, ["report", "--results", str(eval_dir), "--out", str(rep_dir)])
    assert rep.exit_code == 0, rep.output

    html_path = build_showcase(tmp_path, rep_dir)
    html = html_path.read_text(encoding="utf-8")
    assert "__VF_DATA__" not in html
    assert "VisionForge QA" in html
    assert "Expose When AI Guesses Instead of Looking" in html
    assert "vf-ident-easy-01" in html
    # Relative image path from tmp_path/report must resolve back to tmp_path/tasks/... without ../.. overshoot.
    payload = json.loads(html.split('<script id="vf-data" type="application/json">', 1)[1].split("</script>", 1)[0])
    assert payload["tasks"][0]["images"][0].startswith("../tasks/")


def test_stress_test_command(tmp_path):
    from click.testing import CliRunner

    runner = CliRunner()
    out_file = tmp_path / "stress.json"
    res = runner.invoke(cli, ["stress-test", "--out", str(out_file), "--samples", "1"])
    assert res.exit_code == 0, res.output
    data = json.loads(out_file.read_text())
    assert len(data["profiles"]) == 6
    assert data["profiles"][0]["passed"] == 1
