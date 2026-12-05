"""VisionForge QA command line interface.

Built on Click (the pinned ``pallets/click`` baseline in ``repository/click``)
so the factory is driven by composable sub-commands rather than ad-hoc scripts::

    visionforge baseline
    visionforge generate --out tasks --per-cell 3
    visionforge validate  --tasks tasks
    visionforge matrix    --tasks tasks
    visionforge evaluate  --tasks tasks --model glm-4.6v
    visionforge report    --results evaluation/results
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import webbrowser
from collections import Counter
from pathlib import Path

import click

from . import __version__
from .config import DIFFICULTY_PRESETS, FAMILIES
from .evidence import validate_pair, validate_task
from .package import write_task
from .questions import FAMILY_CODE, build_task
from .twins import build_twin

DEFAULT_BASE_COMMIT = "cf19179e8e2fd54c601378cec9e0d21bb12b6fb1"


def _stable_seed(base: int, family: str, difficulty: str, index: int) -> int:
    digest = hashlib.sha256(f"{base}:{family}:{difficulty}:{index}".encode()).hexdigest()
    return int(digest[:8], 16)


def _load_index(tasks_dir: Path) -> list[dict]:
    index_path = tasks_dir / "index.json"
    if not index_path.is_file():
        raise click.ClickException(f"no index.json in {tasks_dir}; run `visionforge generate` first")
    return json.loads(index_path.read_text())["tasks"]


def _resolve_repo_root() -> Path:
    """Find the active VisionForge repository root even if invoked from a parent workspace folder."""
    candidates = [
        Path.cwd(),
        Path.cwd() / "visionforge-qa" / "visionforge-qa",
        Path.cwd() / "visionforge-qa",
        Path(__file__).resolve().parents[1],
    ]
    for cand in candidates:
        if (cand / "tasks" / "index.json").is_file() and (cand / "visionforge" / "__init__.py").is_file():
            return cand.resolve()
    for cand in candidates:
        if (cand / "visionforge" / "__init__.py").is_file():
            return cand.resolve()
    return Path.cwd().resolve()


def _resolve_repo_path(raw: str, repo_root: Path) -> Path:
    """Resolve a path relative to cwd when inside the repo, or relative to repo_root otherwise."""
    p = Path(raw)
    if p.is_absolute():
        return p
    if (Path.cwd() / "visionforge" / "__init__.py").is_file():
        return (Path.cwd() / p).resolve()
    return (repo_root / p).resolve()


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(__version__, prog_name="visionforge")
def cli() -> None:
    """VisionForge QA — a ground-truth-driven PCB inspection benchmark factory."""


@cli.command()
@click.option("--repo", default="repository/click", show_default=True, help="Pinned clone of pallets/click.")
def baseline(repo: str) -> None:
    """Verify the pinned baseline repository and the installed Click version."""

    repo_root = _resolve_repo_root()
    repo_path = _resolve_repo_path(repo, repo_root)
    if not (repo_path / ".git").exists() and (repo_root / ".gitmodules").is_file():
        subprocess.run(["git", "-C", str(repo_root), "submodule", "update", "--init", str(repo)], capture_output=True, text=True)
    if not (repo_path / ".git").exists():
        raise click.ClickException(
            f"baseline repository {repo_path} is not initialized; run `git submodule update --init {repo}`"
        )
    try:
        sha = subprocess.check_output(["git", "-C", str(repo_path), "rev-parse", "HEAD"], text=True).strip()
        describe = subprocess.check_output(
            ["git", "-C", str(repo_path), "describe", "--tags", "--exact-match"], text=True
        ).strip()
        dirty = subprocess.check_output(["git", "-C", str(repo_path), "status", "--porcelain"], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise click.ClickException(f"could not read {repo_path}: {exc}") from exc

    import click as installed_click
    from importlib.metadata import version

    click.echo(f"repository      : {repo_path}")
    click.echo(f"commit          : {sha}")
    click.echo(f"tag             : {describe}")
    click.echo(f"working tree    : {'clean' if not dirty else 'modified'}")
    click.echo(f"installed click : {version('click')}")
    if sha != DEFAULT_BASE_COMMIT:
        click.echo("warning: commit differs from the recorded baseline", err=True)
    if dirty:
        click.echo("warning: working tree is not clean", err=True)


def _classify_gate_failures(failures: list[str]) -> list[str]:
    buckets = []
    for msg in failures:
        if "label ink" in msg:
            buckets.append("silkscreen_legibility")
        elif "label overlaps" in msg or "overlapping labels" in msg:
            buckets.append("label_overlap")
        elif "body too small" in msg or "insufficient contrast" in msg or "empty crop" in msg:
            buckets.append("body_visibility")
        elif "body count mismatch" in msg:
            buckets.append("pixel_body_count")
        elif "gold coverage" in msg:
            buckets.append("gold_coverage")
        elif "solder bridge" in msg:
            buckets.append("solder_bridge_visibility")
        elif "spatial" in msg or "golden" in msg:
            buckets.append("answer_uniqueness")
        else:
            buckets.append("image_integrity")
    return buckets


def _run_generate(
    *,
    out: str,
    per_cell: int,
    families: str,
    difficulties: str,
    seed: int,
    base_commit: str,
    skip_validation: bool,
    rotation: int,
    twins: bool,
) -> dict:
    family_list = list(FAMILIES) if families == "all" else [f.strip() for f in families.split(",")]
    difficulty_list = [d.strip() for d in difficulties.split(",")]
    for name in family_list:
        if name not in FAMILIES:
            raise click.ClickException(f"unknown family: {name}")
    for name in difficulty_list:
        if name not in DIFFICULTY_PRESETS:
            raise click.ClickException(f"unknown difficulty: {name}")

    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    orientation_index = 0
    started = time.time()
    candidates_generated = 0
    twin_candidates_attempted = 0
    gate_rejections: Counter[str] = Counter()

    with click.progressbar(
        [(f, d, i) for f in family_list for d in difficulty_list for i in range(per_cell)],
        label="generating",
    ) as grid:
        for family, difficulty, index in grid:
            base_seed = _stable_seed(seed, family, difficulty, index)
            entry = None
            for attempt in range(12):
                candidates_generated += 1
                force_golden = (orientation_index % 2 == 0) if family == "orientation_check" else None
                spec = build_task(
                    family,
                    difficulty,
                    base_seed + attempt * 7919,
                    rotation=rotation,
                    force_golden=force_golden,
                )
                spec.task_id = f"vf-{FAMILY_CODE[family]}-{difficulty}-{index + 1:02d}"
                if rotation:
                    spec.task_id += f"-rot{rotation}"
                candidate = write_task(spec, root, base_commit=base_commit)
                if skip_validation:
                    entry = candidate
                    break
                task_dir = root / spec.task_id
                if spec.scene_b is None:
                    report = validate_task(spec, {"board.png": str(task_dir / "environment/assets/board.png")})
                else:
                    report = validate_pair(
                        spec,
                        {
                            "board.png": str(task_dir / "environment/assets/board_a.png"),
                            "board_a.png": str(task_dir / "environment/assets/board_a.png"),
                            "board_b.png": str(task_dir / "environment/assets/board_b.png"),
                        },
                    )
                if report.ok:
                    candidate["evidence"] = report.metrics
                    entry = candidate
                    break
                for bucket in _classify_gate_failures(report.failures):
                    gate_rejections[bucket] += 1
                click.echo(f"  retry {spec.task_id}: {report.failures}", err=True)
            if entry is None:
                raise click.ClickException(f"could not generate a valid task for {family}/{difficulty}")
            entry["pair_id"] = spec.task_id
            entry["twin_role"] = "a"
            entries.append(entry)
            if family == "orientation_check":
                orientation_index += 1

            if twins:
                twin_entry = None
                for twin_attempt in range(8):
                    twin_candidates_attempted += 1
                    twin = build_twin(spec, base_seed + 7717 + twin_attempt * 131)
                    if twin is None:
                        gate_rejections["twin_construction"] += 1
                        continue
                    twin.task_id = f"{spec.task_id}-twin"
                    candidate_twin = write_task(twin, root, base_commit=base_commit)
                    twin_dir = root / twin.task_id
                    if skip_validation:
                        twin_entry = candidate_twin
                        break
                    if twin.scene_b is None:
                        twin_report = validate_task(twin, {"board.png": str(twin_dir / "environment/assets/board.png")})
                    else:
                        twin_report = validate_pair(
                            twin,
                            {
                                "board.png": str(twin_dir / "environment/assets/board_a.png"),
                                "board_a.png": str(twin_dir / "environment/assets/board_a.png"),
                                "board_b.png": str(twin_dir / "environment/assets/board_b.png"),
                            },
                        )
                    if twin_report.ok:
                        candidate_twin["evidence"] = twin_report.metrics
                        twin_entry = candidate_twin
                        break
                    for bucket in _classify_gate_failures(twin_report.failures):
                        gate_rejections[bucket] += 1
                    shutil.rmtree(twin_dir, ignore_errors=True)
                    click.echo(f"  twin retry {twin.task_id}: {twin_report.failures}", err=True)
                if twin_entry is None:
                    click.echo(f"  no valid twin for {spec.task_id}", err=True)
                else:
                    twin_entry["pair_id"] = spec.task_id
                    twin_entry["twin_role"] = "b"
                    entries.append(twin_entry)

    total_candidates = candidates_generated + twin_candidates_attempted
    rejected_total = total_candidates - len(entries)
    funnel = {
        "candidates_generated": total_candidates,
        "primary_candidates": candidates_generated,
        "twin_candidates": twin_candidates_attempted,
        "verified_tasks": len(entries),
        "rejected_candidates": rejected_total,
        "pass_rate": round(len(entries) / max(total_candidates, 1), 4),
        "gate_rejections": dict(gate_rejections),
    }
    manifest = {
        "generator": "visionforge-qa",
        "version": __version__,
        "base_commit": base_commit,
        "harbor_version": "0.25.x",
        "seed": seed,
        "per_cell": per_cell,
        "families": family_list,
        "difficulties": difficulty_list,
        "task_count": len(entries),
        "twin_pairs": sum(1 for e in entries if e.get("twin_role") == "b"),
        "elapsed_sec": round(time.time() - started, 2),
        "funnel": funnel,
        "tasks": entries,
    }
    (root / "index.json").write_text(json.dumps(manifest, indent=2) + "\n")
    click.echo(
        f"wrote {len(entries)} tasks to {root} in {manifest['elapsed_sec']}s "
        f"(funnel: {total_candidates} candidates -> {len(entries)} verified, {rejected_total} rejected)"
    )
    return manifest


@cli.command()
@click.option("--out", default="tasks", show_default=True, help="Output directory for task packages.")
@click.option("--per-cell", default=3, show_default=True, help="Tasks per (family, difficulty) cell.")
@click.option("--families", default="all", show_default=True, help="Comma-separated families or 'all'.")
@click.option("--difficulties", default="easy,medium,hard", show_default=True)
@click.option("--seed", default=20261203, show_default=True, help="Base seed for reproducible generation.")
@click.option("--base-commit", default=DEFAULT_BASE_COMMIT, show_default=True)
@click.option("--skip-validation", is_flag=True, help="Package without the pixel-evidence gate.")
@click.option("--rotation", default=0, show_default=True, help="Board rotation in degrees (0/90/180/270).")
@click.option("--twins/--no-twins", default=False, show_default=True, help="Also emit a minimal-pair twin for every task.")
def generate(
    out: str,
    per_cell: int,
    families: str,
    difficulties: str,
    seed: int,
    base_commit: str,
    skip_validation: bool,
    rotation: int,
    twins: bool,
) -> None:
    """Generate, validate and package the task set."""

    _run_generate(
        out=out,
        per_cell=per_cell,
        families=families,
        difficulties=difficulties,
        seed=seed,
        base_commit=base_commit,
        skip_validation=skip_validation,
        rotation=rotation,
        twins=twins,
    )


@cli.command()
@click.option("--tasks", default="tasks", show_default=True)
def validate(tasks: str) -> None:
    """Re-run the independent evidence checks on packaged tasks."""

    root = Path(tasks).resolve()
    entries = _load_index(root)
    failures = 0
    for entry in entries:
        task_dir = root / Path(entry["task_dir"]).name
        spec = _spec_from_entry(entry, task_dir)
        if spec.scene_b is None:
            report = validate_task(spec, {"board.png": str(task_dir / "environment/assets/board.png")})
        else:
            report = validate_pair(
                spec,
                {
                    "board.png": str(task_dir / "environment/assets/board_a.png"),
                    "board_a.png": str(task_dir / "environment/assets/board_a.png"),
                    "board_b.png": str(task_dir / "environment/assets/board_b.png"),
                },
            )
        if not report.ok:
            failures += 1
            click.echo(f"FAIL {entry['task_id']}: {report.failures}")
    click.echo(f"{len(entries) - failures}/{len(entries)} tasks pass evidence validation")
    if failures:
        raise SystemExit(1)


def _infer_params(entry: dict, task_dir: Path | None = None) -> dict:
    if entry.get("params"):
        return dict(entry["params"])
    if task_dir is not None:
        exp_path = task_dir / "tests" / "expected_answer.json"
        if exp_path.is_file():
            exp = json.loads(exp_path.read_text())
            if exp.get("params"):
                return dict(exp["params"])
    family = entry["family"]
    question = entry["question"]
    if family == "spatial_relation":
        match = re.search(
            r"immediately\s+(left|right|above|below)\s+(?:of\s+)?component\s+([A-Z]+\d+)",
            question,
        )
        if match:
            return {"direction": match.group(1), "refdes": match.group(2)}
    if family == "multi_hop_spatial":
        match = re.search(
            r"immediately\s+(left|right|above|below)\s+of the component that is immediately\s+(left|right|above|below)\s+of component\s+([A-Z]+\d+)",
            question,
        )
        if match:
            return {"second": match.group(1), "first": match.group(2), "refdes": match.group(3)}
    return {}


def _spec_from_entry(entry: dict, task_dir: Path | None = None):
    """Rebuild a lightweight spec from an index entry (validation only)."""

    from .questions import Question, TaskSpec
    from .scene import Scene

    scene = Scene.from_dict(entry["scene"]) if "scene" in entry else None
    if scene is None:
        raise click.ClickException("index entry lacks scene data; regenerate tasks")
    scene_b = Scene.from_dict(entry["scene_b"]) if entry.get("scene_b") else None
    question = Question(
        family=entry["family"],
        text=entry["question"],
        answer_type=entry["answer_type"],
        expected=entry["expected"],
        params=_infer_params(entry, task_dir),
        weights=entry["weights"],
        two_boards=scene_b is not None,
    )
    return TaskSpec(
        task_id=entry["task_id"],
        family=entry["family"],
        difficulty=entry["difficulty"],
        seed=entry["seed"],
        scene=scene,
        scene_b=scene_b,
        question=question,
    )


@cli.command()
@click.option("--tasks", default="tasks", show_default=True)
@click.option("--out", default="evidence/matrix.json", show_default=True)
def matrix(tasks: str, out: str) -> None:
    """Simulate the Harbor nop/oracle validation matrix on the host.

    Docker is not available in every build environment, so this runs the exact
    verifier and solver scripts that ship inside each package. The equivalent
    container commands are printed for the judges' Docker environment.
    """

    root = Path(tasks).resolve()
    entries = _load_index(root)
    results = []
    for entry in entries:
        task_dir = root / Path(entry["task_dir"]).name
        app = task_dir / ".matrix" / "app"
        if app.exists():
            shutil.rmtree(app)
        app.mkdir(parents=True)
        for image in entry["images"]:
            shutil.copyfile(root.parent / image, app / Path(image).name)

        env = {
            "VF_APP": str(app),
            "VF_TESTS": str(task_dir / "tests"),
            "VF_LOGS": str(task_dir / ".matrix" / "logs_nop"),
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        }
        if "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
        nop = subprocess.run([sys.executable, str(task_dir / "tests" / "verify.py")], env=env, capture_output=True, text=True)
        nop_reward = _read_reward(task_dir / ".matrix" / "logs_nop" / "reward.txt")

        oracle = subprocess.run(
            [
                sys.executable,
                str(task_dir / "solution" / "vf_oracle.py"),
                "--payload",
                str(task_dir / "solution" / "scene.sealed"),
                "--key",
                str(task_dir / "solution" / "oracle_key.txt"),
                "--out",
                str(app / "answer.json"),
            ],
            capture_output=True,
            text=True,
        )
        env["VF_LOGS"] = str(task_dir / ".matrix" / "logs_oracle")
        subprocess.run([sys.executable, str(task_dir / "tests" / "verify.py")], env=env, capture_output=True, text=True)
        oracle_reward = _read_reward(task_dir / ".matrix" / "logs_oracle" / "reward.txt")
        shutil.rmtree(task_dir / ".matrix", ignore_errors=True)

        results.append(
            {
                "task_id": entry["task_id"],
                "family": entry["family"],
                "difficulty": entry["difficulty"],
                "nop_reward": nop_reward,
                "oracle_reward": oracle_reward,
                "oracle_exit": oracle.returncode,
                "verifier_exit": nop.returncode,
                "pass": nop_reward == 0.0 and oracle_reward == 1.0,
            }
        )

    passed = sum(1 for r in results if r["pass"])
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_count": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
        "commands": {
            "nop": "harbor run -p <task_dir> -a nop -k 1 -o <out> --no-delete -y",
            "oracle": "harbor run -p <task_dir> -a oracle -k 1 -o <out> --no-delete -y",
        },
    }
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    click.echo(f"matrix: {passed}/{len(results)} tasks satisfy nop=0.0 and oracle=1.0 -> {out_path}")
    if passed != len(results):
        for r in results:
            if not r["pass"]:
                click.echo(f"  FAIL {r['task_id']}: nop={r['nop_reward']} oracle={r['oracle_reward']}")
        raise SystemExit(1)


def _read_reward(path: Path) -> float | None:
    try:
        return float(path.read_text().strip())
    except (OSError, ValueError):
        return None


@cli.command()
@click.option("--tasks", default="tasks", show_default=True)
@click.option("--model", default="glm-4.6v", show_default=True)
@click.option("--out", default="evaluation/results", show_default=True)
@click.option("--limit", default=0, show_default=True, help="0 = all tasks")
@click.option("--thinking", is_flag=True, help="Enable the model's thinking mode.")
@click.option("--tag", default="", help="Optional label stored with each result.")
@click.option("--sample", is_flag=True, help="One task per (family, difficulty) cell.")
@click.option(
    "--provider",
    type=click.Choice(["zai", "openai-compat", "dry-run"]),
    default="zai",
    show_default=True,
    help="Inference backend: Z.AI SDK bridge, OpenAI-compatible HTTP (Ollama/OpenRouter/OpenAI), or offline dry-run.",
)
@click.option("--base-url", default=None, help="OpenAI-compatible base URL (e.g. http://localhost:11434/v1).")
@click.option("--api-key-env", default="OPENAI_API_KEY", show_default=True, help="Env var holding API key for openai-compat.")
def evaluate(
    tasks: str,
    model: str,
    out: str,
    limit: int,
    thinking: bool,
    tag: str,
    sample: bool,
    provider: str,
    base_url: str | None,
    api_key_env: str,
) -> None:
    """Run a multimodal model over the task set and score its answers."""

    from .evaluation.runner import run_evaluation

    root = Path(tasks).resolve()
    entries = _load_index(root)
    if sample:
        seen = set()
        sampled = []
        for entry in entries:
            key = (entry["family"], entry["difficulty"])
            if key not in seen:
                seen.add(key)
                sampled.append(entry)
        entries = sampled
    if limit:
        entries = entries[:limit]
    out_path = Path(out)
    out_path.mkdir(parents=True, exist_ok=True)
    run_evaluation(
        entries,
        root,
        model=model,
        thinking=thinking,
        tag=tag,
        out_dir=out_path,
        provider=provider,
        base_url=base_url,
        api_key_env=api_key_env,
    )


@cli.command()
@click.option("--tasks", default="tasks-pairs", show_default=True)
@click.option("--out", default="evaluation/results", show_default=True)
@click.option("--model", default="glm-5.3-flash", show_default=True)
def blindness(tasks: str, out: str, model: str) -> None:
    """Run the text-only blindness gate (question only, no image)."""

    from .evaluation.blindness import run_blindness

    root = Path(tasks).resolve()
    entries = [e for e in _load_index(root) if e.get("twin_role") in (None, "a")]
    # Baselines come from the full index, not the evaluated sample.
    full = _load_index(Path("tasks").resolve()) if Path("tasks/index.json").is_file() else entries
    summary = run_blindness(entries, Path(out), model=model, baseline_entries=full)
    click.echo(
        f"blindness: {summary['tasks']} tasks, flagged answer types: {summary['flagged'] or 'none'}"
    )


@cli.command()
@click.option("--tasks", default="tasks", show_default=True)
@click.option("--out", default="evaluation/results", show_default=True)
@click.option("--model", default="glm-4.6v", show_default=True)
def ablation(tasks: str, out: str, model: str) -> None:
    """Compare full-board answers with zoomed-crop answers (diagnostic)."""

    from .evaluation.ablation import run_ablation

    root = Path(tasks).resolve()
    entries = [e for e in _load_index(root) if e["family"] == "defect_classification"]
    results_path = Path(out) / f"results_{model}.jsonl"
    full = {}
    if results_path.is_file():
        for line in results_path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                full[row["task_id"]] = row
    summary = run_ablation(entries, root, Path(out), model, full)
    click.echo(
        f"ablation: full {summary['full_image_accuracy']:.2f} -> crop {summary['crop_accuracy']:.2f} "
        f"({summary['recovered_by_crop']} recovered, {summary['lost_by_crop']} lost)"
    )


@cli.command()
@click.option("--results", default="evaluation/results", show_default=True)
@click.option("--out", default="docs/report", show_default=True)
def report(results: str, out: str) -> None:
    """Aggregate evaluation results into metrics, charts and tables."""

    from .evaluation.report import build_report

    repo_root = _resolve_repo_root()
    build_report(_resolve_repo_path(results, repo_root), _resolve_repo_path(out, repo_root))


@cli.command()
@click.option("--per-cell", default=3, show_default=True, help="Tasks per (family, difficulty) cell.")
@click.option("--skip-tests", is_flag=True, help="Skip running pytest unit tests.")
@click.pass_context
def reproduce(ctx: click.Context, per_cell: int, skip_tests: bool) -> None:
    """One-command rebuild: test, generate tasks/twins, validate, matrix, mutate, and report."""

    repo_root = _resolve_repo_root()
    if repo_root != Path.cwd().resolve():
        os.chdir(repo_root)
    if not skip_tests:
        click.echo("[1/7] Running pipeline unit tests...")
        subprocess.run([sys.executable, "-m", "pytest", "tests/test_pipeline.py", "-q"], check=True)
    else:
        click.echo("[1/7] Skipping unit tests (--skip-tests)")

    click.echo("[2/7] Verifying baseline repository...")
    if (repo_root / "repository/click").is_dir():
        try:
            ctx.invoke(baseline, repo="repository/click")
        except click.ClickException as exc:
            click.echo(f"note: {exc}", err=True)

    click.echo("[3/7] Generating primary tasks, twin pairs, and 90-deg rotation ablation...")
    _run_generate(
        out="tasks",
        per_cell=per_cell,
        families="all",
        difficulties="easy,medium,hard",
        seed=20261203,
        base_commit=DEFAULT_BASE_COMMIT,
        skip_validation=False,
        rotation=0,
        twins=False,
    )
    _run_generate(
        out="tasks-pairs",
        per_cell=1,
        families="all",
        difficulties="easy,medium,hard",
        seed=20261203,
        base_commit=DEFAULT_BASE_COMMIT,
        skip_validation=False,
        rotation=0,
        twins=True,
    )
    _run_generate(
        out="tasks-rotation",
        per_cell=1,
        families="all",
        difficulties="medium",
        seed=20261203,
        base_commit=DEFAULT_BASE_COMMIT,
        skip_validation=False,
        rotation=90,
        twins=False,
    )

    click.echo("[4/7] Running independent pixel-evidence validation gates...")
    for target in ("tasks", "tasks-pairs", "tasks-rotation"):
        ctx.invoke(validate, tasks=target)

    click.echo("[5/7] Running Harbor nop/oracle verification matrix...")
    ctx.invoke(matrix, tasks="tasks", out="evidence/matrix.json")
    ctx.invoke(matrix, tasks="tasks-pairs", out="evidence/matrix-pairs.json")
    ctx.invoke(matrix, tasks="tasks-rotation", out="evidence/matrix-rotation.json")

    click.echo("[6/7] Running verifier mutation suite & parametric stress sweep...")
    mutation_script = repo_root / "scripts" / "mutation_test.py"
    if mutation_script.is_file():
        subprocess.run([sys.executable, str(mutation_script)], check=True)
    ctx.invoke(stress_test, out="evidence/stress_test.json")

    click.echo("[7/7] Re-scoring cached model outputs and regenerating reports...")
    rescore_script = repo_root / "scripts" / "rescore.py"
    rescore_targets = [
        ("tasks/index.json", "evaluation/results"),
        ("tasks-pairs/index.json", "evaluation/results-pairs"),
        ("tasks-rotation/index.json", "evaluation/results-rotation"),
    ]
    if rescore_script.is_file():
        for idx_rel, eval_rel in rescore_targets:
            eval_dir = repo_root / eval_rel
            idx_path = repo_root / idx_rel
            if not (eval_dir.is_dir() and idx_path.is_file()):
                continue
            for resp in sorted(eval_dir.glob("response_*.jsonl")):
                model_name = resp.name[len("response_"):-len(".jsonl")]
                subprocess.run(
                    [
                        sys.executable,
                        str(rescore_script),
                        str(idx_path),
                        str(resp),
                        str(eval_dir / f"results_{model_name}.jsonl"),
                        model_name,
                    ],
                    check=True,
                )
    if (repo_root / "evaluation/results").is_dir():
        ctx.invoke(report, results="evaluation/results", out="docs/report")
    for script_name in ("pair_consistency.py", "rotation_ablation.py", "make_example_figure.py"):
        script_path = repo_root / "scripts" / script_name
        if script_path.is_file():
            subprocess.run([sys.executable, str(script_path)], check=True)

    click.echo("reproduce: complete (interactive workbench -> docs/report/showcase.html)")


@cli.command("stress-test")
@click.option("--out", default="evidence/stress_test.json", show_default=True)
@click.option("--samples", default=4, show_default=True, help="Boards per difficulty stress profile.")
def stress_test(out: str, samples: int) -> None:
    """Sweep parametric complexity & image degradation across quality gates."""

    from .config import Difficulty
    from .render import render

    profiles = [
        ("easy", Difficulty(14, 1, 0.0, 0.0, 1.0, 0.15)),
        ("medium", Difficulty(20, 2, 0.55, 0.012, 0.9, 0.45)),
        ("hard", Difficulty(26, 3, 0.95, 0.028, 0.78, 0.75)),
        ("stress_blur", Difficulty(26, 3, 1.80, 0.028, 0.78, 0.75)),
        ("stress_noise", Difficulty(26, 3, 0.95, 0.075, 0.78, 0.75)),
        ("stress_extreme", Difficulty(30, 3, 2.20, 0.090, 0.70, 0.90)),
    ]

    summary_rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, diff in profiles:
            contrasts = []
            inks = []
            passed = 0
            failures_seen: Counter[str] = Counter()
            for idx in range(samples):
                preset = "hard" if diff.components >= 26 else ("medium" if diff.components >= 20 else "easy")
                spec = build_task("defect_identification", preset, seed=9000 + idx * 17)
                img_path = tmp_dir / f"{name}_{idx}.png"
                render(spec.scene, img_path, difficulty=diff)
                rep = validate_task(spec, {"board.png": str(img_path)})
                contrasts.append(float(rep.metrics.get("min_body_contrast", 0.0)))
                inks.append(int(rep.metrics.get("min_label_ink", 0)))
                if rep.ok:
                    passed += 1
                else:
                    for bucket in _classify_gate_failures(rep.failures):
                        failures_seen[bucket] += 1
            summary_rows.append(
                {
                    "profile": name,
                    "components": diff.components,
                    "blur_sigma": diff.blur_sigma,
                    "noise_sigma": diff.noise_sigma,
                    "defect_scale": diff.defect_scale,
                    "samples": samples,
                    "passed": passed,
                    "mean_min_contrast": round(sum(contrasts) / len(contrasts), 2),
                    "mean_min_label_ink": round(sum(inks) / len(inks), 1),
                    "gate_failures": dict(failures_seen),
                }
            )
            click.echo(
                f"  {name:14s} | comp={diff.components:2d} blur={diff.blur_sigma:.2f} noise={diff.noise_sigma:.3f} "
                f"| contrast={summary_rows[-1]['mean_min_contrast']:5.2f} ink={summary_rows[-1]['mean_min_label_ink']:5.1f} "
                f"| gate={passed}/{samples}"
            )

    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"profiles": summary_rows}, indent=2) + "\n")
    click.echo(f"stress-test: wrote {out_path}")


@cli.command("verify-container")
@click.option("--task", "tasks_to_check", multiple=True, help="Task package path(s) to build and execute in Docker.")
def verify_container(tasks_to_check: tuple[str, ...]) -> None:
    """Build task Docker image and verify nop=0.0 & oracle=1.0 inside container."""

    targets = list(tasks_to_check) or ["tasks/vf-ident-easy-01", "tasks/vf-compare-easy-01"]
    repo_root = _resolve_repo_root()
    info = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if info.returncode != 0:
        raise click.ClickException(
            "Docker daemon is not reachable. Start Docker Desktop/engine to run container checks "
            f"(host-side equivalent `visionforge matrix` works without Docker).\n{info.stderr.strip()}"
        )

    for rel in targets:
        task_dir = _resolve_repo_path(rel, repo_root)
        if not (task_dir / "environment" / "Dockerfile").is_file():
            raise click.ClickException(f"not a packaged Harbor task: {task_dir}")
        tag = f"visionforge-check:{task_dir.name}".lower()
        click.echo(f"Building {tag} ...")
        subprocess.run(["docker", "build", "-t", tag, str(task_dir / "environment")], check=True)
        for mode in ("nop", "oracle"):
            with tempfile.TemporaryDirectory() as logs_dir:
                cmd = [
                    "docker",
                    "run",
                    "--rm",
                    "-v",
                    f"{task_dir / 'tests'}:/tests:ro",
                    "-v",
                    f"{logs_dir}:/logs/verifier",
                ]
                if mode == "oracle":
                    cmd += ["-v", f"{task_dir / 'solution'}:/solution:ro"]
                    inner = "bash /solution/solve.sh && bash /tests/test.sh"
                else:
                    inner = "bash /tests/test.sh"
                cmd += [tag, "bash", "-c", inner]
                subprocess.run(cmd, check=True)
                reward = _read_reward(Path(logs_dir) / "reward.txt")
                click.echo(f"  {task_dir.name} [{mode}] -> reward={reward}")
                expected_r = 1.0 if mode == "oracle" else 0.0
                if reward != expected_r:
                    raise click.ClickException(f"container {mode} reward {reward} != {expected_r}")


@cli.command()
@click.option("--results", default="evaluation/results", show_default=True)
@click.option("--out", default="docs/report", show_default=True)
@click.option("--open-browser", is_flag=True, help="Open docs/report/showcase.html in the default browser.")
@click.option("--serve", is_flag=True, help="Serve the workspace over HTTP on 127.0.0.1 for live inspection.")
@click.option("--port", default=8765, show_default=True)
def showcase(results: str, out: str, open_browser: bool, serve: bool, port: int) -> None:
    """Build (and optionally serve/open) the interactive Judge Showcase workbench."""

    from .evaluation.showcase import build_showcase

    repo_root = _resolve_repo_root()
    out_dir = _resolve_repo_path(out, repo_root)
    html_path = build_showcase(repo_root, out_dir)
    click.echo(f"showcase: wrote interactive workbench ({repo_root}) -> {html_path}")

    if serve:
        import functools
        import http.server

        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(repo_root))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
        url = f"http://127.0.0.1:{port}/{html_path.relative_to(repo_root).as_posix()}"
        click.echo(f"Serving at {url} (Ctrl+C to stop)")
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            server.shutdown()
    elif open_browser:
        webbrowser.open(html_path.as_uri())


@cli.command("human-eval")
@click.option("--tasks", default="tasks", show_default=True)
@click.option("--out", default="evaluation/results/human_baseline.json", show_default=True)
def human_eval(tasks: str, out: str) -> None:
    """Run an interactive 8-task human audit baseline (1 per family) in the terminal."""

    from .evaluation.showcase import _compact_task, _select_human_challenge
    from .scoring import score_answer

    root = Path(tasks).resolve()
    entries = _load_index(root)
    compact = [_compact_task(e, "primary", root.parent) for e in entries]
    sample = _select_human_challenge(compact)
    entry_by_id = {e["task_id"]: e for e in entries}

    rows = []
    for idx, item in enumerate(sample, 1):
        click.echo(f"\n[{idx}/{len(sample)}] {item['task_id']} ({item['family_title']}, {item['difficulty']})")
        for img in item["images"]:
            click.echo(f"  Image: {(root.parent / img.replace('../../', '')).resolve()}")
        click.echo(f"  Task : {item['question']}")
        raw_ans = click.prompt("  Your answer")
        payload: dict = {"answer": raw_ans, "confidence": 1.0, "evidence": "Human terminal audit."}
        if item["answer_type"] == "bbox":
            raw_box = click.prompt("  Bounding box x1,y1,x2,y2", default="0,0,0,0")
            payload["bounding_box"] = [int(v.strip()) for v in raw_box.split(",")]
        if item["answer_type"] == "compare":
            payload["defect_type"] = click.prompt("  Defect type")
        entry = entry_by_id[item["task_id"]]
        scored = score_answer(
            payload,
            {
                "task_id": entry["task_id"],
                "family": entry["family"],
                "difficulty": entry["difficulty"],
                "answer_type": entry["answer_type"],
                "expected": entry["expected"],
                "checks": entry["checks"],
                "weights": entry["weights"],
            },
        )
        rows.append({"task_id": item["task_id"], "family": item["family"], "expected": entry["expected"], "given": payload, **scored})
        click.echo(f"  -> reward={scored['reward']} checks={scored['checks']}")

    clean = [r for r in rows if r["expected"].get("answer") == "NONE"]
    summary = {
        "evaluator": "human-cli-audit",
        "tasks": len(rows),
        "mean_reward": round(sum(r["reward"] for r in rows) / max(len(rows), 1), 4),
        "answer_accuracy": round(sum(1 for r in rows if r["checks"].get("answer")) / max(len(rows), 1), 4),
        "clean_board_fp": round(sum(1 for r in clean if not r["checks"].get("answer")) / len(clean), 4) if clean else 0.0,
        "rows": rows,
    }
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    click.echo(f"\nhuman-eval saved -> {out_path} (accuracy={summary['answer_accuracy']}, mean_reward={summary['mean_reward']})")


if __name__ == "__main__":  # pragma: no cover
    cli()
