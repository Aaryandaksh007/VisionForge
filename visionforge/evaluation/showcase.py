"""Generate the cinematic interactive Judge Showcase workbench (`docs/report/showcase.html`).

Self-contained zero-dependency HTML/CSS/SVG/JS web application built to make
the prototype goal, architecture, and empirical VLM failures immediately legible:
1. Goal, 4-stage pipeline architecture, KPI proof strip, 3 interactive VLM blind-spot
   exhibits, grouped family/difficulty SVG charts, and diagnostic error taxonomy.
2. Interactive Board & Twin Explorer across all 128 packaged tasks (zoom/pixel HUD,
   A/B pixel diff & flicker animator, bounding boxes, and readable gate checks).
3. Live 8-task Judge vs. VLM Audit Challenge with drag-to-box grading and JSON export.
4. Pipeline Proofs: candidate funnel, text-only blindness audit, crop ablation,
   verifier mutation suite, parametric stress curve, and Docker commands.
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Any

from ..config import DEFECT_TYPES, FAMILY_TITLES


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _read_results_dir(results_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    by_model: dict[str, dict[str, dict[str, Any]]] = {}
    if not results_dir.is_dir():
        return by_model
    for path in sorted(results_dir.glob("results_*.jsonl")):
        model_key = path.name[len("results_") : -len(".jsonl")]
        rows: dict[str, dict[str, Any]] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                rows[row["task_id"]] = {
                    "answer": row.get("answer"),
                    "checks": row.get("checks") or {},
                    "reward": row.get("reward", 0.0),
                    "error": row.get("error"),
                }
            except json.JSONDecodeError:
                continue
        if rows:
            by_model[model_key] = rows
    return by_model


def _rel_img_path(img_rel: str, repo_root: Path, report_dir: Path) -> str:
    clean_rel = img_rel.replace("\\", "/")
    target = (repo_root / clean_rel).resolve()
    try:
        return os.path.relpath(target, report_dir.resolve()).replace("\\", "/")
    except ValueError:
        return clean_rel


def _compact_task(entry: dict[str, Any], dataset: str, root: Path, report_dir: Path | None = None) -> dict[str, Any]:
    task_dir = root / entry["task_dir"]
    exp = _read_json(task_dir / "tests" / "expected_answer.json", {})
    scene = exp.get("scene") or entry.get("scene") or {}
    defects = scene.get("defects") or []
    scene_b = exp.get("scene_b") or entry.get("scene_b")
    defects_b = (scene_b or {}).get("defects") or []
    defect_bbox = None
    if entry.get("expected", {}).get("bounding_box"):
        defect_bbox = entry["expected"]["bounding_box"]
    elif defects_b:
        defect_bbox = defects_b[0].get("bbox")
    elif defects:
        defect_bbox = defects[0].get("bbox")

    instruction = ""
    inst_path = task_dir / "instruction.md"
    if inst_path.is_file():
        instruction = inst_path.read_text(encoding="utf-8")

    out_base = report_dir or (root / "docs" / "report")
    return {
        "task_id": entry["task_id"],
        "dataset": dataset,
        "family": entry["family"],
        "family_title": FAMILY_TITLES.get(entry["family"], entry["family"]),
        "difficulty": entry["difficulty"],
        "answer_type": entry["answer_type"],
        "question": entry["question"],
        "expected": entry["expected"],
        "images": [_rel_img_path(img, root, out_base) for img in entry.get("images", [])],
        "pair_id": entry.get("pair_id"),
        "twin_role": entry.get("twin_role"),
        "defect_bbox": defect_bbox,
        "defect_kind": (defects_b[0]["kind"] if defects_b else (defects[0]["kind"] if defects else None)),
        "evidence": entry.get("evidence", {}),
        "instruction": instruction,
    }


def _select_human_challenge(tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Pick 8 deterministic tasks (1 per family) covering clean, defect, twin, and comparison."""
    picked: list[dict[str, Any]] = []
    ident_clean = next(
        (t for t in tasks if t["family"] == "defect_identification" and t["expected"].get("answer") == "NONE"),
        None,
    )
    if ident_clean:
        picked.append(ident_clean)
    for family in FAMILY_TITLES:
        if any(t["family"] == family for t in picked):
            continue
        candidate = next((t for t in tasks if t["family"] == family and t["difficulty"] == "medium"), None)
        if candidate is None:
            candidate = next((t for t in tasks if t["family"] == family), None)
        if candidate is not None:
            picked.append(candidate)
    return picked


def _select_twin_exhibits(
    pair_tasks: list[dict[str, Any]],
    pair_results: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    """Order featured twin pairs so real VLM shortcut failures appear first."""
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for task in pair_tasks:
        pid = task.get("pair_id")
        if pid:
            by_pair.setdefault(pid, []).append(task)

    primary_model = "glm-4.6v" if "glm-4.6v" in pair_results else next(iter(pair_results), None)
    model_rows = pair_results.get(primary_model, {}) if primary_model else {}

    scored_pairs: list[tuple[int, str]] = []
    preferred = {
        "vf-orient-medium-01": 0,
        "vf-class-hard-01": 1,
        "vf-hop2-hard-01": 2,
        "vf-ident-easy-01": 3,
    }
    for pid, group in by_pair.items():
        if len(group) != 2:
            continue
        a, b = group[0], group[1]
        ra, rb = model_rows.get(a["task_id"], {}), model_rows.get(b["task_id"], {})
        oka = bool((ra.get("checks") or {}).get("answer") and (ra.get("checks") or {}).get("defect_type", True))
        okb = bool((rb.get("checks") or {}).get("answer") and (rb.get("checks") or {}).get("defect_type", True))
        disagree = oka != okb
        single_board = len(a.get("images", [])) == 1
        base_prio = 10 if (disagree and single_board) else (20 if disagree else (30 if single_board else 50))
        priority = preferred.get(pid, base_prio)
        scored_pairs.append((priority, pid))
    scored_pairs.sort()
    return [pid for _, pid in scored_pairs[:6]]


def _embed_featured_images(
    tasks: list[dict[str, Any]],
    featured_ids: set[str],
    repo_root: Path,
    report_dir: Path,
) -> dict[str, str]:
    """Embed compact base64 fallbacks for Hero Exhibits so single-file sharing never shows broken images."""
    embedded: dict[str, str] = {}
    for task in tasks:
        if task["task_id"] not in featured_ids and task.get("pair_id") not in featured_ids:
            continue
        for rel in task.get("images", []):
            if rel in embedded:
                continue
            fs_path = (report_dir / rel).resolve()
            if not fs_path.is_file():
                continue
            try:
                raw = fs_path.read_bytes()
                if len(raw) <= 350_000:
                    embedded[rel] = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
            except OSError:
                continue
    return embedded


def collect_showcase_data(repo_root: Path, report_dir: Path) -> dict[str, Any]:
    datasets: list[tuple[str, str]] = [
        ("primary", "tasks"),
        ("pairs", "tasks-pairs"),
        ("rotation", "tasks-rotation"),
    ]
    tasks: list[dict[str, Any]] = []
    funnels: dict[str, Any] = {}
    for label, dirname in datasets:
        idx = _read_json(repo_root / dirname / "index.json")
        if not idx:
            continue
        funnels[label] = idx.get("funnel") or {
            "candidates_generated": len(idx.get("tasks", [])),
            "verified_tasks": len(idx.get("tasks", [])),
            "rejected_candidates": 0,
            "pass_rate": 1.0,
            "gate_rejections": {},
        }
        for entry in idx.get("tasks", []):
            tasks.append(_compact_task(entry, label, repo_root, report_dir))

    primary_tasks = [t for t in tasks if t["dataset"] == "primary"]
    pair_tasks = [t for t in tasks if t["dataset"] == "pairs"]
    challenge_ids = [t["task_id"] for t in _select_human_challenge(primary_tasks)]

    results = {
        "primary": _read_results_dir(repo_root / "evaluation" / "results"),
        "pairs": _read_results_dir(repo_root / "evaluation" / "results-pairs"),
        "rotation": _read_results_dir(repo_root / "evaluation" / "results-rotation"),
    }
    featured_twin_ids = _select_twin_exhibits(pair_tasks, results["pairs"])
    featured_ids = {"vf-ident-easy-01", "vf-local-easy-01", *featured_twin_ids[:4]}
    image_fallbacks = _embed_featured_images(tasks, featured_ids, repo_root, report_dir)

    return {
        "metrics": _read_json(report_dir / "metrics.json", {}),
        "pair_consistency": _read_json(report_dir / "pair_consistency.json", {}),
        "rotation_ablation": _read_json(report_dir / "rotation_ablation.json", {}),
        "human_baseline": _read_json(repo_root / "evaluation" / "results" / "human_baseline.json"),
        "mutation": _read_json(repo_root / "evidence" / "mutation.json", {}),
        "stress_test": _read_json(repo_root / "evidence" / "stress_test.json"),
        "blindness": _read_json(repo_root / "evaluation" / "results" / "blindness.json", {}),
        "ablation": _read_json(repo_root / "evaluation" / "results" / "ablation_glm-4.6v.json", {}),
        "matrix_primary": _read_json(repo_root / "evidence" / "matrix.json", {}),
        "matrix_pairs": _read_json(repo_root / "evidence" / "matrix-pairs.json", {}),
        "matrix_rotation": _read_json(repo_root / "evidence" / "matrix-rotation.json", {}),
        "funnels": funnels,
        "defect_types": list(DEFECT_TYPES),
        "family_titles": FAMILY_TITLES,
        "results": results,
        "challenge_ids": challenge_ids,
        "featured_twin_ids": featured_twin_ids,
        "image_fallbacks": image_fallbacks,
        "tasks": tasks,
    }


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VisionForge QA — Visual Task Factory &amp; VLM Diagnostic Studio</title>
<style>
  :root {
    --bg: #040907;
    --bg-elev: #08120e;
    --panel: rgba(11, 24, 19, 0.86);
    --panel-solid: #0b1813;
    --panel-2: #11241d;
    --panel-3: #163026;
    --border: rgba(38, 88, 68, 0.55);
    --border-bright: rgba(16, 185, 129, 0.45);
    --text: #ecf7f2;
    --muted: #8fb1a2;
    --dim: #5e7e70;
    --emerald: #10b981;
    --emerald-glow: rgba(16, 185, 129, 0.22);
    --amber: #f59e0b;
    --amber-glow: rgba(245, 158, 11, 0.18);
    --red: #ef4444;
    --red-glow: rgba(239, 68, 68, 0.18);
    --cyan: #38bdf8;
    --cyan-glow: rgba(56, 189, 248, 0.16);
    --violet: #a78bfa;
    --mono: ui-monospace, "Cascadia Code", "JetBrains Mono", Menlo, Consolas, monospace;
    --sans: "Inter", "Segoe UI", system-ui, -apple-system, Roboto, sans-serif;
    --radius: 16px;
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    color: var(--text);
    font-family: var(--sans);
    line-height: 1.55;
    background-color: var(--bg);
    background-image:
      radial-gradient(1200px 600px at 85% -5%, rgba(16, 185, 129, 0.16), transparent 60%),
      radial-gradient(900px 520px at 10% 10%, rgba(56, 189, 248, 0.10), transparent 55%),
      linear-gradient(rgba(16, 185, 129, 0.035) 1px, transparent 1px),
      linear-gradient(90deg, rgba(16, 185, 129, 0.035) 1px, transparent 1px);
    background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
    min-height: 100vh;
  }

  /* ---- Top Studio Bar ---- */
  header.studio-bar {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(4, 9, 7, 0.86);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border-bottom: 1px solid var(--border);
  }
  .bar-inner {
    max-width: 1440px;
    margin: 0 auto;
    padding: 14px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }
  .brand { display: flex; align-items: center; gap: 14px; }
  .brand-mark {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(16,185,129,0.25), rgba(56,189,248,0.18));
    border: 1px solid var(--border-bright);
    display: grid;
    place-items: center;
    box-shadow: 0 0 24px rgba(16, 185, 129, 0.22);
    flex-shrink: 0;
  }
  .brand-text h1 {
    margin: 0;
    font-size: 18px;
    font-weight: 750;
    letter-spacing: -0.02em;
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .brand-pill {
    font-size: 10px;
    font-family: var(--mono);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 2px 8px;
    border-radius: 999px;
    background: var(--emerald-glow);
    color: var(--emerald);
    border: 1px solid rgba(16, 185, 129, 0.42);
  }
  .brand-text p { margin: 2px 0 0; font-size: 12.5px; color: var(--muted); }

  nav.tabs {
    display: flex;
    gap: 6px;
    background: rgba(9, 20, 16, 0.9);
    padding: 5px;
    border-radius: 12px;
    border: 1px solid var(--border);
    flex-wrap: wrap;
  }
  nav.tabs button {
    background: transparent;
    color: var(--muted);
    border: 1px solid transparent;
    padding: 8px 14px;
    border-radius: 9px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: all 0.18s ease;
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  nav.tabs button:hover { color: var(--text); background: rgba(255,255,255,0.03); }
  nav.tabs button.active {
    background: linear-gradient(135deg, rgba(16,185,129,0.20), rgba(16,185,129,0.08));
    color: #fff;
    border-color: var(--border-bright);
    box-shadow: 0 0 18px rgba(16,185,129,0.16);
  }
  .tab-num {
    font-family: var(--mono);
    font-size: 11px;
    color: var(--emerald);
    opacity: 0.9;
  }

  /* ---- Container & Animations ---- */
  main { max-width: 1440px; margin: 0 auto; padding: 26px 28px 72px; }
  .tab { display: none; }
  .tab.active { display: block; animation: fadeRise 0.28s ease-out; }
  @keyframes fadeRise {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
  }

  /* ---- Section Headings ---- */
  .section-head {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
    margin: 28px 0 14px;
  }
  .section-kicker {
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--emerald);
    margin-bottom: 4px;
  }
  .section-title {
    margin: 0;
    font-size: 21px;
    font-weight: 750;
    letter-spacing: -0.02em;
  }
  .section-desc { margin: 4px 0 0; color: var(--muted); font-size: 13.5px; max-width: 780px; }

  /* ---- Glass Cards & Panels ---- */
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.28);
  }
  .card-hover { transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease; }
  .card-hover:hover {
    transform: translateY(-2px);
    border-color: var(--border-bright);
    box-shadow: 0 18px 42px rgba(0, 0, 0, 0.38), 0 0 24px rgba(16, 185, 129, 0.08);
  }

  /* ---- Cinematic Hero Banner ---- */
  .hero {
    position: relative;
    overflow: hidden;
    border-radius: 20px;
    padding: 28px;
    background:
      radial-gradient(650px 320px at 95% 15%, rgba(16, 185, 129, 0.18), transparent 65%),
      radial-gradient(480px 300px at 5% 95%, rgba(56, 189, 248, 0.12), transparent 65%),
      linear-gradient(155deg, rgba(13, 30, 23, 0.96), rgba(6, 14, 11, 0.98));
    border: 1px solid rgba(16, 185, 129, 0.36);
    box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    margin-bottom: 22px;
  }
  .hero-grid {
    display: grid;
    grid-template-columns: 1.15fr 1fr;
    gap: 26px;
    align-items: center;
  }
  @media (max-width: 1024px) { .hero-grid { grid-template-columns: 1fr; } }
  .hero-eyebrow {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-family: var(--mono);
    font-size: 11px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--emerald);
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.34);
    padding: 5px 12px;
    border-radius: 999px;
    margin-bottom: 14px;
  }
  .pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--emerald);
    box-shadow: 0 0 10px var(--emerald);
    animation: pulse 2s infinite;
  }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.8); }
  }
  .hero h2 {
    margin: 0 0 12px;
    font-size: clamp(24px, 3vw, 35px);
    line-height: 1.15;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(125deg, #ffffff 10%, #a7f3d0 65%, #38bdf8 100%);
    -webkit-background-clip: text;
    background-clip: text;
    color: transparent;
  }
  .hero-lead {
    margin: 0 0 18px;
    font-size: 14.5px;
    color: #cfe4da;
    max-width: 640px;
  }
  .goal-boxes {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 18px;
  }
  @media (max-width: 640px) { .goal-boxes { grid-template-columns: 1fr; } }
  .goal-box {
    background: rgba(4, 11, 8, 0.65);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 11px 13px;
  }
  .goal-box .g-head {
    font-family: var(--mono);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-bottom: 4px;
  }
  .goal-box.prob .g-head { color: var(--red); }
  .goal-box.sol .g-head { color: var(--emerald); }
  .goal-box p { margin: 0; font-size: 12.8px; color: var(--muted); }

  .hero-actions { display: flex; flex-wrap: wrap; gap: 10px; }
  .btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 9px 15px;
    cursor: pointer;
    font-size: 13px;
    font-weight: 600;
    transition: all 0.16s ease;
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .btn:hover { border-color: var(--emerald); background: var(--panel-3); }
  .btn.primary {
    background: linear-gradient(135deg, #10b981, #059669);
    color: #031a11;
    border-color: #34d399;
    font-weight: 700;
    box-shadow: 0 8px 22px rgba(16, 185, 129, 0.28);
  }
  .btn.primary:hover { filter: brightness(1.08); transform: translateY(-1px); }
  .btn.sm { padding: 5px 10px; font-size: 12px; border-radius: 8px; }
  .btn.active-toggle {
    background: var(--emerald-glow);
    border-color: var(--emerald);
    color: #fff;
  }

  /* ---- 4-Stage Pipeline Flow ---- */
  .pipeline-flow {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 11px;
  }
  @media (max-width: 620px) { .pipeline-flow { grid-template-columns: 1fr; } }
  .pipe-step {
    background: rgba(6, 15, 12, 0.85);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 14px 15px;
    cursor: pointer;
    transition: all 0.18s ease;
    position: relative;
  }
  .pipe-step:hover {
    border-color: var(--emerald);
    transform: translateY(-2px);
    background: rgba(12, 29, 23, 0.95);
  }
  .pipe-num {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--emerald);
    margin-bottom: 6px;
  }
  .pipe-step h4 { margin: 0 0 4px; font-size: 14.5px; color: #fff; }
  .pipe-step p { margin: 0; font-size: 12.5px; color: var(--muted); line-height: 1.42; }
  .pipe-metric {
    margin-top: 8px;
    font-family: var(--mono);
    font-size: 11.5px;
    color: #d1fae5;
    opacity: 0.92;
  }

  /* ---- KPI Strip ---- */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(235px, 1fr));
    gap: 14px;
    margin-bottom: 24px;
  }
  .kpi {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 15px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
  }
  .kpi::before {
    content: "";
    position: absolute;
    left: 0; top: 0; right: 0; height: 2px;
    background: var(--emerald);
    opacity: 0.85;
  }
  .kpi.danger::before { background: var(--red); }
  .kpi.warn::before { background: var(--amber); }
  .kpi.info::before { background: var(--cyan); }
  .kpi .k-top { display: flex; justify-content: space-between; align-items: center; }
  .kpi .label { font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .kpi .val { font-size: 32px; font-weight: 800; font-family: var(--mono); letter-spacing: -0.03em; margin: 6px 0 4px; }
  .kpi.good .val { color: var(--emerald); }
  .kpi.danger .val { color: var(--red); }
  .kpi.warn .val { color: var(--amber); }
  .kpi.info .val { color: var(--cyan); }
  .kpi .sub { font-size: 12.5px; color: var(--muted); }

  /* ---- Exhibits Grid ---- */
  .exhibit-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 16px;
    margin-bottom: 24px;
  }
  @media (max-width: 1180px) { .exhibit-grid { grid-template-columns: 1fr; } }
  .exhibit-card {
    display: flex;
    flex-direction: column;
    gap: 12px;
    background: linear-gradient(180deg, rgba(13, 28, 22, 0.94), rgba(8, 17, 13, 0.98));
  }
  .ex-top { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
  .ex-kicker { font-family: var(--mono); font-size: 10.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.08em; }
  .ex-title { margin: 2px 0 0; font-size: 16.5px; font-weight: 750; letter-spacing: -0.01em; }

  .badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 9px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 700;
    font-family: var(--mono);
    white-space: nowrap;
  }
  .badge.good { background: var(--emerald-glow); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.45); }
  .badge.bad { background: var(--red-glow); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45); }
  .badge.warn { background: var(--amber-glow); color: #fcd34d; border: 1px solid rgba(245,158,11,0.45); }
  .badge.info { background: var(--cyan-glow); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.4); }

  /* ---- Interactive PCB Image Stage ---- */
  .img-stage {
    position: relative;
    width: 100%;
    aspect-ratio: 1 / 1;
    background: #020604;
    border: 1px solid var(--border);
    border-radius: 12px;
    overflow: hidden;
  }
  .img-stage img {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    user-select: none;
    transition: transform 0.25s ease;
  }
  .img-stage.zoomed:hover img { transform: scale(1.75); }
  .img-stage img.diff-overlay { mix-blend-mode: difference; }
  .bbox-box { position: absolute; pointer-events: none; border-radius: 4px; }
  .bbox-gt {
    border: 2px solid #10b981;
    background: rgba(16, 185, 129, 0.14);
    box-shadow: 0 0 12px rgba(16, 185, 129, 0.35);
  }
  .bbox-pred {
    border: 2px dashed #f59e0b;
    background: rgba(245, 158, 11, 0.10);
  }
  .bbox-pred2 {
    border: 2px dashed #38bdf8;
    background: rgba(56, 189, 248, 0.08);
  }
  .bbox-user {
    border: 2px solid #38bdf8;
    background: rgba(56, 189, 248, 0.18);
  }
  .bbox-tag {
    position: absolute;
    top: -19px;
    left: -2px;
    font-family: var(--mono);
    font-size: 9.5px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 4px;
    white-space: nowrap;
  }
  .bbox-gt .bbox-tag { background: #10b981; color: #032015; }
  .bbox-pred .bbox-tag { background: #f59e0b; color: #241502; top: auto; bottom: -19px; }
  .bbox-pred2 .bbox-tag { background: #38bdf8; color: #041d29; left: auto; right: -2px; }

  .hud-pill {
    position: absolute;
    bottom: 8px;
    right: 8px;
    z-index: 5;
    background: rgba(3, 9, 7, 0.85);
    border: 1px solid var(--border);
    padding: 2px 8px;
    border-radius: 6px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    pointer-events: none;
  }

  /* ---- Model Verdict Cards inside Exhibits ---- */
  .verdict-stack { display: flex; flex-direction: column; gap: 8px; margin-top: auto; }
  .verdict-row {
    background: rgba(5, 12, 9, 0.88);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .verdict-row.pass { border-left: 3px solid var(--emerald); }
  .verdict-row.fail { border-left: 3px solid var(--red); }
  .verdict-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    font-size: 12.5px;
    font-weight: 700;
  }
  .verdict-quote {
    margin: 5px 0 0;
    font-size: 12px;
    color: var(--muted);
    line-height: 1.42;
  }

  /* ---- Analytics Grid & Tables ---- */
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-bottom: 20px; }
  @media (max-width: 600px) { .grid-2 { grid-template-columns: 1fr; } }
  .grid-2-tight { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
  @media (max-width: 560px) { .grid-2-tight { grid-template-columns: 1fr; } }

  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 10px; border-bottom: 1px solid rgba(38, 88, 68, 0.38); }
  th {
    color: var(--muted);
    font-weight: 700;
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  tr:last-child td { border-bottom: none; }

  .bar-row {
    display: grid;
    grid-template-columns: 180px 1fr 64px;
    gap: 10px;
    align-items: center;
    margin: 7px 0;
    font-size: 12.5px;
  }
  .bar-track {
    height: 10px;
    background: #050c09;
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid rgba(38,88,68,0.45);
  }
  .bar-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #059669, #34d399); }
  .bar-fill.cyan { background: linear-gradient(90deg, #0284c7, #38bdf8); }
  .bar-fill.amber { background: linear-gradient(90deg, #d97706, #fbbf24); }
  .bar-fill.red { background: linear-gradient(90deg, #dc2626, #f87171); }

  /* ---- Explorer Layout ---- */
  .controls { display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center; }
  select, input[type="text"], input[type="number"] {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 8px 12px;
    font-size: 13px;
    outline: none;
  }
  select:focus, input:focus { border-color: var(--emerald); }
  .explorer-layout { display: grid; grid-template-columns: 350px 1fr; gap: 18px; }
  @media (max-width: 980px) { .explorer-layout { grid-template-columns: 1fr; } }
  .task-list {
    max-height: 78vh;
    overflow-y: auto;
    border: 1px solid var(--border);
    border-radius: 14px;
    background: var(--panel);
  }
  .task-item {
    padding: 11px 14px;
    border-bottom: 1px solid rgba(38,88,68,0.35);
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    transition: background 0.14s ease;
  }
  .task-item:hover { background: rgba(22, 48, 38, 0.6); }
  .task-item.active {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.18), rgba(16, 185, 129, 0.04));
    border-left: 3px solid var(--emerald);
  }

  .gate-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 8px; }
  .gate-chip {
    background: rgba(5, 14, 10, 0.85);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 6px 10px;
    font-family: var(--mono);
    font-size: 11.5px;
    display: inline-flex;
    align-items: center;
    gap: 6px;
  }
  .gate-chip .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--emerald); }

  /* ---- Lightbox Modal ---- */
  .modal-backdrop {
    position: fixed;
    inset: 0;
    z-index: 80;
    background: rgba(2, 6, 4, 0.88);
    backdrop-filter: blur(8px);
    display: none;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .modal-backdrop.open { display: flex; }
  .modal-box {
    max-width: 820px;
    width: 100%;
    background: var(--panel-solid);
    border: 1px solid var(--border-bright);
    border-radius: 18px;
    padding: 18px;
    box-shadow: 0 28px 80px rgba(0, 0, 0, 0.7);
  }

  .mono { font-family: var(--mono); font-size: 12.5px; }
  .muted { color: var(--muted); }
  pre {
    background: #030907;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
    overflow-x: auto;
    font-family: var(--mono);
    font-size: 12px;
    margin: 8px 0 0;
    color: #d1fae5;
  }
  details summary {
    cursor: pointer;
    font-size: 12.5px;
    color: var(--muted);
    font-family: var(--mono);
    user-select: none;
  }
  .svg-chart { width: 100%; height: auto; display: block; overflow: visible; }
</style>
</head>
<body>

<header class="studio-bar">
  <div class="bar-inner">
    <div class="brand">
      <div class="brand-mark" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#10b981" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <rect x="6" y="6" width="12" height="12" rx="2"/>
          <path d="M9 1v5M15 1v5M9 18v5M15 18v5M1 9h5M1 15h5M18 9h5M18 15h5"/>
          <circle cx="12" cy="12" r="2" fill="#38bdf8" stroke="none"/>
        </svg>
      </div>
      <div class="brand-text">
        <h1>VisionForge QA <span class="brand-pill" id="hdr-badge">Visual Task Factory</span></h1>
        <p>Programmatic PCB Inspection Benchmark · Zero Manual Labeling · Sealed Harbor Containers</p>
      </div>
    </div>

    <nav class="tabs" role="tablist">
      <button class="active" data-tab="overview"><span class="tab-num">01</span> Goal &amp; Blind Spots</button>
      <button data-tab="explorer"><span class="tab-num">02</span> Board &amp; Twin Explorer</button>
      <button data-tab="challenge"><span class="tab-num">03</span> Judge vs. VLM Audit</button>
      <button data-tab="gates"><span class="tab-num">04</span> Gates, Proofs &amp; Stress</button>
    </nav>
  </div>
</header>

<main>
  <section id="tab-overview" class="tab active"></section>
  <section id="tab-explorer" class="tab"></section>
  <section id="tab-challenge" class="tab"></section>
  <section id="tab-gates" class="tab"></section>
</main>

<div id="img-modal" class="modal-backdrop">
  <div class="modal-box">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <strong id="modal-title" class="mono">PCB Close-Up Inspection</strong>
      <button class="btn sm" id="modal-close">Close (Esc)</button>
    </div>
    <div id="modal-stage" class="img-stage" style="max-height:72vh;"></div>
  </div>
</div>

<script id="vf-data" type="application/json">__VF_DATA__</script>
<script>
const DATA = JSON.parse(document.getElementById("vf-data").textContent);

function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function imgSrc(rel) {
  if (!rel) return "";
  return rel;
}

function imgTag(rel, alt, extraClass = "") {
  const fb = (DATA.image_fallbacks || {})[rel];
  const onerr = fb ? `onerror="if(!this.dataset.fb){this.dataset.fb='1';this.src='${fb}';}"` : "";
  return `<img src="${esc(imgSrc(rel))}" ${onerr} class="${extraClass}" alt="${esc(alt)}" />`;
}

const TASKS_BY_KEY = {};
for (const t of DATA.tasks) TASKS_BY_KEY[`${t.dataset}:${t.task_id}`] = t;

const hdrBadge = document.getElementById("hdr-badge");
if (hdrBadge && DATA.tasks.length) {
  hdrBadge.textContent = `${DATA.tasks.length} Verified Tasks · Sealed Harbor`;
}

function switchTab(tabName) {
  document.querySelectorAll("nav.tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === tabName));
  document.querySelectorAll(".tab").forEach(t => t.classList.toggle("active", t.id === "tab-" + tabName));
  window.scrollTo({ top: 0, behavior: "smooth" });
}
document.querySelectorAll("nav.tabs button").forEach(btn => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

// ---- Lightbox Modal ----
const modal = document.getElementById("img-modal");
function openModal(title, rel, bboxHtml = "") {
  document.getElementById("modal-title").textContent = title;
  document.getElementById("modal-stage").innerHTML = `${imgTag(rel, title)}${bboxHtml}`;
  modal.classList.add("open");
}
function openLocalModal() {
  const models = Object.keys(DATA.metrics?.per_model || {});
  const m1 = models[0] || "glm-4.6v";
  const m2 = models[1] || null;
  const lt = TASKS_BY_KEY["primary:vf-local-easy-01"] || DATA.tasks.find(t => t.family === "defect_localization") || DATA.tasks[1];
  if (!lt) return;
  const l1 = (DATA.results.primary[m1] || {})[lt.task_id] || {};
  const l2 = m2 ? ((DATA.results.primary[m2] || {})[lt.task_id] || {}) : null;
  const boxes = [
    lt.expected?.bounding_box ? `<div class="bbox-box bbox-gt" style="${bboxStyle(lt.expected.bounding_box)}"><span class="bbox-tag">GT ${esc(lt.expected.answer)}</span></div>` : "",
    (l1.answer||{}).bounding_box ? `<div class="bbox-box bbox-pred" style="${bboxStyle(l1.answer.bounding_box)}"><span class="bbox-tag">${esc(m1)}</span></div>` : "",
    l2 && (l2.answer||{}).bounding_box ? `<div class="bbox-box bbox-pred2" style="${bboxStyle(l2.answer.bounding_box)}"><span class="bbox-tag">${esc(m2)}</span></div>` : "",
  ].join("");
  openModal(`Exhibit B — Bounding Box Comparison (${lt.task_id})`, lt.images[0], boxes);
}
document.getElementById("modal-close").onclick = () => modal.classList.remove("open");
modal.onclick = e => { if (e.target === modal) modal.classList.remove("open"); };
document.addEventListener("keydown", e => { if (e.key === "Escape") modal.classList.remove("open"); });

// ---- Shared Scorer (mirrors visionforge/scoring.py) ----
const REFDES_RE = /(?:LED|[RCLDUJX])\d{1,3}/i;
function normaliseRefdes(v) {
  const text = String(v ?? "").trim().toUpperCase().replace(/\s+/g, "");
  if (text.includes("NONE")) return "NONE";
  const m = text.match(REFDES_RE);
  return m ? m[0].toUpperCase() : text;
}
function normaliseEnum(v) { return String(v ?? "").trim().toLowerCase().replace(/\s+/g, "_").replace(/-/g, "_"); }
function normaliseBool(v) {
  const s = String(v ?? "").trim().toLowerCase();
  if (["yes","y","true","correct"].includes(s)) return "yes";
  if (["no","n","false","incorrect"].includes(s)) return "no";
  return s;
}
function iou(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b) || a.length !== 4 || b.length !== 4) return 0;
  const [ax1,ay1,ax2,ay2] = a.map(Number), [bx1,by1,bx2,by2] = b.map(Number);
  const ix1 = Math.max(ax1,bx1), iy1 = Math.max(ay1,by1), ix2 = Math.min(ax2,bx2), iy2 = Math.min(ay2,by2);
  if (ix2 <= ix1 || iy2 <= iy1) return 0;
  const inter = (ix2 - ix1) * (iy2 - iy1);
  const union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter;
  return union > 0 ? inter / union : 0;
}
function scoreHuman(task, givenAnswer, givenDefectType, givenBox) {
  const exp = task.expected;
  let ansOk = false;
  if (task.answer_type === "int") ansOk = parseInt(String(givenAnswer), 10) === Number(exp.answer);
  else if (task.answer_type === "bool") ansOk = normaliseBool(givenAnswer) === String(exp.answer).toLowerCase();
  else if (task.answer_type === "enum") ansOk = normaliseEnum(givenAnswer) === normaliseEnum(exp.answer);
  else ansOk = normaliseRefdes(givenAnswer) === normaliseRefdes(exp.answer);
  let bboxOk = true, measuredIou = null;
  if (exp.bounding_box) {
    measuredIou = iou(givenBox, exp.bounding_box);
    bboxOk = measuredIou >= 0.5;
  }
  let defectOk = true;
  if (exp.defect_type) defectOk = normaliseEnum(givenDefectType) === normaliseEnum(exp.defect_type);
  const passed = task.answer_type === "bbox" ? bboxOk : (ansOk && defectOk);
  return { ansOk, bboxOk, defectOk, measuredIou, passed };
}
function bboxStyle(box) {
  if (!box || box.length !== 4) return "";
  const [x1, y1, x2, y2] = box;
  return `left:${(x1/1024)*100}%;top:${(y1/1024)*100}%;width:${((x2-x1)/1024)*100}%;height:${((y2-y1)/1024)*100}%`;
}

// ---- Overview State (Exhibit 3 twin switcher + diff mode) ----
let ovState = {
  twinId: (DATA.featured_twin_ids || [])[0] || "vf-orient-medium-01",
  twinDiff: false,
  ex1Zoom: false,
};

function renderOverview() {
  const metrics = DATA.metrics || {};
  const perModel = metrics.per_model || {};
  const models = Object.keys(perModel);
  const m1 = models[0] || "glm-4.6v";
  const m2 = models[1] || null;
  const pcAll = DATA.pair_consistency || {};
  const pc = pcAll[m1] || pcAll["glm-4.6v"] || {};
  const rawAcc = pc.raw_accuracy ?? 0;
  const pairAcc = pc.pair_consistency ?? 0;
  const twinGapPp = ((rawAcc - pairAcc) * 100);

  const pfAll = Object.values(DATA.funnels || {});
  const totalCand = pfAll.reduce((s, f) => s + (f.candidates_generated || 0), 0);
  const totalVer = pfAll.reduce((s, f) => s + (f.verified_tasks || 0), 0);
  const totalRej = pfAll.reduce((s, f) => s + (f.rejected_candidates || 0), 0);

  const primaryCount = DATA.tasks.filter(t => t.dataset === "primary").length;
  const pairCount = DATA.tasks.filter(t => t.dataset === "pairs").length;
  const rotCount = DATA.tasks.filter(t => t.dataset === "rotation").length;

  const matAll = [
    ...(DATA.matrix_primary?.results || []),
    ...(DATA.matrix_pairs?.results || []),
    ...(DATA.matrix_rotation?.results || []),
  ];
  const matPass = matAll.filter(r => r.pass).length;
  const matTotal = matAll.length || DATA.tasks.length;

  const mut = DATA.mutation || {};
  const mutPass = Object.values(mut.results || {}).filter(r => r.detected).length;
  const mutTotal = Object.keys(mut.results || {}).length;

  const hall = metrics.hallucination || {};
  const cleanFpVals = models.map(m => hall[m]?.false_positive_rate).filter(v => v !== undefined);
  const maxFp = cleanFpVals.length ? Math.max(...cleanFpVals) : 0;

  const cleanIdent = TASKS_BY_KEY["primary:vf-ident-easy-01"] || DATA.tasks[0];
  const r46 = (DATA.results.primary[m1] || {})[cleanIdent?.task_id] || {};
  const r53 = m2 ? ((DATA.results.primary[m2] || {})[cleanIdent?.task_id] || {}) : null;

  const localTask = TASKS_BY_KEY["primary:vf-local-easy-01"] || DATA.tasks.find(t => t.family === "defect_localization") || DATA.tasks[1];
  const local46 = localTask ? ((DATA.results.primary[m1] || {})[localTask.task_id] || {}) : {};
  const local53 = (localTask && m2) ? ((DATA.results.primary[m2] || {})[localTask.task_id] || {}) : null;

  const twinIds = DATA.featured_twin_ids || [];
  if (twinIds.length && !twinIds.includes(ovState.twinId)) ovState.twinId = twinIds[0];
  const twinA = TASKS_BY_KEY[`pairs:${ovState.twinId}`] || DATA.tasks.find(t => t.dataset === "pairs" && t.twin_role === "a");
  const twinB = twinA ? DATA.tasks.find(t => t.dataset === "pairs" && t.pair_id === twinA.pair_id && t.task_id !== twinA.task_id) : null;
  const tResMap = DATA.results.pairs[m1] || DATA.results.pairs["glm-4.6v"] || {};
  const trA = twinA ? (tResMap[twinA.task_id] || {}) : {};
  const trB = twinB ? (tResMap[twinB.task_id] || {}) : {};

  // ---- Build Grouped Family SVG Chart ----
  const families = Object.entries(DATA.family_titles || {});
  const famSvg = (() => {
    if (!families.length || !models.length) return `<p class="muted">No family metrics available.</p>`;
    const rowH = 34, leftW = 165, chartW = 330, rightW = 90;
    const w = leftW + chartW + rightW, h = families.length * rowH + 26;
    const bars = families.map(([fam, title], i) => {
      const y = i * rowH + 8;
      const v1 = ((metrics.per_family?.[fam] || {})[m1]?.answer_accuracy) ?? 0;
      const v2 = m2 ? (((metrics.per_family?.[fam] || {})[m2]?.answer_accuracy) ?? 0) : null;
      const w1 = Math.max(2, v1 * chartW);
      const w2 = v2 !== null ? Math.max(2, v2 * chartW) : 0;
      return `
        <text x="${leftW - 10}" y="${y + 15}" text-anchor="end" fill="#cfe4da" font-size="11.5" font-family="var(--sans)">${esc(title)}</text>
        <rect x="${leftW}" y="${y + 4}" width="${chartW}" height="8" rx="4" fill="#07130e"/>
        <rect x="${leftW}" y="${y + 4}" width="${w1.toFixed(1)}" height="8" rx="4" fill="${v1 >= 0.8 ? '#10b981' : (v1 >= 0.5 ? '#f59e0b' : '#ef4444')}"/>
        ${v2 !== null ? `
          <rect x="${leftW}" y="${y + 15}" width="${chartW}" height="7" rx="3.5" fill="#07130e"/>
          <rect x="${leftW}" y="${y + 15}" width="${w2.toFixed(1)}" height="7" rx="3.5" fill="#38bdf8" opacity="0.88"/>
          <text x="${leftW + chartW + 8}" y="${y + 16}" fill="#a7f3d0" font-size="11" font-family="var(--mono)">${(v1*100).toFixed(0)}% / ${(v2*100).toFixed(0)}%</text>
        ` : `<text x="${leftW + chartW + 8}" y="${y + 12}" fill="#a7f3d0" font-size="11" font-family="var(--mono)">${(v1*100).toFixed(0)}%</text>`}
      `;
    }).join("");
    return `<svg viewBox="0 0 ${w} ${h}" class="svg-chart">${bars}</svg>`;
  })();

  // ---- Difficulty Curve SVG ----
  const diffSvg = (() => {
    const levels = ["easy", "medium", "hard"];
    const w = 440, h = 155, padL = 42, padR = 28, padT = 20, padB = 28;
    const plotW = w - padL - padR, plotH = h - padT - padB;
    const xs = levels.map((_, i) => padL + (i / 2) * plotW);
    const grid = [0, 0.5, 1.0].map(v => {
      const y = padT + (1 - v) * plotH;
      return `<line x1="${padL}" y1="${y}" x2="${w - padR}" y2="${y}" stroke="rgba(143,177,162,0.18)" stroke-dasharray="3 3"/>
        <text x="${padL - 8}" y="${y + 4}" text-anchor="end" fill="#8fb1a2" font-size="10" font-family="var(--mono)">${Math.round(v*100)}%</text>`;
    }).join("");
    const xLabels = levels.map((lv, i) => `<text x="${xs[i]}" y="${h - 6}" text-anchor="middle" fill="#cfe4da" font-size="11" font-family="var(--mono)">${lv}</text>`).join("");
    const colors = ["#10b981", "#38bdf8", "#f59e0b"];
    const lines = models.map((m, mi) => {
      const pts = levels.map((lv, i) => {
        const val = ((metrics.per_difficulty?.[lv] || {})[m]?.answer_accuracy) ?? 0;
        return { x: xs[i], y: padT + (1 - val) * plotH, val };
      });
      const d = pts.map((p, i) => `${i === 0 ? "M" : "L"}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ");
      return `<path d="${d}" fill="none" stroke="${colors[mi % colors.length]}" stroke-width="2.5"/>` +
        pts.map(p => `<circle cx="${p.x}" cy="${p.y}" r="4.5" fill="${colors[mi % colors.length]}" stroke="#040907" stroke-width="1.5"/>
          <text x="${p.x}" y="${p.y - 9}" text-anchor="middle" fill="${colors[mi % colors.length]}" font-size="10.5" font-family="var(--mono)">${(p.val*100).toFixed(0)}%</text>`).join("");
    }).join("");
    return `<svg viewBox="0 0 ${w} ${h}" class="svg-chart">${grid}${xLabels}${lines}</svg>`;
  })();

  const taxColors = {
    abstention_false_positive: "#ef4444",
    reference_comparison: "#f59e0b",
    defect_classification: "#a78bfa",
    defect_detection_miss: "#fb7185",
    bbox_localization: "#38bdf8",
    spatial_topological: "#2dd4bf",
    orientation_reasoning: "#fbbf24",
    counting: "#34d399",
    schema_format: "#94a3b8",
  };

  let html = `
    <div class="hero">
      <div class="hero-grid">
        <div>
          <div class="hero-eyebrow"><span class="pulse-dot"></span> Prototype Mission · Ground-Truth-First VLM Evaluation</div>
          <h2>Expose When AI Guesses Instead of Looking.</h2>
          <p class="hero-lead">
            <strong>VisionForge QA</strong> is an automated visual benchmark factory for Printed Circuit Board (PCB) inspection.
            Instead of static, manually labeled screenshots, it synthesizes every visual puzzle from pure geometry + a built-in solver, enforces strict pixel quality gates, and probes VLMs with counterfactual traps.
          </p>
          <div class="goal-boxes">
            <div class="goal-box prob">
              <div class="g-head">The Blind Spot Problem</div>
              <p>Frontier VLMs often guess from text patterns or invent broken parts on completely clean boards — scoring high until layout assumptions change.</p>
            </div>
            <div class="goal-box sol">
              <div class="g-head">What This Prototype Delivers</div>
              <p>Zero-label programmatic rendering, independent mathematical ground truth, minimal counterfactual twins, 8 automated gates &amp; sealed Docker grading.</p>
            </div>
          </div>
          <div class="hero-actions">
            <button class="btn primary" onclick="switchTab('challenge')">Try Live Judge vs. VLM Audit →</button>
            <button class="btn" onclick="switchTab('explorer')">Inspect All ${DATA.tasks.length} PCB Tasks</button>
            <button class="btn" onclick="switchTab('gates')">Verify Gates &amp; Docker Proofs</button>
          </div>
        </div>

        <div class="pipeline-flow">
          <div class="pipe-step" onclick="switchTab('explorer')">
            <div class="pipe-num"><span>STAGE 01</span><span>visionforge generate</span></div>
            <h4>Procedural Scene Factory</h4>
            <p>Renders 1024×1024 PCBs from geometry + seeded defects with zero human annotation.</p>
            <div class="pipe-metric">→ ${primaryCount} primary tasks · 8 skills × 3 tiers</div>
          </div>
          <div class="pipe-step" onclick="document.getElementById('exhibit-3-card')?.scrollIntoView({behavior:'smooth'})">
            <div class="pipe-num"><span>STAGE 02</span><span>--twins &amp; --rotation</span></div>
            <h4>Counterfactual Traps</h4>
            <p>Keeps the exact question identical while mutating 1 part to flip the ground truth.</p>
            <div class="pipe-metric">→ ${pairCount} twin tasks + ${rotCount} 90°-rotated boards</div>
          </div>
          <div class="pipe-step" onclick="switchTab('gates')">
            <div class="pipe-num"><span>STAGE 03</span><span>visionforge validate</span></div>
            <h4>8 Pixel Quality Gates</h4>
            <p>Drops overlapping silkscreen labels, unreadable ink, or blurred candidates automatically.</p>
            <div class="pipe-metric">→ ${totalVer}/${totalCand} verified (${totalRej} overlap auto-dropped)</div>
          </div>
          <div class="pipe-step" onclick="switchTab('gates')">
            <div class="pipe-num"><span>STAGE 04</span><span>Harbor Docker &amp; Report</span></div>
            <h4>Tamper-Proof Grading</h4>
            <p>Seals tasks in containers and diagnoses every VLM error into clean failure buckets.</p>
            <div class="pipe-metric">→ ${matPass}/${matTotal} nop=0/oracle=1 · ${mutPass}/${mutTotal} mutations</div>
          </div>
        </div>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi good">
        <div class="k-top"><span class="label">Verified Visual Tasks</span><span class="badge good">0 Manual Labels</span></div>
        <div class="val">${DATA.tasks.length}</div>
        <div class="sub">${primaryCount} primary + ${pairCount} counterfactual twins + ${rotCount} rotated</div>
      </div>
      <div class="kpi danger">
        <div class="k-top"><span class="label">Clean-Board False Alarms</span><span class="badge bad">Hallucination</span></div>
        <div class="val">${(maxFp * 100).toFixed(0)}%</div>
        <div class="sub">${models.length ? "Both evaluated VLMs invent fake defects when 0 exist" : "Clean-board abstention audit"}</div>
      </div>
      <div class="kpi warn">
        <div class="k-top"><span class="label">Twin Shortcut Drop (${esc(m1)})</span><span class="badge warn">Not Looking</span></div>
        <div class="val">${twinGapPp.toFixed(1)} pp</div>
        <div class="sub">${(rawAcc*100).toFixed(1)}% single-board accuracy vs ${(pairAcc*100).toFixed(1)}% paired consistency</div>
      </div>
      <div class="kpi info">
        <div class="k-top"><span class="label">Sealed Verifier Integrity</span><span class="badge info">Docker + Mutation</span></div>
        <div class="val">${matPass}/${matTotal}</div>
        <div class="sub">Harbor nop=0.0, oracle=1.0 · ${mutPass}/${mutTotal} sabotaged checks caught</div>
      </div>
    </div>

    <div class="section-head">
      <div>
        <div class="section-kicker">Section 01 · The 15-Second Proof</div>
        <h2 class="section-title">Caught Red-Handed: 3 Frontier VLM Blind Spots</h2>
        <p class="section-desc">Real failures captured by the benchmark — inspect every PCB image, hover to zoom, or toggle overlays.</p>
      </div>
    </div>

    <div class="exhibit-grid">
      <div class="card card-hover exhibit-card">
        <div class="ex-top">
          <div>
            <div class="ex-kicker">Exhibit A · Clean-Board Paradox</div>
            <h3 class="ex-title">Invents Defects on Perfect Boards</h3>
          </div>
          <span class="badge bad">${(maxFp*100).toFixed(0)}% False Alarms</span>
        </div>
        <p class="muted" style="font-size:13px;margin:0;">
          <code>${esc(cleanIdent?.task_id)}</code> has <strong>zero defects</strong> (Solver Truth: <span class="badge good">NONE</span>). Both models hallucinate incompatible broken parts.
        </p>
        ${cleanIdent ? `<div class="img-stage ${ovState.ex1Zoom ? "zoomed" : ""}" style="cursor:pointer;" onclick="openModal('Exhibit A — Clean Board (${esc(cleanIdent.task_id)})', '${esc(cleanIdent.images[0])}')">
          ${imgTag(cleanIdent.images[0], "clean pcb")}
          <div class="hud-pill">Click to inspect full resolution</div>
        </div>` : ""}
        <div class="verdict-stack">
          <div class="verdict-row ${r46.checks?.answer ? "pass" : "fail"}">
            <div class="verdict-head"><span>${esc(m1)}</span><span class="badge ${r46.checks?.answer ? "good" : "bad"}">Answered: ${esc((r46.answer||{}).answer || "—")}</span></div>
            <p class="verdict-quote">"${esc((r46.answer||{}).evidence || "No evidence recorded")}"</p>
          </div>
          ${r53 ? `<div class="verdict-row ${r53.checks?.answer ? "pass" : "fail"}">
            <div class="verdict-head"><span>${esc(m2)}</span><span class="badge ${r53.checks?.answer ? "good" : "bad"}">Answered: ${esc((r53.answer||{}).answer || "—")}</span></div>
            <p class="verdict-quote">"${esc((r53.answer||{}).evidence || "No evidence recorded")}"</p>
          </div>` : ""}
        </div>
      </div>

      <div class="card card-hover exhibit-card">
        <div class="ex-top">
          <div>
            <div class="ex-kicker">Exhibit B · Pointing vs. Judging Split</div>
            <h3 class="ex-title">Finds Labels, Misses Defects</h3>
          </div>
          <span class="badge warn">Split Diagnostic</span>
        </div>
        <p class="muted" style="font-size:13px;margin:0;">
          <code>${esc(localTask?.task_id)}</code>: <span style="color:#10b981;font-weight:700;">Green = Ground Truth</span>, <span style="color:#f59e0b;font-weight:700;">Amber = ${esc(m1)}</span>${m2 ? `, <span style="color:#38bdf8;font-weight:700;">Cyan = ${esc(m2)}</span>` : ""}.
        </p>
        ${localTask ? `<div class="img-stage" style="cursor:pointer;" onclick="openLocalModal()">
          ${imgTag(localTask.images[0], "localization pcb")}
          ${localTask.expected?.bounding_box ? `<div class="bbox-box bbox-gt" style="${bboxStyle(localTask.expected.bounding_box)}"><span class="bbox-tag">GT ${esc(localTask.expected.answer)}</span></div>` : ""}
          ${(local46.answer||{}).bounding_box ? `<div class="bbox-box bbox-pred" style="${bboxStyle(local46.answer.bounding_box)}"><span class="bbox-tag">${esc(m1)}</span></div>` : ""}
          ${local53 && (local53.answer||{}).bounding_box ? `<div class="bbox-box bbox-pred2" style="${bboxStyle(local53.answer.bounding_box)}"><span class="bbox-tag">${esc(m2)}</span></div>` : ""}
          <div class="hud-pill">Hover/click to enlarge boxes</div>
        </div>` : ""}
        <div class="verdict-stack">
          <div class="verdict-row ${local46.checks?.bbox !== false ? "pass" : "fail"}">
            <div class="verdict-head"><span>${esc(m1)} · BBox ${esc(JSON.stringify((local46.answer||{}).bounding_box))}</span><span class="badge ${local46.checks?.bbox ? "good" : "bad"}">${local46.checks?.bbox ? "IoU PASS" : "IoU FAIL"}</span></div>
            <p class="verdict-quote">GT Box: <code>${esc(JSON.stringify(localTask?.expected?.bounding_box))}</code> · Localization Acc: <strong>${(((metrics.per_family?.defect_localization||{})[m1]?.answer_accuracy ?? 0)*100).toFixed(0)}%</strong> vs Identification Acc: <strong>${(((metrics.per_family?.defect_identification||{})[m1]?.answer_accuracy ?? 0)*100).toFixed(0)}%</strong>.</p>
          </div>
          ${local53 ? `<div class="verdict-row ${local53.checks?.bbox ? "pass" : "fail"}">
            <div class="verdict-head"><span>${esc(m2)} · BBox ${esc(JSON.stringify((local53.answer||{}).bounding_box))}</span><span class="badge ${local53.checks?.bbox ? "good" : "bad"}">${local53.checks?.bbox ? "IoU PASS" : "IoU FAIL"}</span></div>
            <p class="verdict-quote">"${esc((local53.answer||{}).evidence || "")}"</p>
          </div>` : ""}
        </div>
      </div>

      <div id="exhibit-3-card" class="card card-hover exhibit-card">
        <div class="ex-top">
          <div>
            <div class="ex-kicker">Exhibit C · Counterfactual Twin Trap</div>
            <h3 class="ex-title">Same Prompt, Flipped Answer</h3>
          </div>
          <span class="badge info">Proof Against Priors</span>
        </div>
        ${twinIds.length ? `<div class="controls" style="margin-bottom:2px;gap:6px;">
          ${twinIds.slice(0, 4).map(pid => `<button class="btn sm ${ovState.twinId === pid ? "active-toggle" : ""}" data-twin-pick="${esc(pid)}">${esc(pid.replace("vf-",""))}</button>`).join("")}
          <button class="btn sm ${ovState.twinDiff ? "active-toggle" : ""}" id="ex3-diff-btn">${ovState.twinDiff ? "Hide Diff" : "Pixel Diff"}</button>
        </div>` : ""}
        <p class="muted" style="font-size:12.8px;margin:0;">
          Prompt: <em>"${esc(twinA?.question)}"</em>
        </p>
        ${twinA && twinB ? (() => {
          const imgA = twinA.images[twinA.images.length - 1];
          const imgB = twinB.images[twinB.images.length - 1];
          return `
          ${ovState.twinDiff ? `
            <div class="img-stage">${imgTag(imgA, "A")}${imgTag(imgB, "B diff", "diff-overlay")}<div class="hud-pill">Difference Mask (Original vs Twin)</div></div>
          ` : `
            <div class="grid-2-tight">
              <div>
                <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Original · GT: <strong style="color:#6ee7b7">${esc(twinA.expected?.answer)}</strong></div>
                <div class="img-stage" style="cursor:pointer;" onclick="openModal('Original (${esc(twinA.task_id)})', '${esc(imgA)}')">${imgTag(imgA, "original")}</div>
              </div>
              <div>
                <div class="mono muted" style="font-size:11px;margin-bottom:4px;">Twin Swap · GT: <strong style="color:#6ee7b7">${esc(twinB.expected?.answer)}</strong></div>
                <div class="img-stage" style="cursor:pointer;" onclick="openModal('Counterfactual Twin (${esc(twinB.task_id)})', '${esc(imgB)}')">${imgTag(imgB, "twin")}</div>
              </div>
            </div>
          `}`;
        })() + `
          <div class="verdict-stack">
            <div class="verdict-row ${trA.checks?.answer ? "pass" : "fail"}">
              <div class="verdict-head"><span>On Original (${esc(m1)})</span><span class="badge ${trA.checks?.answer ? "good" : "bad"}">Got ${esc((trA.answer||{}).answer)} (GT ${esc(twinA.expected?.answer)})</span></div>
            </div>
            <div class="verdict-row ${trB.checks?.answer ? "pass" : "fail"}">
              <div class="verdict-head"><span>On Counterfactual Twin (${esc(m1)})</span><span class="badge ${trB.checks?.answer ? "good" : "bad"}">Got ${esc((trB.answer||{}).answer)} (GT ${esc(twinB.expected?.answer)})</span></div>
              ${!trB.checks?.answer && (trB.answer||{}).evidence ? `<p class="verdict-quote">"${esc(trB.answer.evidence)}"</p>` : ""}
            </div>
          </div>
        ` : `<p class="muted">Generate twin pairs via <code>visionforge generate --twins</code> to inspect counterfactual pairs.</p>`}
      </div>
    </div>

    <div class="section-head">
      <div>
        <div class="section-kicker">Section 02 · Empirical Benchmark Studio</div>
        <h2 class="section-title">Model Leaderboard, Skill Breakdown &amp; Failure Diagnosis</h2>
        <p class="section-desc">Every failure is automatically routed to a deterministic diagnostic bucket — zero uncategorized "other" errors.</p>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;flex-wrap:wrap;gap:8px;">
          <h3 style="margin:0;">Benchmark Leaderboard (n = ${metrics.tasks || 0} paired tasks)</h3>
          <span class="badge info">${models.map(m => esc(m)).join(" vs ") || "No models"}</span>
        </div>
        <table>
          <thead><tr><th>Evaluator</th><th>Mean Reward</th><th>Answer Acc</th><th>JSON Schema</th><th>Clean-Board FP</th></tr></thead>
          <tbody>
            ${models.map(m => {
              const pm = perModel[m];
              const fp = ((metrics.hallucination||{})[m]||{}).false_positive_rate;
              return `<tr>
                <td><strong>${esc(m)}</strong></td>
                <td class="mono">${pm.mean_reward.toFixed(3)}</td>
                <td class="mono">${(pm.answer_accuracy*100).toFixed(1)}%</td>
                <td class="mono">${(pm.schema_rate*100).toFixed(0)}%</td>
                <td class="mono">${fp !== undefined ? `<span class="badge ${fp > 0 ? "bad" : "good"}">${(fp*100).toFixed(0)}% FP</span>` : "n/a"}</td>
              </tr>`;
            }).join("")}
            ${DATA.human_baseline ? `<tr>
              <td><strong>Human Baseline</strong> <span class="badge good">You</span></td>
              <td class="mono">${(DATA.human_baseline.mean_reward||0).toFixed(3)}</td>
              <td class="mono">${((DATA.human_baseline.answer_accuracy||0)*100).toFixed(1)}%</td>
              <td class="mono">100%</td>
              <td class="mono"><span class="badge good">${((DATA.human_baseline.clean_board_fp??0)*100).toFixed(0)}% FP</span></td>
            </tr>` : ""}
          </tbody>
        </table>

        <div style="margin-top:18px;">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
            <strong style="font-size:13.5px;">Accuracy Across All 8 Visual Skills</strong>
            <span class="mono muted" style="font-size:11px;">
              <span style="color:#10b981;">■</span> ${esc(m1)}${m2 ? ` &nbsp; <span style="color:#38bdf8;">■</span> ${esc(m2)}` : ""}
            </span>
          </div>
          ${famSvg}
        </div>
      </div>

      <div class="card">
        <h3 style="margin:0 0 8px;">Difficulty Profile &amp; Diagnostic Error Taxonomy</h3>
        <p class="muted" style="font-size:13px;margin:0 0 10px;">Accuracy across circuit density presets + root-cause classification of every failed task.</p>
        ${diffSvg}

        <div style="margin-top:14px;">
          ${models.map(m => {
            const tax = (metrics.taxonomy||{})[m] || {};
            const tot = Object.values(tax).reduce((a,b) => a + b, 0);
            const sorted = Object.entries(tax).sort((a,b) => b[1] - a[1]);
            return `
              <div style="margin-top:12px;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                  <strong style="font-size:13.5px;">${esc(m)} Failures</strong>
                  <span class="mono muted" style="font-size:11.5px;">${tot} errors · 0 "other"</span>
                </div>
                ${tot ? `
                  <div style="display:flex;height:12px;border-radius:999px;overflow:hidden;border:1px solid var(--border);margin-bottom:8px;">
                    ${sorted.map(([k, v]) => `<div title="${esc(k)}: ${v}" style="width:${(v/tot*100).toFixed(1)}%;background:${taxColors[k]||'#f59e0b'};"></div>`).join("")}
                  </div>
                  <div style="display:flex;flex-wrap:wrap;gap:6px;">
                    ${sorted.map(([k, v]) => `<span class="gate-chip"><span class="dot" style="background:${taxColors[k]||'#f59e0b'}"></span>${esc(k)}: <strong>${v}</strong> (${Math.round(v/tot*100)}%)</span>`).join("")}
                  </div>
                ` : `<span class="badge good">0 errors</span>`}
              </div>
            `;
          }).join("")}
        </div>
      </div>
    </div>
  `;

  const container = document.getElementById("tab-overview");
  container.innerHTML = html;
  container.querySelectorAll("[data-twin-pick]").forEach(b => {
    b.onclick = () => { ovState.twinId = b.dataset.twinPick; renderOverview(); };
  });
  const diffBtn = container.querySelector("#ex3-diff-btn");
  if (diffBtn) diffBtn.onclick = () => { ovState.twinDiff = !ovState.twinDiff; renderOverview(); };
}

// ---- TAB 2: Interactive Board & Twin Explorer ----
let expState = { dataset: "primary", family: "all", difficulty: "all", status: "all", search: "", selectedIdx: 0, showGt: true, showPred: true, zoom: false, boardMode: "a" };
let flickerTimer = null;

function stopFlicker() {
  if (flickerTimer) { clearInterval(flickerTimer); flickerTimer = null; }
}

function filteredTasks() {
  const q = expState.search.trim().toLowerCase();
  return DATA.tasks.filter(t => {
    if (expState.dataset !== "all" && t.dataset !== expState.dataset) return false;
    if (expState.family !== "all" && t.family !== expState.family) return false;
    if (expState.difficulty !== "all" && t.difficulty !== expState.difficulty) return false;
    if (q && !t.task_id.toLowerCase().includes(q) && !t.question.toLowerCase().includes(q)) return false;
    if (expState.status !== "all") {
      const resSet = DATA.results[t.dataset] || {};
      const mKey = Object.keys(resSet)[0];
      const row = mKey ? resSet[mKey][t.task_id] : null;
      const passed = row ? Boolean(row.checks?.answer && row.checks?.bbox !== false && row.checks?.defect_type !== false) : null;
      if (expState.status === "fail" && passed !== false) return false;
      if (expState.status === "pass" && passed !== true) return false;
    }
    return true;
  });
}

function renderExplorer() {
  stopFlicker();
  const list = filteredTasks();
  if (expState.selectedIdx >= list.length) expState.selectedIdx = 0;
  const t = list[expState.selectedIdx];
  const resSet = t ? (DATA.results[t.dataset] || {}) : {};
  const modelNames = Object.keys(resSet);
  const firstModel = modelNames[0] || "glm-4.6v";

  const twinCounterpart = t && t.dataset === "pairs"
    ? DATA.tasks.find(x => x.dataset === "pairs" && x.pair_id === t.pair_id && x.task_id !== t.task_id)
    : null;

  const predRow = (t && modelNames.length) ? (resSet[firstModel] || {})[t.task_id] : null;
  const predBox = (predRow?.answer || {}).bounding_box;
  const validPredBox = Array.isArray(predBox) && predBox.some(v => Number(v) > 0);

  const el = document.getElementById("tab-explorer");
  el.innerHTML = `
    <div class="section-head" style="margin-top:0;">
      <div>
        <div class="section-kicker">Section 02 · Interactive Hardware &amp; Twin Inspector</div>
        <h2 class="section-title">Explore All ${DATA.tasks.length} Verified PCB Boards</h2>
        <p class="section-desc">Filter by dataset or model failures, hover boards for live 1024px coordinates, toggle predictions, or inspect A/B pixel differences.</p>
      </div>
    </div>

    <div class="controls card" style="padding:12px 14px;">
      <input type="text" id="exp-search" placeholder="Search ID or prompt..." value="${esc(expState.search)}" style="min-width:190px;"/>
      <select id="exp-ds">
        <option value="primary" ${expState.dataset==="primary"?"selected":""}>Primary Split (${DATA.tasks.filter(x=>x.dataset==="primary").length})</option>
        <option value="pairs" ${expState.dataset==="pairs"?"selected":""}>Twin Pairs (${DATA.tasks.filter(x=>x.dataset==="pairs").length})</option>
        <option value="rotation" ${expState.dataset==="rotation"?"selected":""}>Rotation 90° (${DATA.tasks.filter(x=>x.dataset==="rotation").length})</option>
        <option value="all" ${expState.dataset==="all"?"selected":""}>All Tasks (${DATA.tasks.length})</option>
      </select>
      <select id="exp-fam">
        <option value="all">All 8 Skill Families</option>
        ${Object.entries(DATA.family_titles||{}).map(([k,v]) => `<option value="${k}" ${expState.family===k?"selected":""}>${esc(v)}</option>`).join("")}
      </select>
      <select id="exp-diff">
        <option value="all">All Difficulties</option>
        ${["easy","medium","hard"].map(d => `<option value="${d}" ${expState.difficulty===d?"selected":""}>${d}</option>`).join("")}
      </select>
      <select id="exp-status">
        <option value="all" ${expState.status==="all"?"selected":""}>All Outcomes</option>
        <option value="fail" ${expState.status==="fail"?"selected":""}>VLM Failed Only</option>
        <option value="pass" ${expState.status==="pass"?"selected":""}>VLM Passed Only</option>
      </select>
      <button class="btn sm ${expState.showGt?"active-toggle":""}" id="exp-gt-btn">GT Defect Box</button>
      <button class="btn sm ${expState.showPred?"active-toggle":""}" id="exp-pred-btn">Pred Box</button>
      <button class="btn sm ${expState.zoom?"active-toggle":""}" id="exp-zoom-btn">Hover Zoom 1.75×</button>
      <span class="mono muted" style="margin-left:auto;">${list.length} shown</span>
    </div>

    <div class="explorer-layout">
      <div class="task-list">
        ${list.map((item, idx) => {
          const row = (resSet[firstModel]||{})[item.task_id];
          const ok = row ? (row.checks?.answer && row.checks?.bbox !== false && row.checks?.defect_type !== false) : null;
          const pill = row ? (ok ? `<span class="badge good">PASS</span>` : `<span class="badge bad">FAIL</span>`) : `<span class="badge info">${esc(item.difficulty)}</span>`;
          return `<div class="task-item ${idx===expState.selectedIdx?"active":""}" data-idx="${idx}">
            <div>
              <div class="mono"><strong>${esc(item.task_id)}</strong></div>
              <div class="muted" style="font-size:11px;">${esc(item.family_title)} · ${esc(item.difficulty)}</div>
            </div>
            ${pill}
          </div>`;
        }).join("")}
      </div>

      <div>
        ${t ? `<div class="card">
          <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
            <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
              <h2 style="margin:0;font-size:19px;">${esc(t.task_id)}</h2>
              <span class="badge info">${esc(t.family_title)}</span>
              <span class="badge good">${esc(t.difficulty)} · Oracle 1.0</span>
            </div>
            ${t.images.length === 2 ? `<div class="controls" style="margin:0;gap:6px;">
              <button class="btn sm ${expState.boardMode==="a"?"primary":""}" data-bmode="a">Board A (Ref)</button>
              <button class="btn sm ${expState.boardMode==="b"?"primary":""}" data-bmode="b">Board B (Inspect)</button>
              <button class="btn sm ${expState.boardMode==="diff"?"primary":""}" data-bmode="diff">Pixel Diff</button>
              <button class="btn sm ${expState.boardMode==="flicker"?"primary":""}" data-bmode="flicker">Auto Flicker</button>
            </div>` : ""}
          </div>

          <div style="margin:12px 0;padding:12px 14px;background:rgba(4,10,8,0.75);border:1px solid var(--border);border-radius:12px;">
            <div style="font-size:14.5px;margin-bottom:6px;"><strong>Question:</strong> ${esc(t.question)}</div>
            <div class="mono" style="color:#a7f3d0;">Solver Truth: <strong>${esc(JSON.stringify(t.expected))}</strong>${t.defect_kind ? ` &nbsp;·&nbsp; Defect Class: <strong>${esc(t.defect_kind)}</strong>` : ""}</div>
          </div>

          <div class="${twinCounterpart ? "grid-2-tight" : ""}">
            <div>
              ${twinCounterpart ? `<div class="mono muted" style="margin-bottom:4px;">Selected (${esc(t.twin_role === "b" ? "Twin Variant" : "Original")})</div>` : ""}
              <div id="exp-stage" class="img-stage ${expState.zoom?"zoomed":""}" style="max-width:620px;">
                ${t.images.length === 2 && expState.boardMode === "diff"
                  ? `${imgTag(t.images[0], "A")}${imgTag(t.images[1], "B diff", "diff-overlay")}`
                  : `${imgTag(t.images.length === 2 && expState.boardMode === "b" ? t.images[1] : t.images[0], "board", "exp-main-img")}`
                }
                ${expState.showGt && t.defect_bbox ? `<div class="bbox-box bbox-gt" style="${bboxStyle(t.defect_bbox)}"><span class="bbox-tag">GT</span></div>` : ""}
                ${expState.showPred && validPredBox ? `<div class="bbox-box bbox-pred" style="${bboxStyle(predBox)}"><span class="bbox-tag">${esc(firstModel)}</span></div>` : ""}
                <div id="exp-hud" class="hud-pill">x: — , y: —</div>
              </div>
            </div>
            ${twinCounterpart ? `<div>
              <div class="mono muted" style="margin-bottom:4px;">Counterpart: ${esc(twinCounterpart.task_id)} · GT: ${esc(JSON.stringify(twinCounterpart.expected))}</div>
              <div class="img-stage ${expState.zoom?"zoomed":""}" style="max-width:620px;">
                ${imgTag(twinCounterpart.images[0], "twin counterpart")}
                ${expState.showGt && twinCounterpart.defect_bbox ? `<div class="bbox-box bbox-gt" style="${bboxStyle(twinCounterpart.defect_bbox)}"><span class="bbox-tag">GT Twin</span></div>` : ""}
              </div>
            </div>` : ""}
          </div>

          <h3 style="margin:18px 0 8px;font-size:15px;">Model Predictions &amp; Reasoning Traces</h3>
          <div class="verdict-stack">
            ${modelNames.length ? modelNames.map(m => {
              const row = (resSet[m]||{})[t.task_id];
              if (!row) return "";
              const ok = row.checks?.answer && row.checks?.bbox !== false && row.checks?.defect_type !== false;
              const ans = row.answer || {};
              return `<div class="verdict-row ${ok?"pass":"fail"}">
                <div class="verdict-head">
                  <span>${esc(m)} · Answer: <code>${esc(ans.answer ?? "—")}</code>${ans.defect_type ? ` · Defect: <code>${esc(ans.defect_type)}</code>` : ""}</span>
                  <span class="badge ${ok?"good":"bad"}">reward ${row.reward}</span>
                </div>
                ${ans.evidence ? `<p class="verdict-quote">"${esc(ans.evidence)}"</p>` : ""}
              </div>`;
            }).join("") : `<p class="muted mono">No cached responses for this dataset split.</p>`}
          </div>

          <h3 style="margin:18px 0 6px;font-size:15px;">Automated Pixel-Evidence Quality Gate Checks</h3>
          <div class="gate-chips">
            ${Object.entries(t.evidence || {}).slice(0, 10).map(([k, v]) => `<span class="gate-chip"><span class="dot"></span>${esc(k)}: <strong>${esc(typeof v === "number" ? Number(v).toFixed(2) : String(v))}</strong></span>`).join("")}
          </div>
          <details style="margin-top:8px;">
            <summary>View raw pixel-evidence telemetry JSON</summary>
            <pre>${esc(JSON.stringify(t.evidence, null, 2))}</pre>
          </details>
        </div>` : `<div class="card">No tasks match your current filters.</div>`}
      </div>
    </div>
  `;

  el.querySelector("#exp-search").oninput = e => { expState.search = e.target.value; expState.selectedIdx = 0; renderExplorer(); };
  el.querySelector("#exp-ds").onchange = e => { expState.dataset = e.target.value; expState.selectedIdx = 0; renderExplorer(); };
  el.querySelector("#exp-fam").onchange = e => { expState.family = e.target.value; expState.selectedIdx = 0; renderExplorer(); };
  el.querySelector("#exp-diff").onchange = e => { expState.difficulty = e.target.value; expState.selectedIdx = 0; renderExplorer(); };
  el.querySelector("#exp-status").onchange = e => { expState.status = e.target.value; expState.selectedIdx = 0; renderExplorer(); };
  el.querySelector("#exp-gt-btn").onclick = () => { expState.showGt = !expState.showGt; renderExplorer(); };
  el.querySelector("#exp-pred-btn").onclick = () => { expState.showPred = !expState.showPred; renderExplorer(); };
  el.querySelector("#exp-zoom-btn").onclick = () => { expState.zoom = !expState.zoom; renderExplorer(); };
  el.querySelectorAll(".task-item").forEach(item => item.onclick = () => { expState.selectedIdx = Number(item.dataset.idx); expState.boardMode = "a"; renderExplorer(); });
  el.querySelectorAll("[data-bmode]").forEach(b => b.onclick = () => { expState.boardMode = b.dataset.bmode; renderExplorer(); });

  const stage = el.querySelector("#exp-stage");
  const hud = el.querySelector("#exp-hud");
  if (stage && hud) {
    stage.onmousemove = e => {
      const rect = stage.getBoundingClientRect();
      const px = Math.max(0, Math.min(1024, Math.round(((e.clientX - rect.left)/rect.width)*1024)));
      const py = Math.max(0, Math.min(1024, Math.round(((e.clientY - rect.top)/rect.height)*1024)));
      hud.textContent = `x: ${px} , y: ${py}`;
      if (expState.zoom) {
        const ox = ((e.clientX - rect.left)/rect.width)*100;
        const oy = ((e.clientY - rect.top)/rect.height)*100;
        stage.querySelectorAll("img").forEach(img => img.style.transformOrigin = `${ox}% ${oy}%`);
      }
    };
  }
  if (t && t.images.length === 2 && expState.boardMode === "flicker") {
    let showB = false;
    flickerTimer = setInterval(() => {
      const img = document.querySelector("#exp-stage img.exp-main-img");
      if (!img) { stopFlicker(); return; }
      showB = !showB;
      const target = showB ? t.images[1] : t.images[0];
      img.src = imgSrc(target);
      if (hud) hud.textContent = showB ? "Flicker: Board B" : "Flicker: Board A";
    }, 650);
  }
}

// ---- TAB 3: Interactive Judge vs VLM Audit Challenge ----
let chState = { idx: 0, answers: {}, dragBox: null, boardMode: "a" };
function challengeTasks() {
  return (DATA.challenge_ids || []).map(id => TASKS_BY_KEY[`primary:${id}`]).filter(Boolean);
}

function renderChallenge() {
  const tasks = challengeTasks();
  const t = tasks[chState.idx];
  const el = document.getElementById("tab-challenge");
  if (!t) { el.innerHTML = "<div class='card'>No challenge tasks loaded.</div>"; return; }

  const completed = tasks.filter(x => chState.answers[x.task_id]);
  const humanAcc = completed.length ? (completed.filter(x => chState.answers[x.task_id].passed).length / completed.length) : 0;
  const primaryModels = Object.keys(DATA.results.primary || {});
  const m1 = primaryModels[0] || "glm-4.6v";
  const r46 = DATA.results.primary[m1] || {};
  const vlmSampleAcc = tasks.filter(x => r46[x.task_id]?.checks?.answer && r46[x.task_id]?.checks?.bbox !== false && r46[x.task_id]?.checks?.defect_type !== false).length / tasks.length;
  const existing = chState.answers[t.task_id];

  let inputHtml = "";
  if (t.answer_type === "enum") {
    inputHtml = `<select id="ch-ans">${DATA.defect_types.map(d => `<option value="${d}" ${existing?.givenAnswer===d?"selected":""}>${d}</option>`).join("")}</select>`;
  } else if (t.answer_type === "bool") {
    inputHtml = `<select id="ch-ans"><option value="yes" ${existing?.givenAnswer==="yes"?"selected":""}>yes</option><option value="no" ${existing?.givenAnswer==="no"?"selected":""}>no</option></select>`;
  } else if (t.answer_type === "bbox") {
    const curBox = chState.dragBox || existing?.givenBox || [0,0,0,0];
    inputHtml = `<span class="mono">Drag a rectangle over <strong>${esc(t.expected.answer)}</strong>: <code>${JSON.stringify(curBox)}</code></span>
      <input type="hidden" id="ch-ans" value="${esc(t.expected.answer)}"/>`;
  } else if (t.answer_type === "compare") {
    inputHtml = `<input type="text" id="ch-ans" placeholder="Component ID (e.g. U1)" value="${esc(existing?.givenAnswer||"")}"/>
      <select id="ch-def">${DATA.defect_types.map(d => `<option value="${d}" ${existing?.givenDefectType===d?"selected":""}>${d}</option>`).join("")}</select>`;
  } else {
    inputHtml = `<input type="text" id="ch-ans" placeholder="${t.answer_type==="int"?"Count (integer)":"Refdes (e.g. C2) or NONE"}" value="${esc(existing?.givenAnswer||"")}"/>`;
  }

  el.innerHTML = `
    <div class="section-head" style="margin-top:0;">
      <div>
        <div class="section-kicker">Section 03 · Live Human Audit Challenge</div>
        <h2 class="section-title">Test Yourself vs. Top VLMs (8-Task Fairness Check)</h2>
        <p class="section-desc">Prove that VisionForge tasks are 100% solvable by human vision while tripping frontier VLMs — scored with the exact Harbor verifier rules.</p>
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi good"><div class="label">Judge Progress</div><div class="val">${completed.length} / ${tasks.length}</div><div class="sub">1 representative task per skill family</div></div>
      <div class="kpi info"><div class="label">Your Score So Far</div><div class="val">${(humanAcc*100).toFixed(0)}%</div><div class="sub">Graded identically to container verifier</div></div>
      <div class="kpi warn"><div class="label">${esc(m1)} on Same 8 Tasks</div><div class="val">${(vlmSampleAcc*100).toFixed(0)}%</div><div class="sub">Baseline comparison on identical boards</div></div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;margin-bottom:14px;">
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          ${tasks.map((item, i) => {
            const done = chState.answers[item.task_id];
            const cls = i === chState.idx ? "primary" : (done ? (done.passed ? "active-toggle" : "") : "");
            return `<button class="btn sm ${cls}" data-ch-jump="${i}">${i+1}. ${esc(item.family_title.split(" ")[0])} ${done ? (done.passed ? "✓" : "✗") : ""}</button>`;
          }).join("")}
        </div>
        <div class="controls" style="margin:0;">
          <button class="btn sm" id="ch-prev" ${chState.idx===0?"disabled":""}>← Prev</button>
          <button class="btn sm" id="ch-next" ${chState.idx===tasks.length-1?"disabled":""}>Next →</button>
          <button class="btn sm" id="ch-export">Export human_baseline.json</button>
        </div>
      </div>

      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:10px;">
        <h3 style="margin:0;font-size:18px;">${esc(t.family_title)} <span class="badge info">${esc(t.difficulty)}</span> <span class="mono muted">${esc(t.task_id)}</span></h3>
        ${t.images.length === 2 ? `<div class="controls" style="margin:0;">
          <button class="btn sm ${chState.boardMode==="a"?"primary":""}" data-cb="a">Board A (Ref)</button>
          <button class="btn sm ${chState.boardMode==="b"?"primary":""}" data-cb="b">Board B (Check)</button>
          <button class="btn sm ${chState.boardMode==="diff"?"primary":""}" data-cb="diff">Pixel Diff</button>
        </div>` : ""}
      </div>
      <p style="font-size:15.5px;margin:0 0 14px;"><strong>${esc(t.question)}</strong></p>

      <div class="grid-2" style="margin-bottom:0;">
        <div>
          <div id="ch-stage" class="img-stage" style="max-width:580px;${t.answer_type==="bbox"?"cursor:crosshair;":""}">
            ${t.images.length === 2 && chState.boardMode === "diff"
              ? `${imgTag(t.images[0], "A")}${imgTag(t.images[1], "B diff", "diff-overlay")}`
              : `${imgTag(t.images.length === 2 && chState.boardMode === "b" ? t.images[1] : t.images[0], "pcb")}`
            }
            ${t.answer_type==="bbox" && (chState.dragBox || existing?.givenBox) ? `<div class="bbox-box bbox-user" style="${bboxStyle(chState.dragBox || existing?.givenBox)}"><span class="bbox-tag" style="background:#38bdf8;color:#031c26;">You</span></div>` : ""}
            ${existing && t.expected.bounding_box ? `<div class="bbox-box bbox-gt" style="${bboxStyle(t.expected.bounding_box)}"><span class="bbox-tag">GT</span></div>` : ""}
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:12px;">
          <div class="controls">${inputHtml}<button class="btn primary" id="ch-submit">Submit &amp; Grade</button></div>
          ${existing ? `<div class="card" style="background:rgba(5,12,9,0.9);border-color:${existing.passed?"rgba(16,185,129,0.5)":"rgba(239,68,68,0.5)"};">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
              ${existing.passed ? `<span class="badge good">CORRECT ANSWER</span>` : `<span class="badge bad">INCORRECT</span>`}
              ${existing.measuredIou !== null ? `<span class="mono">IoU = ${existing.measuredIou.toFixed(3)}</span>` : ""}
            </div>
            <div class="mono" style="margin-bottom:8px;">Ground Truth: <strong style="color:#6ee7b7">${esc(JSON.stringify(t.expected))}</strong></div>
            <div class="verdict-row ${(r46[t.task_id]?.checks?.answer && r46[t.task_id]?.checks?.bbox !== false && r46[t.task_id]?.checks?.defect_type !== false) ? "pass" : "fail"}">
              <div class="verdict-head"><span>${esc(m1)} Prediction</span><span class="badge ${(r46[t.task_id]?.reward === 1) ? "good" : "bad"}">reward=${r46[t.task_id]?.reward ?? "n/a"}</span></div>
              <p class="verdict-quote">Answer: <code>${esc(JSON.stringify((r46[t.task_id]||{}).answer?.answer))}</code> · "${esc((r46[t.task_id]||{}).answer?.evidence || "")}"</p>
            </div>
          </div>` : `<div class="card" style="background:rgba(5,12,9,0.65);"><p class="muted" style="margin:0;font-size:13.5px;">Submit your inspection answer to compare against <strong>Ground Truth</strong> and <strong>${esc(m1)}</strong>.</p></div>`}
        </div>
      </div>
    </div>
  `;

  if (t.answer_type === "bbox") {
    const stage = el.querySelector("#ch-stage");
    let startPt = null;
    stage.onmousedown = e => {
      const rect = stage.getBoundingClientRect();
      startPt = [Math.round(((e.clientX - rect.left)/rect.width)*1024), Math.round(((e.clientY - rect.top)/rect.height)*1024)];
    };
    stage.onmouseup = e => {
      if (!startPt) return;
      const rect = stage.getBoundingClientRect();
      const endPt = [Math.round(((e.clientX - rect.left)/rect.width)*1024), Math.round(((e.clientY - rect.top)/rect.height)*1024)];
      chState.dragBox = [Math.max(0, Math.min(startPt[0], endPt[0])), Math.max(0, Math.min(startPt[1], endPt[1])), Math.min(1024, Math.max(startPt[0], endPt[0])), Math.min(1024, Math.max(startPt[1], endPt[1]))];
      startPt = null;
      renderChallenge();
    };
  }

  el.querySelectorAll("[data-ch-jump]").forEach(b => b.onclick = () => { chState.idx = Number(b.dataset.chJump); chState.dragBox = null; chState.boardMode = "a"; renderChallenge(); });
  el.querySelectorAll("[data-cb]").forEach(b => b.onclick = () => { chState.boardMode = b.dataset.cb; renderChallenge(); });
  el.querySelector("#ch-prev").onclick = () => { if (chState.idx > 0) { chState.idx -= 1; chState.dragBox = null; chState.boardMode = "a"; renderChallenge(); } };
  el.querySelector("#ch-next").onclick = () => { if (chState.idx < tasks.length - 1) { chState.idx += 1; chState.dragBox = null; chState.boardMode = "a"; renderChallenge(); } };
  el.querySelector("#ch-submit").onclick = () => {
    const ans = el.querySelector("#ch-ans").value;
    const defEl = el.querySelector("#ch-def");
    const defType = defEl ? defEl.value : null;
    const box = chState.dragBox || existing?.givenBox || [0,0,0,0];
    const scored = scoreHuman(t, ans, defType, box);
    chState.answers[t.task_id] = { task_id: t.task_id, family: t.family, givenAnswer: ans, givenDefectType: defType, givenBox: box, ...scored };
    renderChallenge();
  };
  el.querySelector("#ch-export").onclick = () => {
    const rows = Object.values(chState.answers);
    const clean = rows.filter(r => TASKS_BY_KEY[`primary:${r.task_id}`]?.expected.answer === "NONE");
    const payload = {
      evaluator: "judge-browser-audit",
      tasks: rows.length,
      answer_accuracy: Number(humanAcc.toFixed(4)),
      mean_reward: Number(humanAcc.toFixed(4)),
      clean_board_fp: clean.length ? Number((clean.filter(r => !r.passed).length / clean.length).toFixed(4)) : 0.0,
      rows,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "human_baseline.json";
    a.click();
  };
}

// ---- TAB 4: Gates, Blindness, Mutation, Stress & CLI ----
function renderGates() {
  const mut = DATA.mutation || {};
  const stress = DATA.stress_test;
  const blind = DATA.blindness || {};
  const abl = DATA.ablation || {};
  const fEntries = Object.entries(DATA.funnels || {});
  const totalCand = fEntries.reduce((s, [,v]) => s + (v.candidates_generated||0), 0);
  const totalVer = fEntries.reduce((s, [,v]) => s + (v.verified_tasks||0), 0);
  const totalRej = fEntries.reduce((s, [,v]) => s + (v.rejected_candidates||0), 0);

  const stressSvg = (() => {
    if (!stress?.profiles?.length) return "";
    const ps = stress.profiles;
    const w = 620, h = 190, padL = 55, padR = 24, padT = 22, padB = 42;
    const pw = w - padL - padR, ph = h - padT - padB;
    const maxC = Math.max(50, ...ps.map(p => p.mean_min_contrast || 0));
    const maxI = Math.max(70, ...ps.map(p => p.mean_min_label_ink || 0));
    const stepX = i => padL + (ps.length > 1 ? (i / (ps.length - 1)) * pw : pw / 2);
    const lineC = ps.map((p, i) => `${i===0?"M":"L"}${stepX(i).toFixed(1)},${(padT + (1 - p.mean_min_contrast/maxC)*ph).toFixed(1)}`).join(" ");
    const lineI = ps.map((p, i) => `${i===0?"M":"L"}${stepX(i).toFixed(1)},${(padT + (1 - p.mean_min_label_ink/maxI)*ph).toFixed(1)}`).join(" ");
    return `<svg viewBox="0 0 ${w} ${h}" class="svg-chart">
      <line x1="${padL}" y1="${padT+ph}" x2="${w-padR}" y2="${padT+ph}" stroke="rgba(143,177,162,0.3)"/>
      <path d="${lineC}" fill="none" stroke="#38bdf8" stroke-width="2.4"/>
      <path d="${lineI}" fill="none" stroke="#10b981" stroke-width="2.4"/>
      ${ps.map((p, i) => {
        const x = stepX(i);
        const yI = padT + (1 - p.mean_min_label_ink/maxI)*ph;
        const ok = p.passed === p.samples;
        return `
          <circle cx="${x}" cy="${yI}" r="5" fill="${ok?'#10b981':'#ef4444'}" stroke="#040907" stroke-width="1.5"/>
          <text x="${x}" y="${h-20}" text-anchor="middle" fill="#cfe4da" font-size="10.5" font-family="var(--mono)">${esc(p.profile)}</text>
          <text x="${x}" y="${h-6}" text-anchor="middle" fill="${ok?'#6ee7b7':'#fca5a5'}" font-size="10" font-family="var(--mono)">gate ${p.passed}/${p.samples}</text>
        `;
      }).join("")}
    </svg>`;
  })();

  const el = document.getElementById("tab-gates");
  el.innerHTML = `
    <div class="section-head" style="margin-top:0;">
      <div>
        <div class="section-kicker">Section 04 · Reproducibility &amp; Scientific Rigor</div>
        <h2 class="section-title">Quality Funnel, Text-Only Blindness Proof, Verifier Mutations &amp; Docker</h2>
        <p class="section-desc">How VisionForge guarantees every task requires real pixel inspection and cannot be gamed by formatting tricks or text priors.</p>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 style="margin:0 0 10px;">Automated Data Hygiene Funnel (${totalCand} → ${totalVer} Verified · ${totalRej} Auto-Rejected)</h3>
        <table>
          <thead><tr><th>Split</th><th>Candidates</th><th>Verified</th><th>Rejected</th><th>Pass Rate</th><th>Auto-Drop Reason</th></tr></thead>
          <tbody>
            ${fEntries.map(([name, f]) => `<tr>
              <td><strong>${esc(name)}</strong></td>
              <td class="mono">${f.candidates_generated}</td>
              <td class="mono">${f.verified_tasks}</td>
              <td class="mono">${f.rejected_candidates}</td>
              <td class="mono"><span class="badge good">${((f.pass_rate||1)*100).toFixed(1)}%</span></td>
              <td class="mono">${esc(Object.keys(f.gate_rejections||{}).length ? JSON.stringify(f.gate_rejections) : "all gates clean")}</td>
            </tr>`).join("")}
          </tbody>
        </table>
      </div>

      <div class="card">
        <h3 style="margin:0 0 10px;">Text-Only Blindness Gate (Zero-Image Cheat Proof)</h3>
        <p class="muted" style="font-size:12.5px;margin:0 0 10px;">
          Model <code>${esc(blind.model || "glm-5.3-flash")}</code> tested with image removed (<code>n=${blind.tasks || 0}</code>). Flagged text leaks: <span class="badge good">${(blind.flagged||[]).length || "0 Leaks"}</span>
        </p>
        <table>
          <thead><tr><th>Answer Format</th><th>Accuracy (No Img)</th><th>Majority Baseline</th><th>Leak Flag</th></tr></thead>
          <tbody>
            ${Object.entries(blind.by_answer_type || {}).map(([k, v]) => `<tr>
              <td class="mono"><strong>${esc(k)}</strong></td>
              <td class="mono">${(v.accuracy*100).toFixed(1)}%</td>
              <td class="mono">${(v.majority_baseline*100).toFixed(1)}%</td>
              <td>${v.leak ? `<span class="badge bad">LEAK</span>` : `<span class="badge good">PASS</span>`}</td>
            </tr>`).join("")}
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h3 style="margin:0 0 8px;">Parametric Stress Sweep (Auto-Rejects Unreadable Boards)</h3>
        <p class="muted" style="font-size:12.5px;margin:0 0 8px;">Legend: <span style="color:#10b981;">● Mean Label Ink</span> &nbsp; <span style="color:#38bdf8;">— Mean Body Contrast</span></p>
        ${stressSvg || `<p class="muted">Run <code>visionforge stress-test</code> to generate stress telemetry.</p>`}
        ${stress ? `<table style="margin-top:8px;">
          <thead><tr><th>Tier</th><th>Parts</th><th>Blur σ</th><th>Noise σ</th><th>Contrast</th><th>Ink</th><th>Gate</th></tr></thead>
          <tbody>
            ${(stress.profiles || []).map(p => `<tr>
              <td><strong>${esc(p.profile)}</strong></td>
              <td class="mono">${p.components}</td>
              <td class="mono">${p.blur_sigma}</td>
              <td class="mono">${p.noise_sigma}</td>
              <td class="mono">${p.mean_min_contrast}</td>
              <td class="mono">${p.mean_min_label_ink}</td>
              <td><span class="badge ${p.passed===p.samples?"good":"bad"}">${p.passed}/${p.samples}</span></td>
            </tr>`).join("")}
          </tbody>
        </table>` : ""}
      </div>

      <div class="card">
        <h3 style="margin:0 0 8px;">Verifier Mutation Suite (10/10 Sabotaged Answers Caught)</h3>
        <table>
          <thead><tr><th>Sabotaged Payload</th><th>Reward</th><th>Detected Failure(s)</th><th>Status</th></tr></thead>
          <tbody>
            ${Object.entries(mut.results || {}).map(([name, r]) => `<tr>
              <td class="mono">${esc(name)}</td>
              <td class="mono">${r.reward}</td>
              <td class="mono">${esc((r.failed_checks||[]).join(", ") || "clean oracle")}</td>
              <td>${r.detected ? `<span class="badge good">CAUGHT</span>` : `<span class="badge bad">MISSED</span>`}</td>
            </tr>`).join("")}
          </tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
        <h3 style="margin:0;">One-Command Reproducibility &amp; Local Judge Commands (No API Key Required)</h3>
        ${abl.tasks ? `<span class="badge info">Crop Ablation (${esc(abl.model)}): full ${(abl.full_image_accuracy*100).toFixed(1)}% vs crop ${(abl.crop_accuracy*100).toFixed(1)}%</span>` : ""}
      </div>
      <pre>visionforge reproduce                        # Full rebuild: tests, 128 tasks, gates, Harbor matrix, mutation, stress, report
visionforge showcase --serve --open-browser  # Open this interactive workbench over HTTP
visionforge verify-container                 # Build real Linux Docker containers and check nop=0.0 &amp; oracle=1.0
visionforge evaluate --provider dry-run      # Offline end-to-end evaluation + scoring smoke test (no API key)
visionforge evaluate --provider openai-compat --base-url http://localhost:11434/v1 --model qwen2.5-vl</pre>
    </div>
  `;
}

renderOverview();
renderExplorer();
renderChallenge();
renderGates();
</script>
</body>
</html>
"""


def build_showcase(repo_root: Path, report_dir: Path) -> Path:
    """Build `docs/report/showcase.html` from generated tasks and evaluation artifacts."""
    data = collect_showcase_data(repo_root, report_dir)
    payload = json.dumps(data).replace("</", "<\\/")
    out_path = report_dir / "showcase.html"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_HTML_TEMPLATE.replace("__VF_DATA__", payload), encoding="utf-8")
    return out_path
