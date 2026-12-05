# Submission map

| Hackathon deliverable | Where to find it |
|---|---|
| Runnable source code | `visionforge/`, `pyproject.toml`, `README.md` |
| Setup and execution instructions | `README.md` (Quickstart), `SUBMISSION.md` |
| Sample task outputs | `tasks/` (72 Harbor packages), `tasks/index.json` |
| Twin-pair outputs | `tasks-pairs/` (48 packages, 24 pairs) |
| Rotation ablation outputs | `tasks-rotation/` (8 packages) |
| Validation evidence | `evidence/matrix.json` (72/72), `evidence/matrix-pairs.json` (48/48), `evidence/matrix-rotation.json` (8/8), `evidence/mutation.json`, `tests/` |
| Model evaluation findings | `evaluation/results/`, `docs/report/metrics.json`, `docs/report/pair_consistency.json`, `docs/report/summary.md` |
| Interactive judge workbench | `docs/report/showcase.html` (`visionforge showcase`) |
| Demo walkthrough video | `docs/visionforge-qa-demo.mp4` (`1920x1080`, `89.0s`, voiceover + captions) |
| Parametric stress sweep | `evidence/stress_test.json` (`visionforge stress-test`) |
| Technical explanation | `README.md`, `docs/report/` |
| Baseline repository | `repository/click` at `cf19179e`, `repository/BASELINE.md` |
| Pipeline tests | `tests/test_pipeline.py` (18 tests) |

## Reproduce (One Command, No API Key Required)

```bash
git clone --recurse-submodules https://github.com/Aaryandaksh007/VisionForge.git
cd VisionForge
pip install -e .
visionforge reproduce
visionforge showcase --serve --open-browser
```

Or run individual steps (`visionforge baseline`, `generate`, `validate`, `matrix`, `stress-test`, `report`, `pytest`).
An API key is **never required** for generation, gates, matrix checks, mutation testing, stress sweeps, offline dry-runs (`--provider dry-run`), or the interactive Judge Workbench. Credentials are only needed when running live VLM inference (`visionforge evaluate` via `--provider zai` or `--provider openai-compat` for OpenAI / OpenRouter / Gemini / local Ollama).

## Hackathon Form Copy (<= 1,024 chars each)

### Prototype Brief

VisionForge QA is an automated Visual Task Factory for industrial PCB inspection, packaged as Harbor v0.25.x tasks. Rather than hand-labeling static images, a deterministic scene graph generates both the board photograph and exact ground-truth answers via an independent stdlib oracle before any pixels exist, sealing the scene graph inside solution/ so containers expose only the board image. The benchmark spans 72 primary tasks across 8 visual reasoning families and 3 difficulty levels, 24 minimal-pair control vs. trap twins (48 tasks) that hold prompts byte-identical while flipping answers, and 8 rotated ablation tasks. Eight deterministic pixel-evidence and answerability gates auto-drop invalid candidates (49 -> 48 verified twins), backed by a 10/10 verifier mutation suite, parametric stress sweeps, and an interactive Judge Workbench (showcase.html) exposing 100% clean-board VLM false positives and a 12.5-point twin shortcut gap.

### Technology Stack

Python 3.11+ packaged on a pinned pallets/click 8.5.1 (commit cf19179e) CLI baseline (`visionforge reproduce`, `generate`, `validate`, `matrix`, `stress-test`, `evaluate`, `report`, `showcase`, `verify-container`, `human-eval`); Pillow, NumPy, SciPy, and Matplotlib for deterministic PCB rendering, pixel-level evidence segmentation, and diagnostic reporting; standard-library-only container solvers (HMAC-SHA256 keystream sealing via `vf_seal.py` / `vf_oracle.py`) and Harbor v0.25.x verifiers (`verify.py`, `vf_scoring.py`); Node.js `z-ai-web-dev-sdk` bridge plus pure-stdlib OpenAI-compatible HTTP (`--provider openai-compat` for OpenAI, OpenRouter, Gemini, or local Ollama open-weight VLMs) and offline `--provider dry-run` runner; zero-dependency HTML/JS Judge Workbench (`showcase.html`) with Board A/B pixel diff and client-side human audit scoring.

## Container validation (Docker + Harbor 0.25.x)

```bash
harbor run -p tasks/vf-ident-easy-01 -a nop -k 1 -o out/nop --no-delete -y
harbor run -p tasks/vf-ident-easy-01 -a oracle -k 1 -o out/oracle --no-delete -y
```

Expected rewards: `0.0` for nop and `1.0` for oracle.
