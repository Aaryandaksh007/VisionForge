# Walkthrough demo script

A three-minute screen recording that leads with a VLM failure hook and shows the factory operating end to end.
Run every command from the repository root (`visionforge-qa`).

## Hook — VLM Failure Showcase (0:00–0:15)

Open `tasks/vf-ident-easy-01/environment/assets/board.png` side-by-side with `evaluation/results/results_glm-4.6v.jsonl` line 1:
show a **completely defect-free PCB** where `glm-4.6v` confidently hallucinates a defect (`100% false-positive rate on clean boards`), followed by `docs/report/figures/pair_consistency.png` showing the **12.5-point shortcut gap** (`87.5%` raw accuracy vs. `75.0%` twin consistency).

## Shot 1 — One-Command Rebuild & Baseline (0:15–0:45)

```bash
visionforge baseline
visionforge reproduce
```

Show the pinned Click commit hash (`cf19179e`, tag `8.5.1`) recorded in every `task.toml` under `[metadata] base_commit`, and show `visionforge reproduce` running all 16 unit tests, generating tasks + minimal-pair twins, running quality gates, simulating the Harbor validation matrix, running verifier mutation tests, and regenerating reports with zero API keys needed.

## Shot 2 — Task Package & Twin Pairs (0:45–1:30)

Open `tasks/vf-ident-easy-01/` and `tasks-pairs/vf-spatial-easy-01/` vs `vf-spatial-easy-01-twin/`. Point out that `environment/` contains **only the photograph**, the encrypted scene lives in `solution/scene.sealed`, and the minimal-pair twin preserves the exact question text while flipping the answer.

## Shot 3 — Automated Quality Gates & Validation Matrix (1:30–2:15)

Show `tasks-pairs/index.json`'s `funnel` block (`49 candidates -> 48 verified, 1 rejected by label_overlap`) and `evidence/matrix.json` (`72/72 nop=0.0, oracle=1.0`) plus `evidence/mutation.json` (`10/10 detected`). Show the two Harbor container commands:

```bash
harbor run -p tasks/vf-ident-easy-01 -a nop -k 1 -o out/nop --no-delete -y
harbor run -p tasks/vf-ident-easy-01 -a oracle -k 1 -o out/oracle --no-delete -y
```

## Shot 4 — Diagnostic Benchmark & Taxonomy (2:15–3:00)

Open `docs/report/figures/accuracy_by_family.png` and `docs/report/summary.md`. Highlight the three actionable findings: localization (`1.00`) dissociates from detection (`0.22`), models cannot abstain on clean boards (`1.00` false-positive rate), and minimal pairs catch prior-driven guessing (`0.875 -> 0.750`).
