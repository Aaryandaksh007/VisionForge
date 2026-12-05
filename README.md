# VisionForge QA

**A ground-truth-driven visual reasoning benchmark for industrial PCB inspection, packaged as Harbor v0.25.x tasks.**

VisionForge QA is an automated task factory. It procedurally generates printed
circuit board photographs with controlled manufacturing defects, asks visual
questions about them, derives every reference answer from the scene graph that
produced the image, independently re-checks the evidence from pixels, and ships
each example as a containerized Harbor task with a deterministic verifier.

```
scene graph  ──►  renderer  ──►  photograph
     │                              │
     │                              ├──► pixel evidence checks
     ▼                              │
deterministic oracle ──► answer ────┴──► Harbor task package
```

## Why PCB inspection

Electronic assembly inspection is a real, high-volume quality gate. A missed
solder bridge or a rotated connector can escape to a customer and become a
field failure, a recall, or a safety incident. Human inspection is expensive and
does not scale with board complexity, so manufacturers want to know whether
multimodal models can actually perform the visual judgements an inspector
makes — not merely describe a board.

## What makes the answers trustworthy

1. **Ground truth first.** The board layout, the defect and the question are all
   generated *before* any pixels exist. The reference answer is a deterministic
   function of that scene graph (`visionforge/oracle.py`), never of a model.
2. **Independent pixel verification.** `visionforge/evidence.py` re-derives
   structural facts from the rendered image — component count, per-part
   visibility and contrast, silkscreen legibility, and the presence of each
   injected solder bridge — and rejects any task where pixels and scene graph
   disagree.
3. **No answer key inside the container.** The agent image contains the
   photograph only. The scene graph ships as an authenticated, keystream-sealed
   blob whose key lives in `solution/`, which Harbor copies in only for the
   oracle run. The verifier's answer key lives in `tests/`, which Harbor copies
   in only at verification time.

## Question families

| Family | What it tests | Answer type |
|---|---|---|
| `defect_identification` | find the faulty part in an open set, including "no defect" | refdes or `NONE` |
| `defect_classification` | name the failure mode of a named part | 7-way enum |
| `defect_localization` | return a pixel bounding box for a named part | bbox (IoU) |
| `component_counting` | count parts of one type | integer |
| `spatial_relation` | name the unique nearest neighbour in a direction | refdes |
| `multi_hop_spatial` | chain two directional relations through an intermediate part | refdes |
| `reference_comparison` | diff two boards that differ by exactly one defect | refdes + defect type |
| `orientation_check` | decide whether a named part is rotated | yes/no |

Each family is generated at three difficulty levels (`easy`, `medium`, `hard`)
that control component count, defect size, clutter, blur and sensor noise.

## Minimal-pair twins

Every family can emit a twin board that differs by one controlled visual change
while the question text stays byte-identical:

* the defect moves to a different component;
* the queried component shifts off its pads;
* one part is added or removed, changing a count;
* a polarity marker flips;
* a new part is inserted between an anchor and its nearest neighbour.

The reference answer must flip or the twin is rejected. Pair consistency (both
twins correct) is reported next to raw accuracy; the gap between the two is the
shortcut signal. The release ships 24 twin pairs covering all eight families.

## Quickstart

One-command rebuild & interactive judge workbench (requires no API key):

```bash
git clone --recurse-submodules https://github.com/Aaryandaksh007/VisionForge.git
cd VisionForge
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
visionforge reproduce
visionforge showcase --serve --open-browser         # interactive explorer + Board A/B diff + Judge vs. VLM quiz
```

Or step-by-step:

```bash
# 1. verify the pinned baseline repository
visionforge baseline

# 2. generate, validate and package the task sets (72 main tasks + 48 twin-pair tasks)
visionforge generate --out tasks --per-cell 3
visionforge generate --out tasks-pairs --per-cell 1 --twins
visionforge generate --out tasks-rotation --per-cell 1 --difficulties medium --rotation 90

# 3. re-run the independent evidence gate & parametric difficulty stress sweep
visionforge validate --tasks tasks
visionforge validate --tasks tasks-pairs
visionforge stress-test

# 4. host-side simulation of the Harbor validation matrix & verifier mutation suite
visionforge matrix --tasks tasks --out evidence/matrix.json
visionforge matrix --tasks tasks-pairs --out evidence/matrix-pairs.json
python scripts/mutation_test.py

# 5. evaluate models (offline dry-run, local Ollama / OpenAI-compatible HTTP, or Z.AI)
visionforge evaluate --tasks tasks --provider dry-run --model dry-run-oracle --out /tmp/dry-eval
visionforge evaluate --tasks tasks --provider openai-compat --base-url http://localhost:11434/v1 --model qwen2.5-vl
# or Z.AI: cd evaluation && npm install && cd .. && visionforge evaluate --tasks tasks --model glm-4.6v

# 6. aggregate metrics, charts, tables & interactive showcase.html (works offline)
visionforge report --results evaluation/results --out docs/report
visionforge human-eval                              # optional 8-task interactive terminal human baseline
```

### Container validation (requires Docker)

```bash
pip install "harbor==0.25.*"

# baseline: no agent action -> reward 0.0
harbor run -p tasks/vf-ident-easy-01 -a nop -k 1 -o out/nop --no-delete -y

# reference solution -> reward 1.0
harbor run -p tasks/vf-ident-easy-01 -a oracle -k 1 -o out/oracle --no-delete -y
```

`evidence/matrix.json` records the host-side equivalent of both commands for
every packaged task: **72/72 tasks produce nop = 0.0 and oracle = 1.0**,
`evidence/matrix-pairs.json` does the same for all **48/48 twin-pair tasks**, and
`evidence/matrix-rotation.json` for all **8/8 rotation tasks**.

`evidence/mutation.json` records a mutation suite for the verifier itself: ten
deliberately broken answers (wrong component, shifted box, wrong defect type,
missing evidence, malformed JSON) across two families. All ten are detected,
and the unmodified oracle answer still scores 1.0.

## Repository baseline

Per the hackathon rules the pipeline is built on a verified clone of one of the
three designated repositories:

| Field | Value |
|---|---|
| Repository | `https://github.com/pallets/click` |
| Tag | `8.5.1` (release, 2026-11-05) |
| Commit | `cf19179e8e2fd54c601378cec9e0d21bb12b6fb1` |
| Working tree | clean |
| Installed Click | 8.5.1 |
| Test suite | 2373 passed, 24 skipped, 1 xfailed |

Click is the CLI framework for the whole factory (`visionforge generate`,
`validate`, `matrix`, `evaluate`, `report`). The 24 tests in
`tests/test_utils/test_echo_via_pager.py` require a TTY and fail in a headless
sandbox; excluding that file the baseline suite is green.

## Task package layout

```
tasks/vf-ident-easy-01/
├── task.toml                  # Harbor schema_version 1.4
├── instruction.md             # the only document the agent sees
├── environment/
│   ├── Dockerfile             # python:3.12-slim pinned by digest, non-root user
│   └── assets/board.png       # the photograph, nothing else
├── solution/
│   ├── solve.sh               # reference solver (oracle run only)
│   ├── vf_oracle.py           # stdlib-only answer derivation
│   ├── vf_oracle_core.py
│   ├── vf_seal.py
│   ├── scene.sealed           # encrypted scene graph
│   └── oracle_key.txt         # 32-byte key, never in the agent image
└── tests/
    ├── test.sh                # writes /logs/verifier/reward.txt
    ├── verify.py              # stdlib-only verifier
    ├── vf_scoring.py          # shared scorer
    ├── expected_answer.json   # answer key + weighted feature checks
    ├── fail_to_pass.json
    └── pass_to_pass.json
```

### Reward rule

* any regression check fails → `0.0`
* all feature checks pass → `1.0`
* otherwise → weighted share of passing feature checks

Feature checks are `schema`, `answer`, `bbox` (localization only),
`defect_type` (comparison only) and `evidence`. Regression checks are image
integrity and the absence of ground-truth files in `/app`.

## Headline results

Two GLM vision models were evaluated on all 72 tasks (answers scored with the
same implementation as the container verifier):

| Model | Answer accuracy | Mean reward | Localization IoU pass | Clean-board false positives |
|---|---|---|---|---|
| glm-4.6v | 0.750 | 0.781 | 1.00 | 1.00 |
| glm-5.3-flash | 0.736 | 0.731 | 0.44 | 1.00 |

Key findings:

* **Detection and localization dissociate.** glm-4.6v localizes a named
  component perfectly (IoU pass 1.00) yet finds the defective component in only
  22% of boards. Pointing at a part is not the same as judging it.
* **Models cannot abstain.** On defect-free boards both models report a defect
  100% of the time. This is the most consequential failure mode for inspection,
  because a false alarm stops a production line.
* **Minimal pairs expose shortcuts.** On 24 twin pairs glm-4.6v answers 87.5%
  of boards correctly but only 75% of pairs consistently; identification pairs
  are never consistent.
* **A zoomed crop does not help classification** (0.625 with and without the
  crop), which locates that failure in reasoning rather than resolution.
* **Rotation ablation needs clean re-sampling.** Of 7 paired 90-degree medium
  tasks in the cached run, 2 failed with HTTP 429 API rate-limit errors rather
  than reasoning errors; on the 5 error-free pairs, glm-4.6v scored 0.80 at
  both 0 and 90 degrees (`docs/report/rotation_ablation.json`).
* **Question type dominates difficulty.** Clutter, blur and noise produce no
  monotonic degradation at 1024 px, which suggests the current difficulty knobs
  sit below the models' perceptual threshold.

## Validation gates & data hygiene funnel

| Gate | What it proves | Evidence |
|---|---|---|
| Independent solver | the reference answer is derivable from the sealed scene | oracle reward 1.0 on every task |
| Pixel evidence | the image shows what the scene claims (bodies, labels, no overlaps, bridges) | 72/72 main, 48/48 pairs, 8/8 rotation pass |
| Generation funnel | automated rejection without manual editing | 129 candidates -> automated gates -> 128 verified (1 twin rejected for label overlap and regenerated) |
| Harbor matrix | nop = 0.0, oracle = 1.0 | `evidence/matrix.json`, `matrix-pairs.json`, `matrix-rotation.json` |
| Verifier mutation | wrong answers are rejected | `evidence/mutation.json` (10/10) |
| Text-only blindness | questions are not answerable without pixels | `evaluation/results/blindness.json` (no flags) |

Charts, tables, and the interactive showcase (`docs/report/showcase.html`) live in `docs/report/`, and the rendered 1080p YouTube walkthrough video with voiceover and captions is at [`docs/visionforge-qa-demo.mp4`](docs/visionforge-qa-demo.mp4).

## Reproducibility

* Every task is a pure function of `(seed, family, difficulty, rotation)`.
* Rendering is deterministic; `visionforge validate` re-checks every package.
* The generator, oracle, scorer and verifier are all standard-library only
  inside the container (the pipeline itself uses Pillow, NumPy, SciPy and
  Matplotlib).
* Model runs are cached in `evaluation/results/response_*.jsonl` and resumable;
  `visionforge reproduce` re-scores cached responses and rebuilds every artifact
  **without requiring any API key**. A Z.AI SDK key (`evaluation/` + `npm install`)
  is only needed to run new live calls (`evaluate`, `blindness`, `ablation`).

## Limitations

* Boards are synthetic and cleaner than real factory imagery; there is no
  specular glare, dust, curved surfaces or mixed lighting.
* The difficulty knobs need recalibration (see the difficulty finding above).
* Cached model runs cover two GLM vision models (no human baseline yet); re-running
  live VLM calls across 3–5 diverse models after the prompt/pad/twin fixes is
  recommended to replace the cached pre-fix responses.

## License

MIT. The pinned `pallets/click` clone retains its own BSD-3-Clause license.
