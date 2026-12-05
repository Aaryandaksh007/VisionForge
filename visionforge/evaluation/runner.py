"""Multimodal model evaluation runner.

The runner is model-agnostic: it turns each packaged Harbor task into a
multimodal request (instruction + board photograph), calls the Node bridge that
talks to the Z.AI vision API, and scores every answer with the same
``score_answer`` implementation the Harbor verifier uses.

That last point matters: the leaderboard and the container reward can never
disagree, because they share one scorer.
"""

from __future__ import annotations

import base64
import json
import os
import random
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..config import DEFECT_TYPES
from ..scoring import score_answer

_DEFAULT_BRIDGE = Path(__file__).resolve().parents[2] / "evaluation" / "vision_bridge.mjs"
if not _DEFAULT_BRIDGE.exists():  # installed package: fall back to the working directory
    _DEFAULT_BRIDGE = Path.cwd() / "evaluation" / "vision_bridge.mjs"
BRIDGE = Path(os.environ.get("VISIONFORGE_BRIDGE", _DEFAULT_BRIDGE))


def extract_json(text: str | None) -> dict[str, Any] | None:
    """Pull the last valid JSON object out of a model response."""

    if not text:
        return None
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    idx = 0
    while idx < len(text):
        pos = text.find("{", idx)
        if pos == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, pos)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    return candidates[-1] if candidates else None


def build_prompt(instruction: str, images: list[str]) -> str:
    names = ", ".join(f"`/app/{Path(image).name}`" for image in images)
    return (
        f"{instruction.strip()}\n\n"
        f"Images available in the container: {names}.\n"
        "Return only the JSON object, with no markdown fences and no extra text."
    )


def _expected_from_entry(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "task_id": entry["task_id"],
        "family": entry["family"],
        "difficulty": entry["difficulty"],
        "answer_type": entry["answer_type"],
        "expected": entry["expected"],
        "checks": entry["checks"],
        "weights": entry["weights"],
    }


def _encode_data_url(image_path: Path) -> str:
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _load_done_ids(response_path: Path) -> set[str]:
    done: set[str] = set()
    if not response_path.exists():
        response_path.write_text("")
        return done
    for line in response_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if not record.get("error"):
                done.add(record["task_id"])
        except json.JSONDecodeError:
            continue
    return done


def _call_openai_compat(
    items: list[dict[str, Any]],
    *,
    model: str,
    base_url: str,
    api_key: str,
    response_path: Path,
    delay_sec: float = 0.2,
) -> None:
    done = _load_done_ids(response_path)
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    with response_path.open("a", encoding="utf-8") as handle:
        for item in items:
            if item["task_id"] in done:
                continue
            content: list[dict[str, Any]] = [{"type": "text", "text": item["prompt"]}]
            for img in item["images"]:
                content.append({"type": "image_url", "image_url": {"url": _encode_data_url(Path(img))}})
            body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0.0}).encode()

            record: dict[str, Any] | None = None
            for attempt in range(1, 5):
                req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
                try:
                    with urllib.request.urlopen(req, timeout=90) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                    raw = data.get("choices", [{}])[0].get("message", {}).get("content")
                    record = {"task_id": item["task_id"], "model": model, "raw": raw, "usage": data.get("usage")}
                    break
                except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError) as exc:
                    msg = str(exc)
                    if attempt == 4:
                        record = {"task_id": item["task_id"], "model": model, "raw": None, "error": msg}
                        break
                    time.sleep(1.5 * (2 ** (attempt - 1)))
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            time.sleep(delay_sec)


def _run_dry(
    entries: list[dict[str, Any]],
    *,
    model: str,
    response_path: Path,
) -> None:
    """Offline deterministic smoke baseline (zero API calls)."""
    rng = random.Random(f"dry-run:{model}")
    oracle_mode = "oracle" in model.lower()
    with response_path.open("w", encoding="utf-8") as handle:
        for entry in entries:
            if oracle_mode:
                ans: dict[str, Any] = {
                    "answer": entry["expected"]["answer"],
                    "bounding_box": entry["expected"].get("bounding_box", [0, 0, 0, 0]),
                    "confidence": 1.0,
                    "evidence": "Offline dry-run oracle check.",
                }
                if "defect_type" in entry["expected"]:
                    ans["defect_type"] = entry["expected"]["defect_type"]
            else:
                atype = entry["answer_type"]
                if atype == "int":
                    val: Any = rng.randint(2, 7)
                elif atype == "bool":
                    val = rng.choice(["yes", "no"])
                elif atype == "enum":
                    val = rng.choice(DEFECT_TYPES)
                else:
                    val = rng.choice(["R1", "C1", "U1", "D1"])
                ans = {
                    "answer": val,
                    "bounding_box": [100, 100, 160, 140] if atype == "bbox" else [0, 0, 0, 0],
                    "confidence": 0.5,
                    "evidence": "Offline dry-run heuristic baseline.",
                }
                if atype == "compare":
                    ans["defect_type"] = rng.choice(DEFECT_TYPES)
            handle.write(json.dumps({"task_id": entry["task_id"], "model": model, "raw": json.dumps(ans)}) + "\n")


def run_evaluation(
    entries: list[dict[str, Any]],
    tasks_root: Path,
    *,
    model: str,
    thinking: bool,
    tag: str,
    out_dir: Path,
    provider: str = "zai",
    base_url: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
) -> Path:
    """Evaluate ``entries`` with ``model`` and write a JSONL result file."""

    items = []
    for entry in entries:
        task_dir = tasks_root / Path(entry["task_dir"]).name
        instruction = (task_dir / "instruction.md").read_text()
        images = [str(tasks_root.parent / image) for image in entry["images"]]
        items.append(
            {
                "task_id": entry["task_id"],
                "images": images,
                "prompt": build_prompt(instruction, entry["images"]),
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    safe_model = model.replace("/", "_").replace(":", "_")
    request_path = out_dir / f"request_{safe_model}{'_thinking' if thinking else ''}.json"
    response_path = out_dir / f"response_{safe_model}{'_thinking' if thinking else ''}.jsonl"
    request_path.write_text(
        json.dumps({"model": model, "thinking": thinking, "delayMs": 2500, "items": items}, indent=2)
    )

    started = time.time()
    if provider == "dry-run":
        _run_dry(entries, model=model, response_path=response_path)
    elif provider == "openai-compat":
        resolved_url = base_url or os.environ.get("VISIONFORGE_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "http://localhost:11434/v1"
        api_key = os.environ.get(api_key_env) or os.environ.get("VISIONFORGE_API_KEY") or ""
        _call_openai_compat(items, model=model, base_url=resolved_url, api_key=api_key, response_path=response_path)
    else:
        completed = subprocess.run(
            ["node", str(BRIDGE), str(request_path), str(response_path)],
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"vision bridge failed: {completed.stderr[-2000:]}")

    # De-duplicate by task id, preferring successful records over error records.
    records: dict[str, dict[str, Any]] = {}
    for line in response_path.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        previous = records.get(record["task_id"])
        if previous is None or (previous.get("error") and not record.get("error")):
            records[record["task_id"]] = record

    results: list[dict[str, Any]] = []
    for record in records.values():
        entry = next((e for e in entries if e["task_id"] == record["task_id"]), None)
        if entry is None:
            continue
        answer = extract_json(record.get("raw"))
        scored = score_answer(answer, _expected_from_entry(entry)) if answer is not None else {
            "checks": {check["id"]: False for check in entry["checks"]},
            "reward": 0.0,
        }
        results.append(
            {
                "task_id": entry["task_id"],
                "family": entry["family"],
                "difficulty": entry["difficulty"],
                "model": model,
                "thinking": thinking,
                "tag": tag,
                "expected": entry["expected"],
                "answer": answer,
                "raw": record.get("raw"),
                "error": record.get("error"),
                "checks": scored["checks"],
                "reward": scored["reward"],
                "latency_sec": None,
            }
        )

    label = f"{safe_model}{'_thinking' if thinking else ''}{'_' + tag if tag else ''}"
    out_path = out_dir / f"results_{label}.jsonl"
    out_path.write_text("".join(json.dumps(r) + "\n" for r in results))
    summary = {
        "model": model,
        "thinking": thinking,
        "tag": tag,
        "tasks": len(results),
        "mean_reward": round(sum(r["reward"] for r in results) / max(len(results), 1), 4),
        "elapsed_sec": round(time.time() - started, 1),
    }
    (out_dir / f"summary_{label}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return out_path
