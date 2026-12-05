#!/usr/bin/env python3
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
    Path(args.out).write_text(json.dumps(answer, indent=2) + "\n")
    print(json.dumps({"answer": answer.get("answer"), "out": args.out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
