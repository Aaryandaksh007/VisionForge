#!/bin/bash
# Reference solver. Harbor copies solution/ into the container only for the
# oracle run, so the sealed scene and its key are never visible to the agent.
set -euo pipefail

python3 /solution/vf_oracle.py \
  --payload /solution/scene.sealed \
  --key /solution/oracle_key.txt \
  --out /app/answer.json
