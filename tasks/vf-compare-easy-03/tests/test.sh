#!/bin/bash
# Harbor verifier entry point. Rewrites the reward file on every run.
set -uo pipefail

mkdir -p /logs/verifier
python3 /tests/verify.py
