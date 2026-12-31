#!/bin/bash
set -euo pipefail
# Only the verifier may see the tests and logs, including Harbor's reward files.
mkdir -p /logs/verifier
chmod 700 /tests /logs
export HORIZONMATH_SUBMISSION_USER=nobody
exec python -B /tests/scripts/verify.py
