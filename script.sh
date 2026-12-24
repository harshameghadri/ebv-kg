#!/usr/bin/env bash
# EBV Knowledge System Queue & File Ingestion Progress Monitor
# Usage: ./script.sh [--watch] [--once]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Default to --watch if no arguments provided for live real-time updates
ARGS="$@"
if [ -z "$ARGS" ]; then
    ARGS="--watch"
fi

"${PYTHON_BIN:-python3}" "${SCRIPT_DIR}/scripts/monitor_progress.py" $ARGS
