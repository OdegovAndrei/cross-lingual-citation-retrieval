#!/usr/bin/env bash
# Benchmark runner with conda environment activation and logging.
#
# Usage:
#   ./pipeline/run.sh              # Full benchmark
#   ./pipeline/run.sh --test       # Test mode on small data
#   ./pipeline/run.sh --test --skip-training

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"

# Timestamp for log file
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$PROJECT_ROOT/pipeline/results"
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/benchmark_${TIMESTAMP}.log"

echo "=== Russian Citation Benchmark ==="
echo "Project root: $PROJECT_ROOT"
echo "Log file: $LOG_FILE"
echo "Arguments: $@"
echo ""

# Activate conda environment
if command -v conda &> /dev/null; then
    eval "$(conda shell.bash hook)"
    conda activate rmc
    echo "Activated conda environment: rmc"
else
    echo "WARNING: conda not found, using current Python"
fi

echo "Python: $(which python)"
echo "Starting benchmark..."
echo ""

# Run benchmark, logging to both stdout and file
python pipeline/run_benchmark.py "$@" 2>&1 | tee "$LOG_FILE"

echo ""
echo "=== Benchmark complete ==="
echo "Log saved to: $LOG_FILE"
