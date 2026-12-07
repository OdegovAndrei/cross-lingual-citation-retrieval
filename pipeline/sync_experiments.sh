#!/usr/bin/env bash
# sync_experiments.sh — selective rsync of experiments/ between server and local
#
# Modes:
#   results      — only metrics + logs + configs (~MB total)
#   prefetched   — results + prefetched_ids JSONs (needed for CE training)
#   embeddings   — results + paper_embedding.pkl for listed experiments
#   full         — everything (use sparingly)
#
# Usage examples:
#   # Pull results from server to local:
#   ./pipeline/sync_experiments.sh pull results user@server:/path/to/RMC
#
#   # Push new pipeline scripts and pull results back:
#   ./pipeline/sync_experiments.sh push results user@server:/path/to/RMC
#
#   # Pull embeddings for specific experiments:
#   ./pipeline/sync_experiments.sh pull embeddings user@server:/path/to/RMC \
#       me5-large_infonce_no rrs_hybrid_rrf_me5_base
#
#   # Pull a single model checkpoint:
#   ./pipeline/sync_experiments.sh pull model user@server:/path/to/RMC \
#       me5-base_infonce_no_v2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCAL_ROOT="$(dirname "$SCRIPT_DIR")"

usage() {
    echo "Usage: $0 <pull|push> <results|prefetched|embeddings|model|full> <user@server:/path/to/RMC> [exp_name ...]"
    echo ""
    echo "Modes:"
    echo "  results     — metrics_test.json, val_metrics.json, logs, configs (~MB)"
    echo "  prefetched  — results + *_with_prefetched_ids.json (~100MB)"
    echo "  embeddings  — results + paper_embedding.pkl for given experiments"
    echo "  model       — results + model/*.pt for given experiments"
    echo "  full        — everything (no filters)"
    echo ""
    echo "Examples:"
    echo "  $0 pull results myserver:/home/user/RMC"
    echo "  $0 pull embeddings myserver:/home/user/RMC me5-large_infonce_no scincl_infonce_avg"
    echo "  $0 pull model myserver:/home/user/RMC me5-base_infonce_no_v2"
    echo "  $0 push results myserver:/home/user/RMC   # sync src/ pipeline/ + pull results"
    exit 1
}

[ $# -lt 3 ] && usage

DIRECTION="$1"   # pull | push
MODE="$2"        # results | prefetched | embeddings | model | full
REMOTE="$3"      # user@server:/path/to/RMC
shift 3
EXP_NAMES=("$@")  # optional list of experiment names

REMOTE_HOST="${REMOTE%%:*}"
REMOTE_PATH="${REMOTE#*:}"

rsync_opts=(-avz --progress)

# ── Build include/exclude filter for experiments/ ────────────────────────────

# EXP_FILTER is a global array populated by build_experiment_filter
EXP_FILTER=()

build_experiment_filter() {
    local mode="$1"
    shift
    local exps=("$@")

    # Paths are relative to experiments/ (source dir), so no "experiments/" prefix
    EXP_FILTER=(
        "--include=*/"
        "--include=*/results/"
        "--include=*/results/*.json"
        "--include=*/log/"
        "--include=*/log/*.json"
        "--include=*/log/*.log"
    )

    case "$mode" in
        results)
            EXP_FILTER+=(
                "--exclude=*/embedding/"
                "--exclude=*/embedding/**"
                "--exclude=*/model/"
                "--exclude=*/model/**"
                "--exclude=*/dataset/"
                "--exclude=*/dataset/**"
                "--exclude=*"
            )
            ;;
        prefetched)
            EXP_FILTER+=(
                "--include=*/dataset/"
                "--include=*/dataset/*_prefetched_ids.json"
                "--exclude=*/embedding/"
                "--exclude=*/embedding/**"
                "--exclude=*/model/"
                "--exclude=*/model/**"
                "--exclude=*/dataset/**"
                "--exclude=*"
            )
            ;;
        embeddings)
            if [ ${#exps[@]} -eq 0 ]; then
                echo "ERROR: embeddings mode requires at least one experiment name"
                usage
            fi
            for exp in "${exps[@]}"; do
                EXP_FILTER+=(
                    "--include=*/$exp/embedding/"
                    "--include=*/$exp/embedding/paper_embedding.pkl"
                )
            done
            EXP_FILTER+=(
                "--exclude=*/embedding/"
                "--exclude=*/embedding/**"
                "--exclude=*/model/"
                "--exclude=*/model/**"
                "--exclude=*/dataset/"
                "--exclude=*/dataset/**"
                "--exclude=*"
            )
            ;;
        model)
            if [ ${#exps[@]} -eq 0 ]; then
                echo "ERROR: model mode requires at least one experiment name"
                usage
            fi
            for exp in "${exps[@]}"; do
                EXP_FILTER+=(
                    "--include=*/$exp/model/"
                    "--include=*/$exp/model/*.pt"
                )
            done
            EXP_FILTER+=(
                "--exclude=*/embedding/"
                "--exclude=*/embedding/**"
                "--exclude=*/model/"
                "--exclude=*/model/**"
                "--exclude=*/dataset/"
                "--exclude=*/dataset/**"
                "--exclude=*"
            )
            ;;
        full)
            ;;
        *)
            echo "Unknown mode: $mode"
            usage
            ;;
    esac
}

# ── Sync ─────────────────────────────────────────────────────────────────────

build_experiment_filter "$MODE" ${EXP_NAMES[@]+"${EXP_NAMES[@]}"}

# Common excludes (never sync these)
common_excludes=(
    "--exclude=.git/"
    "--exclude=__pycache__/"
    "--exclude=*.pyc"
    "--exclude=._*"
    "--exclude=.DS_Store"
    "--exclude=model_hub/"
    "--exclude=data/*/papers.json"
    "--exclude=data/*/bibref2info.json"
)

if [ "$DIRECTION" == "pull" ]; then
    echo "=== PULL: $REMOTE → local ($MODE) ==="

    rsync "${rsync_opts[@]}" "${EXP_FILTER[@]}" "${common_excludes[@]}" \
        "$REMOTE/experiments/" "$LOCAL_ROOT/experiments/"

    echo ""
    echo "=== PULL done ==="

elif [ "$DIRECTION" == "push" ]; then
    echo "=== PUSH: local → $REMOTE (src/, pipeline/, configs) ==="

    rsync "${rsync_opts[@]}" "${common_excludes[@]}" \
        --exclude=experiments/ \
        --exclude=data/ \
        --exclude=Thesis_text/ \
        "$LOCAL_ROOT/src/" "$REMOTE/src/"

    rsync "${rsync_opts[@]}" "${common_excludes[@]}" \
        --exclude=experiments/ \
        --exclude=results/status*.json \
        "$LOCAL_ROOT/pipeline/" "$REMOTE/pipeline/"

    rsync "${rsync_opts[@]}" "${common_excludes[@]}" \
        "$LOCAL_ROOT/RESULTS_ANALYSIS.md" \
        "$LOCAL_ROOT/CLAUDE.md" \
        "$REMOTE/"

    echo ""
    echo "=== Pulling results back after push ==="
    build_experiment_filter "results"
    rsync "${rsync_opts[@]}" "${EXP_FILTER[@]}" "${common_excludes[@]}" \
        "$REMOTE/experiments/" "$LOCAL_ROOT/experiments/"

    echo ""
    echo "=== PUSH+PULL done ==="

else
    echo "Unknown direction: $DIRECTION (use pull or push)"
    usage
fi

# ── Summary of what's in experiments/ locally ────────────────────────────────

echo ""
echo "=== Local experiments summary ==="
for ds_dir in "$LOCAL_ROOT/experiments"/*/; do
    ds=$(basename "$ds_dir")
    count=0
    for exp_dir in "$ds_dir"*/; do
        [ -d "$exp_dir" ] || continue
        exp=$(basename "$exp_dir")
        has_emb=""
        has_model=""
        has_result=""
        [ -f "$exp_dir/embedding/paper_embedding.pkl" ] && has_emb="[emb]"
        [ -n "$(ls "$exp_dir/model/"*.pt 2>/dev/null)" ] && has_model="[model]"
        [ -f "$exp_dir/results/metrics_test.json" ] && has_result="[result]"
        if [ -n "$has_result$has_emb$has_model" ]; then
            echo "  $ds/$exp  $has_result $has_emb $has_model"
            ((count++))
        fi
    done
done
