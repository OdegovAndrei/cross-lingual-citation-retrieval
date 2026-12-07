"""
Restore corrupted metrics_test.json files from experiment log files.

Bug: run_fixes_pipeline.py (and the predecessor improved_benchmark pipeline) pass an existing
experiment's config to do_evaluate, which writes metrics_test.json into the base experiment's
results/ folder, overwriting original results.

This script recovers ground-truth metrics from log files by looking for evaluations where
"DONE: {exp_name}" confirms the evaluation was actually FOR this experiment (not a different one
that accidentally wrote to this folder).

Usage:
    python pipeline/restore_metrics.py              # dry-run: show diffs only
    python pipeline/restore_metrics.py --write      # actually restore files
    python pipeline/restore_metrics.py --datasets russian russian_translated
"""

import os
import sys
import ast
import re
import json
import shutil
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.utils.constants import experiments_folder

# Matches the full metrics dict printed by do_evaluate()
# Example: "2026-03-26 10:39:56 - INFO - src.evaluating.evaluate - {'map': 0.125...}"
LOG_METRICS_PATTERN = re.compile(
    r'- src\.evaluating\.evaluate - (\{\'map\':.*\})\s*$'
)

# Matches "DONE: {exp_name}" confirmation line from any pipeline runner
# Example: "benchmark_translated - [3/9] DONE: scincl_concat_static (195.7s)"
DONE_PATTERN = re.compile(r'DONE:\s+(\S+)')

# Words that indicate a derived/secondary experiment (hybrid, rerank, etc.)
# These should NOT be treated as a direct evaluation of the base experiment.
_DERIVED_KEYWORDS = frozenset([
    'hybrid', 'rrf', 'rerank', 'interpolation', 'interp',
    'bm25', 'cross', 'encoder', 'ce',
])


def done_matches_exp(done_key, exp_name):
    """
    Return True if a DONE status key confirms a direct evaluation of exp_name.

    Handles multiple pipeline naming conventions:
    - Exact:          "scincl_concat_static"        → "scincl_concat_static"
    - Phase prefix:   "p2_me5-large_infonce_no"     → "me5-large_infonce_no"
    - Round prefix:   "R1_russian_scincl_infonce_avg" → "scincl_infonce_avg"
    - Dataset infix:  "p2_me5-base_translated_no_static" → "me5-base_no_static"
    """
    # 1. Exact match
    if done_key == exp_name:
        return True

    # 2. Strip a leading alphanumeric phase/round prefix (p1_, R2_, a1_, etc.)
    stripped = re.sub(r'^[a-zA-Z]+\d+_', '', done_key)

    if stripped == exp_name:
        return True

    # 3. Dataset suffix: "russian_scincl_infonce_avg" ends with "_scincl_infonce_avg"
    #    Only match if the remaining prefix consists solely of dataset words.
    if stripped.endswith('_' + exp_name):
        prefix = stripped[: -(len(exp_name) + 1)]          # part before _exp_name
        prefix_words = set(re.split(r'[_\-]', prefix.lower())) - {''}
        _DATASET_WORDS = {'russian', 'translated', 'og', 'base', 'extended'}
        if prefix_words.issubset(_DATASET_WORDS):
            return True
        # Reject if prefix contains derived-evaluation words
        if prefix_words & _DERIVED_KEYWORDS:
            return False

    # 4. Dataset infix: strip "_translated_" or "_russian_" from anywhere
    #    e.g. "me5-base_translated_no_static" → "me5-base_no_static"
    for ds_infix in ['_translated_', '_russian_']:
        candidate = stripped.replace(ds_infix, '_')
        if candidate == exp_name:
            return True

    # 5. Strip dataset word from the very start of stripped
    for ds_prefix in ['russian_translated_', 'russian_', 'translated_']:
        if stripped.startswith(ds_prefix):
            candidate = stripped[len(ds_prefix):]
            if candidate == exp_name:
                return True

    return False


def int_keys_to_str(obj):
    """Recursively convert int dict keys to strings (logs use int keys, JSON uses strings)."""
    if isinstance(obj, dict):
        return {str(k): int_keys_to_str(v) for k, v in obj.items()}
    return obj


def extract_metrics_for_experiment(log_path, exp_name):
    """
    Extract the metrics dict from a log file where the evaluation was confirmed
    to be FOR this specific experiment (via a "DONE: {exp_name}" line).

    Returns (metrics_dict, done_exp_name) or (None, None) if not found.

    Logic:
    - Scan lines sequentially
    - When a metrics line is found, remember it
    - When a DONE line is found:
        - If DONE mentions exp_name → return the last remembered metrics
        - If DONE mentions something else → discard the remembered metrics
          (they belonged to a different experiment that accidentally wrote here)
    """
    pending_metrics = None  # Last metrics dict seen, waiting for DONE confirmation

    try:
        with open(log_path, 'r', encoding='utf-8', errors='replace') as f:
            lines = f.readlines()
    except Exception as e:
        return None, None

    for line in lines:
        # Check for metrics line
        m = LOG_METRICS_PATTERN.search(line)
        if m:
            try:
                pending_metrics = ast.literal_eval(m.group(1))
            except Exception:
                pending_metrics = None
            continue

        # Check for DONE line
        d = DONE_PATTERN.search(line)
        if d:
            done_exp = d.group(1).rstrip('(').rstrip()
            if done_matches_exp(done_exp, exp_name) and pending_metrics is not None:
                return int_keys_to_str(pending_metrics), done_exp
            else:
                # This DONE was for a different experiment — discard pending metrics
                pending_metrics = None

    return None, None


def scan_experiments(datasets=None):
    """
    Scan all experiments for log-confirmed metrics.
    Returns list of records with clean/corrupted/no-log-match status.
    """
    if datasets is None:
        datasets = ['russian', 'russian_translated']

    results = []
    exp_base = experiments_folder.rstrip('/')

    for dataset in sorted(datasets):
        dataset_dir = os.path.join(exp_base, dataset)
        if not os.path.isdir(dataset_dir):
            continue

        for exp_name in sorted(os.listdir(dataset_dir)):
            exp_dir = os.path.join(dataset_dir, exp_name)
            if exp_name.startswith('.') or not os.path.isdir(exp_dir):
                continue

            log_dir = os.path.join(exp_dir, 'log')
            if not os.path.isdir(log_dir):
                continue

            metrics_path = os.path.join(exp_dir, 'results', 'metrics_test.json')

            # Find all .log files, try oldest first (original run first)
            log_files = sorted([
                os.path.join(log_dir, f)
                for f in os.listdir(log_dir)
                if f.endswith('.log') and not f.startswith('._')
                   and f not in ('gpu_usage.log',)
            ])
            if not log_files:
                continue

            # Find the first log that has a confirmed direct evaluation for this experiment
            confirmed_metrics = None
            confirmed_log = None
            for lf in log_files:
                m, _ = extract_metrics_for_experiment(lf, exp_name)
                if m is not None:
                    confirmed_metrics = m
                    confirmed_log = lf
                    break

            current_metrics = None
            if os.path.exists(metrics_path):
                try:
                    with open(metrics_path, 'r') as f:
                        current_metrics = json.load(f)
                except Exception:
                    pass

            results.append({
                'dataset': dataset,
                'exp_name': exp_name,
                'confirmed_log': confirmed_log,
                'confirmed_metrics': confirmed_metrics,
                'metrics_path': metrics_path,
                'current_metrics': current_metrics,
            })

    return results


def map_value(metrics):
    if metrics is None:
        return None
    v = metrics.get('map') or metrics.get('MAP')
    if isinstance(v, dict):
        return None
    return float(v) if v is not None else None


def maps_differ(a, b, tol=1e-4):
    if a is None or b is None:
        return True
    return abs(a - b) > tol


def main():
    parser = argparse.ArgumentParser(description='Restore corrupted metrics_test.json from logs')
    parser.add_argument('--write', action='store_true',
                        help='Actually write restored files (default: dry-run only)')
    parser.add_argument('--datasets', nargs='+',
                        default=['russian', 'russian_translated'],
                        help='Datasets to scan (default: russian russian_translated)')
    args = parser.parse_args()

    mode = "WRITE" if args.write else "DRY-RUN"
    print(f"\n{'='*60}")
    print(f"restore_metrics.py — mode: {mode}")
    print(f"Datasets: {args.datasets}")
    print(f"{'='*60}\n")

    entries = scan_experiments(datasets=args.datasets)

    clean = []
    corrupted = []
    no_log_match = []   # No confirmed direct evaluation found in any log
    missing_file = []   # No metrics_test.json at all

    for e in entries:
        log_map = map_value(e['confirmed_metrics'])
        cur_map = map_value(e['current_metrics'])

        if e['current_metrics'] is None:
            missing_file.append(e)
        elif e['confirmed_metrics'] is None:
            no_log_match.append(e)
        elif maps_differ(log_map, cur_map):
            corrupted.append(e)
        else:
            clean.append(e)

    # ─── Report ──────────────────────────────────────────────────────────────
    print(f"=== CLEAN ({len(clean)}) ===")
    for e in clean:
        print(f"  OK    {e['dataset']}/{e['exp_name']}  MAP={map_value(e['current_metrics']):.4f}")

    print(f"\n=== CORRUPTED — will restore ({len(corrupted)}) ===")
    for e in corrupted:
        lm = map_value(e['confirmed_metrics'])
        cm = map_value(e['current_metrics'])
        delta = cm - lm if (lm and cm) else float('nan')
        sign = '+' if delta >= 0 else ''
        print(f"\n  CORRUPTED  {e['dataset']}/{e['exp_name']}")
        print(f"    log MAP:     {lm:.6f}  ({os.path.basename(e['confirmed_log'])})")
        print(f"    current MAP: {cm:.6f}  (delta {sign}{delta:.6f})")
        print(f"    restore to:  {e['metrics_path']}")

    print(f"\n=== NO LOG MATCH — need manual re-evaluation ({len(no_log_match)}) ===")
    for e in no_log_match:
        cm = map_value(e['current_metrics'])
        print(f"  SKIP  {e['dataset']}/{e['exp_name']}  current MAP={cm:.4f}"
              f" (no confirmed direct evaluation found in logs)")

    if missing_file:
        print(f"\n=== MISSING metrics_test.json ({len(missing_file)}) ===")
        for e in missing_file:
            print(f"  MISSING  {e['dataset']}/{e['exp_name']}")

    print(f"\n{'='*60}")
    print(f"Summary: {len(clean)} clean, {len(corrupted)} corrupted (restorable), "
          f"{len(no_log_match)} no-log-match (need re-eval), {len(missing_file)} missing")

    if not args.write:
        print("\nDry-run complete. Run with --write to restore restorable files.")
        return

    # ─── Write phase ─────────────────────────────────────────────────────────
    restored = 0
    for e in corrupted:
        metrics_path = e['metrics_path']
        log_metrics = e['confirmed_metrics']
        cur_map = map_value(e['current_metrics'])
        log_map = map_value(log_metrics)

        # Backup current file
        bak_path = metrics_path + '.bak'
        if not os.path.exists(bak_path):
            shutil.copy2(metrics_path, bak_path)
            print(f"  Backed up → {bak_path}")

        # Write restored metrics
        os.makedirs(os.path.dirname(metrics_path), exist_ok=True)
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(log_metrics, f, ensure_ascii=False, indent=2)
        print(f"  RESTORED  {e['dataset']}/{e['exp_name']}  MAP {cur_map:.4f} → {log_map:.4f}")
        restored += 1

    print(f"\nRestored {restored} files.")
    if no_log_match:
        print(f"\n⚠ {len(no_log_match)} experiments need re-evaluation from embeddings:")
        for e in no_log_match:
            print(f"    {e['dataset']}/{e['exp_name']}")


if __name__ == '__main__':
    main()
