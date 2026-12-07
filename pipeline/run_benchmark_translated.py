"""
Benchmark orchestrator for the translated Russian dataset.

Uses scincl model on the russian_translated corpus (Russian papers translated to English).
Splits are shared with the russian dataset (same paper IDs), so no split swap is needed
in normal mode. In --test mode, mini translated splits are created and swapped in.

Usage:
    python pipeline/run_benchmark_translated.py              # Full benchmark
    python pipeline/run_benchmark_translated.py --test        # Test run on small data
    python pipeline/run_benchmark_translated.py --skip-training  # Skip fine-tuning
    python pipeline/run_benchmark_translated.py --resume      # Resume from previous status
"""
import argparse
import json
import logging
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent) + '/'
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger('benchmark_translated')


def get_status_path():
    return PROJECT_ROOT + 'pipeline/results/status_translated.json'


def load_status():
    path = get_status_path()
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {'experiments': {}}


def save_status(status):
    os.makedirs(os.path.dirname(get_status_path()), exist_ok=True)
    with open(get_status_path(), 'w') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def update_experiment_status(status, name, state, elapsed=None, error=None):
    status['experiments'][name] = {
        'state': state,
        'elapsed_sec': elapsed,
        'error': error,
    }
    save_status(status)


def run_experiment(status, name, func, *args, **kwargs):
    """Run a single experiment with timing and error handling."""
    prev = status['experiments'].get(name, {})
    if prev.get('state') == 'completed':
        logger.info(f"SKIP (already completed): {name}")
        return True

    total = status.get('_total', '?')
    done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    tag = f"[{done + 1}/{total}]"

    logger.info(f"{tag} START: {name}")
    update_experiment_status(status, name, 'running')
    t0 = time.time()
    try:
        func(*args, **kwargs)
        elapsed = time.time() - t0
        update_experiment_status(status, name, 'completed', elapsed=elapsed)
        done_now = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
        logger.info(f"[{done_now}/{total}] DONE: {name} ({elapsed:.1f}s)")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        update_experiment_status(status, name, 'failed', elapsed=elapsed, error=error_msg)
        logger.error(f"{tag} FAILED: {name} ({elapsed:.1f}s)\n{error_msg}")
        return False


def swap_data_files(src_folder, data_folder, backup_folder):
    """Replace data splits with versions from src_folder, backing up originals."""
    os.makedirs(backup_folder, exist_ok=True)
    for fname in ['train.json', 'val.json', 'test.json']:
        orig = data_folder + fname
        backup = backup_folder + fname
        replacement = src_folder + fname
        if os.path.exists(orig) and not os.path.exists(backup):
            shutil.copy2(orig, backup)
            logger.info(f"Backed up {orig} -> {backup}")
        if os.path.exists(replacement):
            shutil.copy2(replacement, orig)
            logger.info(f"Replaced {orig} with {replacement}")


def restore_data_files(data_folder, backup_folder):
    """Restore original data splits from backup."""
    for fname in ['train.json', 'val.json', 'test.json']:
        orig = data_folder + fname
        backup = backup_folder + fname
        if os.path.exists(backup):
            shutil.copy2(backup, orig)
            os.remove(backup)
            logger.info(f"Restored {orig} from {backup}")


def main():
    parser = argparse.ArgumentParser(description='Translated Russian dataset benchmark (scincl)')
    parser.add_argument('--test', action='store_true', help='Run on small test data')
    parser.add_argument('--skip-training', action='store_true', help='Skip fine-tuning experiments')
    parser.add_argument('--num-runs', type=int, default=1, help='Number of runs for training experiments')
    parser.add_argument('--resume', action='store_true', help='Resume from previous status (skip completed)')
    args = parser.parse_args()

    data_folder = PROJECT_ROOT + 'data/'
    backup_folder = PROJECT_ROOT + 'pipeline/backup_data_translated/'

    if args.test:
        DATASET = 'russian_translated_test'
        CONFIG = 'test'
        splits_src = PROJECT_ROOT + 'pipeline/test_data_translated/'
    else:
        DATASET = 'russian_translated'
        CONFIG = 'example'
        # In normal mode, splits are the same as russian (shared paper IDs).
        # We read them from data/ root directly — no swap needed.
        splits_src = None

    MODEL = 'scincl'

    # Compute total experiment count
    n_static = 6
    n_training = 0 if args.skip_training else (2 * args.num_runs if args.num_runs > 1 else 2)
    n_bm25 = 1
    n_create = 1 if args.test else 0
    total_experiments = n_create + n_bm25 + n_static + n_training

    # Load or reset status
    if args.resume:
        status = load_status()
    else:
        status = {'experiments': {}, 'dataset': DATASET, 'test_mode': args.test,
                   'start_time': time.strftime('%Y-%m-%d %H:%M:%S')}
    status['_total'] = total_experiments
    save_status(status)

    logger.info(f"=== Pipeline Translated (russian_translated/scincl): {total_experiments} experiments to run ===")

    try:
        # Step 0: Create test data if needed
        if args.test:
            logger.info("=== Creating translated test data ===")
            from pipeline.create_test_data_translated import create_test_data_translated

            def _create():
                create_test_data_translated(n_samples=10, n_random_extra=200)

            success = run_experiment(status, 'create_test_data', _create)
            if not success:
                logger.error("Failed to create translated test data, aborting.")
                return

            # Swap mini splits into data/ root for test mode
            swap_data_files(splits_src, data_folder, backup_folder)

        # In normal mode, splits already live in data/ root — no swap needed.

        # Step 1: BM25
        logger.info("=== BM25 Baseline ===")
        from src.bm25 import evaluate_bm25

        max_num_ref = 5 if args.test else 10
        run_experiment(status, 'whoosh', evaluate_bm25, DATASET, _max_num_ref=max_num_ref)

        # Step 2: Direct PLM evaluations (static, no fine-tuning)
        logger.info("=== Direct PLM Baselines (scincl) ===")
        from src.evaluating.direct_plm_evaluating import evaluate_direct_plm

        static_experiments = [
            ('scincl_no_static', 'no', None),
            ('scincl_concat_static', 'concat', None),
            ('scincl_avg_static', 'avg', None),
            ('scincl_avg_ratio6_static', 'avg', 0.6),
            ('scincl_atten_static', 'atten', None),
            ('scincl_atten_ratio6_static', 'atten', 0.6),
        ]

        for exp_name, way_ref, ratio_ref in static_experiments:
            kwargs = {'_model_name': MODEL, '_dataset_name': DATASET, 'way_ref': way_ref}
            if ratio_ref is not None:
                kwargs['ratio_ref'] = ratio_ref
            run_experiment(status, exp_name, evaluate_direct_plm, **kwargs)

        # Step 3: Fine-tuning experiments
        if not args.skip_training:
            logger.info("=== Fine-tuning Experiments (scincl) ===")
            from src.training.run_training import run_one_experiment

            training_experiments = [
                ('scincl_avg_finetuned', 'avg', 0.6),
                ('scincl_atten_finetuned', 'atten', 0.6),
            ]

            for exp_name, way_ref, ratio_ref in training_experiments:
                if args.num_runs > 1:
                    for run_idx in range(args.num_runs):
                        run_name = f"{exp_name}_{run_idx}"
                        run_experiment(
                            status, run_name, run_one_experiment,
                            _model_name=MODEL, _dataset_name=DATASET,
                            _config_name=CONFIG, _way_ref=way_ref,
                            _experiment_name=run_name, _ratio_ref=ratio_ref
                        )
                else:
                    run_experiment(
                        status, exp_name, run_one_experiment,
                        _model_name=MODEL, _dataset_name=DATASET,
                        _config_name=CONFIG, _way_ref=way_ref,
                        _experiment_name=exp_name, _ratio_ref=ratio_ref
                    )
        else:
            logger.info("=== Skipping fine-tuning ===")

    finally:
        # Restore data splits if we swapped them (only in test mode)
        if args.test:
            logger.info("=== Restoring original data files ===")
            restore_data_files(data_folder, backup_folder)

    # Step 4: Collect results
    logger.info("=== Collecting Results ===")
    from pipeline.collect_results import collect_results
    try:
        summary = collect_results(DATASET)
        if summary:
            logger.info(f"Collected results for {len(summary)} experiments")
        else:
            logger.warning("No results collected")
    except Exception as e:
        logger.error(f"Failed to collect results: {e}")

    # Final status
    status['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    n_completed = sum(1 for v in status['experiments'].values() if v['state'] == 'completed')
    n_failed = sum(1 for v in status['experiments'].values() if v['state'] == 'failed')
    n_total = len(status['experiments'])
    status['summary'] = f"{n_completed}/{n_total} completed, {n_failed} failed"
    save_status(status)

    logger.info(f"=== Benchmark Translated finished: {status['summary']} ===")
    if n_failed > 0:
        logger.info("Failed experiments:")
        for name, info in status['experiments'].items():
            if info['state'] == 'failed':
                logger.info(f"  - {name}")


if __name__ == '__main__':
    main()
