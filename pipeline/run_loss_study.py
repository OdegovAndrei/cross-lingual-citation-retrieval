"""
Controlled loss function comparison: InfoNCE vs Triplet loss.

All experiments share identical architecture and training schedule.
Only loss_type and initial_learning_rate vary between conditions.

Models:
  - mE5-base  on russian            (way_ref: no, avg)
  - SciNCL    on russian_translated (way_ref: no, avg)

LR variants tested for each loss: 2e-5, 5e-6

Experiment matrix (16 total):
  loss_study_me5base_{loss}_{way_ref}_{lr}   (dataset: russian)
  loss_study_scincl_{loss}_{way_ref}_{lr}    (dataset: russian_translated)

Usage:
    python pipeline/run_loss_study.py                       # all 16 experiments
    python pipeline/run_loss_study.py --phase russian       # mE5-base only (8 exp)
    python pipeline/run_loss_study.py --phase translated    # SciNCL only (8 exp)
    python pipeline/run_loss_study.py --resume              # skip completed
    python pipeline/run_loss_study.py --test                # quick smoke-test (4 exp, 1 loop)

Results:
    pipeline/results/status_loss_study.json   — per-experiment status
    pipeline/results/loss_study_comparison.md — comparison table (R@10 | MAP)
"""

import argparse
import gc
import json
import logging
import os
import sys
import time
import traceback
from pathlib import Path

import torch

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent) + '/'
sys.path.insert(0, PROJECT_ROOT)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(name)s - %(message)s'
)
logger = logging.getLogger('loss_study')

STATUS_FILE = PROJECT_ROOT + 'pipeline/results/status_loss_study.json'


# ─── Experiment definitions ───────────────────────────────────────────────────

def _exp(dataset, model, loss, way_ref, lr_tag, lr_val, ratio_ref=None):
    model_tag = 'me5base' if model == 'me5-base' else 'scincl'
    exp_name = f'loss_study_{model_tag}_{loss}_{way_ref}_{lr_tag}'
    config_name = f'loss_study_{loss}_{lr_tag}'
    return {
        'name': exp_name,
        'dataset': dataset,
        'model': model,
        'config': config_name,
        'way_ref': way_ref,
        'ratio_ref': ratio_ref,
        'loss': loss,
        'lr': lr_val,
    }


EXPERIMENTS_RUSSIAN = [
    _exp('russian', 'me5-base', 'infonce', 'no',  'lr2e5', 2e-5),
    _exp('russian', 'me5-base', 'infonce', 'no',  'lr5e6', 5e-6),
    _exp('russian', 'me5-base', 'triplet', 'no',  'lr2e5', 2e-5),
    _exp('russian', 'me5-base', 'triplet', 'no',  'lr5e6', 5e-6),
    _exp('russian', 'me5-base', 'infonce', 'avg', 'lr2e5', 2e-5, ratio_ref=0.6),
    _exp('russian', 'me5-base', 'infonce', 'avg', 'lr5e6', 5e-6, ratio_ref=0.6),
    _exp('russian', 'me5-base', 'triplet', 'avg', 'lr2e5', 2e-5, ratio_ref=0.6),
    _exp('russian', 'me5-base', 'triplet', 'avg', 'lr5e6', 5e-6, ratio_ref=0.6),
]

EXPERIMENTS_TRANSLATED = [
    _exp('russian_translated', 'scincl', 'infonce', 'no',  'lr2e5', 2e-5),
    _exp('russian_translated', 'scincl', 'infonce', 'no',  'lr5e6', 5e-6),
    _exp('russian_translated', 'scincl', 'triplet', 'no',  'lr2e5', 2e-5),
    _exp('russian_translated', 'scincl', 'triplet', 'no',  'lr5e6', 5e-6),
    _exp('russian_translated', 'scincl', 'infonce', 'avg', 'lr2e5', 2e-5, ratio_ref=0.6),
    _exp('russian_translated', 'scincl', 'infonce', 'avg', 'lr5e6', 5e-6, ratio_ref=0.6),
    _exp('russian_translated', 'scincl', 'triplet', 'avg', 'lr2e5', 2e-5, ratio_ref=0.6),
    _exp('russian_translated', 'scincl', 'triplet', 'avg', 'lr5e6', 5e-6, ratio_ref=0.6),
]

# Smoke-test subset: one InfoNCE + one Triplet per dataset, way_ref=no, lr=2e-5
TEST_EXPERIMENTS = [
    EXPERIMENTS_RUSSIAN[0],   # infonce no lr2e5
    EXPERIMENTS_RUSSIAN[2],   # triplet no lr2e5
    EXPERIMENTS_TRANSLATED[0],
    EXPERIMENTS_TRANSLATED[2],
]

# Config names for --test mode override (1 loop, 10 iterations)
_TEST_CONFIG_MAP = {
    'infonce': 'loss_study_infonce_test',
    'triplet': 'loss_study_triplet_test',
}


# ─── Status helpers ───────────────────────────────────────────────────────────

def load_status():
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE, 'r') as f:
            return json.load(f)
    return {'experiments': {}}


def save_status(status):
    os.makedirs(os.path.dirname(STATUS_FILE), exist_ok=True)
    with open(STATUS_FILE, 'w') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def run_experiment(status, name, func, *args, **kwargs):
    if status['experiments'].get(name, {}).get('state') == 'completed':
        logger.info(f"SKIP (already completed): {name}")
        return True

    total = status.get('_total', '?')
    done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    logger.info(f"[{done + 1}/{total}] START: {name}")
    status['experiments'][name] = {'state': 'running'}
    save_status(status)
    t0 = time.time()
    try:
        func(*args, **kwargs)
        elapsed = time.time() - t0
        status['experiments'][name] = {'state': 'completed', 'elapsed_sec': round(elapsed, 1)}
        save_status(status)
        done_now = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
        logger.info(f"[{done_now}/{total}] DONE: {name} ({elapsed:.1f}s)")
        return True
    except Exception as e:
        elapsed = time.time() - t0
        msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        status['experiments'][name] = {'state': 'failed', 'elapsed_sec': round(elapsed, 1), 'error': msg}
        save_status(status)
        logger.error(f"FAILED: {name} ({elapsed:.1f}s)\n{msg}")
        return False
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ─── Training wrapper ─────────────────────────────────────────────────────────

def train_one(dataset, model, config_name, way_ref, exp_name, ratio_ref):
    from src.training.run_training import run_one_experiment
    run_one_experiment(
        _model_name=model,
        _dataset_name=dataset,
        _config_name=config_name,
        _way_ref=way_ref,
        _experiment_name=exp_name,
        _ratio_ref=ratio_ref,
    )


# ─── Result collection ────────────────────────────────────────────────────────

def collect_loss_study_results(experiments):
    """Build pipeline/results/loss_study_comparison.md from completed experiments."""
    from src.utils.constants import experiments_folder

    rows = []
    for exp in experiments:
        metrics_path = os.path.join(
            experiments_folder, exp['dataset'], exp['name'], 'results', 'metrics_test.json'
        )
        if not os.path.exists(metrics_path):
            rows.append({**exp, 'r10': None, 'map': None})
            continue
        with open(metrics_path, 'r') as f:
            m = json.load(f)
        r10 = m.get('recall', {}).get('10') or m.get('R@10')
        map_val = m.get('map') or m.get('MAP')
        rows.append({**exp, 'r10': r10, 'map': map_val})

    output_path = PROJECT_ROOT + 'pipeline/results/loss_study_comparison.md'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    lines = [
        '# Loss Study: InfoNCE vs Triplet Loss\n',
        '| Dataset | Model | Loss | way_ref | lr | R@10 | MAP |',
        '|---------|-------|------|---------|-----|------|-----|',
    ]
    for r in rows:
        r10 = f"{r['r10']:.4f}" if r['r10'] is not None else '—'
        map_v = f"{r['map']:.4f}" if r['map'] is not None else '—'
        lines.append(
            f"| {r['dataset']} | {r['model']} | {r['loss']} | {r['way_ref']} "
            f"| {r['lr']:.0e} | {r10} | {map_v} |"
        )

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines) + '\n')

    n_done = sum(1 for r in rows if r['r10'] is not None)
    logger.info(f"Loss study table written → {output_path} ({n_done}/{len(rows)} experiments complete)")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='InfoNCE vs Triplet loss comparison pipeline')
    parser.add_argument(
        '--phase', nargs='+',
        default=['russian', 'translated'],
        choices=['russian', 'translated'],
        help='Datasets to run. Default: russian translated',
    )
    parser.add_argument('--resume', action='store_true',
                        help='Skip already-completed experiments from status file')
    parser.add_argument('--test', action='store_true',
                        help='Smoke-test mode: 4 experiments, 1 training loop')
    args = parser.parse_args()

    # Build experiment list
    if args.test:
        experiments = TEST_EXPERIMENTS
    else:
        experiments = []
        if 'russian' in args.phase:
            experiments += EXPERIMENTS_RUSSIAN
        if 'translated' in args.phase:
            experiments += EXPERIMENTS_TRANSLATED

    # Override config names in test mode
    if args.test:
        experiments = [
            {**e, 'config': _TEST_CONFIG_MAP[e['loss']], 'name': e['name'] + '_test'}
            for e in experiments
        ]

    status = load_status() if args.resume else {
        'experiments': {},
        'start_time': time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    status['_total'] = len(experiments)
    save_status(status)

    logger.info(f"=== Loss Study: {len(experiments)} experiments, "
                f"phase={args.phase}, test={args.test}, resume={args.resume} ===")

    for exp in experiments:
        run_experiment(
            status, exp['name'],
            train_one,
            exp['dataset'], exp['model'], exp['config'],
            exp['way_ref'], exp['name'], exp['ratio_ref'],
        )

    collect_loss_study_results(experiments)

    n_done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    n_fail = sum(1 for v in status['experiments'].values() if v.get('state') == 'failed')
    status['summary'] = f"{n_done}/{len(experiments)} completed, {n_fail} failed"
    status['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save_status(status)

    logger.info(f"=== Loss Study done: {status['summary']} ===")
    if n_fail:
        for name, info in status['experiments'].items():
            if info.get('state') == 'failed':
                logger.info(f"  FAILED: {name}")


if __name__ == '__main__':
    main()
