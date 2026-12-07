"""
Unified benchmark pipeline for improved citation recommendation experiments.

Runs all phases of the thesis improvement plan:
  Phase 1: InfoNCE training (SciNCL on translated data)
  Phase 2: Multilingual models (mE5-base/large on native Russian)
  Phase 3: Hybrid BM25+Neural retrieval (RRF)
  Phase 4: Cross-encoder reranking

Usage:
    python pipeline/run_improved_benchmark.py                    # All phases
    python pipeline/run_improved_benchmark.py --phase 1          # Phase 1 only
    python pipeline/run_improved_benchmark.py --phase 1 2        # Phases 1 and 2
    python pipeline/run_improved_benchmark.py --test              # Quick test run
    python pipeline/run_improved_benchmark.py --resume            # Resume from status
    python pipeline/run_improved_benchmark.py --skip-training     # Static/eval only
    python pipeline/run_improved_benchmark.py --dataset russian   # Specific dataset
"""

import argparse
import gc
import json
import logging
import os
import shutil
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
logger = logging.getLogger('improved_benchmark')

STATUS_FILE = PROJECT_ROOT + 'pipeline/results/status_improved.json'


def load_status():
    if os.path.exists(STATUS_FILE):
        with open(STATUS_FILE, 'r') as f:
            return json.load(f)
    return {'experiments': {}}


def save_status(status):
    os.makedirs(os.path.dirname(STATUS_FILE), exist_ok=True)
    with open(STATUS_FILE, 'w') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def _save_result_json(result, experiments_folder, dataset, exp_name):
    """Save evaluation result dict to experiments/<dataset>/<exp_name>/results/metrics_test.json."""
    if result is None:
        return
    result_dir = os.path.join(experiments_folder, dataset, exp_name, 'results')
    os.makedirs(result_dir, exist_ok=True)
    result_path = os.path.join(result_dir, 'metrics_test.json')
    with open(result_path, 'w') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved results to {result_path}")


def run_experiment(status, name, func, *args, **kwargs):
    """Run a single experiment with timing, status tracking, and error handling."""
    prev = status['experiments'].get(name, {})
    if prev.get('state') == 'completed':
        logger.info(f"SKIP (already completed): {name}")
        return True

    total = status.get('_total', '?')
    done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    tag = f"[{done + 1}/{total}]"

    logger.info(f"{tag} START: {name}")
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
        error_msg = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
        status['experiments'][name] = {'state': 'failed', 'elapsed_sec': round(elapsed, 1), 'error': error_msg}
        save_status(status)
        logger.error(f"{tag} FAILED: {name} ({elapsed:.1f}s)\n{error_msg}")
        return False
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ─── Phase 1: InfoNCE Training ──────────────────────────────────────────────

def run_phase1(status, args):
    """Phase 1: InfoNCE training with SciNCL on translated data."""
    logger.info("=" * 60)
    logger.info("PHASE 1: InfoNCE Training (SciNCL, translated)")
    logger.info("=" * 60)

    from src.training.run_training import run_one_experiment
    from src.evaluating.direct_plm_evaluating import evaluate_direct_plm

    DATASET = 'russian_translated_test' if args.test else 'russian_translated'
    CONFIG = 'test' if args.test else 'infonce'
    MODEL = 'scincl'

    # 1a. Static baselines (for comparison — reuse existing if available)
    if not args.skip_training:
        # InfoNCE fine-tuned: avg mode
        run_experiment(
            status, 'p1_scincl_infonce_avg',
            run_one_experiment,
            _model_name=MODEL, _dataset_name=DATASET,
            _config_name=CONFIG, _way_ref='avg',
            _experiment_name='scincl_infonce_avg', _ratio_ref=0.6
        )

        # InfoNCE fine-tuned: no refs (content only)
        run_experiment(
            status, 'p1_scincl_infonce_no',
            run_one_experiment,
            _model_name=MODEL, _dataset_name=DATASET,
            _config_name=CONFIG, _way_ref='no',
            _experiment_name='scincl_infonce_no', _ratio_ref=None
        )


# ─── Phase 2: Multilingual Models ───────────────────────────────────────────

def run_phase2(status, args):
    """Phase 2: Multilingual embedding models on native Russian."""
    logger.info("=" * 60)
    logger.info("PHASE 2: Multilingual Models (native Russian)")
    logger.info("=" * 60)

    from src.evaluating.direct_plm_evaluating import evaluate_direct_plm
    from src.training.run_training import run_one_experiment

    DATASET = 'russian_test' if args.test else 'russian'
    CONFIG = 'test' if args.test else 'infonce'

    models_to_test = ['me5-base']  # Start with base, add 'me5-large' if base works
    if not args.test:
        models_to_test.append('me5-large')

    for model in models_to_test:
        # Static evaluation (no fine-tuning, content only)
        run_experiment(
            status, f'p2_{model}_no_static',
            evaluate_direct_plm,
            _model_name=model, _dataset_name=DATASET, way_ref='no'
        )

        # Fine-tuned with InfoNCE
        if not args.skip_training:
            # Use reduced batch/seq config for large models to avoid OOM
            model_config = CONFIG
            if not args.test and 'large' in model:
                model_config = 'infonce_large'
            run_experiment(
                status, f'p2_{model}_infonce_no',
                run_one_experiment,
                _model_name=model, _dataset_name=DATASET,
                _config_name=model_config, _way_ref='no',
                _experiment_name=f'{model}_infonce_no', _ratio_ref=None
            )

    # Also test multilingual models on translated data for comparison
    DATASET_TR = 'russian_translated_test' if args.test else 'russian_translated'
    for model in models_to_test:
        run_experiment(
            status, f'p2_{model}_translated_no_static',
            evaluate_direct_plm,
            _model_name=model, _dataset_name=DATASET_TR, way_ref='no'
        )


# ─── Phase 3: Hybrid Retrieval ──────────────────────────────────────────────

def run_phase3(status, args):
    """Phase 3: Hybrid BM25 + Neural retrieval with RRF."""
    logger.info("=" * 60)
    logger.info("PHASE 3: Hybrid BM25+Neural Retrieval")
    logger.info("=" * 60)

    from src.utils.helper import prepare_config, Dict2Class, create_folders, prepare_logging, load_json
    from src.utils.constants import scripts_folder, data_folder, experiments_folder
    from src.evaluating.evaluate import do_evaluate
    from src.datautils.dataset import MCDataset
    from src.modules.compute_papers_embedding import compute_paper_embeddings

    # Find best bi-encoder experiment to combine with BM25
    # Try InfoNCE first, fall back to original finetuned
    DATASET = 'russian_translated_test' if args.test else 'russian_translated'
    CONFIG = 'test' if args.test else 'infonce'

    bi_encoder_experiments = [
        'scincl_infonce_avg',   # Phase 1 result
        'scincl_avg_finetuned', # Original baseline
    ]

    for bi_exp in bi_encoder_experiments:
        exp_dir = experiments_folder + f'{DATASET}/{bi_exp}/'
        embedding_path = exp_dir + 'embedding/paper_embedding.pkl'

        if not os.path.exists(embedding_path):
            logger.info(f"Skipping hybrid for {bi_exp} — no embeddings found at {embedding_path}")
            continue

        config_path = scripts_folder + f'configs/{DATASET}/{CONFIG}.config'
        _config = prepare_config(config_path, DATASET, bi_exp)
        _config['model'] = 'scincl'
        _config['dataset'] = DATASET
        _config['model_para']['way_ref'] = 'avg'
        _config = Dict2Class(_config)

        test_dataset = MCDataset(name=DATASET, split='test',
                                 paper_batch_size=_config.paper_batch_size, config=_config)

        # Build BM25 whoosh index (required for hybrid retrieval)
        from src.bm25 import do_get_inverted_index_whoosh
        _emb_folder = _config.common_path['embedding_folder']
        _max_ref = _config.model_para['max_num_ref']
        def _build_bm25_p3(_ef=_emb_folder, _mr=_max_ref):
            do_get_inverted_index_whoosh(
                _dataset=test_dataset, _embedding_save_folder=_ef, _max_num_ref=_mr
            )
        if not run_experiment(status, f'p3_build_bm25_{bi_exp}', _build_bm25_p3):
            break  # Cannot run hybrid without BM25 index

        # RRF fusion
        for method in ['rrf', 'interpolation']:
            if method == 'interpolation':
                for alpha in [0.3, 0.5, 0.7]:
                    exp_name = f'p3_hybrid_{method}_a{int(alpha*10)}_{bi_exp}'
                    def _run(_m=method, _a=alpha, _en=exp_name):
                        result = do_evaluate(
                            _config=_config, _dataset=test_dataset,
                            _ranker_type='hybrid', _hybrid_method=_m,
                            _hybrid_alpha=_a, _print=True, _save_predications=False,
                            _save_metrics=False
                        )
                        _save_result_json(result, experiments_folder, DATASET, _en)
                        logger.info(f"Hybrid {_m} alpha={_a}: {result}")
                    run_experiment(status, exp_name, _run)
            else:
                exp_name = f'p3_hybrid_{method}_{bi_exp}'
                def _run(_m=method, _en=exp_name):
                    result = do_evaluate(
                        _config=_config, _dataset=test_dataset,
                        _ranker_type='hybrid', _hybrid_method=_m,
                        _print=True, _save_predications=False,
                        _save_metrics=False
                    )
                    _save_result_json(result, experiments_folder, DATASET, _en)
                    logger.info(f"Hybrid {_m}: {result}")
                run_experiment(status, exp_name, _run)

        break  # Only run hybrid for the first available experiment


# ─── Phase 4: Cross-Encoder Reranking ────────────────────────────────────────

def run_phase4(status, args):
    """Phase 4: Cross-encoder training and reranking."""
    logger.info("=" * 60)
    logger.info("PHASE 4: Cross-Encoder Reranking")
    logger.info("=" * 60)

    from src.utils.constants import experiments_folder

    if args.skip_training:
        logger.info("Skipping cross-encoder training (--skip-training)")
        return

    DATASET = 'russian_translated_test' if args.test else 'russian_translated'

    # Find best bi-encoder to use as source of hard negatives
    bi_encoder_exp = None
    for candidate in ['scincl_infonce_avg', 'scincl_avg_finetuned']:
        prefetched_path = experiments_folder + f'{DATASET}/{candidate}/dataset/train_with_prefetched_ids.json'
        if os.path.exists(prefetched_path):
            bi_encoder_exp = candidate
            break

    if bi_encoder_exp is None:
        logger.warning("No bi-encoder experiment with prefetched IDs found. Skipping Phase 4.")
        return

    # Train cross-encoder
    from src.training.train_cross_encoder import train_cross_encoder

    class CEArgs:
        model = 'scincl'  # Use same model for cross-encoder
        dataset = DATASET
        bi_encoder_experiment = bi_encoder_exp
        output_name = 'ce_scincl'
        config_name = 'infonce' if not args.test else 'test'
        batch_size = 16
        epochs = 3 if args.test else 5
        lr = 2e-5
        max_length = 512 if not args.test else 128
        neg_per_pos = 4

    ce_args = CEArgs()

    run_experiment(
        status, 'p4_train_cross_encoder',
        train_cross_encoder, ce_args
    )

    # Evaluate with reranking
    ce_model_path = experiments_folder + f'{DATASET}/ce_scincl/model/cross_encoder_best.pt'
    if not os.path.exists(ce_model_path):
        logger.warning(f"Cross-encoder model not found at {ce_model_path}")
        return

    from src.utils.helper import prepare_config, Dict2Class, load_json
    from src.utils.constants import scripts_folder
    from src.evaluating.evaluate import do_evaluate
    from src.datautils.dataset import MCDataset

    config_path = scripts_folder + f'configs/{DATASET}/{ce_args.config_name}.config'
    _config = prepare_config(config_path, DATASET, bi_encoder_exp)
    _config['model'] = 'scincl'
    _config['dataset'] = DATASET
    _config['model_para']['way_ref'] = 'avg'
    _config = Dict2Class(_config)

    test_dataset = MCDataset(name=DATASET, split='test',
                             paper_batch_size=_config.paper_batch_size, config=_config)

    for top_k in [50, 100, 200]:
        exp_name = f'p4_rerank_top{top_k}'
        def _run(_k=top_k, _en=exp_name):
            result = do_evaluate(
                _config=_config, _dataset=test_dataset,
                _ranker_type='rerank',
                _cross_encoder_path=ce_model_path,
                _rerank_top_k=_k,
                _print=True, _save_predications=False,
                _save_metrics=False
            )
            _save_result_json(result, experiments_folder, DATASET, _en)
            logger.info(f"Rerank top-{_k}: {result}")
        run_experiment(status, exp_name, _run)

    # Build BM25 index for hybrid+rerank (may already exist from Phase 3)
    from src.bm25 import do_get_inverted_index_whoosh
    _emb_folder = _config.common_path['embedding_folder']
    _max_ref = _config.model_para['max_num_ref']
    def _build_bm25_p4(_ef=_emb_folder, _mr=_max_ref):
        do_get_inverted_index_whoosh(
            _dataset=test_dataset, _embedding_save_folder=_ef, _max_num_ref=_mr
        )
    run_experiment(status, 'p4_build_bm25', _build_bm25_p4)

    # Hybrid + Rerank (best combination)
    exp_name = 'p4_hybrid_rrf_rerank_top100'
    def _run_hybrid_rerank(_en=exp_name):
        result = do_evaluate(
            _config=_config, _dataset=test_dataset,
            _ranker_type='hybrid_rerank',
            _hybrid_method='rrf',
            _cross_encoder_path=ce_model_path,
            _rerank_top_k=100,
            _print=True, _save_predications=False,
            _save_metrics=False
        )
        _save_result_json(result, experiments_folder, DATASET, _en)
        logger.info(f"Hybrid RRF + Rerank top-100: {result}")
    run_experiment(status, exp_name, _run_hybrid_rerank)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Improved citation recommendation benchmark')
    parser.add_argument('--phase', type=int, nargs='+', default=[1, 2, 3, 4],
                        help='Which phases to run (1-4). Default: all')
    parser.add_argument('--test', action='store_true',
                        help='Quick test run on small dataset')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip fine-tuning, only run static/eval experiments')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from previous status (skip completed experiments)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='Override dataset name')
    args = parser.parse_args()

    # ── Test data setup ───────────────────────────────────────────────────────
    data_folder_path = PROJECT_ROOT + 'data/'
    backup_folder = PROJECT_ROOT + 'pipeline/backup_data_improved/'
    _swapped_splits = False

    if args.test:
        from pipeline.create_test_data import create_test_data
        from pipeline.create_test_data_translated import create_test_data_translated

        russian_test_papers = data_folder_path + 'russian_test/papers.json'
        translated_test_papers = data_folder_path + 'russian_translated_test/papers.json'

        if not os.path.exists(russian_test_papers):
            logger.info("Creating russian_test dataset (first-time setup)...")
            create_test_data(n_samples=10, n_random_extra=200)

        if not os.path.exists(translated_test_papers):
            logger.info("Creating russian_translated_test dataset (first-time setup)...")
            create_test_data_translated(n_samples=10, n_random_extra=200)

        # Swap data/ root splits with mini versions so training uses 10-sample data
        splits_src = PROJECT_ROOT + 'pipeline/test_data/'
        if os.path.exists(splits_src + 'train.json'):
            os.makedirs(backup_folder, exist_ok=True)
            for fname in ['train.json', 'val.json', 'test.json']:
                orig = data_folder_path + fname
                backup = backup_folder + fname
                replacement = splits_src + fname
                if os.path.exists(orig) and not os.path.exists(backup):
                    shutil.copy2(orig, backup)
                if os.path.exists(replacement):
                    shutil.copy2(replacement, orig)
            _swapped_splits = True
            logger.info("Swapped data/ splits with mini test versions")
        else:
            logger.warning(f"Mini splits not found at {splits_src} — run create_test_data.py first")

    # ── Status ────────────────────────────────────────────────────────────────
    # Load or reset status
    if args.resume:
        status = load_status()
    else:
        status = {
            'experiments': {},
            'phases': args.phase,
            'test_mode': args.test,
            'start_time': time.strftime('%Y-%m-%d %H:%M:%S')
        }
    save_status(status)

    phase_runners = {
        1: run_phase1,
        2: run_phase2,
        3: run_phase3,
        4: run_phase4,
    }

    # Count total experiments (rough estimate for progress display)
    status['_total'] = '~'
    save_status(status)

    logger.info(f"=== Improved Benchmark: phases {args.phase}, test={args.test} ===")

    try:
        for phase_num in args.phase:
            if phase_num in phase_runners:
                phase_runners[phase_num](status, args)
            else:
                logger.warning(f"Unknown phase: {phase_num}")
    finally:
        # Always restore original data/ splits if we swapped them
        if _swapped_splits:
            for fname in ['train.json', 'val.json', 'test.json']:
                orig = data_folder_path + fname
                backup = backup_folder + fname
                if os.path.exists(backup):
                    shutil.copy2(backup, orig)
                    os.remove(backup)
            logger.info("Restored original data/ splits")

    # Collect all results
    logger.info("=" * 60)
    logger.info("COLLECTING RESULTS")
    logger.info("=" * 60)

    from pipeline.collect_results import collect_results
    for dataset in ['russian', 'russian_translated']:
        if args.test:
            dataset += '_test'
        try:
            summary = collect_results(dataset)
            if summary:
                logger.info(f"Collected {len(summary)} results for {dataset}")
        except Exception as e:
            logger.error(f"Failed to collect results for {dataset}: {e}")

    # Final summary
    status['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    n_completed = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    n_failed = sum(1 for v in status['experiments'].values() if v.get('state') == 'failed')
    n_total = len(status['experiments'])
    status['summary'] = f"{n_completed}/{n_total} completed, {n_failed} failed"
    save_status(status)

    logger.info(f"=== Improved Benchmark finished: {status['summary']} ===")

    if n_failed > 0:
        logger.info("Failed experiments:")
        for name, info in status['experiments'].items():
            if info.get('state') == 'failed':
                logger.info(f"  - {name}")


if __name__ == '__main__':
    main()
