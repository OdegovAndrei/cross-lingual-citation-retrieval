"""
Unified math/math_translated pipeline.

Usage:
    python pipeline/run_math_pipeline.py --dataset math            [--device 0] [--fresh]
    python pipeline/run_math_pipeline.py --dataset math_translated [--device 1] [--fresh]

Default: resumes from existing status. Use --fresh to restart from scratch.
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

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)

from src.utils.constants import experiments_folder, data_folder, default_K_list
from src.utils.helper import ensure_dir_exists

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

STATUS_DIR = os.path.join(PROJECT_ROOT, 'pipeline', 'results')

# ---- Per-dataset configuration ----
DATASET_CONFIG = {
    'math': {
        'prefix':       'math_',
        'models':       ['rubert', 'ruscibert', 'me5-base'],
        'bm25_stemmer': True,
    },
    'math_translated': {
        'prefix':       'matht_',
        'models':       ['bert', 'scibert', 'me5-base', 'scincl'],
        'bm25_stemmer': False,
    },
}

WAY_REFS   = ['no', 'avg', 'atten']
ALPHAS     = [0.5, 0.6, 0.7, 0.8, 0.9]
LOSS_RUNS  = [
    ('infonce', 'lr2e5', 2e-5),
    ('infonce', 'lr5e6', 5e-6),
    ('triplet', 'lr2e5', 2e-5),
    ('triplet', 'lr5e6', 5e-6),
]
MAX_NUM_REF_BM25 = 50

# ---- Status helpers ----

def _status_path(dataset):
    return os.path.join(STATUS_DIR, f'status_math_pipeline_{dataset}.json')


def _atomic_save(path, data):
    """Write JSON atomically (crash-safe)."""
    tmp = path + '.tmp'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_status(dataset, fresh=False):
    path = _status_path(dataset)
    if not fresh and os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            return json.load(f)
    return {
        'dataset':      dataset,
        'start_time':   time.strftime('%Y-%m-%d %H:%M:%S'),
        'end_time':     None,
        '_total':       '?',
        'experiments':  {},
        'best':         {},
        'summary':      '',
    }


def save_status(status, dataset):
    _atomic_save(_status_path(dataset), status)


def _mark(status, dataset, name, state, elapsed=None, error=None):
    status['experiments'][name] = {
        'state':       state,
        'elapsed_sec': elapsed,
        'error':       error,
    }
    save_status(status, dataset)


def run_experiment(status, dataset, name, func, *args, **kwargs):
    """Run one experiment with timing, error capture, and GPU cleanup."""
    if status['experiments'].get(name, {}).get('state') == 'completed':
        logger.info(f'SKIP (completed): {name}')
        return True

    total = status.get('_total', '?')
    done  = sum(1 for v in status['experiments'].values()
                if v.get('state') == 'completed')
    logger.info(f'[{done + 1}/{total}] START: {name}')
    _mark(status, dataset, name, 'running')
    t0 = time.time()
    try:
        func(*args, **kwargs)
        elapsed = round(time.time() - t0, 1)
        _mark(status, dataset, name, 'completed', elapsed=elapsed)
        done_now = sum(1 for v in status['experiments'].values()
                       if v.get('state') == 'completed')
        logger.info(f'[{done_now}/{total}] DONE: {name} ({elapsed}s)')
        return True
    except Exception as e:
        elapsed = round(time.time() - t0, 1)
        err = f'{type(e).__name__}: {e}\n{traceback.format_exc()}'
        _mark(status, dataset, name, 'failed', elapsed=elapsed, error=err)
        logger.error(f'FAILED: {name} ({elapsed}s)\n{err}')
        return False
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def pick_best_by_map(exp_names, dataset):
    """Return (best_exp_name, map_value) by reading metrics_test.json for each name."""
    best_name, best_map = None, -1.0
    for name in exp_names:
        path = os.path.join(experiments_folder, dataset, name,
                            'results', 'metrics_test.json')
        if not os.path.exists(path):
            logger.warning(f'pick_best_by_map: metrics not found for {name}, skipping')
            continue
        with open(path, encoding='utf-8') as f:
            m = json.load(f)
        val = float(m.get('map', 0.0))
        if val > best_map:
            best_map, best_name = val, name
    return best_name, best_map


# ---- Phase 1: BM25 ----

def run_phase1_bm25(status, dataset, prefix, has_stemmer):
    from src.bm25 import evaluate_bm25

    exp_standard = f'{prefix}bm25_standard'
    run_experiment(status, dataset, exp_standard,
                   evaluate_bm25, dataset,
                   _max_num_ref=MAX_NUM_REF_BM25,
                   _experiment_name=exp_standard)

    if has_stemmer:
        from src.bm25_ru_stemmer import evaluate_bm25_ru_stemmer
        exp_stemmer = f'{prefix}bm25_ru_stemmer'
        run_experiment(status, dataset, exp_stemmer,
                       evaluate_bm25_ru_stemmer, dataset, exp_stemmer)

    # Auto-select best BM25 by MAP
    candidates = [exp_standard]
    if has_stemmer:
        candidates.append(f'{prefix}bm25_ru_stemmer')

    completed = [n for n in candidates
                 if status['experiments'].get(n, {}).get('state') == 'completed']
    if not completed:
        logger.warning('Phase 1: no BM25 completed, skipping best selection')
        return

    best_name, best_map = pick_best_by_map(completed, dataset)
    status['best']['bm25'] = {'exp': best_name, 'map': best_map}
    save_status(status, dataset)
    logger.info(f'Phase 1 best BM25: {best_name} (MAP={best_map:.4f})')


# ---- Phase 2: Neural Models ----

def _neural_config(model, dataset):
    """Return config name for (model, dataset) fine-tuning."""
    if model == 'me5-base':
        return 'infonce_me5base'
    return 'infonce'


def run_phase2_neural(status, dataset, prefix, models):
    from src.evaluating.direct_plm_evaluating import evaluate_direct_plm
    from src.training.run_training import run_one_experiment

    finetuned_names = []

    for model in models:
        model_slug = model.replace('-', '')  # me5-base -> me5base

        # Static baselines (no training)
        for way_ref in WAY_REFS:
            exp = f'{prefix}{model_slug}_{way_ref}_static'
            run_experiment(status, dataset, exp,
                           evaluate_direct_plm,
                           model, dataset, way_ref)

        # Fine-tuned
        config = _neural_config(model, dataset)
        for way_ref in WAY_REFS:
            exp = f'{prefix}{model_slug}_{way_ref}_finetuned'
            run_experiment(status, dataset, exp,
                           run_one_experiment,
                           _model_name=model,
                           _dataset_name=dataset,
                           _config_name=config,
                           _way_ref=way_ref,
                           _experiment_name=exp,
                           _ratio_ref=0.6 if way_ref in ('avg', 'atten') else None)
            finetuned_names.append(exp)

    # Auto-select best fine-tuned by MAP
    completed = [n for n in finetuned_names
                 if status['experiments'].get(n, {}).get('state') == 'completed']
    if not completed:
        raise RuntimeError(
            'Phase 2: zero fine-tuned experiments completed — cannot proceed to Phase 3.')

    best_name, best_map = pick_best_by_map(completed, dataset)

    # Decode model and way_ref from experiment name
    # Format: {prefix}{model_slug}_{way_ref}_finetuned
    stripped = best_name[len(prefix):]          # e.g. 'rubert_avg_finetuned'
    parts    = stripped.replace('_finetuned', '').rsplit('_', 1)
    slug2model   = {m.replace('-', ''): m for m in models}
    best_model   = slug2model.get(parts[0], parts[0])  # 'me5base' -> 'me5-base'
    best_way_ref = parts[1]                     # e.g. 'avg'

    status['best']['neural'] = {
        'exp':      best_name,
        'map':      best_map,
        'model':    best_model,
        'way_ref':  best_way_ref,
    }
    save_status(status, dataset)
    logger.info(f'Phase 2 best: {best_name} (MAP={best_map:.4f})')


# ---- Phase 3: Loss Study ----

def run_phase3_loss_study(status, dataset, prefix):
    from src.training.run_training import run_one_experiment

    best_neural = status.get('best', {}).get('neural')
    if not best_neural:
        raise RuntimeError('Phase 3: best.neural not set — Phase 2 must complete first.')

    best_model   = best_neural['model']
    best_way_ref = best_neural['way_ref']
    ratio_ref    = 0.6 if best_way_ref in ('avg', 'atten') else None

    loss_exp_names = []
    for loss_type, lr_tag, _lr in LOSS_RUNS:
        exp     = f'{prefix}loss_{loss_type}_{lr_tag}'
        config  = f'loss_study_{loss_type}_{lr_tag}'
        run_experiment(status, dataset, exp,
                       run_one_experiment,
                       _model_name=best_model,
                       _dataset_name=dataset,
                       _config_name=config,
                       _way_ref=best_way_ref,
                       _experiment_name=exp,
                       _ratio_ref=ratio_ref)
        loss_exp_names.append(exp)

    # Auto-select best loss config by MAP
    completed = [n for n in loss_exp_names
                 if status['experiments'].get(n, {}).get('state') == 'completed']
    if not completed:
        raise RuntimeError(
            'Phase 3: zero loss study experiments completed — cannot proceed to Phase 4.')

    best_name, best_map = pick_best_by_map(completed, dataset)

    # Decode loss and lr from experiment name: {prefix}loss_{loss_type}_{lr_tag}
    stripped   = best_name[len(prefix):]        # e.g. 'loss_infonce_lr2e5'
    _, loss_type, lr_tag = stripped.split('_', 2)

    status['best']['loss_study'] = {
        'exp':       best_name,
        'map':       best_map,
        'loss':      loss_type,
        'lr_tag':    lr_tag,
        'model':     best_model,
        'way_ref':   best_way_ref,
    }
    save_status(status, dataset)
    logger.info(f'Phase 3 best: {best_name} (MAP={best_map:.4f})')


# ---- Phase 4: Hybrid BM25 + Bi-encoder ----

class _NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np
        if isinstance(obj, np.integer):  return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return super().default(obj)


def _save_hybrid_metrics(metrics, dataset, exp_name, extra=None):
    path = os.path.join(experiments_folder, dataset, exp_name, 'results', 'metrics_test.json')
    ensure_dir_exists(path)
    data = dict(metrics)
    if extra:
        data.update(extra)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=1, cls=_NumpyEncoder)
    logger.info(f'Saved metrics -> {path}')


def _run_hybrid_eval(status, dataset, exp_name, neural, bm25, queries, method, alpha=None):
    from src.modules.hybrid_ranker import HybridRanker
    from src.evaluating.metrics import calculate_metrics

    def _do():
        kwargs = {'method': method}
        if alpha is not None:
            kwargs['alpha'] = alpha
        ranker = HybridRanker(neural, bm25, **kwargs)
        rankings, positives = [], []
        for q in queries:
            qid = q['id']
            ranked, _ = ranker.get_top_n(qid=qid, n=2000)
            ranked = [p for p in ranked if p != qid]
            rankings.append(ranked)
            positives.append(q['positive_ids'])
        metrics = calculate_metrics(
            _candidates_list=rankings,
            _positive_ids_list=positives,
            K_list=default_K_list,
        )
        extra = {'method': method}
        if alpha is not None:
            extra['alpha'] = alpha
        _save_hybrid_metrics(metrics, dataset, exp_name, extra)

    run_experiment(status, dataset, exp_name, _do)


def run_phase4_hybrid(status, dataset, prefix):
    from src.modules.rankers import PLMRanker, BM25Ranker_whoosh

    best_bm25        = status.get('best', {}).get('bm25', {})
    best_loss_study  = status.get('best', {}).get('loss_study', {})

    if not best_bm25 or not best_loss_study:
        raise RuntimeError(
            'Phase 4: best.bm25 or best.loss_study not set — previous phases must complete first.')

    bm25_exp      = best_bm25['exp']
    embedding_exp = best_loss_study['exp']

    # Load corpus
    papers_path  = os.path.join(data_folder, dataset, 'papers.json')
    bibref_path  = os.path.join(data_folder, dataset, 'bibref2info.json')
    logger.info(f'Loading papers from {papers_path}...')
    with open(papers_path, encoding='utf-8') as f:
        papers = json.load(f)
    logger.info(f'Loading bibrefs from {bibref_path}...')
    with open(bibref_path, encoding='utf-8') as f:
        bibrefs = json.load(f)

    # Load test queries
    test_path = os.path.join(data_folder, 'test.json')
    with open(test_path, encoding='utf-8') as f:
        queries = json.load(f)
    logger.info(f'Loaded {len(queries)} test queries')

    # Build rankers
    embedding_path = os.path.join(experiments_folder, dataset, embedding_exp,
                                  'embedding', 'paper_embedding.pkl')
    if not os.path.exists(embedding_path):
        raise FileNotFoundError(
            f'Neural embeddings not found: {embedding_path}\n'
            f'Run Phase 3 ({embedding_exp}) on the server first.')

    logger.info(f'Loading neural embeddings: {embedding_path}')
    neural = PLMRanker(embedding_path)

    bm25_index_folder = os.path.join(experiments_folder, dataset, bm25_exp, 'embedding') + '/'
    logger.info(f'Loading BM25 index: {bm25_index_folder}')
    bm25 = BM25Ranker_whoosh(
        corpus=papers,
        index_path=bm25_index_folder,
        bibrefs=bibrefs,
        _max_num_ref=MAX_NUM_REF_BM25,
    )

    # RRF
    rrf_exp = f'{prefix}hybrid_rrf'
    _run_hybrid_eval(status, dataset, rrf_exp, neural, bm25, queries, method='rrf')

    # Interpolation alpha-grid
    for alpha in ALPHAS:
        alpha_tag = int(alpha * 100)
        interp_exp = f'{prefix}hybrid_interp_a{alpha_tag}'
        _run_hybrid_eval(status, dataset, interp_exp, neural, bm25, queries,
                         method='interpolation', alpha=alpha)

    logger.info('Phase 4 complete.')


# ---- Phase 4b: Cross-Dataset Hybrid (math only) ----

def run_phase4b_cross_hybrid(status, dataset):
    """Run hybrid experiments for `math` using BM25 from `math_translated`.

    Skips with a warning if math_translated Phase 1 has not completed.
    Safe to re-run: existing completed experiments are skipped via resume logic.
    """
    from src.modules.rankers import PLMRanker, BM25Ranker_whoosh

    # --- Dependency: math_translated best.bm25 ---
    mt_status_path = _status_path('math_translated')
    if not os.path.exists(mt_status_path):
        logger.warning(
            'Phase 4b: math_translated status not found — skipping cross-hybrid. '
            'Re-run after math_translated Phase 1 completes.')
        return
    with open(mt_status_path, encoding='utf-8') as f:
        mt_status = json.load(f)
    bm25_info = mt_status.get('best', {}).get('bm25')
    if not bm25_info:
        logger.warning(
            'Phase 4b: math_translated best.bm25 not set — skipping cross-hybrid. '
            'Re-run after math_translated Phase 1 completes.')
        return

    # --- Dependency: math best.loss_study ---
    best_loss_study = status.get('best', {}).get('loss_study', {})
    if not best_loss_study:
        raise RuntimeError(
            'Phase 4b: best.loss_study not set — Phase 3 must complete first.')

    embedding_exp = best_loss_study['exp']
    bm25_exp      = bm25_info['exp']

    # --- Neural ranker (from math) ---
    embedding_path = os.path.join(experiments_folder, dataset, embedding_exp,
                                  'embedding', 'paper_embedding.pkl')
    if not os.path.exists(embedding_path):
        raise FileNotFoundError(
            f'Neural embeddings not found: {embedding_path}\n'
            f'Run Phase 3 ({embedding_exp}) on the server first.')
    logger.info(f'Phase 4b: loading neural embeddings: {embedding_path}')
    neural = PLMRanker(embedding_path)

    # --- BM25 ranker (from math_translated) ---
    mt_papers_path = os.path.join(data_folder, 'math_translated', 'papers.json')
    mt_bibref_path = os.path.join(data_folder, 'math_translated', 'bibref2info.json')
    logger.info(f'Phase 4b: loading math_translated papers from {mt_papers_path}')
    with open(mt_papers_path, encoding='utf-8') as f:
        mt_papers = json.load(f)
    with open(mt_bibref_path, encoding='utf-8') as f:
        mt_bibrefs = json.load(f)
    bm25_index_folder = os.path.join(
        experiments_folder, 'math_translated', bm25_exp, 'embedding') + '/'
    logger.info(f'Phase 4b: loading BM25 index: {bm25_index_folder}')
    bm25 = BM25Ranker_whoosh(
        corpus=mt_papers,
        index_path=bm25_index_folder,
        bibrefs=mt_bibrefs,
        _max_num_ref=MAX_NUM_REF_BM25,
    )

    # --- Test queries (shared) ---
    test_path = os.path.join(data_folder, 'test.json')
    with open(test_path, encoding='utf-8') as f:
        queries = json.load(f)
    logger.info(f'Phase 4b: {len(queries)} test queries loaded')

    # --- Run 6 hybrid experiments ---
    _run_hybrid_eval(status, dataset, 'math_hybrid_cross_rrf',
                     neural, bm25, queries, method='rrf')
    for alpha in ALPHAS:
        alpha_tag = int(alpha * 100)
        _run_hybrid_eval(status, dataset, f'math_hybrid_cross_interp_a{alpha_tag}',
                         neural, bm25, queries, method='interpolation', alpha=alpha)

    logger.info('Phase 4b complete.')


# ---- Main ----

def main():
    parser = argparse.ArgumentParser(description='Math/math_translated unified pipeline')
    parser.add_argument('--dataset', required=True,
                        choices=['math', 'math_translated'],
                        help='Dataset to run on')
    parser.add_argument('--device',  type=int, default=0,
                        help='GPU device index, -1 for CPU (default: 0)')
    parser.add_argument('--fresh',   action='store_true',
                        help='Reset status and restart from scratch (default: resume)')
    args = parser.parse_args()

    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.device) if args.device >= 0 else ''

    cfg     = DATASET_CONFIG[args.dataset]
    prefix  = cfg['prefix']
    models  = cfg['models']
    dataset = args.dataset

    logger.info(f'=== Math Pipeline: dataset={dataset}, device={args.device}, '
                f'fresh={args.fresh} ===')

    status = load_status(dataset, fresh=args.fresh)

    # Count total experiments
    n_bm25         = 2 if cfg['bm25_stemmer'] else 1
    n_static       = len(models) * len(WAY_REFS)
    n_finetuned    = len(models) * len(WAY_REFS)
    n_loss         = len(LOSS_RUNS)
    n_hybrid       = 1 + len(ALPHAS)
    n_cross_hybrid = 1 + len(ALPHAS) if dataset == 'math' else 0
    total          = n_bm25 + n_static + n_finetuned + n_loss + n_hybrid + n_cross_hybrid
    status['_total'] = total
    save_status(status, dataset)

    try:
        # Phase 1
        logger.info('=== Phase 1: BM25 ===')
        run_phase1_bm25(status, dataset, prefix, cfg['bm25_stemmer'])

        # Phase 2
        logger.info('=== Phase 2: Neural Models ===')
        run_phase2_neural(status, dataset, prefix, models)

        # Phase 3
        logger.info('=== Phase 3: Loss Study ===')
        run_phase3_loss_study(status, dataset, prefix)

        # Phase 4
        logger.info('=== Phase 4: Hybrid ===')
        run_phase4_hybrid(status, dataset, prefix)

        # Phase 4b (math only): cross-dataset hybrid using BM25 from math_translated
        if dataset == 'math':
            logger.info('=== Phase 4b: Cross-Dataset Hybrid ===')
            run_phase4b_cross_hybrid(status, dataset)

    finally:
        status['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
        n_done   = sum(1 for v in status['experiments'].values()
                       if v['state'] == 'completed')
        n_failed = sum(1 for v in status['experiments'].values()
                       if v['state'] == 'failed')
        n_total  = len(status['experiments'])
        status['summary'] = f'{n_done}/{n_total} completed, {n_failed} failed'
        save_status(status, dataset)
        logger.info(f'=== Pipeline finished: {status["summary"]} ===')


if __name__ == '__main__':
    main()
