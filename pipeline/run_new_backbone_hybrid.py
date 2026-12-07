"""
Hybrid experiments on best standalone backbone models.

Backbones (never used as hybrid base before):
  Russian:             loss_study_me5base_infonce_avg_lr2e5  MAP=0.1306  R@10=0.2721
  russian_translated:  scincl_avg_finetuned                  MAP=0.1181  R@10=0.2836

Each phase runs: RRF + linear interpolation α ∈ {0.5, 0.6, 0.7, 0.8, 0.9}

New experiment names (no overlap with existing folders):
  Phase 1 (Russian):
    rrs_hybrid_rrf_me5base_infonce_avg
    hybrid_interp_a{5..9}_me5base_infonce_avg

  Phase 2 (russian_translated):
    rrt_hybrid_rrf_scincl_avg_ft
    rrt_hybrid_interp_a{5..9}_scincl_avg_ft

Usage:
    # Both phases:
    python pipeline/run_new_backbone_hybrid.py

    # Single phase:
    python pipeline/run_new_backbone_hybrid.py --phases 1

    # Smoke test (first 20 queries):
    python pipeline/run_new_backbone_hybrid.py --limit 20

    # Re-run existing:
    python pipeline/run_new_backbone_hybrid.py --force
"""

import os
import sys
import json
import time
import argparse
import logging
import traceback
from datetime import datetime
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.modules.rankers import PLMRanker, BM25Ranker_whoosh
from src.modules.hybrid_ranker import HybridRanker
from src.evaluating.metrics import calculate_metrics
from src.utils.constants import experiments_folder, data_folder, default_K_list
from src.utils.helper import ensure_dir_exists

logger = logging.getLogger(__name__)

STATUS_PATH = os.path.join(
    str(Path(__file__).parent), 'results', 'status_new_backbone_hybrid.json'
)

ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]

PHASE_CONFIGS = {
    1: {
        'name': 'Russian — RRF + interpolation α-grid (mE5-base InfoNCE avg, loss study best)',
        'dataset': 'russian',
        'embedding_exp': 'loss_study_me5base_infonce_avg_lr2e5',  # neural embeddings
        'bm25_exp': 'me5-base_infonce_no',                        # whoosh index (corpus-only, reusable)
        'papers_path': data_folder + 'russian/papers.json',
        'bibref_path': data_folder + 'russian/bibref2info.json',
        'rrf_exp_name': 'rrs_hybrid_rrf_me5base_infonce_avg',
        'interp_exp_name_fn': lambda a: f"hybrid_interp_a{int(a * 10)}_me5base_infonce_avg",
    },
    2: {
        'name': 'russian_translated — RRF + interpolation α-grid (SciNCL avg fine-tuned)',
        'dataset': 'russian_translated',
        'embedding_exp': 'scincl_avg_finetuned',    # neural embeddings
        'bm25_exp': 'scincl_infonce_avg',           # whoosh index (corpus-only, reusable)
        'papers_path': data_folder + 'russian_translated/papers.json',
        'bibref_path': data_folder + 'russian_translated/bibref2info.json',
        'rrf_exp_name': 'rrt_hybrid_rrf_scincl_avg_ft',
        'interp_exp_name_fn': lambda a: f"rrt_hybrid_interp_a{int(a * 10)}_scincl_avg_ft",
    },
}


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def load_queries(limit=None):
    path = data_folder + 'test.json'
    queries = json.load(open(path, encoding='utf-8'))
    if limit:
        queries = queries[:limit]
    return queries


def load_corpus(papers_path, bibref_path):
    logger.info(f"Loading papers from {papers_path} …")
    papers = json.load(open(papers_path, encoding='utf-8'))
    logger.info(f"Loading bibrefs from {bibref_path} …")
    bibrefs = json.load(open(bibref_path, encoding='utf-8'))
    return papers, bibrefs


def build_rankers(dataset, embedding_exp, bm25_exp, papers, bibrefs):
    # Neural embeddings — from the backbone model's experiment folder
    neural_folder = os.path.join(
        experiments_folder, dataset, embedding_exp, 'embedding'
    ) + '/'
    embedding_path = neural_folder + 'paper_embedding.pkl'
    if not os.path.exists(embedding_path):
        raise FileNotFoundError(
            f"Neural embeddings not found: {embedding_path}\n"
            f"Make sure the backbone experiment was run on the server first."
        )
    logger.info(f"Loading neural embeddings: {embedding_path}")
    neural = PLMRanker(embedding_path)

    # BM25 Whoosh index — corpus-only, reuse from any existing experiment
    bm25_folder = os.path.join(
        experiments_folder, dataset, bm25_exp, 'embedding'
    ) + '/'
    logger.info(f"Loading BM25 index from: {bm25_folder}")
    bm25 = BM25Ranker_whoosh(
        index_path=bm25_folder,
        corpus=papers,
        bibrefs=bibrefs,
        _max_num_ref=50,
    )
    return neural, bm25


def evaluate_ranker(ranker, queries):
    all_rankings, all_positives = [], []
    for idx, query in enumerate(queries):
        qid = query['id']
        if (idx + 1) % 100 == 0:
            logger.info(f"  [{idx + 1}/{len(queries)}] {qid}")
        ranked_pids, _ = ranker.get_top_n(qid=qid, n=2000)
        if qid in ranked_pids:
            ranked_pids = [p for p in ranked_pids if p != qid]
        all_rankings.append(ranked_pids)
        all_positives.append(query['positive_ids'])
    return all_rankings, all_positives


def save_metrics(metrics, dataset, exp_name, extra=None):
    result_path = os.path.join(
        experiments_folder, dataset, exp_name, 'results', 'metrics_test.json'
    )
    ensure_dir_exists(result_path)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1, cls=NumpyEncoder)
    logger.info(f"  Saved → {result_path}")

    comparison_path = os.path.join(
        str(Path(__file__).parent), 'results', f'comparison_{dataset}.json'
    )
    if os.path.exists(comparison_path):
        with open(comparison_path, encoding='utf-8') as f:
            comparison = json.load(f)
    else:
        comparison = {}

    entry = {
        'map':          round(float(metrics['map']), 4),
        'mrr':          round(float(metrics['mrr']), 4),
        'ndcg':         round(float(metrics['ndcg']), 4),
        'recall@10':    round(float(metrics['recall'][10]), 4),
        'recall@20':    round(float(metrics['recall'][20]), 4),
        'precision@10': round(float(metrics['precision'][10]), 4),
    }
    if extra:
        entry.update(extra)
    comparison[exp_name] = entry

    with open(comparison_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    logger.info(f"  Updated comparison → {comparison_path}")


def load_status():
    if os.path.exists(STATUS_PATH):
        with open(STATUS_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {'experiments': {}, 'phases': [], 'start_time': None, 'summary': '', 'end_time': None}


def save_status(status):
    ensure_dir_exists(STATUS_PATH)
    completed = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    failed = sum(1 for v in status['experiments'].values() if v.get('state') == 'failed')
    total = len(status['experiments'])
    status['summary'] = f"{completed}/{total} completed, {failed} failed"
    with open(STATUS_PATH, 'w', encoding='utf-8') as f:
        json.dump(status, f, ensure_ascii=False, indent=2)


def mark_running(status, exp_name):
    status['experiments'][exp_name] = {'state': 'running', 'elapsed_sec': None}
    save_status(status)
    return time.time()


def mark_done(status, exp_name, t0):
    status['experiments'][exp_name] = {
        'state': 'completed',
        'elapsed_sec': round(time.time() - t0, 1),
    }
    save_status(status)


def mark_failed(status, exp_name, t0, exc=None):
    entry = {
        'state': 'failed',
        'elapsed_sec': round(time.time() - t0, 1),
    }
    if exc is not None:
        entry['error'] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    status['experiments'][exp_name] = entry
    save_status(status)


def results_exist(dataset, exp_name):
    path = os.path.join(
        experiments_folder, dataset, exp_name, 'results', 'metrics_test.json'
    )
    return os.path.exists(path)


def log_metrics(metrics, label):
    logger.info(
        f"  {label}: MAP={metrics['map']:.4f}  "
        f"NDCG={metrics['ndcg']:.4f}  "
        f"R@10={metrics['recall'][10]:.4f}"
    )


TOTAL_EXPERIMENTS = 12  # 6 per phase × 2 phases


def run_phase(cfg, queries, args, status):
    logger.info(f"\n{'=' * 60}")
    logger.info(f"=== {cfg['name']} ===")
    logger.info(f"{'=' * 60}")

    papers, bibrefs = load_corpus(cfg['papers_path'], cfg['bibref_path'])
    neural, bm25 = build_rankers(
        cfg['dataset'], cfg['embedding_exp'], cfg['bm25_exp'], papers, bibrefs
    )

    def _progress():
        done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
        return f"[{done + 1}/{TOTAL_EXPERIMENTS}]"

    # RRF
    rrf_name = cfg['rrf_exp_name']
    if not args.force and results_exist(cfg['dataset'], rrf_name):
        logger.info(f"  [SKIP] {rrf_name} already exists (use --force to re-run)")
    else:
        logger.info(f"  {_progress()} START: {rrf_name}")
        t0 = mark_running(status, rrf_name)
        try:
            ranker = HybridRanker(neural, bm25, method='rrf')
            rankings, positives = evaluate_ranker(ranker, queries)
            metrics = calculate_metrics(
                _candidates_list=rankings,
                _positive_ids_list=positives,
                K_list=default_K_list,
            )
            log_metrics(metrics, 'RRF')
            save_metrics(metrics, cfg['dataset'], rrf_name,
                         extra={'method': 'rrf', 'backbone': cfg['embedding_exp']})
            mark_done(status, rrf_name, t0)
            logger.info(f"  DONE: {rrf_name} ({round(time.time() - t0, 1)}s)")
        except Exception as e:
            mark_failed(status, rrf_name, t0, exc=e)
            raise

    # Interpolation α-grid
    for alpha in ALPHAS:
        exp_name = cfg['interp_exp_name_fn'](alpha)

        if not args.force and results_exist(cfg['dataset'], exp_name):
            logger.info(f"  [SKIP] {exp_name} already exists (use --force to re-run)")
            continue

        logger.info(f"  {_progress()} START: {exp_name}")
        t0 = mark_running(status, exp_name)
        try:
            ranker = HybridRanker(neural, bm25, method='interpolation', alpha=alpha)
            rankings, positives = evaluate_ranker(ranker, queries)
            metrics = calculate_metrics(
                _candidates_list=rankings,
                _positive_ids_list=positives,
                K_list=default_K_list,
            )
            log_metrics(metrics, f"interp α={alpha}")
            save_metrics(metrics, cfg['dataset'], exp_name,
                         extra={'method': 'interpolation', 'alpha': alpha,
                                'backbone': cfg['embedding_exp']})
            mark_done(status, exp_name, t0)
            logger.info(f"  DONE: {exp_name} ({round(time.time() - t0, 1)}s)")
        except Exception as e:
            mark_failed(status, exp_name, t0, exc=e)
            raise


def main():
    parser = argparse.ArgumentParser(
        description='Hybrid experiments on best standalone backbones',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--phases', nargs='+', type=int, default=[1, 2],
        choices=[1, 2],
        help='Phases to run (1=Russian, 2=russian_translated)',
    )
    parser.add_argument(
        '--force', action='store_true',
        help='Re-run even if results already exist',
    )
    parser.add_argument(
        '--limit', type=int, default=None,
        help='Process only first N queries (smoke test)',
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )

    queries = load_queries(args.limit)
    logger.info(f"Loaded {len(queries)} test queries")

    status = load_status()
    if status['start_time'] is None:
        status['start_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    phase_labels = {1: 'Phase1_Russian', 2: 'Phase2_Translated'}
    for phase_id in sorted(args.phases):
        label = phase_labels[phase_id]
        if label not in status['phases']:
            status['phases'].append(label)
        cfg = PHASE_CONFIGS[phase_id]
        try:
            run_phase(cfg, queries, args, status)
        except FileNotFoundError as e:
            logger.error(f"Phase {phase_id} skipped: {e}")
            continue

    status['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    save_status(status)
    logger.info(f"\nDone. Status: {status['summary']}")

    failed = [name for name, v in status['experiments'].items() if v.get('state') == 'failed']
    if failed:
        logger.info("Failed experiments:")
        for name in failed:
            logger.info(f"  - {name}")


if __name__ == '__main__':
    main()
