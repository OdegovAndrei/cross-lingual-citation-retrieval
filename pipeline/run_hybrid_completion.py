"""
Complete Hybrid Ranking Study — fills gaps in existing experiments.

Gap analysis (April 2026):
  Russian:
    - RRF exists for mE5-base v1/v2/large/SciNCL  ✓
    - Interpolation α-grid exists for mE5-large (α=0.5–0.9)  ✓
    - Interpolation α-grid for mE5-base v1 (me5-base_infonce_no): MISSING  ✗
    - Only one interp point (α=0.7) exists, and for v2 not v1

  russian_translated:
    - RRF exists for mE5-base, mE5-large, SciNCL  ✓
    - Interpolation α-grid exists for SciNCL avg and concat  ✓
    - Interpolation α-grid for mE5-base (me5_base_infonce_no): MISSING  ✗

This script adds:
  Phase 1 — Russian: interpolation α ∈ {0.5, 0.6, 0.7, 0.8, 0.9}, backbone me5-base_infonce_no
            → experiments/russian/hybrid_interp_a{n}_me5base/results/metrics_test.json
  Phase 2 — russian_translated: interpolation α ∈ {0.5, 0.6, 0.7, 0.8, 0.9}, backbone me5_base_infonce_no
            → experiments/russian_translated/hybrid_interp_a{n}_me5base/results/metrics_test.json
  Phase 3 — LLM reranking (DeepSeek V3) on Russian, mE5-base RRF as first stage
            → experiments/russian/llm_rerank_N{N}_K{K}_deepseek_v3_me5base/results/metrics_test.json

Usage:
    # All phases (Phase 3 requires --deepseek_key):
    python pipeline/run_hybrid_completion.py --deepseek_key $DEEPSEEK_API_KEY

    # Only hybrid phases (no LLM API calls):
    python pipeline/run_hybrid_completion.py --phases 1 2

    # Smoke test with LLM:
    python pipeline/run_hybrid_completion.py --limit 10 --deepseek_key $DEEPSEEK_API_KEY

    # Re-run even if results exist:
    python pipeline/run_hybrid_completion.py --phases 1 2 --force
"""

import os
import sys
import json
import argparse
import logging
import time
import re
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.modules.rankers import PLMRanker, BM25Ranker_whoosh
from src.modules.hybrid_ranker import HybridRanker
from src.evaluating.metrics import calculate_metrics
from src.utils.constants import experiments_folder, data_folder, default_K_list
from src.utils.helper import ensure_dir_exists

logger = logging.getLogger(__name__)


# ─── Phase configs ─────────────────────────────────────────────────────────────

ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]

PHASE_CONFIGS = {
    1: {
        'name': 'Russian — interpolation α-grid (mE5-base fine-tuned v1)',
        'dataset': 'russian',
        'embedding_exp': 'me5-base_infonce_no',
        'papers_path': data_folder + 'russian/papers.json',
        'bibref_path': data_folder + 'russian/bibref2info.json',
        'method': 'interpolation',
        'alphas': ALPHAS,
        'exp_name_fn': lambda a: f"hybrid_interp_a{int(a * 10)}_me5base",
    },
    2: {
        'name': 'russian_translated — interpolation α-grid (mE5-base fine-tuned)',
        'dataset': 'russian_translated',
        'embedding_exp': 'me5_base_infonce_no',
        'papers_path': data_folder + 'russian_translated/papers.json',
        'bibref_path': data_folder + 'russian_translated/bibref2info.json',
        'method': 'interpolation',
        'alphas': ALPHAS,
        'exp_name_fn': lambda a: f"hybrid_interp_a{int(a * 10)}_me5base",
    },
    3: {
        'name': 'Russian — LLM reranking (DeepSeek V3, mE5-base RRF first stage)',
        'dataset': 'russian',
        'embedding_exp': 'me5-base_infonce_no',
        'papers_path': data_folder + 'russian/papers.json',
        'bibref_path': data_folder + 'russian/bibref2info.json',
        'method': 'rrf',
        'requires_llm': True,
    },
}


# ─── JSON encoder for numpy types ─────────────────────────────────────────────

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


# ─── Helpers ──────────────────────────────────────────────────────────────────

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


def build_rankers(dataset, embedding_exp, papers, bibrefs):
    embedding_folder = os.path.join(
        experiments_folder, dataset, embedding_exp, 'embedding'
    ) + '/'
    embedding_path = embedding_folder + 'paper_embedding.pkl'

    if not os.path.exists(embedding_path):
        raise FileNotFoundError(f"Embeddings not found: {embedding_path}")

    logger.info(f"Loading neural embeddings: {embedding_path}")
    neural = PLMRanker(embedding_path)

    logger.info(f"Loading BM25 index: {embedding_folder}")
    bm25 = BM25Ranker_whoosh(
        index_path=embedding_folder,
        corpus=papers,
        bibrefs=bibrefs,
        _max_num_ref=50,
    )
    return neural, bm25


def evaluate_ranker(ranker, queries, retrieval_depth=2000):
    """Rank all queries and return (rankings_list, positives_list)."""
    all_rankings, all_positives = [], []
    for idx, query in enumerate(queries):
        qid = query['id']
        if (idx + 1) % 100 == 0:
            logger.info(f"  [{idx + 1}/{len(queries)}] {qid}")
        ranked_pids, _ = ranker.get_top_n(qid=qid, n=retrieval_depth)
        if qid in ranked_pids:
            ranked_pids = [p for p in ranked_pids if p != qid]
        all_rankings.append(ranked_pids)
        all_positives.append(query['positive_ids'])
    return all_rankings, all_positives


def save_metrics(metrics, dataset, exp_name, comparison_extra=None):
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
    if comparison_extra:
        entry.update(comparison_extra)
    comparison[exp_name] = entry

    with open(comparison_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    logger.info(f"  Updated comparison → {comparison_path}")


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


# ─── Phase 1 & 2: Hybrid interpolation α-grid ─────────────────────────────────

def run_interpolation_phase(cfg, queries, args):
    logger.info(f"\n=== {cfg['name']} ===")

    papers, bibrefs = load_corpus(cfg['papers_path'], cfg['bibref_path'])
    neural, bm25 = build_rankers(cfg['dataset'], cfg['embedding_exp'], papers, bibrefs)

    for alpha in cfg['alphas']:
        exp_name = cfg['exp_name_fn'](alpha)

        if not args.force and results_exist(cfg['dataset'], exp_name):
            logger.info(f"  [SKIP] {exp_name} already exists (use --force to re-run)")
            continue

        logger.info(f"  α={alpha} → {exp_name}")
        ranker = HybridRanker(neural, bm25, method='interpolation', alpha=alpha)
        rankings, positives = evaluate_ranker(ranker, queries)
        metrics = calculate_metrics(
            _candidates_list=rankings,
            _positive_ids_list=positives,
            K_list=default_K_list,
        )
        log_metrics(metrics, f"α={alpha}")
        save_metrics(
            metrics, cfg['dataset'], exp_name,
            comparison_extra={'alpha': alpha, 'backbone': cfg['embedding_exp']},
        )


# ─── Phase 3: LLM reranking ───────────────────────────────────────────────────

def build_prompt(query_title, query_abstract, candidates_info, top_k):
    system = (
        "You are a scientific literature expert. "
        "Your task is to identify which candidate papers are most likely "
        "to be missing citations in the query paper."
    )
    candidates_text = ""
    for i, (title, abstract) in enumerate(candidates_info, 1):
        candidates_text += f"{i}. Title: {title}\n   Abstract: {abstract}\n\n"
    user = (
        f"Query paper:\n"
        f"Title: {query_title}\n"
        f"Abstract: {query_abstract}\n\n"
        f"Rank the {top_k} most relevant candidates as missing citations.\n"
        f"Return a JSON array of {top_k} integers (1-based indices), "
        f"most relevant first.\n\n"
        f"Candidates:\n{candidates_text}"
        f"Output ONLY a JSON array, e.g.: [3, 1, 7, ...]"
    )
    return system, user


def call_llm(system, user, model, api_key):
    import requests
    response = requests.post(
        "https://api.deepseek.com/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0.0,
            "max_tokens": 200,
        },
        timeout=60,
    )
    response.raise_for_status()
    return response.json()['choices'][0]['message']['content']


def parse_llm_response(text, N, K):
    match = re.search(r'\[[\d,\s]+\]', text)
    if match:
        text = match.group()
    indices = json.loads(text.strip())
    if not isinstance(indices, list):
        raise ValueError(f"Expected list, got {type(indices).__name__}")
    if len(indices) != K:
        raise ValueError(f"Expected {K} indices, got {len(indices)}")
    if not all(isinstance(i, int) and 1 <= i <= N for i in indices):
        bad = [i for i in indices if not (isinstance(i, int) and 1 <= i <= N)]
        raise ValueError(f"Invalid indices: {bad}")
    if len(set(indices)) != K:
        raise ValueError(f"Duplicate indices: {indices}")
    return indices


def rerank_query_llm(query, papers, ranker, args):
    qid = query['id']
    N, K = args.n_candidates, args.top_k
    depth = max(2000, N + 200)

    ranked_pids, _ = ranker.get_top_n(qid=qid, n=depth)
    if qid in ranked_pids:
        ranked_pids = [p for p in ranked_pids if p != qid]
    top_n_pids = ranked_pids[:N]

    query_paper = papers.get(qid, {})
    candidates_info = [
        (papers.get(pid, {}).get('title', ''), papers.get(pid, {}).get('abstract', ''))
        for pid in top_n_pids
    ]
    system, user = build_prompt(
        query_paper.get('title', ''), query_paper.get('abstract', ''),
        candidates_info, K,
    )

    llm_indices = None
    for attempt in range(args.max_retries + 1):
        try:
            raw = call_llm(system, user, args.model, args.deepseek_key)
            llm_indices = parse_llm_response(raw, N, K)
            break
        except Exception as exc:
            if attempt < args.max_retries:
                logger.warning(f"[{qid}] attempt {attempt + 1} failed: {exc}. Retrying…")
                time.sleep(2)
            else:
                logger.warning(f"[{qid}] all attempts failed: {exc}. Falling back.")

    if llm_indices is not None:
        llm_pids = [top_n_pids[i - 1] for i in llm_indices]
    else:
        llm_pids = top_n_pids[:K]

    llm_set = set(llm_pids)
    tail = [p for p in top_n_pids if p not in llm_set]
    beyond = ranked_pids[N:]
    return llm_pids + tail + beyond


def run_llm_phase(cfg, queries, args):
    logger.info(f"\n=== {cfg['name']} ===")

    exp_name = f"llm_rerank_N{args.n_candidates}_K{args.top_k}_deepseek_v3_me5base"
    if args.limit:
        exp_name += f"_limit{args.limit}"

    if not args.force and results_exist(cfg['dataset'], exp_name):
        logger.info(f"  [SKIP] {exp_name} already exists (use --force to re-run)")
        return

    papers, bibrefs = load_corpus(cfg['papers_path'], cfg['bibref_path'])
    neural, bm25 = build_rankers(cfg['dataset'], cfg['embedding_exp'], papers, bibrefs)
    ranker = HybridRanker(neural, bm25, method='rrf')

    all_rankings, all_positives = [], []
    for idx, query in enumerate(queries):
        qid = query['id']
        logger.info(f"  [{idx + 1}/{len(queries)}] {qid}")
        try:
            ranking = rerank_query_llm(query, papers, ranker, args)
        except Exception as exc:
            logger.error(f"Fatal error for {qid}: {exc}. Skipping.")
            continue
        all_rankings.append(ranking)
        all_positives.append(query['positive_ids'])

    metrics = calculate_metrics(
        _candidates_list=all_rankings,
        _positive_ids_list=all_positives,
        K_list=default_K_list,
    )
    log_metrics(metrics, exp_name)
    save_metrics(
        metrics, cfg['dataset'], exp_name,
        comparison_extra={'first_stage': cfg['embedding_exp'], 'method': 'rrf'},
    )


# ─── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Complete hybrid ranking study pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--phases', nargs='+', type=int, default=[1, 2, 3],
        choices=[1, 2, 3],
        help='Phases to run (1=RU interp, 2=RT interp, 3=LLM rerank)',
    )
    parser.add_argument(
        '--force', action='store_true',
        help='Re-run even if results already exist',
    )
    parser.add_argument(
        '--limit', type=int, default=None,
        help='Process only first N queries (smoke test)',
    )
    # Phase 3 args
    parser.add_argument(
        '--n_candidates', type=int, default=50,
        help='[Phase 3] Number of candidates fed to LLM (N)',
    )
    parser.add_argument(
        '--top_k', type=int, default=20,
        help='[Phase 3] Number of results LLM outputs (K)',
    )
    parser.add_argument(
        '--model', default='deepseek-chat',
        help='[Phase 3] DeepSeek model ID',
    )
    parser.add_argument(
        '--deepseek_key',
        default=os.environ.get('DEEPSEEK_API_KEY'),
        help='[Phase 3] DeepSeek API key',
    )
    parser.add_argument(
        '--max_retries', type=int, default=2,
        help='[Phase 3] LLM parse retries before fallback',
    )
    args = parser.parse_args()

    if 3 in args.phases and not args.deepseek_key:
        parser.error('Phase 3 requires --deepseek_key (or DEEPSEEK_API_KEY env var)')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )

    queries = load_queries(args.limit)
    logger.info(f"Loaded {len(queries)} test queries")

    for phase_id in sorted(args.phases):
        cfg = PHASE_CONFIGS[phase_id]
        try:
            if phase_id in (1, 2):
                run_interpolation_phase(cfg, queries, args)
            elif phase_id == 3:
                run_llm_phase(cfg, queries, args)
        except FileNotFoundError as e:
            logger.error(f"Phase {phase_id} skipped: {e}")
            continue

    logger.info("\nDone.")


if __name__ == '__main__':
    main()
