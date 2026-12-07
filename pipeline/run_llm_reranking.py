"""
LLM Reranking Pipeline for RMC Citation Recommendation.

Two-stage pipeline:
  Stage 1 — Hybrid retrieval (BM25 + neural bi-encoder)
             Best by R@10 per dataset:
               russian:            scincl_infonce_avg, RRF           (R@10=0.2721)
               russian_translated: scincl_concat_static, alpha=0.9  (R@10=0.3054)
  Stage 2 — DeepSeek V3 listwise reranking of top-N candidates
             Outputs top-K paper IDs in ranked order
  Final   — LLM top-K + bi-encoder tail (positions K+1 onward)

Usage (smoke test — 10 queries):
    python pipeline/run_llm_reranking.py \\
        --dataset russian \\
        --openrouter_key $OPENROUTER_API_KEY \\
        --limit 10

Full run (both datasets):
    python pipeline/run_llm_reranking.py --dataset russian --openrouter_key $KEY
    python pipeline/run_llm_reranking.py --dataset russian_translated --openrouter_key $KEY

Override first-stage:
    python pipeline/run_llm_reranking.py --dataset russian \\
        --embedding_exp me5-large_infonce_no --alpha 0.8 \\
        --openrouter_key $KEY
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
from src.utils.helper import save_json, ensure_dir_exists

logger = logging.getLogger(__name__)

# ─── Default first-stage configs (best by R@10) ───────────────────────────────

DATASET_DEFAULTS = {
    'russian': {
        'embedding_exp': 'scincl_infonce_avg',  # best by R@10=0.2721 (rrs_hybrid_rrf_scincl)
        'alpha': 0.5,  # not used for RRF
        'hybrid_method': 'rrf',
        'papers_path': data_folder + 'russian/papers.json',
        'bibref_path': data_folder + 'russian/bibref2info.json',
    },
    'russian_translated': {
        'embedding_exp': 'scincl_concat_static',
        'alpha': 0.9,
        'hybrid_method': 'interpolation',
        'papers_path': data_folder + 'russian_translated/papers.json',
        'bibref_path': data_folder + 'russian_translated/bibref2info.json',
    },
}

# ─── JSON encoder for numpy types ────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        import numpy as np
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ─── Data loading ─────────────────────────────────────────────────────────────

def load_data(args):
    """Load test queries and paper corpus for the chosen dataset."""
    cfg = DATASET_DEFAULTS[args.dataset]

    test_path = data_folder + 'test.json'
    queries = json.load(open(test_path, encoding='utf-8'))
    if args.limit:
        queries = queries[:args.limit]

    papers_path = cfg['papers_path']
    papers = json.load(open(papers_path, encoding='utf-8'))

    bibref_path = cfg['bibref_path']
    bibrefs = json.load(open(bibref_path, encoding='utf-8'))

    return queries, papers, bibrefs


# ─── Ranker construction ──────────────────────────────────────────────────────

def build_ranker(args, papers, bibrefs):
    """Build hybrid ranker using pre-computed embeddings and BM25 index."""
    cfg = DATASET_DEFAULTS[args.dataset]

    embedding_exp = args.embedding_exp or cfg['embedding_exp']
    alpha = args.alpha if args.alpha is not None else cfg['alpha']
    method = args.hybrid_method or cfg['hybrid_method']

    embedding_folder = os.path.join(
        experiments_folder, args.dataset, embedding_exp, 'embedding'
    ) + '/'
    embedding_path = embedding_folder + 'paper_embedding.pkl'

    logger.info(f"Loading neural embeddings from {embedding_path}")
    neural_ranker = PLMRanker(embedding_path)

    logger.info(f"Loading BM25 index from {embedding_folder}")
    bm25_ranker = BM25Ranker_whoosh(
        index_path=embedding_folder,
        corpus=papers,
        bibrefs=bibrefs,
        _max_num_ref=50,
    )

    logger.info(f"Hybrid method={method}, alpha={alpha}")
    return HybridRanker(neural_ranker, bm25_ranker, method=method, alpha=alpha)


# ─── Prompt builder ───────────────────────────────────────────────────────────

def build_prompt(query_title, query_abstract, candidates_info, top_k):
    """Return (system, user) strings for the LLM reranking call."""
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


# ─── OpenRouter API call ──────────────────────────────────────────────────────

def call_llm(system, user, model, api_key):
    """Call OpenRouter chat completions and return the raw response text."""
    import requests

    response = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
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
    data = response.json()
    return data['choices'][0]['message']['content']


# ─── Response parsing ─────────────────────────────────────────────────────────

def parse_llm_response(text, N, K):
    """
    Parse and validate LLM response. Returns list of K 1-based integer indices.
    Raises ValueError on any validation failure.
    """
    # Extract JSON array from response (LLM may add explanation text)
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
        raise ValueError(f"Invalid indices (must be int in [1..{N}]): {bad}")
    if len(set(indices)) != K:
        raise ValueError(f"Duplicate indices in response: {indices}")

    return indices


# ─── Per-query reranking ──────────────────────────────────────────────────────

# How many docs to retrieve from hybrid ranker.
# Must be >= N and >= max K_list value for accurate metrics.
RETRIEVAL_DEPTH = 2000


def rerank_query(query, papers, ranker, args):
    """
    Retrieve hybrid candidates and rerank top-N with LLM.
    Returns the final ranked list of paper PIDs.
    """
    qid = query['id']
    N = args.n_candidates
    K = args.top_k

    # ── Stage 1: hybrid retrieval ──────────────────────────────────────────
    depth = max(RETRIEVAL_DEPTH, N + 200)
    ranked_pids, _ = ranker.get_top_n(qid=qid, n=depth)

    # Remove query paper from candidates (self-retrieval)
    if qid in ranked_pids:
        ranked_pids = [p for p in ranked_pids if p != qid]

    top_n_pids = ranked_pids[:N]

    # ── Stage 2: build prompt ──────────────────────────────────────────────
    query_paper = papers.get(qid, {})
    candidates_info = [
        (papers.get(pid, {}).get('title', ''), papers.get(pid, {}).get('abstract', ''))
        for pid in top_n_pids
    ]

    system, user = build_prompt(
        query_paper.get('title', ''),
        query_paper.get('abstract', ''),
        candidates_info,
        K,
    )

    # ── Stage 2: LLM call with retries ────────────────────────────────────
    llm_indices = None
    for attempt in range(args.max_retries + 1):
        try:
            raw = call_llm(system, user, args.model, args.openrouter_key)
            if attempt == 0:
                logger.debug(f"LLM raw response for {qid}: {raw[:200]}")
            llm_indices = parse_llm_response(raw, N, K)
            break
        except Exception as exc:
            if attempt < args.max_retries:
                logger.warning(
                    f"[{qid}] attempt {attempt + 1}/{args.max_retries + 1} failed: {exc}. Retrying in 2s…"
                )
                time.sleep(2)
            else:
                logger.warning(
                    f"[{qid}] all attempts failed: {exc}. Falling back to bi-encoder order."
                )

    # ── Stage 3: assemble final ranking ───────────────────────────────────
    if llm_indices is not None:
        llm_pids = [top_n_pids[i - 1] for i in llm_indices]  # 1-based → 0-based
    else:
        llm_pids = top_n_pids[:K]  # fallback: bi-encoder top-K

    llm_set = set(llm_pids)
    tail_top_n = [p for p in top_n_pids if p not in llm_set]
    beyond_n = ranked_pids[N:]

    return llm_pids + tail_top_n + beyond_n


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='LLM reranking for RMC citation recommendation',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--dataset', required=True,
        choices=list(DATASET_DEFAULTS.keys()),
        help='Dataset to evaluate',
    )
    parser.add_argument(
        '--n_candidates', type=int, default=20,
        help='Number of candidates fed to LLM (N)',
    )
    parser.add_argument(
        '--top_k', type=int, default=20,
        help='Number of results LLM outputs (K)',
    )
    parser.add_argument(
        '--model', default='deepseek/deepseek-chat-v3-0324',
        help='OpenRouter model ID',
    )
    parser.add_argument(
        '--openrouter_key',
        default=os.environ.get('OPENROUTER_API_KEY'),
        help='OpenRouter API key (or set OPENROUTER_API_KEY env var)',
    )
    parser.add_argument(
        '--limit', type=int, default=None,
        help='Process only first LIMIT queries (smoke test)',
    )
    parser.add_argument(
        '--embedding_exp', default=None,
        help='Override neural embedding experiment name',
    )
    parser.add_argument(
        '--alpha', type=float, default=None,
        help='Override hybrid interpolation alpha',
    )
    parser.add_argument(
        '--hybrid_method', default=None,
        choices=['interpolation', 'rrf'],
        help='Override hybrid fusion method',
    )
    parser.add_argument(
        '--max_retries', type=int, default=2,
        help='LLM parse retries before fallback',
    )
    args = parser.parse_args()

    if not args.openrouter_key:
        parser.error('--openrouter_key is required (or set OPENROUTER_API_KEY)')

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )

    # ── Load data ──────────────────────────────────────────────────────────
    logger.info(f"Dataset: {args.dataset}")
    queries, papers, bibrefs = load_data(args)
    logger.info(f"Queries: {len(queries)}  Papers: {len(papers)}")

    # ── Build ranker ───────────────────────────────────────────────────────
    ranker = build_ranker(args, papers, bibrefs)

    # ── Process queries ────────────────────────────────────────────────────
    all_rankings = []
    all_positives = []
    fallback_count = 0

    for idx, query in enumerate(queries):
        qid = query['id']
        logger.info(f"[{idx + 1}/{len(queries)}] {qid}")

        try:
            ranking = rerank_query(query, papers, ranker, args)
        except Exception as exc:
            logger.error(f"Fatal error for {qid}: {exc}. Skipping query.")
            continue

        all_rankings.append(ranking)
        all_positives.append(query['positive_ids'])

    logger.info(f"Processed {len(all_rankings)}/{len(queries)} queries "
                f"(fallback_count tracked per-query in logs)")

    # ── Compute metrics ────────────────────────────────────────────────────
    metrics = calculate_metrics(
        _candidates_list=all_rankings,
        _positive_ids_list=all_positives,
        K_list=default_K_list,
    )

    logger.info(
        f"MAP={metrics['map']:.4f}  "
        f"MRR={metrics['mrr']:.4f}  "
        f"NDCG@10={metrics['ndcg']:.4f}  "
        f"R@10={metrics['recall'][10]:.4f}  "
        f"R@20={metrics['recall'][20]:.4f}"
    )

    # ── Determine experiment name ──────────────────────────────────────────
    cfg = DATASET_DEFAULTS[args.dataset]
    emb_exp = args.embedding_exp or cfg['embedding_exp']
    exp_name = f"llm_rerank_N{args.n_candidates}_K{args.top_k}_deepseek_v3"
    if args.limit:
        exp_name += f"_limit{args.limit}"

    # ── Save metrics_test.json ─────────────────────────────────────────────
    result_path = os.path.join(
        experiments_folder, args.dataset, exp_name, 'results', 'metrics_test.json'
    )
    ensure_dir_exists(result_path)
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1, cls=NumpyEncoder)
    logger.info(f"Saved metrics → {result_path}")

    # ── Update comparison JSON ─────────────────────────────────────────────
    comparison_path = os.path.join(
        str(Path(__file__).parent), 'results', f'comparison_{args.dataset}.json'
    )
    if os.path.exists(comparison_path):
        with open(comparison_path, encoding='utf-8') as f:
            comparison = json.load(f)
    else:
        comparison = {}

    comparison[exp_name] = {
        'map':          round(float(metrics['map']), 4),
        'mrr':          round(float(metrics['mrr']), 4),
        'ndcg':         round(float(metrics['ndcg']), 4),
        'recall@1':     round(float(metrics['recall'][1]), 4),
        'recall@5':     round(float(metrics['recall'][5]), 4),
        'recall@10':    round(float(metrics['recall'][10]), 4),
        'recall@20':    round(float(metrics['recall'][20]), 4),
        'precision@10': round(float(metrics['precision'][10]), 4),
        'f1@10':        round(float(metrics['f1'][10]), 4),
    }

    with open(comparison_path, 'w', encoding='utf-8') as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)
    logger.info(f"Updated comparison → {comparison_path}")


if __name__ == '__main__':
    main()
