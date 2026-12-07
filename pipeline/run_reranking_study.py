"""
Comprehensive reranking study pipeline.

Systematically evaluates all retrieval + reranking combinations on both
russian and russian_translated datasets to definitively identify the best
approach for the thesis.

Answers:
  1. Does reranking consistently improve over retrieval-only?
  2. Best first-stage: BM25 vs neural vs hybrid?
  3. Does CE backbone matter (match vs mismatch with bi-encoder)?
  4. Optimal rerank_top_k: 50, 100, or 200?
  5. Russian vs Russian-translated: which benefits more from reranking?

Phases:
  R1 - Train missing bi-encoders
       (scincl on russian; me5-base on russian_translated)
  R2 - Train cross-encoder rerankers
       (4 combinations: dataset x backbone)
  R3 - Evaluate all retrieval + reranking combinations
  R4 - Collect results, generate CSV + console comparison table

Usage:
    python pipeline/run_reranking_study.py
    python pipeline/run_reranking_study.py --phase R1 R2
    python pipeline/run_reranking_study.py --resume
    python pipeline/run_reranking_study.py --skip-training
    python pipeline/run_reranking_study.py --dataset russian
    python pipeline/run_reranking_study.py --phase R4
"""

import argparse
import csv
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
logger = logging.getLogger('reranking_study')

STATUS_FILE = PROJECT_ROOT + 'pipeline/results/status_reranking_study.json'
RESULTS_DIR = PROJECT_ROOT + 'pipeline/results/'


# ─── Infrastructure helpers (same pattern as run_improved_benchmark.py) ───────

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


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _datasets_to_run(args):
    if args.dataset:
        return [args.dataset]
    return ['russian', 'russian_translated']


def _prefix(dataset):
    return 'rrs' if dataset == 'russian' else 'rrt'


def _slug(model_name):
    """Convert model name to a filesystem-safe slug."""
    return model_name.replace('-', '_').replace('/', '_')


def _ensure_bm25_index(emb_folder, dataset_obj, max_num_ref):
    """Build Whoosh BM25 index in emb_folder if not already present."""
    from src.bm25 import do_get_inverted_index_whoosh
    if os.path.isdir(emb_folder):
        if any(f.endswith('.toc') for f in os.listdir(emb_folder)):
            logger.info(f"BM25 index already present at {emb_folder}")
            return
    logger.info(f"Building BM25 index in {emb_folder}")
    do_get_inverted_index_whoosh(
        _dataset=dataset_obj,
        _embedding_save_folder=emb_folder,
        _max_num_ref=max_num_ref
    )


def _make_config(dataset, experiment_name, model, way_ref, config_name='infonce'):
    """Build a Dict2Class config pointing to the given experiment folder."""
    from src.utils.helper import prepare_config, Dict2Class
    from src.utils.constants import scripts_folder
    config_path = scripts_folder + f'configs/{dataset}/{config_name}.config'
    _config = prepare_config(config_path, dataset, experiment_name)
    _config['model'] = model
    _config['dataset'] = dataset
    _config['model_para']['way_ref'] = way_ref
    return Dict2Class(_config)


def _get_k_metric(metrics, key, k):
    """Extract metric at cut-off k from nested dict, handling str/int keys."""
    val = metrics.get(key)
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, dict):
        return val.get(str(k), val.get(k))
    return None


# ─── Experiment configuration ─────────────────────────────────────────────────

# Bi-encoder specs per dataset: (model, way_ref, experiment_name, ratio_ref)
# Phase 1 trains scincl_infonce_avg on russian_translated.
# Phase 2 trains me5-base_infonce_no on russian.
# Phase R1 fills in the two missing cross-dataset entries.
BIENC_CONFIG = {
    'russian': [
        ('scincl',   'avg', 'scincl_infonce_avg',  0.6),
        ('me5-base', 'no',  'me5-base_infonce_no', None),
    ],
    'russian_translated': [
        ('scincl',   'avg', 'scincl_infonce_avg',  0.6),
        ('me5-base', 'no',  'me5_base_infonce_no', None),
    ],
}

# Cross-encoder experiment output names
CE_OUTPUT = {
    'scincl':   'ce_scincl',
    'me5-base': 'ce_me5_base',
}


# ─── Phase R1: Train missing bi-encoders ─────────────────────────────────────

def run_phase_R1(status, args):
    logger.info("=" * 60)
    logger.info("PHASE R1: Train missing bi-encoders")
    logger.info("=" * 60)

    if args.skip_training:
        logger.info("R1: --skip-training active, skipping")
        return

    from src.training.run_training import run_one_experiment
    from src.utils.constants import experiments_folder

    # Only the two entries NOT already trained by Phases 1 & 2:
    #   russian_translated / scincl  → already from Phase 1 (scincl_infonce_avg)
    #   russian / me5-base           → already from Phase 2 (me5-base_infonce_no)
    new_bienc = [
        ('russian',            'scincl',   'avg', 'scincl_infonce_avg',  0.6,  'infonce'),
        ('russian_translated', 'me5-base', 'no',  'me5_base_infonce_no', None, 'infonce'),
    ]

    for (dataset, model, way_ref, exp_name, ratio_ref, config_name) in new_bienc:
        if dataset not in _datasets_to_run(args):
            continue

        status_key = f'R1_{dataset}_{exp_name}'
        model_path = experiments_folder + f'{dataset}/{exp_name}/model/model_best.pt'

        if os.path.exists(model_path):
            logger.info(f"R1: {exp_name} on {dataset} already trained, marking done")
            if status['experiments'].get(status_key, {}).get('state') != 'completed':
                status['experiments'][status_key] = {'state': 'completed', 'note': 'pre-existing'}
                save_status(status)
            continue

        run_experiment(
            status, status_key,
            run_one_experiment,
            _model_name=model, _dataset_name=dataset,
            _config_name=config_name, _way_ref=way_ref,
            _experiment_name=exp_name, _ratio_ref=ratio_ref
        )


# ─── Phase R2: Train cross-encoders ──────────────────────────────────────────

def run_phase_R2(status, args):
    logger.info("=" * 60)
    logger.info("PHASE R2: Train cross-encoder rerankers (dataset × backbone)")
    logger.info("=" * 60)

    if args.skip_training:
        logger.info("R2: --skip-training active, skipping")
        return

    from src.training.train_cross_encoder import train_cross_encoder
    from src.utils.constants import experiments_folder

    # 4 combinations: 2 datasets × 2 backbones
    ce_jobs = [
        ('russian_translated', 'scincl',   'scincl_infonce_avg',  CE_OUTPUT['scincl']),
        ('russian_translated', 'me5-base', 'me5_base_infonce_no', CE_OUTPUT['me5-base']),
        ('russian',            'scincl',   'scincl_infonce_avg',  CE_OUTPUT['scincl']),
        ('russian',            'me5-base', 'me5-base_infonce_no', CE_OUTPUT['me5-base']),
    ]

    for (dataset, backbone, bi_enc_exp, output_name) in ce_jobs:
        if dataset not in _datasets_to_run(args):
            continue

        status_key = f'R2_{dataset}_{output_name}'
        ce_path = experiments_folder + f'{dataset}/{output_name}/model/cross_encoder_best.pt'

        if os.path.exists(ce_path):
            logger.info(f"R2: {output_name} on {dataset} already trained, marking done")
            if status['experiments'].get(status_key, {}).get('state') != 'completed':
                status['experiments'][status_key] = {'state': 'completed', 'note': 'pre-existing'}
                save_status(status)
            continue

        prefetched = (experiments_folder +
                      f'{dataset}/{bi_enc_exp}/dataset/train_with_prefetched_ids.json')
        if not os.path.exists(prefetched):
            logger.warning(f"R2: prefetched_ids missing for {bi_enc_exp} on {dataset}. "
                           f"Skipping CE training for {output_name}.")
            status['experiments'][status_key] = {
                'state': 'skipped',
                'reason': f'missing prefetched_ids: {prefetched}'
            }
            save_status(status)
            continue

        class CEArgs:
            pass

        ce_args = CEArgs()
        ce_args.model = backbone
        ce_args.dataset = dataset
        ce_args.bi_encoder_experiment = bi_enc_exp
        ce_args.output_name = output_name
        ce_args.config_name = 'infonce'
        ce_args.batch_size = 16
        ce_args.epochs = 5
        ce_args.lr = 2e-5
        ce_args.max_length = 512
        ce_args.neg_per_pos = 4

        run_experiment(status, status_key, train_cross_encoder, ce_args)


# ─── Phase R3: Evaluate all combinations ─────────────────────────────────────

def run_phase_R3(status, args):
    logger.info("=" * 60)
    logger.info("PHASE R3: Evaluate retrieval + reranking combinations")
    logger.info("=" * 60)

    for dataset in _datasets_to_run(args):
        logger.info(f"\n{'─' * 50}")
        logger.info(f"R3: Dataset = {dataset}")
        logger.info(f"{'─' * 50}")
        _run_R3_for_dataset(status, dataset)


def _run_R3_for_dataset(status, dataset):
    from src.evaluating.evaluate import do_evaluate
    from src.evaluating.direct_plm_evaluating import evaluate_direct_plm
    from src.datautils.dataset import MCDataset
    from src.utils.constants import experiments_folder

    pfx = _prefix(dataset)

    # ── 3b. Static PLM baselines (no fine-tuning) ────────────────────────────
    for model in ['scincl', 'me5-base']:
        key = f'R3_{dataset}_static_{_slug(model)}'
        run_experiment(
            status, key,
            evaluate_direct_plm,
            _model_name=model, _dataset_name=dataset, way_ref='no'
        )

    # ── 3c/3d/3e. Per bi-encoder: PLM / Hybrid / Rerank ─────────────────────
    bm25_done_for_dataset = False

    for (model, way_ref, bi_enc_exp, _ratio_ref) in BIENC_CONFIG[dataset]:
        emb_path = (experiments_folder +
                    f'{dataset}/{bi_enc_exp}/embedding/paper_embedding.pkl')
        if not os.path.exists(emb_path):
            logger.warning(f"R3: embeddings missing for {bi_enc_exp} on {dataset} "
                           f"({emb_path}). Skipping this block.")
            continue

        _config = _make_config(dataset, bi_enc_exp, model, way_ref)
        test_dataset = MCDataset(name=dataset, split='test',
                                 paper_batch_size=_config.paper_batch_size,
                                 config=_config)

        ms = _slug(model)
        emb_folder = _config.common_path['embedding_folder']
        max_num_ref = _config.model_para['max_num_ref']

        # 3a. BM25-only (run once per dataset using first available embedding folder)
        if not bm25_done_for_dataset:
            bm25_key = f'R3_{dataset}_bm25'
            def _run_bm25(_cfg=_config, _ds=test_dataset, _ef=experiments_folder,
                          _d=dataset, _pfx=pfx, _emb=emb_folder, _mr=max_num_ref):
                _ensure_bm25_index(_emb, _ds, _mr)
                result = do_evaluate(_config=_cfg, _dataset=_ds,
                                     _ranker_type='whoosh', _print=True,
                                     _save_metrics=False)
                _save_result_json(result, _ef, _d, f'{_pfx}_bm25')
            run_experiment(status, bm25_key, _run_bm25)
            bm25_done_for_dataset = True

        # 3c. Fine-tuned PLM only
        plm_key = f'R3_{dataset}_plm_{ms}'
        def _run_plm(_cfg=_config, _ds=test_dataset, _ef=experiments_folder,
                     _d=dataset, _pfx=pfx, _ms=ms):
            result = do_evaluate(_config=_cfg, _dataset=_ds,
                                 _ranker_type='plm', _print=True,
                                 _save_metrics=False)
            _save_result_json(result, _ef, _d, f'{_pfx}_plm_{_ms}')
        run_experiment(status, plm_key, _run_plm)

        # 3d. Hybrid RRF
        hybrid_key = f'R3_{dataset}_hybrid_rrf_{ms}'
        def _run_hybrid(_cfg=_config, _ds=test_dataset, _ef=experiments_folder,
                        _d=dataset, _pfx=pfx, _ms=ms,
                        _emb=emb_folder, _mr=max_num_ref):
            _ensure_bm25_index(_emb, _ds, _mr)
            result = do_evaluate(_config=_cfg, _dataset=_ds,
                                 _ranker_type='hybrid', _hybrid_method='rrf',
                                 _print=True, _save_metrics=False)
            _save_result_json(result, _ef, _d, f'{_pfx}_hybrid_rrf_{_ms}')
        run_experiment(status, hybrid_key, _run_hybrid)

        # 3e. Reranking — requires CE model
        ce_path = (experiments_folder +
                   f'{dataset}/{CE_OUTPUT[model]}/model/cross_encoder_best.pt')
        if not os.path.exists(ce_path):
            logger.warning(f"R3: CE model missing at {ce_path}, "
                           f"skipping reranking experiments for {model} on {dataset}")
            continue

        # top_k sweep: 50, 100, 200
        for top_k in [50, 100, 200]:
            rk_key = f'R3_{dataset}_rerank_{ms}_top{top_k}'
            def _run_rerank(_cfg=_config, _ds=test_dataset, _ef=experiments_folder,
                            _d=dataset, _pfx=pfx, _ms=ms, _cp=ce_path, _k=top_k):
                result = do_evaluate(_config=_cfg, _dataset=_ds,
                                     _ranker_type='rerank',
                                     _cross_encoder_path=_cp,
                                     _rerank_top_k=_k, _print=True,
                                     _save_metrics=False)
                _save_result_json(result, _ef, _d, f'{_pfx}_rerank_{_ms}_top{_k}')
            run_experiment(status, rk_key, _run_rerank)

        # Hybrid RRF + CE rerank @ top_k=100
        hrk_key = f'R3_{dataset}_hybrid_rerank_{ms}'
        def _run_hybrid_rerank(_cfg=_config, _ds=test_dataset, _ef=experiments_folder,
                               _d=dataset, _pfx=pfx, _ms=ms, _cp=ce_path,
                               _emb=emb_folder, _mr=max_num_ref):
            _ensure_bm25_index(_emb, _ds, _mr)
            result = do_evaluate(_config=_cfg, _dataset=_ds,
                                 _ranker_type='hybrid_rerank',
                                 _hybrid_method='rrf',
                                 _cross_encoder_path=_cp,
                                 _rerank_top_k=100, _print=True,
                                 _save_metrics=False)
            _save_result_json(result, _ef, _d, f'{_pfx}_hybrid_rerank_{_ms}')
        run_experiment(status, hrk_key, _run_hybrid_rerank)

    # Cross-model probe: scincl retriever + me5-base CE
    _run_cross_model_probe(status, dataset)


def _run_cross_model_probe(status, dataset):
    """scincl bi-encoder embeddings + me5-base cross-encoder (tests backbone mismatch)."""
    from src.evaluating.evaluate import do_evaluate
    from src.datautils.dataset import MCDataset
    from src.utils.constants import experiments_folder

    pfx = _prefix(dataset)

    # Find scincl bi-encoder config for this dataset
    scincl_entry = next(
        ((m, w, e, r) for (m, w, e, r) in BIENC_CONFIG[dataset] if m == 'scincl'),
        None
    )
    if scincl_entry is None:
        return

    _model, _way_ref, scincl_exp, _ratio = scincl_entry
    emb_path = experiments_folder + f'{dataset}/{scincl_exp}/embedding/paper_embedding.pkl'
    if not os.path.exists(emb_path):
        logger.warning(f"Cross-model probe: scincl embeddings missing, skipping")
        return

    me5_ce_path = (experiments_folder +
                   f'{dataset}/{CE_OUTPUT["me5-base"]}/model/cross_encoder_best.pt')
    if not os.path.exists(me5_ce_path):
        logger.warning(f"Cross-model probe: me5-base CE missing at {me5_ce_path}, skipping")
        return

    _config = _make_config(dataset, scincl_exp, 'scincl', 'avg')
    test_dataset = MCDataset(name=dataset, split='test',
                             paper_batch_size=_config.paper_batch_size,
                             config=_config)

    key = f'R3_{dataset}_rerank_cross_scincl_me5ce_top100'
    def _run(_cfg=_config, _ds=test_dataset, _cp=me5_ce_path,
             _ef=experiments_folder, _d=dataset, _pfx=pfx):
        result = do_evaluate(_config=_cfg, _dataset=_ds,
                             _ranker_type='rerank',
                             _cross_encoder_path=_cp,
                             _rerank_top_k=100, _print=True,
                             _save_metrics=False)
        _save_result_json(result, _ef, _d, f'{_pfx}_rerank_cross_scincl_me5ce')
    run_experiment(status, key, _run)


# ─── Phase R4: Collect results and comparison table ───────────────────────────

# Named result folders written by _save_result_json in R3
_R3_RESULT_NAMES = {
    'russian': [
        'rrs_bm25',
        'rrs_plm_scincl',
        'rrs_plm_me5_base',
        'rrs_hybrid_rrf_scincl',
        'rrs_hybrid_rrf_me5_base',
        'rrs_rerank_scincl_top50',
        'rrs_rerank_scincl_top100',
        'rrs_rerank_scincl_top200',
        'rrs_rerank_me5_base_top50',
        'rrs_rerank_me5_base_top100',
        'rrs_rerank_me5_base_top200',
        'rrs_hybrid_rerank_scincl',
        'rrs_hybrid_rerank_me5_base',
        'rrs_rerank_cross_scincl_me5ce',
    ],
    'russian_translated': [
        'rrt_bm25',
        'rrt_plm_scincl',
        'rrt_plm_me5_base',
        'rrt_hybrid_rrf_scincl',
        'rrt_hybrid_rrf_me5_base',
        'rrt_rerank_scincl_top50',
        'rrt_rerank_scincl_top100',
        'rrt_rerank_scincl_top200',
        'rrt_rerank_me5_base_top50',
        'rrt_rerank_me5_base_top100',
        'rrt_rerank_me5_base_top200',
        'rrt_hybrid_rerank_scincl',
        'rrt_hybrid_rerank_me5_base',
        'rrt_rerank_cross_scincl_me5ce',
    ],
}

# evaluate_direct_plm auto-names its folders; map auto-name → display name
_STATIC_FOLDERS = {
    'russian': [
        ('scincl_no_static',   'rrs_static_scincl'),
        ('me5-base_no_static', 'rrs_static_me5_base'),
    ],
    'russian_translated': [
        ('scincl_no_static',   'rrt_static_scincl'),
        ('me5-base_no_static', 'rrt_static_me5_base'),
    ],
}


def run_phase_R4(status, args):
    logger.info("=" * 60)
    logger.info("PHASE R4: Collect results + comparison table")
    logger.info("=" * 60)

    for dataset in _datasets_to_run(args):
        _collect_and_report(dataset)


def _collect_and_report(dataset):
    from src.utils.constants import experiments_folder

    records = []

    # Results written by _save_result_json
    for exp_name in _R3_RESULT_NAMES[dataset]:
        path = os.path.join(experiments_folder, dataset, exp_name,
                            'results', 'metrics_test.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                records.append(_build_record(exp_name, json.load(f)))
        else:
            logger.debug(f"R4: not found: {path}")

    # Results written by evaluate_direct_plm (auto-named folders)
    for (auto_folder, display_name) in _STATIC_FOLDERS[dataset]:
        path = os.path.join(experiments_folder, dataset, auto_folder,
                            'results', 'metrics_test.json')
        if os.path.exists(path):
            with open(path, 'r', encoding='utf-8') as f:
                records.append(_build_record(display_name, json.load(f)))
        else:
            logger.debug(f"R4: static not found: {path}")

    if not records:
        logger.warning(f"R4: No results found for {dataset}. Run Phase R3 first.")
        return

    # Sort by NDCG@10 descending
    records.sort(key=lambda r: (r['ndcg@10'] or 0.0), reverse=True)

    # Save CSV
    os.makedirs(RESULTS_DIR, exist_ok=True)
    csv_path = RESULTS_DIR + f'reranking_comparison_{dataset}.csv'
    fieldnames = ['experiment', 'ndcg@10', 'map', 'mrr', 'recall@10', 'recall@100', 'p@10']
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    logger.info(f"Saved CSV: {csv_path}")

    _print_table(dataset, records)


def _build_record(name, m):
    return {
        'experiment': name,
        'ndcg@10':    _get_k_metric(m, 'ndcg', 10),
        'map':        m.get('map'),
        'mrr':        m.get('mrr'),
        'recall@10':  _get_k_metric(m, 'recall', 10),
        'recall@100': _get_k_metric(m, 'recall', 100),
        'p@10':       _get_k_metric(m, 'precision', 10),
    }


def _fmt(val):
    return f"{val:.4f}" if val is not None else '  N/A'


def _print_table(dataset, records):
    sep = '─' * 90
    logger.info(sep)
    logger.info(f"  RERANKING STUDY — {dataset.upper()}  ({len(records)} results)")
    logger.info(sep)
    logger.info(f"  {'Rank':<5} {'Experiment':<44} {'NDCG@10':>8} {'MAP':>8} "
                f"{'MRR':>8} {'R@10':>7} {'R@100':>7}")
    logger.info(sep)
    for i, r in enumerate(records):
        rank = f"#{i+1}"
        mark = '>>>' if i == 0 else '   '
        name = r['experiment'][:44]
        logger.info(f"{mark} {rank:<5} {name:<44} {_fmt(r['ndcg@10']):>8} "
                    f"{_fmt(r['map']):>8} {_fmt(r['mrr']):>8} "
                    f"{_fmt(r['recall@10']):>7} {_fmt(r['recall@100']):>7}")
    logger.info(sep)
    w = records[0]
    logger.info(f"  WINNER: {w['experiment']}")
    logger.info(f"    NDCG@10={_fmt(w['ndcg@10'])}  MAP={_fmt(w['map'])}  "
                f"MRR={_fmt(w['mrr'])}  Recall@10={_fmt(w['recall@10'])}")
    logger.info(sep)


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Comprehensive reranking study for RMC citation recommendation'
    )
    parser.add_argument(
        '--phase', type=str, nargs='+', default=['R1', 'R2', 'R3', 'R4'],
        choices=['R1', 'R2', 'R3', 'R4'],
        help='Phases to run (default: all)'
    )
    parser.add_argument('--resume', action='store_true',
                        help='Resume: skip experiments already marked completed')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip R1 and R2 training; go straight to evaluation')
    parser.add_argument('--dataset', type=str, default=None,
                        choices=['russian', 'russian_translated'],
                        help='Run on one specific dataset only')
    args = parser.parse_args()

    if args.resume:
        status = load_status()
        logger.info("Resuming from existing status file")
    else:
        status = {
            'experiments': {},
            'phases': args.phase,
            'start_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
    save_status(status)

    phase_runners = {
        'R1': run_phase_R1,
        'R2': run_phase_R2,
        'R3': run_phase_R3,
        'R4': run_phase_R4,
    }

    logger.info(f"=== Reranking Study: phases={args.phase}, "
                f"dataset={args.dataset or 'both'}, "
                f"skip_training={args.skip_training} ===")

    for phase in args.phase:
        phase_runners[phase](status, args)

    status['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    n_done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    n_skip = sum(1 for v in status['experiments'].values() if v.get('state') == 'skipped')
    n_fail = sum(1 for v in status['experiments'].values() if v.get('state') == 'failed')
    n_total = len(status['experiments'])
    status['summary'] = f"{n_done} done, {n_skip} skipped, {n_fail} failed / {n_total} total"
    save_status(status)

    logger.info(f"=== Reranking Study finished: {status['summary']} ===")
    if n_fail:
        logger.info("Failed experiments:")
        for name, info in status['experiments'].items():
            if info.get('state') == 'failed':
                logger.info(f"  - {name}: {info.get('error', '')[:150]}")


if __name__ == '__main__':
    main()
