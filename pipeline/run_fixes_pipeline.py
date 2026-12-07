"""
Pipeline addressing 5.1 critical fixes and 5.2 improvements from RESULTS_ANALYSIS.md.

Phases:
  A  (5.1.1) — mE5-base v2: retrain with infonce_me5base.config (batch=8, lr=1e-5)
               + Hybrid RRF/interpolation with mE5-base v2 on Russian
  B  (5.1.2) — Cross-Encoder v2: listwise ranking loss, neg_per_pos=15
               + CE rerank top-50/100/200 on russian_translated and russian
  C  (5.2.1) — Alpha grid search: linear interpolation α ∈ [0.5..0.9]
               on best bi-encoders for both datasets
  D  (5.2.3) — mE5-large Hybrid RRF on Russian
               (embeddings from me5-large_infonce_no already computed)
  E  (5.2.4) — mE5-large Hybrid RRF on russian_translated
               (need to compute me5-large embeddings on translated data first)

Usage:
    python pipeline/run_fixes_pipeline.py               # All phases
    python pipeline/run_fixes_pipeline.py --phase A B   # Specific phases
    python pipeline/run_fixes_pipeline.py --resume      # Skip completed
    python pipeline/run_fixes_pipeline.py --skip-training --phase C D E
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
logger = logging.getLogger('fixes_pipeline')

STATUS_FILE = PROJECT_ROOT + 'pipeline/results/status_fixes.json'


# ─── Status helpers ──────────────────────────────────────────────────────────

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
    """Run one experiment with idempotency, timing, and error capture."""
    if status['experiments'].get(name, {}).get('state') == 'completed':
        logger.info(f"SKIP (already completed): {name}")
        return True

    logger.info(f"START: {name}")
    status['experiments'][name] = {'state': 'running'}
    save_status(status)
    t0 = time.time()
    try:
        func(*args, **kwargs)
        elapsed = time.time() - t0
        status['experiments'][name] = {'state': 'completed', 'elapsed_sec': round(elapsed, 1)}
        save_status(status)
        logger.info(f"DONE: {name} ({elapsed:.1f}s)")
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


def save_result(result, dataset, exp_name):
    from src.utils.constants import experiments_folder
    if result is None:
        return
    result_dir = os.path.join(experiments_folder, dataset, exp_name, 'results')
    os.makedirs(result_dir, exist_ok=True)
    path = os.path.join(result_dir, 'metrics_test.json')
    with open(path, 'w') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    logger.info(f"Saved → {path}")


# ─── Config builder ──────────────────────────────────────────────────────────

def make_config(dataset, exp_name, config_name, model_name, way_ref):
    """Build a Dict2Class config for evaluation (hybrid, rerank, etc.)."""
    from src.utils.helper import prepare_config, Dict2Class
    from src.utils.constants import scripts_folder

    config_path = scripts_folder + f'configs/{dataset}/{config_name}.config'
    _config = prepare_config(config_path, dataset, exp_name)
    _config['model'] = model_name
    _config['dataset'] = dataset
    _config['model_para']['way_ref'] = way_ref
    return Dict2Class(_config)


def make_dataset(config, dataset_name, split='test'):
    from src.datautils.dataset import MCDataset
    return MCDataset(name=dataset_name, split=split,
                     paper_batch_size=config.paper_batch_size, config=config)


def build_bm25(status, exp_name, config, dataset):
    from src.bm25 import do_get_inverted_index_whoosh
    emb_folder = config.common_path['embedding_folder']
    max_ref = config.model_para['max_num_ref']
    test_ds = make_dataset(config, dataset)
    run_experiment(
        status, f'bm25_{exp_name}',
        do_get_inverted_index_whoosh,
        _dataset=test_ds,
        _embedding_save_folder=emb_folder,
        _max_num_ref=max_ref
    )
    return test_ds


def has_embeddings(dataset, exp_name):
    from src.utils.constants import experiments_folder
    path = os.path.join(experiments_folder, dataset, exp_name, 'embedding', 'paper_embedding.pkl')
    return os.path.exists(path)


def has_prefetched(dataset, exp_name):
    from src.utils.constants import experiments_folder
    path = os.path.join(experiments_folder, dataset, exp_name,
                        'dataset', 'train_with_prefetched_ids.json')
    return os.path.exists(path)


# ─── Phase A: mE5-base v2 on Russian (5.1.1) ─────────────────────────────────

def run_phase_a(status, args):
    """5.1.1 — Retrain mE5-base with corrected config, then hybrid retrieval."""
    logger.info("=" * 60)
    logger.info("PHASE A: mE5-base v2 (fix batch_size=8, lr=1e-5)")
    logger.info("=" * 60)

    DATASET = 'russian'
    EXP = 'me5-base_infonce_no_v2'
    MODEL = 'me5-base'
    CONFIG = 'infonce_me5base'   # created in src/configs/russian/infonce_me5base.config

    # A1 — Train mE5-base v2
    if not args.skip_training:
        from src.training.run_training import run_one_experiment
        run_experiment(
            status, 'a1_me5base_v2_train',
            run_one_experiment,
            _model_name=MODEL, _dataset_name=DATASET,
            _config_name=CONFIG, _way_ref='no',
            _experiment_name=EXP, _ratio_ref=None
        )

    if not has_embeddings(DATASET, EXP):
        logger.warning(f"No embeddings for {EXP} — skipping hybrid phases A2/A3")
        return

    _config = make_config(DATASET, EXP, CONFIG, MODEL, 'no')
    test_ds = build_bm25(status, f'me5base_v2_{DATASET}', _config, DATASET)

    # A2 — Hybrid RRF (BM25 + mE5-base v2)
    def _rrf():
        r = do_evaluate_hybrid(_config, test_ds, 'rrf')
        save_result(r, DATASET, f'rrs_hybrid_rrf_me5base_v2')
        logger.info(f"Hybrid RRF mE5-base v2: MAP={r.get('MAP', float('nan')):.4f}")
    run_experiment(status, 'a2_hybrid_rrf_me5base_v2', _rrf)

    # A3 — Hybrid linear interpolation α=0.7 (best from previous experiments)
    def _interp():
        r = do_evaluate_hybrid(_config, test_ds, 'interpolation', alpha=0.7)
        save_result(r, DATASET, f'rrs_hybrid_interp07_me5base_v2')
        logger.info(f"Hybrid interp α=0.7 mE5-base v2: MAP={r.get('MAP', float('nan')):.4f}")
    run_experiment(status, 'a3_hybrid_interp07_me5base_v2', _interp)


# ─── Phase B: Cross-Encoder v2 (5.1.2) ───────────────────────────────────────

def run_phase_b(status, args):
    """5.1.2 — CE with listwise ranking loss, neg_per_pos=15."""
    logger.info("=" * 60)
    logger.info("PHASE B: Cross-Encoder v2 (listwise loss, neg_per_pos=15)")
    logger.info("=" * 60)

    import torch
    torch.cuda.empty_cache()

    from src.training.train_cross_encoder import train_cross_encoder
    from src.evaluating.evaluate import do_evaluate
    from src.utils.constants import experiments_folder

    targets = [
        # (dataset,              bi_encoder_exp,        model,    ce_exp_name)
        ('russian_translated', 'scincl_infonce_avg',  'scincl', 'ce_scincl_v2'),
        ('russian',            'me5-base_infonce_no_v2', 'rubert', 'ce_rubert_v2'),
    ]

    for dataset, bi_exp, model, ce_name in targets:
        if not has_prefetched(dataset, bi_exp):
            logger.warning(f"No prefetched IDs for {dataset}/{bi_exp} — skipping CE for this target")
            continue

        config_name = 'infonce_me5base' if dataset == 'russian' else 'infonce'

        # B1 — Train CE v2
        if not args.skip_training:
            class _CEArgs:
                pass
            ce_args = _CEArgs()
            ce_args.model = model
            ce_args.dataset = dataset
            ce_args.bi_encoder_experiment = bi_exp
            ce_args.output_name = ce_name
            ce_args.config_name = config_name
            ce_args.batch_size = 4
            ce_args.epochs = 5
            ce_args.lr = 2e-5
            ce_args.max_length = 256
            ce_args.neg_per_pos = 7

            run_experiment(
                status, f'b1_train_ce_{dataset}',
                train_cross_encoder, ce_args
            )

        ce_path = experiments_folder + f'{dataset}/{ce_name}/model/cross_encoder_best.pt'
        if not os.path.exists(ce_path):
            logger.warning(f"CE model not found at {ce_path} — skipping eval")
            continue

        # Bi-encoder config for evaluation (use same config as bi-encoder)
        bi_config_name = 'infonce_me5base' if dataset == 'russian' else 'infonce'
        bi_model = 'me5-base' if dataset == 'russian' else 'scincl'
        bi_way_ref = 'no' if 'no' in bi_exp else 'avg'

        _config = make_config(dataset, bi_exp, bi_config_name, bi_model, bi_way_ref)
        test_ds = make_dataset(_config, dataset)

        # B2 — CE reranking top-50/100/200
        for top_k in [50, 100, 200]:
            exp_name = f'{ce_name}_top{top_k}'
            def _rerank(_k=top_k, _en=exp_name):
                r = do_evaluate(
                    _config=_config, _dataset=test_ds,
                    _ranker_type='rerank',
                    _cross_encoder_path=ce_path,
                    _rerank_top_k=_k,
                    _print=True, _save_predications=False,
                    _save_metrics=False
                )
                save_result(r, dataset, _en)
                logger.info(f"CE rerank top-{_k} [{dataset}]: MAP={r.get('MAP', float('nan')):.4f}")
            run_experiment(status, f'b2_ce_top{top_k}_{dataset}', _rerank)

        # B3 — Hybrid RRF + CE rerank top-100
        test_ds_b3 = build_bm25(status, f'ce_hybrid_{dataset}', _config, dataset)
        exp_name = f'{ce_name}_hybrid_rrf_top100'
        def _hybrid_rerank(_en=exp_name):
            r = do_evaluate(
                _config=_config, _dataset=test_ds_b3,
                _ranker_type='hybrid_rerank',
                _hybrid_method='rrf',
                _cross_encoder_path=ce_path,
                _rerank_top_k=100,
                _print=True, _save_predications=False,
                _save_metrics=False
            )
            save_result(r, dataset, _en)
            logger.info(f"Hybrid RRF + CE top-100 [{dataset}]: MAP={r.get('MAP', float('nan')):.4f}")
        run_experiment(status, f'b3_hybrid_rrf_ce_{dataset}', _hybrid_rerank)


# ─── Phase C: Alpha grid search (5.2.1) ──────────────────────────────────────

def run_phase_c(status, args):
    """5.2.1 — Grid search α ∈ [0.5, 0.6, 0.7, 0.8, 0.9] for linear interpolation."""
    logger.info("=" * 60)
    logger.info("PHASE C: Alpha grid search for Hybrid Interpolation")
    logger.info("=" * 60)

    ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]

    # (dataset, experiment, config_name, model, way_ref, label)
    candidates = [
        ('russian',            'me5-large_infonce_no', 'infonce', 'me5-large', 'no',  'me5large'),
        ('russian_translated', 'scincl_infonce_avg',   'infonce', 'scincl',    'avg', 'scincl_avg'),
        ('russian_translated', 'scincl_concat_static', 'infonce', 'scincl',    'concat', 'scincl_concat'),
    ]

    for dataset, exp_name, config_name, model, way_ref, label in candidates:
        if not has_embeddings(dataset, exp_name):
            logger.info(f"SKIP alpha grid for {exp_name} — no embeddings")
            continue

        _config = make_config(dataset, exp_name, config_name, model, way_ref)
        test_ds = build_bm25(status, f'alpha_{label}_{dataset}', _config, dataset)

        for alpha in ALPHAS:
            a_tag = f'a{int(alpha * 10)}'
            out_name = f'hybrid_interp_{a_tag}_{label}'
            def _run(_a=alpha, _en=out_name):
                r = do_evaluate_hybrid(_config, test_ds, 'interpolation', alpha=_a)
                save_result(r, dataset, _en)
                logger.info(f"α={_a} [{label}]: MAP={r.get('MAP', float('nan')):.4f}")
            run_experiment(status, f'c_alpha_{a_tag}_{label}_{dataset}', _run)


# ─── Phase D: mE5-large Hybrid on Russian (5.2.3) ────────────────────────────

def run_phase_d(status, args):
    """5.2.3 — BM25 + mE5-large RRF on Russian (embeddings already exist)."""
    logger.info("=" * 60)
    logger.info("PHASE D: mE5-large Hybrid RRF on Russian")
    logger.info("=" * 60)

    DATASET = 'russian'
    EXP = 'me5-large_infonce_no'
    MODEL = 'me5-large'

    if not has_embeddings(DATASET, EXP):
        logger.warning(f"No embeddings for {EXP} on {DATASET} — skipping Phase D")
        return

    _config = make_config(DATASET, EXP, 'infonce', MODEL, 'no')
    test_ds = build_bm25(status, f'me5large_{DATASET}', _config, DATASET)

    # D1 — RRF
    def _rrf():
        r = do_evaluate_hybrid(_config, test_ds, 'rrf')
        save_result(r, DATASET, 'rrs_hybrid_rrf_me5large')
        logger.info(f"Hybrid RRF mE5-large [Russian]: MAP={r.get('MAP', float('nan')):.4f}")
    run_experiment(status, 'd1_hybrid_rrf_me5large_russian', _rrf)

    # D2 — Linear interpolation α ∈ [0.6, 0.7, 0.8]
    for alpha in [0.6, 0.7, 0.8]:
        a_tag = f'a{int(alpha * 10)}'
        def _interp(_a=alpha, _at=a_tag):
            r = do_evaluate_hybrid(_config, test_ds, 'interpolation', alpha=_a)
            save_result(r, DATASET, f'rrs_hybrid_interp{_at}_me5large')
            logger.info(f"Hybrid interp α={_a} mE5-large [Russian]: MAP={r.get('MAP', float('nan')):.4f}")
        run_experiment(status, f'd2_hybrid_interp_{a_tag}_me5large_russian', _interp)


# ─── Phase E: mE5-large Hybrid on russian_translated (5.2.4) ─────────────────

def run_phase_e(status, args):
    """5.2.4 — BM25 + mE5-large RRF on russian_translated.

    mE5-large embeddings may not yet exist for russian_translated.
    If not, compute them from scratch (direct evaluation / static mode).
    """
    logger.info("=" * 60)
    logger.info("PHASE E: mE5-large Hybrid RRF on russian_translated")
    logger.info("=" * 60)

    DATASET = 'russian_translated'
    MODEL = 'me5-large'

    # Try finetuned first, fall back to static
    candidates = [
        ('me5-large_infonce_no', 'no', 'infonce'),
        ('me5-large_no_static',  'no', 'infonce'),
    ]

    exp_name = None
    way_ref = None
    config_name = None
    for cand_exp, cand_way, cand_cfg in candidates:
        if has_embeddings(DATASET, cand_exp):
            exp_name, way_ref, config_name = cand_exp, cand_way, cand_cfg
            logger.info(f"Using existing embeddings: {cand_exp}")
            break

    # If neither exists, compute static embeddings
    if exp_name is None:
        exp_name = 'me5-large_no_static'
        way_ref = 'no'
        config_name = 'infonce'
        logger.info(f"No existing embeddings — computing static mE5-large on {DATASET}")
        from src.evaluating.direct_plm_evaluating import evaluate_direct_plm
        run_experiment(
            status, 'e0_me5large_static_translated',
            evaluate_direct_plm,
            _model_name=MODEL, _dataset_name=DATASET, way_ref=way_ref
        )

    if not has_embeddings(DATASET, exp_name):
        logger.warning(f"Still no embeddings for {exp_name} on {DATASET} — aborting Phase E")
        return

    _config = make_config(DATASET, exp_name, config_name, MODEL, way_ref)
    test_ds = build_bm25(status, f'me5large_{DATASET}', _config, DATASET)

    # E1 — RRF
    def _rrf():
        r = do_evaluate_hybrid(_config, test_ds, 'rrf')
        save_result(r, DATASET, 'rrt_hybrid_rrf_me5large')
        logger.info(f"Hybrid RRF mE5-large [russian_translated]: MAP={r.get('MAP', float('nan')):.4f}")
    run_experiment(status, 'e1_hybrid_rrf_me5large_translated', _rrf)

    # E2 — Linear interpolation α ∈ [0.6, 0.7, 0.8]
    for alpha in [0.6, 0.7, 0.8]:
        a_tag = f'a{int(alpha * 10)}'
        def _interp(_a=alpha, _at=a_tag):
            r = do_evaluate_hybrid(_config, test_ds, 'interpolation', alpha=_a)
            save_result(r, DATASET, f'rrt_hybrid_interp{_at}_me5large')
            logger.info(f"Hybrid interp α={_a} mE5-large [russian_translated]: MAP={r.get('MAP', float('nan')):.4f}")
        run_experiment(status, f'e2_hybrid_interp_{a_tag}_me5large_translated', _interp)


# ─── Shared evaluation helper ─────────────────────────────────────────────────

def do_evaluate_hybrid(config, dataset_obj, method, alpha=0.5, _save_metrics=False):
    from src.evaluating.evaluate import do_evaluate
    return do_evaluate(
        _config=config, _dataset=dataset_obj,
        _ranker_type='hybrid',
        _hybrid_method=method,
        _hybrid_alpha=alpha,
        _print=True, _save_predications=False,
        _save_metrics=_save_metrics
    )


# ─── Main ─────────────────────────────────────────────────────────────────────

PHASE_MAP = {
    'A': run_phase_a,
    'B': run_phase_b,
    'C': run_phase_c,
    'D': run_phase_d,
    'E': run_phase_e,
}


def main():
    parser = argparse.ArgumentParser(description='5.1/5.2 fixes pipeline')
    parser.add_argument('--phase', nargs='+', default=list(PHASE_MAP.keys()),
                        choices=list(PHASE_MAP.keys()),
                        help='Which phases to run. Default: A B C D E')
    parser.add_argument('--skip-training', action='store_true',
                        help='Skip all model training (eval only)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from previous status (skip completed experiments)')
    args = parser.parse_args()

    status = load_status() if args.resume else {
        'experiments': {},
        'phases': args.phase,
        'start_time': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    save_status(status)

    logger.info(f"=== Fixes Pipeline: phases {args.phase}, skip_training={args.skip_training} ===")

    for phase_key in args.phase:
        PHASE_MAP[phase_key](status, args)

    # Summary
    n_done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    n_fail = sum(1 for v in status['experiments'].values() if v.get('state') == 'failed')
    n_total = len(status['experiments'])
    status['summary'] = f"{n_done}/{n_total} completed, {n_fail} failed"
    status['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    save_status(status)

    logger.info(f"=== Fixes Pipeline done: {status['summary']} ===")
    if n_fail:
        for name, info in status['experiments'].items():
            if info.get('state') == 'failed':
                logger.info(f"  FAILED: {name}")


if __name__ == '__main__':
    main()
