"""
Methodology-focused pipeline for the thesis follow-up experiments.

Goals:
  1. Re-run mE5-base on russian_translated as a clean baseline without
     conflicting with existing experiment folders.
  2. Run a symmetric mE5-base loss-study block on russian_translated
     (same loss/way_ref/lr matrix that exists for russian).
  3. Evaluate a more methodologically correct russian hybrid:
     native neural retriever + BM25 built on russian_translated.

Default phases:
  - references: translated BM25, translated mE5-base static baseline,
                native mE5-base InfoNCE avg reference run
  - translated_loss: 8 translated mE5-base loss-study experiments
  - cross_hybrid: RRF + interpolation alpha-grid on russian with
                  translated BM25 and native mE5-base InfoNCE avg

Outputs:
  - pipeline/results/status_methodology_pipeline.json
  - pipeline/results/methodology_pipeline_results.csv
  - refreshed pipeline/results/comparison_russian*.{json,md}

Important note:
  The upstream codebase uses shared root split files in data/train.json,
  data/val.json, data/test.json for both russian and russian_translated.
  If those root splits currently point to another corpus (for example math),
  this pipeline automatically restores the canonical russian split trio from
  git history, runs the experiments, and then restores the original root files.
"""

import argparse
import csv
import gc
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent) + '/'
sys.path.insert(0, PROJECT_ROOT)

from src.utils.constants import data_folder, default_K_list, experiments_folder, scripts_folder
from src.utils.helper import (
    Dict2Class,
    create_folders,
    ensure_dir_exists,
    get_direct_lm_name_and_path,
    prepare_config,
    prepare_logging,
)
from pipeline.collect_results import collect_results

logger = logging.getLogger('methodology_pipeline')

STATUS_PATH = PROJECT_ROOT + 'pipeline/results/status_methodology_pipeline.json'
CSV_PATH = PROJECT_ROOT + 'pipeline/results/methodology_pipeline_results.csv'
BACKUP_SPLITS_DIR = PROJECT_ROOT + 'pipeline/backup_data_methodology/'
CANONICAL_RUSSIAN_SPLITS_COMMIT = '0853b46'

TRANSLATED_BM25_EXP = 'method_rt_bm25'
TRANSLATED_STATIC_EXP = 'method_rt_me5base_no_static'
NATIVE_REFERENCE_EXP = 'method_ru_me5base_infonce_avg_lr2e5'

ALPHAS = [0.5, 0.6, 0.7, 0.8, 0.9]
LOSS_RUNS = [
    ('infonce', 'lr2e5', 2e-5),
    ('infonce', 'lr5e6', 5e-6),
    ('triplet', 'lr2e5', 2e-5),
    ('triplet', 'lr5e6', 5e-6),
]
WAY_REFS = [
    ('no', None),
    ('avg', 0.6),
]


def _translated_loss_experiments():
    experiments = []
    for loss_name, lr_tag, lr_value in LOSS_RUNS:
        for way_ref, ratio_ref in WAY_REFS:
            experiments.append({
                'phase': 'translated_loss',
                'type': 'train',
                'dataset': 'russian_translated',
                'name': f'method_rt_me5base_{loss_name}_{way_ref}_{lr_tag}',
                'model': 'me5-base',
                'way_ref': way_ref,
                'ratio_ref': ratio_ref,
                'config_name': f'loss_study_{loss_name}_{lr_tag}',
                'loss': loss_name,
                'lr': lr_value,
                'notes': 'Symmetric translated mE5-base loss-study run',
            })
    return experiments


def _cross_hybrid_experiments():
    experiments = [{
        'phase': 'cross_hybrid',
        'type': 'cross_hybrid',
        'dataset': 'russian',
        'name': 'method_ru_crosshybrid_tbm25_rrf_me5base_infonce_avg',
        'method': 'rrf',
        'alpha': None,
        'neural_dataset': 'russian',
        'neural_exp': NATIVE_REFERENCE_EXP,
        'bm25_dataset': 'russian_translated',
        'bm25_exp': TRANSLATED_BM25_EXP,
        'notes': 'Cross-view hybrid: native neural + translated BM25',
    }]
    for alpha in ALPHAS:
        experiments.append({
            'phase': 'cross_hybrid',
            'type': 'cross_hybrid',
            'dataset': 'russian',
            'name': f'method_ru_crosshybrid_tbm25_interp_a{int(alpha * 10)}_me5base_infonce_avg',
            'method': 'interpolation',
            'alpha': alpha,
            'neural_dataset': 'russian',
            'neural_exp': NATIVE_REFERENCE_EXP,
            'bm25_dataset': 'russian_translated',
            'bm25_exp': TRANSLATED_BM25_EXP,
            'notes': 'Cross-view hybrid: native neural + translated BM25',
        })
    return experiments


EXPERIMENTS = [
    {
        'phase': 'references',
        'type': 'bm25',
        'dataset': 'russian_translated',
        'name': TRANSLATED_BM25_EXP,
        'max_num_ref': 50,
        'notes': 'Translated BM25 index for cross-hybrid and baseline checks',
    },
    {
        'phase': 'references',
        'type': 'direct_plm',
        'dataset': 'russian_translated',
        'name': TRANSLATED_STATIC_EXP,
        'model': 'me5-base',
        'way_ref': 'no',
        'ratio_ref': None,
        'notes': 'mE5-base translated baseline without fine-tuning',
    },
    {
        'phase': 'references',
        'type': 'train',
        'dataset': 'russian',
        'name': NATIVE_REFERENCE_EXP,
        'model': 'me5-base',
        'way_ref': 'avg',
        'ratio_ref': 0.6,
        'config_name': 'loss_study_infonce_lr2e5',
        'loss': 'infonce',
        'lr': 2e-5,
        'notes': 'Native reference run for the corrected hybrid',
    },
    *_translated_loss_experiments(),
    *_cross_hybrid_experiments(),
]

TOTAL_EXPERIMENTS = len(EXPERIMENTS)
EXPERIMENTS_BY_NAME = {exp['name']: exp for exp in EXPERIMENTS}


def _atomic_save(path, payload):
    tmp = path + '.tmp'
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def load_status(fresh=False):
    if not fresh and os.path.exists(STATUS_PATH):
        with open(STATUS_PATH, encoding='utf-8') as f:
            return json.load(f)
    return {
        'pipeline': 'methodology_pipeline',
        'start_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'end_time': None,
        '_total': TOTAL_EXPERIMENTS,
        'experiments': {},
        'best': {},
        'summary': '',
    }


def save_status(status):
    completed = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    failed = sum(1 for v in status['experiments'].values() if v.get('state') == 'failed')
    status['summary'] = f'{completed}/{TOTAL_EXPERIMENTS} completed, {failed} failed'
    _atomic_save(STATUS_PATH, status)


def metrics_path(dataset, exp_name):
    return os.path.join(experiments_folder, dataset, exp_name, 'results', 'metrics_test.json')


def experiment_path(dataset, exp_name):
    return os.path.join(experiments_folder, dataset, exp_name)


def result_exists(dataset, exp_name):
    return os.path.exists(metrics_path(dataset, exp_name))


def _metric_value(metrics, key, k=None):
    value = metrics.get(key)
    if isinstance(value, dict) and k is not None:
        return value.get(str(k), value.get(k))
    return value


def load_metrics(dataset, exp_name):
    path = metrics_path(dataset, exp_name)
    if not os.path.exists(path):
        return None
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _load_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _load_git_file(commit, path):
    try:
        return subprocess.check_output(
            ['git', 'show', f'{commit}:{path}'],
            cwd=PROJECT_ROOT,
            text=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f'Failed to load {path} from git commit {commit}'
        ) from exc


def _root_split_paths():
    return {
        split: os.path.join(data_folder, f'{split}.json')
        for split in ('train', 'val', 'test')
    }


def _validate_split_against_corpus(split_name, samples, corpus_ids):
    for sample in samples:
        sample_id = sample['id']
        if sample_id not in corpus_ids:
            return (
                False,
                f'{split_name}.json contains query id {sample_id} '
                f'that is missing from the active corpus'
            )
        for pos_id in sample.get('positive_ids', []):
            if pos_id not in corpus_ids:
                return (
                    False,
                    f'{split_name}.json contains positive id {pos_id} '
                    f'that is missing from the active corpus'
                )
        for neg_id in sample.get('prefetched_ids', []):
            if neg_id not in corpus_ids:
                return (
                    False,
                    f'{split_name}.json contains prefetched id {neg_id} '
                    f'that is missing from the active corpus'
                )
    return True, None


def validate_root_splits_for_dataset(dataset):
    papers_path = os.path.join(data_folder, dataset, 'papers.json')
    if not os.path.exists(papers_path):
        raise FileNotFoundError(f'Corpus not found for dataset={dataset}: {papers_path}')

    corpus_ids = set(_load_json(papers_path).keys())
    for split_name, split_path in _root_split_paths().items():
        if not os.path.exists(split_path):
            return False, f'Missing root split file: {split_path}'
        samples = _load_json(split_path)
        ok, reason = _validate_split_against_corpus(split_name, samples, corpus_ids)
        if not ok:
            return False, reason
    return True, None


def validate_active_root_splits():
    # russian and russian_translated share ids, so validating against russian is enough.
    return validate_root_splits_for_dataset('russian')


def swap_root_splits_from(src_dir):
    src_dir = os.path.abspath(src_dir)
    os.makedirs(BACKUP_SPLITS_DIR, exist_ok=True)
    for split_name, dst_path in _root_split_paths().items():
        src_path = os.path.join(src_dir, f'{split_name}.json')
        if not os.path.exists(src_path):
            raise FileNotFoundError(
                f'Split source is incomplete: expected {src_path}'
            )
        backup_path = os.path.join(BACKUP_SPLITS_DIR, f'{split_name}.json')
        if os.path.exists(dst_path) and not os.path.exists(backup_path):
            shutil.copy2(dst_path, backup_path)
        shutil.copy2(src_path, dst_path)
    logger.info('Swapped root data splits from %s', src_dir)


def swap_root_splits_from_git_commit(commit):
    os.makedirs(BACKUP_SPLITS_DIR, exist_ok=True)
    for split_name, dst_path in _root_split_paths().items():
        backup_path = os.path.join(BACKUP_SPLITS_DIR, f'{split_name}.json')
        if os.path.exists(dst_path) and not os.path.exists(backup_path):
            shutil.copy2(dst_path, backup_path)
        raw_text = _load_git_file(commit, f'data/{split_name}.json')
        with open(dst_path, 'w', encoding='utf-8') as f:
            f.write(raw_text)
    logger.info(
        'Swapped root data splits from git commit %s (canonical russian splits)',
        commit,
    )


def restore_root_splits():
    restored = False
    for split_name, dst_path in _root_split_paths().items():
        backup_path = os.path.join(BACKUP_SPLITS_DIR, f'{split_name}.json')
        if os.path.exists(backup_path):
            shutil.copy2(backup_path, dst_path)
            os.remove(backup_path)
            restored = True
    if restored:
        logger.info('Restored original root data splits from %s', BACKUP_SPLITS_DIR)


def ensure_compatible_root_splits(splits_src=None):
    ok, reason = validate_active_root_splits()
    if ok:
        logger.info('Root data splits are compatible with russian/russian_translated')
        return False

    logger.warning('Root data splits are incompatible: %s', reason)
    if splits_src:
        swap_root_splits_from(splits_src)
    else:
        swap_root_splits_from_git_commit(CANONICAL_RUSSIAN_SPLITS_COMMIT)
    ok, reason = validate_active_root_splits()
    if not ok:
        raise RuntimeError(
            'Tried to restore russian root splits automatically, but the resulting '
            f'files are still incompatible: {reason}'
        )
    if splits_src:
        logger.info('Validated root data splits after swap from %s', os.path.abspath(splits_src))
    else:
        logger.info(
            'Validated root data splits after automatic restore from git commit %s',
            CANONICAL_RUSSIAN_SPLITS_COMMIT,
        )
    return True


def _csv_rows(status):
    rows = []
    for exp in EXPERIMENTS:
        current = status['experiments'].get(exp['name'], {})
        metrics = load_metrics(exp['dataset'], exp['name'])
        rows.append({
            'phase': exp['phase'],
            'dataset': exp['dataset'],
            'experiment_name': exp['name'],
            'experiment_type': exp['type'],
            'status': current.get('state', 'pending'),
            'elapsed_sec': current.get('elapsed_sec'),
            'model': exp.get('model'),
            'way_ref': exp.get('way_ref'),
            'loss': exp.get('loss'),
            'lr': exp.get('lr'),
            'method': exp.get('method'),
            'alpha': exp.get('alpha'),
            'neural_dataset': exp.get('neural_dataset'),
            'neural_exp': exp.get('neural_exp'),
            'bm25_dataset': exp.get('bm25_dataset'),
            'bm25_exp': exp.get('bm25_exp'),
            'metrics_path': metrics_path(exp['dataset'], exp['name']),
            'map': _metric_value(metrics, 'map') if metrics else None,
            'mrr': _metric_value(metrics, 'mrr') if metrics else None,
            'ndcg_at_10': _metric_value(metrics, 'ndcg', 10) if metrics else None,
            'recall_at_10': _metric_value(metrics, 'recall', 10) if metrics else None,
            'recall_at_20': _metric_value(metrics, 'recall', 20) if metrics else None,
            'precision_at_10': _metric_value(metrics, 'precision', 10) if metrics else None,
            'notes': exp.get('notes'),
        })
    return rows


def write_results_csv(status):
    rows = _csv_rows(status)
    ensure_dir_exists(CSV_PATH)
    fieldnames = [
        'phase',
        'dataset',
        'experiment_name',
        'experiment_type',
        'status',
        'elapsed_sec',
        'model',
        'way_ref',
        'loss',
        'lr',
        'method',
        'alpha',
        'neural_dataset',
        'neural_exp',
        'bm25_dataset',
        'bm25_exp',
        'metrics_path',
        'map',
        'mrr',
        'ndcg_at_10',
        'recall_at_10',
        'recall_at_20',
        'precision_at_10',
        'notes',
    ]
    with open(CSV_PATH, 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def update_best(status):
    translated_candidates = [
        exp['name'] for exp in EXPERIMENTS
        if exp['phase'] == 'translated_loss'
    ]
    translated_best = None
    for name in translated_candidates:
        metrics = load_metrics('russian_translated', name)
        if not metrics:
            continue
        value = float(metrics['map'])
        if translated_best is None or value > translated_best['map']:
            translated_best = {'exp': name, 'map': value}
    if translated_best:
        status['best']['translated_me5base'] = translated_best

    cross_candidates = [
        exp['name'] for exp in EXPERIMENTS
        if exp['phase'] == 'cross_hybrid'
    ]
    cross_best = None
    for name in cross_candidates:
        metrics = load_metrics('russian', name)
        if not metrics:
            continue
        value = float(metrics['map'])
        if cross_best is None or value > cross_best['map']:
            cross_best = {'exp': name, 'map': value}
    if cross_best:
        status['best']['cross_hybrid'] = cross_best


def _mark_completed_from_existing(status, exp):
    status['experiments'][exp['name']] = {
        'state': 'completed',
        'elapsed_sec': status['experiments'].get(exp['name'], {}).get('elapsed_sec'),
        'reused_existing': True,
        'phase': exp['phase'],
        'dataset': exp['dataset'],
    }
    update_best(status)
    save_status(status)
    write_results_csv(status)


def _mark_running(status, exp):
    status['experiments'][exp['name']] = {
        'state': 'running',
        'elapsed_sec': None,
        'phase': exp['phase'],
        'dataset': exp['dataset'],
    }
    save_status(status)
    write_results_csv(status)
    return time.time()


def _mark_finished(status, exp, t0, exc=None):
    entry = {
        'state': 'completed' if exc is None else 'failed',
        'elapsed_sec': round(time.time() - t0, 1),
        'phase': exp['phase'],
        'dataset': exp['dataset'],
    }
    if exc is not None:
        entry['error'] = f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}'
    status['experiments'][exp['name']] = entry
    update_best(status)
    save_status(status)
    write_results_csv(status)


def reset_experiment_artifacts(dataset, exp_name):
    exp_path = experiment_path(dataset, exp_name)
    if os.path.exists(exp_path):
        shutil.rmtree(exp_path)
        logger.info('Removed stale experiment directory: %s', exp_path)


def maybe_reset_train_experiment(status, exp, force=False):
    if exp['type'] != 'train':
        return

    prev = status['experiments'].get(exp['name'], {})
    exp_path = experiment_path(exp['dataset'], exp['name'])
    has_partial_artifacts = os.path.exists(exp_path) and not result_exists(exp['dataset'], exp['name'])
    should_reset = force or prev.get('state') in {'failed', 'running'} or has_partial_artifacts
    if should_reset:
        reset_experiment_artifacts(exp['dataset'], exp['name'])


def run_static_direct_plm(dataset, model_name, way_ref, exp_name, ratio_ref=None):
    from src.datautils.dataset import MCDataset
    from src.evaluating.evaluate import do_evaluate
    from src.modules.compute_papers_embedding import compute_paper_embeddings
    from src.modules.models import PLMEncoder

    config_path = scripts_folder + f'configs/{dataset}/example.config'
    config = prepare_config(config_path, dataset, exp_name)
    config['model'] = model_name
    config['dataset'] = dataset
    config['model_para']['way_ref'] = way_ref
    cfg = Dict2Class(config)
    model_para = Dict2Class(cfg.model_para)
    paths = Dict2Class(cfg.common_path)

    create_folders(cfg.common_path)
    prepare_logging(paths.log_folder)

    plm_name, plm_path = get_direct_lm_name_and_path(cfg)
    if not (plm_name and plm_path):
        raise ValueError(f'No PLM resolved for model={model_name}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PLMEncoder(
        plm_path=plm_path,
        embed_dim=model_para.embed_dim,
        max_length=model_para.max_seq_len,
        device=device,
        way_ref=model_para.way_ref,
        with_linear=model_para.with_linear,
        ratio_ref=ratio_ref,
        model_name=model_name,
    )
    model.eval()

    dataset_obj = MCDataset(
        name=cfg.dataset,
        split='test',
        paper_batch_size=cfg.paper_batch_size,
        config=cfg,
    )
    compute_paper_embeddings(_config=cfg, dataset=dataset_obj, _model=model)
    do_evaluate(_config=cfg, _dataset=dataset_obj, _save_predications=True, _print=True)


def train_one(dataset, model_name, config_name, way_ref, exp_name, ratio_ref=None):
    from src.training.run_training import run_one_experiment

    run_one_experiment(
        _model_name=model_name,
        _dataset_name=dataset,
        _config_name=config_name,
        _way_ref=way_ref,
        _experiment_name=exp_name,
        _ratio_ref=ratio_ref,
    )


def load_queries():
    with open(data_folder + 'test.json', encoding='utf-8') as f:
        return json.load(f)


def load_corpus(dataset):
    papers_path = data_folder + f'{dataset}/papers.json'
    bibref_path = data_folder + f'{dataset}/bibref2info.json'
    with open(papers_path, encoding='utf-8') as f:
        papers = json.load(f)
    with open(bibref_path, encoding='utf-8') as f:
        bibrefs = json.load(f)
    return papers, bibrefs


def build_cross_hybrid_rankers(neural_dataset, neural_exp, bm25_dataset, bm25_exp):
    from src.modules.rankers import BM25Ranker_whoosh, PLMRanker

    neural_path = os.path.join(
        experiments_folder, neural_dataset, neural_exp, 'embedding', 'paper_embedding.pkl'
    )
    if not os.path.exists(neural_path):
        raise FileNotFoundError(
            f'Neural embeddings not found: {neural_path}\n'
            f'Run the reference phase first.'
        )
    neural = PLMRanker(neural_path)

    papers, bibrefs = load_corpus(bm25_dataset)
    bm25_folder = os.path.join(experiments_folder, bm25_dataset, bm25_exp, 'embedding') + '/'
    if not os.path.exists(bm25_folder):
        raise FileNotFoundError(
            f'BM25 index folder not found: {bm25_folder}\n'
            f'Run the translated BM25 phase first.'
        )
    bm25 = BM25Ranker_whoosh(
        index_path=bm25_folder,
        corpus=papers,
        bibrefs=bibrefs,
        _max_num_ref=50,
    )
    return neural, bm25


def evaluate_hybrid(ranker, queries):
    from src.evaluating.metrics import calculate_metrics

    candidates_list = []
    positives_list = []
    for query in queries:
        qid = query['id']
        ranked_ids, _ = ranker.get_top_n(qid=qid, n=2000)
        if qid in ranked_ids:
            ranked_ids = [pid for pid in ranked_ids if pid != qid]
        candidates_list.append(ranked_ids)
        positives_list.append(query['positive_ids'])
    return calculate_metrics(
        _candidates_list=candidates_list,
        _positive_ids_list=positives_list,
        K_list=default_K_list,
    )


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


def save_hybrid_metrics(dataset, exp_name, metrics, extra=None):
    result_path = metrics_path(dataset, exp_name)
    ensure_dir_exists(result_path)
    payload = dict(metrics)
    if extra:
        payload['_meta'] = extra
    with open(result_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1, cls=NumpyEncoder)


def run_cross_hybrid(exp):
    from src.modules.hybrid_ranker import HybridRanker

    neural, bm25 = build_cross_hybrid_rankers(
        exp['neural_dataset'],
        exp['neural_exp'],
        exp['bm25_dataset'],
        exp['bm25_exp'],
    )
    if exp['method'] == 'rrf':
        ranker = HybridRanker(neural, bm25, method='rrf')
    else:
        ranker = HybridRanker(neural, bm25, method='interpolation', alpha=exp['alpha'])
    metrics = evaluate_hybrid(ranker, load_queries())
    save_hybrid_metrics(
        exp['dataset'],
        exp['name'],
        metrics,
        extra={
            'method': exp['method'],
            'alpha': exp['alpha'],
            'neural_dataset': exp['neural_dataset'],
            'neural_exp': exp['neural_exp'],
            'bm25_dataset': exp['bm25_dataset'],
            'bm25_exp': exp['bm25_exp'],
        },
    )


def run_experiment(status, exp, force=False):
    if not force and result_exists(exp['dataset'], exp['name']):
        logger.info(f"SKIP (existing metrics): {exp['name']}")
        _mark_completed_from_existing(status, exp)
        return True

    maybe_reset_train_experiment(status, exp, force=force)

    done = sum(1 for v in status['experiments'].values() if v.get('state') == 'completed')
    logger.info(f'[{done + 1}/{TOTAL_EXPERIMENTS}] START: {exp["name"]}')
    t0 = _mark_running(status, exp)

    try:
        if exp['type'] == 'bm25':
            from src.bm25 import evaluate_bm25

            evaluate_bm25(
                exp['dataset'],
                _max_num_ref=exp.get('max_num_ref', 50),
                _experiment_name=exp['name'],
            )
        elif exp['type'] == 'direct_plm':
            run_static_direct_plm(
                exp['dataset'],
                exp['model'],
                exp['way_ref'],
                exp['name'],
                ratio_ref=exp.get('ratio_ref'),
            )
        elif exp['type'] == 'train':
            train_one(
                exp['dataset'],
                exp['model'],
                exp['config_name'],
                exp['way_ref'],
                exp['name'],
                ratio_ref=exp.get('ratio_ref'),
            )
        elif exp['type'] == 'cross_hybrid':
            run_cross_hybrid(exp)
        else:
            raise ValueError(f'Unknown experiment type: {exp["type"]}')
        _mark_finished(status, exp, t0)
        return True
    except Exception as exc:
        _mark_finished(status, exp, t0, exc=exc)
        logger.error(f'FAILED: {exp["name"]}\n{traceback.format_exc()}')
        return False
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def selected_experiments(phases):
    phase_set = set(phases)
    return [exp for exp in EXPERIMENTS if exp['phase'] in phase_set]


def refresh_global_summaries():
    collect_results('russian')
    collect_results('russian_translated')


def main():
    parser = argparse.ArgumentParser(
        description='Methodology-focused experiment pipeline',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--phases',
        nargs='+',
        default=['references', 'translated_loss', 'cross_hybrid'],
        choices=['references', 'translated_loss', 'cross_hybrid'],
        help='Which pipeline phases to run',
    )
    parser.add_argument(
        '--force',
        action='store_true',
        help='Re-run experiments even if metrics already exist',
    )
    parser.add_argument(
        '--fresh',
        action='store_true',
        help='Reset only the status tracking file before running',
    )
    parser.add_argument(
        '--splits-src',
        type=str,
        default=None,
        help=(
            'Optional folder containing train.json, val.json, test.json for '
            'the russian/russian_translated split family. If the current root '
            'data/ splits are incompatible, the pipeline will first try to '
            'restore canonical russian splits from git history; this flag is '
            'only a manual override source.'
        ),
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        datefmt='%H:%M:%S',
    )

    swapped_root_splits = False
    try:
        swapped_root_splits = ensure_compatible_root_splits(args.splits_src)

        status = load_status(fresh=args.fresh)
        status['_total'] = TOTAL_EXPERIMENTS
        save_status(status)
        write_results_csv(status)

        logger.info(
            '=== Methodology pipeline: phases=%s force=%s fresh=%s splits_src=%s ===',
            args.phases, args.force, args.fresh, args.splits_src,
        )

        experiments_to_run = selected_experiments(args.phases)
        for exp in experiments_to_run:
            run_experiment(status, exp, force=args.force)

        status['end_time'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        update_best(status)
        save_status(status)
        write_results_csv(status)
        refresh_global_summaries()

        logger.info('Done. %s', status['summary'])
        logger.info('CSV summary written to %s', CSV_PATH)
    finally:
        if swapped_root_splits:
            restore_root_splits()


if __name__ == '__main__':
    main()
