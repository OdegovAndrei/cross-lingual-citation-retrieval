"""
Collect experiment metrics and produce comparison tables.

Scans experiments/{dataset}/*/results/metrics_test.json and builds
a JSON summary and markdown comparison table.
"""
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent) + '/'
sys.path.insert(0, PROJECT_ROOT)


# Display name mapping for experiments
EXPERIMENT_DISPLAY_NAMES = {
    'whoosh': 'BM25',
    # Russian (ruBERT)
    'rubert_no_static': 'ruBERT (no, static)',
    'rubert_concat_static': 'ruBERT (concat, static)',
    'rubert_avg_static': 'ruBERT (avg, static)',
    'rubert_avg_ratio6_static': 'ruBERT (avg, r=0.6, static)',
    'rubert_atten_static': 'ruBERT (atten, static)',
    'rubert_atten_ratio6_static': 'ruBERT (atten, r=0.6, static)',
    'rubert_avg_finetuned': 'ruBERT (avg, r=0.6, finetune)',
    'rubert_atten_finetuned': 'ruBERT (atten, r=0.6, finetune)',
    # English base (SciNCL)
    'scincl_no_static': 'SciNCL (no, static)',
    'scincl_concat_static': 'SciNCL (concat, static)',
    'scincl_avg_static': 'SciNCL (avg, static)',
    'scincl_avg_ratio6_static': 'SciNCL (avg, r=0.6, static)',
    'scincl_atten_static': 'SciNCL (atten, static)',
    'scincl_atten_ratio6_static': 'SciNCL (atten, r=0.6, static)',
    'scincl_avg_finetuned': 'SciNCL (avg, r=0.6, finetune)',
    'scincl_atten_finetuned': 'SciNCL (atten, r=0.6, finetune)',
}

# Ordered list for table rows
EXPERIMENT_ORDER = [
    'whoosh',
    'rubert_no_static',
    'rubert_concat_static',
    'rubert_avg_static',
    'rubert_avg_ratio6_static',
    'rubert_atten_static',
    'rubert_atten_ratio6_static',
    'rubert_avg_finetuned',
    'rubert_atten_finetuned',
    'scincl_no_static',
    'scincl_concat_static',
    'scincl_avg_static',
    'scincl_avg_ratio6_static',
    'scincl_atten_static',
    'scincl_atten_ratio6_static',
    'scincl_avg_finetuned',
    'scincl_atten_finetuned',
]


def get_metric_value(metrics, key, k=None):
    """Extract a metric value, handling both dict-by-K and scalar formats."""
    val = metrics.get(key)
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, dict) and k is not None:
        return val.get(str(k), val.get(k))
    if isinstance(val, list) and k is not None:
        # Some formats use list indexed by position in K_list
        return None
    return val


def collect_results(dataset_name, output_dir=None):
    if output_dir is None:
        output_dir = PROJECT_ROOT + 'pipeline/results/'
    os.makedirs(output_dir, exist_ok=True)

    experiments_dir = PROJECT_ROOT + f'experiments/{dataset_name}/'
    if not os.path.exists(experiments_dir):
        print(f"No experiments directory found: {experiments_dir}")
        return {}

    results = {}
    for exp_name in sorted(os.listdir(experiments_dir)):
        metrics_path = os.path.join(experiments_dir, exp_name, 'results', 'metrics_test.json')
        if not os.path.exists(metrics_path):
            continue
        with open(metrics_path, 'r', encoding='utf-8') as f:
            metrics = json.load(f)
        results[exp_name] = metrics

    if not results:
        print(f"No metrics_test.json found in {experiments_dir}")
        return {}

    # Build summary
    summary = {}
    for exp_name, metrics in results.items():
        row = {
            'map': get_metric_value(metrics, 'map'),
            'mrr': get_metric_value(metrics, 'mrr'),
            'ndcg': get_metric_value(metrics, 'ndcg', k=10),
            'recall@1': get_metric_value(metrics, 'recall', k=1),
            'recall@5': get_metric_value(metrics, 'recall', k=5),
            'recall@10': get_metric_value(metrics, 'recall', k=10),
            'recall@20': get_metric_value(metrics, 'recall', k=20),
            'precision@10': get_metric_value(metrics, 'precision', k=10),
            'f1@10': get_metric_value(metrics, 'f1', k=10),
        }
        summary[exp_name] = row

    # Save JSON
    json_path = output_dir + f'comparison_{dataset_name}.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved JSON: {json_path}")

    # Build markdown table
    columns = [
        ('MAP', 'map'),
        ('MRR', 'mrr'),
        ('NDCG@10', 'ndcg'),
        ('R@1', 'recall@1'),
        ('R@5', 'recall@5'),
        ('R@10', 'recall@10'),
        ('R@20', 'recall@20'),
        ('P@10', 'precision@10'),
        ('F1@10', 'f1@10'),
    ]

    header = '| Approach' + ''.join(f' | {c[0]}' for c in columns) + ' |'
    separator = '|' + '---|' * (len(columns) + 1)

    rows = []
    # First add experiments in defined order
    for exp_name in EXPERIMENT_ORDER:
        if exp_name in summary:
            display = EXPERIMENT_DISPLAY_NAMES.get(exp_name, exp_name)
            row = f'| {display}'
            for _, key in columns:
                val = summary[exp_name].get(key)
                if val is not None:
                    row += f' | {val:.4f}'
                else:
                    row += ' | —'
            row += ' |'
            rows.append(row)

    # Then add any experiments not in the predefined order, sorted by MAP descending
    remaining = [e for e in summary.keys() if e not in EXPERIMENT_ORDER]
    remaining.sort(key=lambda e: summary[e].get('map') if summary[e].get('map') is not None else -1,
                   reverse=True)
    for exp_name in remaining:
        if exp_name not in EXPERIMENT_ORDER:
            display = EXPERIMENT_DISPLAY_NAMES.get(exp_name, exp_name)
            row = f'| {display}'
            for _, key in columns:
                val = summary[exp_name].get(key)
                if val is not None:
                    row += f' | {val:.4f}'
                else:
                    row += ' | —'
            row += ' |'
            rows.append(row)

    md_content = f'# Benchmark Results: {dataset_name}\n\n'
    md_content += header + '\n' + separator + '\n'
    md_content += '\n'.join(rows) + '\n'

    md_path = output_dir + f'comparison_{dataset_name}.md'
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write(md_content)
    print(f"Saved markdown: {md_path}")

    return summary


if __name__ == '__main__':
    ds = sys.argv[1] if len(sys.argv) > 1 else 'russian'
    collect_results(ds)
