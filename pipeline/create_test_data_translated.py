"""
Create a small test dataset from the translated Russian corpus.

Takes first N samples from train/val/test splits, collects all referenced paper IDs,
adds random papers for negatives, and writes a mini translated corpus.

Splits are read from data/ root (same as russian — shared paper IDs).
Corpus is read from data/russian_translated/.
"""
import json
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent) + '/'
sys.path.insert(0, PROJECT_ROOT)


def collect_paper_ids_from_samples(samples):
    """Collect all paper IDs referenced in samples (query ids + positive_ids)."""
    ids = set()
    for s in samples:
        ids.add(s['id'])
        for pid in s.get('positive_ids', []):
            ids.add(pid)
        for pid in s.get('prefetched_ids', []):
            ids.add(pid)
    return ids


def create_test_data_translated(n_samples=10, n_random_extra=200, seed=42):
    random.seed(seed)

    data_folder = PROJECT_ROOT + 'data/'
    translated_folder = data_folder + 'russian_translated/'
    output_corpus_folder = data_folder + 'russian_translated_test/'
    output_splits_folder = PROJECT_ROOT + 'pipeline/test_data_translated/'

    os.makedirs(output_corpus_folder, exist_ok=True)
    os.makedirs(output_splits_folder, exist_ok=True)

    # Load and slice splits from data/ root (same splits as russian)
    splits = {}
    for split_name in ['train', 'val', 'test']:
        path = data_folder + f'{split_name}.json'
        with open(path, 'r', encoding='utf-8') as f:
            all_samples = json.load(f)
        splits[split_name] = all_samples[:n_samples]
        print(f"  {split_name}: {len(splits[split_name])} samples (from {len(all_samples)})")

    # Collect all needed paper IDs
    needed_ids = set()
    for split_name, samples in splits.items():
        needed_ids |= collect_paper_ids_from_samples(samples)
    print(f"  Needed paper IDs from splits: {len(needed_ids)}")

    # Load papers from translated corpus
    papers_path = translated_folder + 'papers.json'
    if not os.path.exists(papers_path):
        sys.exit(f"papers.json not found at {papers_path}. Run pipeline/translate_russian.py first.")

    print(f"  Loading {papers_path} ...")
    with open(papers_path, 'r', encoding='utf-8') as f:
        all_papers = json.load(f)
    all_paper_ids = list(all_papers.keys())
    print(f"  Loaded {len(all_paper_ids)} papers total")

    found_papers = {pid: all_papers[pid] for pid in needed_ids if pid in all_papers}
    print(f"  Found {len(found_papers)}/{len(needed_ids)} needed papers")

    # Add random extra papers for negatives / BM25 corpus
    remaining_ids = [pid for pid in all_paper_ids if pid not in found_papers]
    n_extra = min(n_random_extra, len(remaining_ids))
    extra_ids = set(random.sample(remaining_ids, n_extra))
    found_papers.update({pid: all_papers[pid] for pid in extra_ids})
    print(f"  Added {n_extra} random extra papers for negatives")
    print(f"  Total papers collected: {len(found_papers)}")
    del all_papers

    # Collect all bibref IDs referenced by collected papers
    needed_bibrefs = set()
    for pid, paper in found_papers.items():
        for bref in paper.get('bib_refs', []):
            needed_bibrefs.add(bref)
    print(f"  Needed bibref IDs: {len(needed_bibrefs)}")

    # Load bibrefs from translated corpus
    bibref_path = translated_folder + 'bibref2info.json'
    found_bibrefs = {}
    if os.path.exists(bibref_path):
        print(f"  Loading {bibref_path}...")
        with open(bibref_path, 'r', encoding='utf-8') as f:
            all_bibrefs = json.load(f)
        found_bibrefs = {bid: all_bibrefs[bid] for bid in needed_bibrefs if bid in all_bibrefs}
        print(f"  Found {len(found_bibrefs)}/{len(needed_bibrefs)} bibrefs")
    else:
        print(f"  WARNING: bibref2info.json not found at {bibref_path}, skipping")

    # Filter samples to only include papers that exist in our corpus
    available_pids = set(found_papers.keys())
    for split_name in splits:
        filtered = []
        for s in splits[split_name]:
            if s['id'] not in available_pids:
                continue
            s['positive_ids'] = [pid for pid in s.get('positive_ids', []) if pid in available_pids]
            s['prefetched_ids'] = [pid for pid in s.get('prefetched_ids', []) if pid in available_pids]
            if s['positive_ids']:
                filtered.append(s)
        splits[split_name] = filtered

    # Write outputs
    print("  Writing output files...")

    with open(output_corpus_folder + 'papers.json', 'w', encoding='utf-8') as f:
        json.dump(found_papers, f, ensure_ascii=False)
    with open(output_corpus_folder + 'bibref2info.json', 'w', encoding='utf-8') as f:
        json.dump(found_bibrefs, f, ensure_ascii=False)

    for split_name, samples in splits.items():
        with open(output_splits_folder + f'{split_name}.json', 'w', encoding='utf-8') as f:
            json.dump(samples, f, ensure_ascii=False, indent=1)
        print(f"  Wrote {split_name}.json: {len(samples)} samples")

    print(f"  Corpus: {len(found_papers)} papers, {len(found_bibrefs)} bibrefs")
    print("  Done creating translated test data.")

    return output_corpus_folder, output_splits_folder


if __name__ == '__main__':
    create_test_data_translated()
