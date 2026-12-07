"""
One-time script to translate Cyrillic text in the Russian corpus to English.

Single process (default, auto-merges at the end):
    python pipeline/translate_russian.py
    python pipeline/translate_russian.py --batch-size 64

Multi-shard — run N processes in parallel, then merge:
    python pipeline/translate_russian.py --num-shards 3 --shard-id 0 &
    python pipeline/translate_russian.py --num-shards 3 --shard-id 1 &
    python pipeline/translate_russian.py --num-shards 3 --shard-id 2 &
    wait
    python pipeline/translate_russian.py --merge --num-shards 3

Each shard resumes automatically if interrupted — just re-run the same command.
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent) + '/'
sys.path.insert(0, PROJECT_ROOT)

CYRILLIC_RE = re.compile(r'[а-яёА-ЯЁ]')


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def is_cyrillic(text):
    return bool(text) and bool(CYRILLIC_RE.search(text))


def load_json(path, default=None):
    if os.path.exists(path):
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {} if default is None else default


def atomic_save_json(path, data):
    """Write JSON atomically: write to .tmp then os.replace (crash-safe)."""
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def get_shard_ids(all_ids, shard_id, num_shards):
    """Stable deterministic partition: sort all IDs, assign every num_shards-th to this shard."""
    return [pid for i, pid in enumerate(sorted(all_ids)) if i % num_shards == shard_id]


def shard_dir(dst_folder, shard_id, num_shards):
    return os.path.join(dst_folder, f'.shard_{shard_id}_of_{num_shards}', '')


# ---------------------------------------------------------------------------
# Translation helpers
# ---------------------------------------------------------------------------

def build_translator(device):
    from transformers import pipeline as hf_pipeline
    return hf_pipeline(
        "translation",
        model="facebook/nllb-200-distilled-600M",
        src_lang="rus_Cyrl",
        tgt_lang="eng_Latn",
        device=device,
        max_length=512,
    )


def translate_batch(translator, texts):
    """Send a pre-sized list of texts to the translator, return translated strings."""
    if not texts:
        return []
    out = translator(texts, max_length=512)
    return [t['translation_text'] for t in out]


def apply_translation(all_texts, needs_tr, translated):
    """Reconstruct full list: translated where needed, original otherwise."""
    tr_iter = iter(translated)
    return [next(tr_iter) if flag else orig for orig, flag in zip(all_texts, needs_tr)]


# ---------------------------------------------------------------------------
# Per-shard translation
# ---------------------------------------------------------------------------

def run_shard(src_folder, dst_folder, shard_id, num_shards, translator, batch_size):
    sdir = shard_dir(dst_folder, shard_id, num_shards)
    os.makedirs(sdir, exist_ok=True)

    prefix = f"[shard {shard_id}/{num_shards}]"
    checkpoint_path = sdir + 'checkpoint.json'
    checkpoint = load_json(checkpoint_path, {'papers': {}, 'bibrefs': {}})

    # ---- Papers ----
    print(f"\n{prefix} Loading papers.json...")
    papers_src = load_json(src_folder + 'papers.json')
    print(f"{prefix} {len(papers_src)} papers total")

    shard_pids = get_shard_ids(list(papers_src.keys()), shard_id, num_shards)
    to_translate = [
        pid for pid in shard_pids
        if pid not in checkpoint['papers']
        and is_cyrillic((papers_src[pid].get('title') or '') + ' ' + (papers_src[pid].get('abstract') or ''))
    ]

    papers_out_path = sdir + 'papers.json'
    papers_out = load_json(papers_out_path)  # previously translated entries for this shard

    n_done_before = len(checkpoint['papers'])
    total_p = len(to_translate)
    print(f"{prefix} papers in shard: {len(shard_pids)}, to translate: {total_p}, already done: {n_done_before}")

    for i in range(0, total_p, batch_size):
        chunk_pids = to_translate[i:i + batch_size]

        titles    = [papers_src[pid].get('title') or ''    for pid in chunk_pids]
        abstracts = [papers_src[pid].get('abstract') or '' for pid in chunk_pids]

        all_texts = titles + abstracts
        needs_tr  = [is_cyrillic(t) for t in all_texts]
        translated = translate_batch(translator, [t for t, f in zip(all_texts, needs_tr) if f])
        translated_all = apply_translation(all_texts, needs_tr, translated)

        tr_titles    = translated_all[:len(chunk_pids)]
        tr_abstracts = translated_all[len(chunk_pids):]

        for pid, title, abstract in zip(chunk_pids, tr_titles, tr_abstracts):
            paper = dict(papers_src[pid])
            paper['title']    = title
            paper['abstract'] = abstract
            papers_out[pid]   = paper
            checkpoint['papers'][pid] = True

        atomic_save_json(papers_out_path,   papers_out)
        atomic_save_json(checkpoint_path,   checkpoint)
        print(f"{prefix} papers: {min(i + batch_size, total_p)}/{total_p}")

    del papers_src
    del papers_out

    # ---- Bibrefs ----
    bibref_src_path = src_folder + 'bibref2info.json'
    if not os.path.exists(bibref_src_path):
        print(f"{prefix} WARNING: bibref2info.json not found, skipping")
        return

    print(f"\n{prefix} Loading bibref2info.json...")
    bibrefs_src = load_json(bibref_src_path)
    print(f"{prefix} {len(bibrefs_src)} bibrefs total")

    shard_bids = get_shard_ids(list(bibrefs_src.keys()), shard_id, num_shards)
    to_translate_b = [
        bid for bid in shard_bids
        if bid not in checkpoint['bibrefs']
        and is_cyrillic(bibrefs_src[bid].get('title') or '')
    ]

    bibrefs_out_path = sdir + 'bibref2info.json'
    bibrefs_out = load_json(bibrefs_out_path)

    total_b = len(to_translate_b)
    print(f"{prefix} bibrefs in shard: {len(shard_bids)}, to translate: {total_b}, "
          f"already done: {len(checkpoint['bibrefs'])}")

    for i in range(0, total_b, batch_size):
        chunk_bids = to_translate_b[i:i + batch_size]

        titles   = [bibrefs_src[bid].get('title') or '' for bid in chunk_bids]
        needs_tr = [is_cyrillic(t) for t in titles]
        translated = translate_batch(translator, [t for t, f in zip(titles, needs_tr) if f])
        tr_titles  = apply_translation(titles, needs_tr, translated)

        for bid, title in zip(chunk_bids, tr_titles):
            bibref = dict(bibrefs_src[bid])
            bibref['title']  = title
            bibrefs_out[bid] = bibref
            checkpoint['bibrefs'][bid] = True

        atomic_save_json(bibrefs_out_path, bibrefs_out)
        atomic_save_json(checkpoint_path,  checkpoint)
        print(f"{prefix} bibrefs: {min(i + batch_size, total_b)}/{total_b}")

    del bibrefs_src
    del bibrefs_out


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def merge_shards(src_folder, dst_folder, num_shards):
    print(f"\nMerging {num_shards} shard(s) -> {dst_folder}")
    os.makedirs(dst_folder, exist_ok=True)

    # Print shard progress summary
    for shard_id in range(num_shards):
        sdir = shard_dir(dst_folder, shard_id, num_shards)
        cp = load_json(sdir + 'checkpoint.json', {})
        print(f"  shard {shard_id}: {len(cp.get('papers', {}))} papers, "
              f"{len(cp.get('bibrefs', {}))} bibrefs done")

    # Papers
    print("\nMerging papers.json...")
    merged_papers = load_json(src_folder + 'papers.json')
    n_translated = 0
    for shard_id in range(num_shards):
        sdir = shard_dir(dst_folder, shard_id, num_shards)
        shard_papers = load_json(sdir + 'papers.json')
        merged_papers.update(shard_papers)
        n_translated += len(shard_papers)
        print(f"  shard {shard_id}: {len(shard_papers)} translated papers")
    print(f"  total translated: {n_translated} / {len(merged_papers)}")
    atomic_save_json(dst_folder + 'papers.json', merged_papers)
    print(f"  saved papers.json")
    del merged_papers

    # Bibrefs
    bibref_src = src_folder + 'bibref2info.json'
    if not os.path.exists(bibref_src):
        print("  WARNING: bibref2info.json not found in source, skipping")
        return

    print("\nMerging bibref2info.json...")
    merged_bibrefs = load_json(bibref_src)
    n_translated = 0
    for shard_id in range(num_shards):
        sdir = shard_dir(dst_folder, shard_id, num_shards)
        shard_bibrefs = load_json(sdir + 'bibref2info.json')
        merged_bibrefs.update(shard_bibrefs)
        n_translated += len(shard_bibrefs)
        print(f"  shard {shard_id}: {len(shard_bibrefs)} translated bibrefs")
    print(f"  total translated: {n_translated} / {len(merged_bibrefs)}")
    atomic_save_json(dst_folder + 'bibref2info.json', merged_bibrefs)
    print(f"  saved bibref2info.json")

    print("\nMerge complete!")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description='Translate Russian corpus to English')
    parser.add_argument('--num-shards',  type=int, default=1,  help='Total number of shards (default: 1)')
    parser.add_argument('--shard-id',    type=int, default=0,  help='Index of this shard, 0-based (default: 0)')
    parser.add_argument('--merge',       action='store_true',   help='Merge completed shard outputs into final files')
    parser.add_argument('--batch-size',  type=int, default=32,  help='Translation batch size (default: 32)')
    parser.add_argument('--device',      type=int, default=0,   help='GPU device index, -1 for CPU (default: 0)')
    args = parser.parse_args()

    src_folder = PROJECT_ROOT + 'data/russian/'
    dst_folder = PROJECT_ROOT + 'data/russian_translated/'
    os.makedirs(dst_folder, exist_ok=True)

    if args.merge:
        merge_shards(src_folder, dst_folder, args.num_shards)
        return

    if args.shard_id >= args.num_shards:
        print(f"ERROR: --shard-id {args.shard_id} must be < --num-shards {args.num_shards}")
        sys.exit(1)

    print(f"Loading translation model (shard {args.shard_id}/{args.num_shards}, "
          f"batch_size={args.batch_size}, device={args.device})...")
    t0 = time.time()
    translator = build_translator(args.device)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    run_shard(src_folder, dst_folder, args.shard_id, args.num_shards, translator, args.batch_size)

    if args.num_shards == 1:
        # Single process: auto-merge immediately
        merge_shards(src_folder, dst_folder, 1)
        print(f"\nTranslation complete! Output: {dst_folder}")
    else:
        print(f"\nShard {args.shard_id} complete.")
        print(f"When all {args.num_shards} shards are done, run:")
        print(f"  python pipeline/translate_russian.py --merge --num-shards {args.num_shards}")


if __name__ == '__main__':
    main()
