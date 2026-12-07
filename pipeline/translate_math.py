"""
One-time script to translate non-English text in the Math corpus to English.

Single process (default, auto-merges at the end):
    python pipeline/translate_math.py
    python pipeline/translate_math.py --batch-size 64

Multi-shard — run N processes in parallel, then merge:
    python pipeline/translate_math.py --num-shards 3 --shard-id 0 &
    python pipeline/translate_math.py --num-shards 3 --shard-id 1 &
    python pipeline/translate_math.py --num-shards 3 --shard-id 2 &
    wait
    python pipeline/translate_math.py --merge --num-shards 3

Each shard resumes automatically if interrupted — just re-run the same command.

Requires: pip install langdetect
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent) + '/'
sys.path.insert(0, PROJECT_ROOT)

# ISO 639-1 → NLLB BCP-47
LANG2NLLB = {
    'ru': 'rus_Cyrl',
    'uk': 'ukr_Cyrl',
    'bg': 'bul_Cyrl',
    'de': 'deu_Latn',
    'fr': 'fra_Latn',
    'it': 'ita_Latn',
    'es': 'spa_Latn',
    'pt': 'por_Latn',
    'lv': 'lvs_Latn',
    'pl': 'pol_Latn',
    'sv': 'swe_Latn',
    'fi': 'fin_Latn',
    'he': 'heb_Hebr',
    'hu': 'hun_Latn',
    'cs': 'ces_Latn',
    'nl': 'nld_Latn',
    'ca': 'cat_Latn',
    'sl': 'slv_Latn',
    'la': 'lat_Latn',
    'zh-cn': 'zho_Hans',
    'zh-tw': 'zho_Hant',
    'ko': 'kor_Hang',
    'ja': 'jpn_Jpan',
    'ar': 'arb_Arab',
}

MIN_DETECT_LEN = 15  # chars; shorter texts are not worth detecting


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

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
# Language detection
# ---------------------------------------------------------------------------

try:
    from langdetect import detect as _langdetect
    from langdetect import DetectorFactory
    DetectorFactory.seed = 0  # reproducibility
    _LANGDETECT_OK = True
except ImportError:
    _LANGDETECT_OK = False
    print("WARNING: langdetect not installed. Only Cyrillic (Russian) will be detected.")
    print("         Install with: pip install langdetect")


def detect_src_lang(text):
    """
    Returns NLLB src_lang code if text needs translation (non-English),
    or None if English / too short / unrecognised language.
    """
    if not text or len(text.strip()) < MIN_DETECT_LEN:
        return None
    if _LANGDETECT_OK:
        try:
            lang = _langdetect(text)
        except Exception:
            return None
        if lang == 'en':
            return None
        return LANG2NLLB.get(lang)
    else:
        import re
        return 'rus_Cyrl' if re.search(r'[а-яёА-ЯЁ]', text) else None


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def build_translator(device):
    import torch
    from transformers import AutoModelForSeq2SeqLM, NllbTokenizer

    model_name = "facebook/nllb-200-distilled-600M"
    tokenizer = NllbTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    dev = torch.device(f'cuda:{device}' if device >= 0 else 'cpu')
    model = model.to(dev).eval()
    return tokenizer, model, dev


def _translate_group(tokenizer, model, dev, texts, src_lang, max_length):
    """Translate a same-language list of texts → English."""
    import torch
    tokenizer.src_lang = src_lang
    tgt_id = tokenizer.lang_code_to_id["eng_Latn"]
    inputs = tokenizer(
        texts, return_tensors="pt", padding=True,
        truncation=True, max_length=max_length,
    )
    inputs = {k: v.to(dev) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, forced_bos_token_id=tgt_id, max_length=max_length)
    return tokenizer.batch_decode(out, skip_special_tokens=True)


def translate_batch(tokenizer, model, dev, texts, precomputed_langs=None, max_length=512):
    """
    Translate a list of texts to English.
    precomputed_langs: list of NLLB codes (or None) parallel to texts — avoids re-detection.
    Groups texts by source language for GPU efficiency.
    Returns list of strings (original kept where no translation needed).
    """
    results = list(texts)

    langs = precomputed_langs if precomputed_langs is not None else [detect_src_lang(t) for t in texts]

    by_lang = defaultdict(list)
    for i, lang in enumerate(langs):
        if lang:
            by_lang[lang].append(i)

    for src_lang, indices in by_lang.items():
        group = [texts[i] for i in indices]
        try:
            translated = _translate_group(tokenizer, model, dev, group, src_lang, max_length)
            for i, t in zip(indices, translated):
                results[i] = t
        except Exception as e:
            print(f"  WARNING: translation failed src_lang={src_lang}: {e}")

    return results


# ---------------------------------------------------------------------------
# Per-shard translation
# ---------------------------------------------------------------------------

def run_shard(src_folder, dst_folder, shard_id, num_shards, tokenizer, model, dev, batch_size):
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

    print(f"{prefix} Detecting languages...")
    pid_title_lang    = {}
    pid_abstract_lang = {}
    to_translate      = []
    for pid in shard_pids:
        if pid in checkpoint['papers']:
            continue
        tl = detect_src_lang(papers_src[pid].get('title') or '')
        al = detect_src_lang(papers_src[pid].get('abstract') or '')
        if tl or al:
            pid_title_lang[pid]    = tl
            pid_abstract_lang[pid] = al
            to_translate.append(pid)

    papers_out_path = sdir + 'papers.json'
    papers_out = load_json(papers_out_path)

    total_p = len(to_translate)
    print(f"{prefix} papers in shard: {len(shard_pids)}, to translate: {total_p}, "
          f"already done: {len(checkpoint['papers'])}")

    for i in range(0, total_p, batch_size):
        chunk_pids = to_translate[i:i + batch_size]

        titles    = [papers_src[pid].get('title') or ''    for pid in chunk_pids]
        abstracts = [papers_src[pid].get('abstract') or '' for pid in chunk_pids]

        tr_titles = translate_batch(
            tokenizer, model, dev, titles,
            precomputed_langs=[pid_title_lang[p] for p in chunk_pids],
        )
        tr_abstracts = translate_batch(
            tokenizer, model, dev, abstracts,
            precomputed_langs=[pid_abstract_lang[p] for p in chunk_pids],
        )

        for pid, title, abstract in zip(chunk_pids, tr_titles, tr_abstracts):
            paper = dict(papers_src[pid])
            paper['title']    = title
            paper['abstract'] = abstract
            papers_out[pid]   = paper
            checkpoint['papers'][pid] = True

        atomic_save_json(papers_out_path, papers_out)
        atomic_save_json(checkpoint_path, checkpoint)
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

    print(f"{prefix} Detecting bibref languages...")
    bid_lang       = {}
    to_translate_b = []
    for bid in shard_bids:
        if bid in checkpoint['bibrefs']:
            continue
        lang = detect_src_lang(bibrefs_src[bid].get('title') or '')
        if lang:
            bid_lang[bid] = lang
            to_translate_b.append(bid)

    bibrefs_out_path = sdir + 'bibref2info.json'
    bibrefs_out = load_json(bibrefs_out_path)

    total_b = len(to_translate_b)
    print(f"{prefix} bibrefs in shard: {len(shard_bids)}, to translate: {total_b}, "
          f"already done: {len(checkpoint['bibrefs'])}")

    for i in range(0, total_b, batch_size):
        chunk_bids = to_translate_b[i:i + batch_size]
        titles = [bibrefs_src[bid].get('title') or '' for bid in chunk_bids]

        tr_titles = translate_batch(
            tokenizer, model, dev, titles,
            precomputed_langs=[bid_lang[b] for b in chunk_bids],
        )

        for bid, title in zip(chunk_bids, tr_titles):
            bibref = dict(bibrefs_src[bid])
            bibref['title'] = title
            bibrefs_out[bid] = bibref
            checkpoint['bibrefs'][bid] = True

        atomic_save_json(bibrefs_out_path, bibrefs_out)
        atomic_save_json(checkpoint_path, checkpoint)
        print(f"{prefix} bibrefs: {min(i + batch_size, total_b)}/{total_b}")

    del bibrefs_src
    del bibrefs_out


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------

def merge_shards(src_folder, dst_folder, num_shards):
    print(f"\nMerging {num_shards} shard(s) -> {dst_folder}")
    os.makedirs(dst_folder, exist_ok=True)

    for shard_id in range(num_shards):
        sdir = shard_dir(dst_folder, shard_id, num_shards)
        cp = load_json(sdir + 'checkpoint.json', {})
        print(f"  shard {shard_id}: {len(cp.get('papers', {}))} papers, "
              f"{len(cp.get('bibrefs', {}))} bibrefs done")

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
    parser = argparse.ArgumentParser(description='Translate Math corpus to English')
    parser.add_argument('--num-shards',  type=int, default=1)
    parser.add_argument('--shard-id',    type=int, default=0)
    parser.add_argument('--merge',       action='store_true')
    parser.add_argument('--batch-size',  type=int, default=32)
    parser.add_argument('--device',      type=int, default=0)
    args = parser.parse_args()

    src_folder = PROJECT_ROOT + 'data/math/'
    dst_folder = PROJECT_ROOT + 'data/math_translated/'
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
    tokenizer, model, dev = build_translator(args.device)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    run_shard(src_folder, dst_folder, args.shard_id, args.num_shards,
              tokenizer, model, dev, args.batch_size)

    if args.num_shards == 1:
        merge_shards(src_folder, dst_folder, 1)
        print(f"\nTranslation complete! Output: {dst_folder}")
    else:
        print(f"\nShard {args.shard_id} complete.")
        print(f"When all {args.num_shards} shards are done, run:")
        print(f"  python pipeline/translate_math.py --merge --num-shards {args.num_shards}")


if __name__ == '__main__':
    main()
