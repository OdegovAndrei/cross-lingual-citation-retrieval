#!/usr/bin/env python3
"""
02_build_math.py — Конвертация OpenAlex parquet → RMC-формат (математический датасет).

Источники данных:
  - openalex_math_ru_articles.parquet  (L1+L2 корпус: L1=язык ru, L2=остальные)
  - temp_math/refs_of_refs_*.parquet   (L3: ссылки L2-статей, нужны для bib_refs REF-*)

Результат:
  data/math/papers.json
  data/math/bibref2info.json
  data/train.json
  data/val.json
  data/test.json

Запуск (из любой директории):
  python data/make_dataset_raw/02_build_math.py
"""
import json
import random
import logging
from pathlib import Path
from typing import Tuple

import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# ========== НАСТРОЙКИ ==========
SCRIPT_DIR   = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
PARQUET_FILE = SCRIPT_DIR / 'openalex_math_ru_articles.parquet'
TEMP_DIR     = SCRIPT_DIR / 'temp_math'
OUTPUT_DIR   = PROJECT_ROOT / 'data' / 'math'
DATA_DIR     = PROJECT_ROOT / 'data'

RANDOM_SEED    = 42
TRAIN_RATIO    = 0.70
VAL_RATIO      = 0.15
MIN_VALID_REFS = 2

random.seed(RANDOM_SEED)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ========== ШАГ 1: Загрузка L1+L2 из parquet ==========
def load_corpus() -> Tuple[pd.DataFrame, pd.DataFrame, set, set]:
    logging.info(f'Читаем {PARQUET_FILE.name}...')
    df = pd.read_parquet(PARQUET_FILE).drop_duplicates(subset='id')
    logging.info(f'Всего записей в parquet: {len(df):,}')

    df_ru  = df[df['language'] == 'ru'].copy()
    df_ref = df[df['language'] != 'ru'].copy()
    logging.info(f'L1 (ru):  {len(df_ru):,} | L2 (ref): {len(df_ref):,}')

    ru_ids     = set(df_ru['id'])
    corpus_ids = set(df['id'])
    return df_ru, df_ref, ru_ids, corpus_ids


def glob_parquet(directory: Path, pattern: str):
    """glob для .parquet, исключает macOS metadata-файлы (._*)."""
    return sorted(f for f in directory.glob(pattern) if not f.name.startswith("._"))


# ========== ШАГ 2: Загрузка L3 ==========
def load_l3(corpus_ids: set) -> dict:
    l3_files = glob_parquet(TEMP_DIR, 'refs_of_refs_*.parquet')
    if not l3_files:
        logging.warning('L3-файлы не найдены. REF-* статьи будут без bib_refs.')
        return {}

    kept_ids_path = TEMP_DIR / 'l3_kept_ids.json'
    kept_ids = None
    if kept_ids_path.exists():
        import json as _json
        with open(kept_ids_path) as f:
            kept_ids = set(_json.load(f))
        logging.info(f'Семантический фильтр L3: {len(kept_ids):,} разрешённых ID')
    else:
        logging.info('temp_math/l3_kept_ids.json не найден — загружаем все L3 без фильтра.')

    logging.info(f'Загружаем L3 ({len(l3_files)} файлов)...')
    chunks = []
    for f in tqdm(l3_files, desc='L3'):
        d = pq.read_table(f).to_pandas()
        d = d[~d['id'].isin(corpus_ids)]
        if kept_ids is not None:
            d = d[d['id'].isin(kept_ids)]
        if not d.empty:
            chunks.append(d)

    if not chunks:
        logging.warning('После фильтрации L3 пустой.')
        return {}

    df_l3 = pd.concat(chunks, ignore_index=True).drop_duplicates(subset='id')
    logging.info(f'L3 (чистые): {len(df_l3):,} уникальных статей')
    return {row['id']: row for _, row in df_l3.iterrows()}


# ========== ШАГ 3: Назначение PID ==========
def assign_pids(df_ru: pd.DataFrame, df_ref: pd.DataFrame,
                ru_ids: set) -> dict:
    def short(url: str) -> str:
        return url.rstrip('/').split('/')[-1]

    openalex2pid = {}
    for _, row in pd.concat([df_ru, df_ref], ignore_index=True).iterrows():
        oid    = row['id']
        prefix = 'MATH' if oid in ru_ids else 'REF'
        openalex2pid[oid] = f'{prefix}-{short(oid)}'

    math_cnt = sum(1 for v in openalex2pid.values() if v.startswith('MATH'))
    ref_cnt  = sum(1 for v in openalex2pid.values() if v.startswith('REF'))
    logging.info(f'PIDs: MATH={math_cnt:,}, REF={ref_cnt:,}')
    return openalex2pid


# ========== ШАГ 4: Формирование query-сэмплов ==========
def build_samples(df_ru: pd.DataFrame,
                  openalex2pid: dict,
                  corpus_ids: set) -> list:
    samples         = []
    skipped_no_refs = 0

    for _, row in tqdm(df_ru.iterrows(), total=len(df_ru),
                       desc='Формирование query-сэмплов'):
        oid  = row['id']
        raw  = row['referenced_works']
        refs = list(raw) if raw is not None and len(raw) > 0 else []
        valid_refs = [r for r in refs if r in corpus_ids]

        if len(valid_refs) < MIN_VALID_REFS:
            skipped_no_refs += 1
            continue

        positive_oid = random.choice(valid_refs)
        bib_oids     = [r for r in valid_refs if r != positive_oid]

        samples.append({
            'id':            openalex2pid[oid],
            'positive_ids':  [openalex2pid[positive_oid]],
            'bib_refs_oids': bib_oids,
        })

    logging.info(f'Query-сэмплов: {len(samples):,} | '
                 f'Пропущено (мало ссылок): {skipped_no_refs:,}')
    return samples


# ========== ШАГ 5: Построение bibref2info ==========
def build_bibref2info(samples: list,
                      df_all: pd.DataFrame,
                      df_ref: pd.DataFrame,
                      openalex2pid: dict,
                      corpus_ids: set,
                      l3_lookup: dict) -> Tuple[dict, dict]:
    logging.info('Строим oid2row lookup...')
    oid2row = {row['id']: row for _, row in df_all.iterrows()}
    oid2row.update(l3_lookup)

    bibref2info    = {}
    bibref_counter = 0
    sid2bibrefs    = {}

    # A: bib_refs для MATH-* query
    for sample in tqdm(samples, desc='bibref2info (MATH query)'):
        pid, bibrefs = sample['id'], []
        for idx, ref_oid in enumerate(sample['bib_refs_oids']):
            bid = f'BIBREF-{bibref_counter:07d}'
            bibref_counter += 1
            r = oid2row.get(ref_oid)
            bibref2info[bid] = {
                'title':               str(r['title'])            if r is not None else '',
                'year':                int(r['publication_year']) if r is not None else 0,
                'venue':               '',
                'from_paper':          pid,
                'ref_id_':             f'b{idx}',
                'already_recommended': '',
            }
            bibrefs.append(bid)
        sid2bibrefs[pid] = bibrefs

    logging.info(f'bibref2info после MATH: {len(bibref2info):,}')

    # B: bib_refs для REF-* из L3
    l3_ids        = set(l3_lookup.keys())
    corpus_id_set = corpus_ids

    ref_oid2pid = {row['id']: openalex2pid[row['id']]
                   for _, row in df_ref.iterrows()
                   if row['id'] in openalex2pid}

    for ref_oid, ref_pid in tqdm(ref_oid2pid.items(), desc='bibref2info (REF)'):
        row = oid2row.get(ref_oid)
        if row is None:
            sid2bibrefs.setdefault(ref_pid, [])
            continue

        raw   = row['referenced_works']
        refs  = list(raw) if raw is not None and len(raw) > 0 else []
        valid = [r for r in refs if r in l3_ids or r in corpus_id_set]

        if not valid:
            sid2bibrefs[ref_pid] = []
            continue

        bibrefs = []
        for idx, l3_oid in enumerate(valid):
            bid = f'BIBREF-{bibref_counter:07d}'
            bibref_counter += 1
            r = oid2row.get(l3_oid)
            bibref2info[bid] = {
                'title':               str(r['title'])            if r is not None else '',
                'year':                int(r['publication_year']) if r is not None else 0,
                'venue':               '',
                'from_paper':          ref_pid,
                'ref_id_':             f'b{idx}',
                'already_recommended': '',
            }
            bibrefs.append(bid)
        sid2bibrefs[ref_pid] = bibrefs

    ref_with = sum(1 for pid, bibs in sid2bibrefs.items()
                   if pid.startswith('REF-') and bibs)
    logging.info(f'bibref2info итого: {len(bibref2info):,} | '
                 f'REF-* с bib_refs: {ref_with:,}/{len(ref_oid2pid):,}')
    return bibref2info, sid2bibrefs


# ========== ШАГ 6: papers.json ==========
def build_papers(samples: list,
                 df_all: pd.DataFrame,
                 openalex2pid: dict,
                 sid2bibrefs: dict) -> dict:
    query_pids    = {s['id'] for s in samples}
    positive_pids = {pid for s in samples for pid in s['positive_ids']}
    ref_pids      = {pid for pid in openalex2pid.values() if pid.startswith('REF-')}
    corpus_pids   = query_pids | ref_pids | positive_pids

    papers = {}
    for _, row in tqdm(df_all.iterrows(), total=len(df_all), desc='papers.json'):
        oid = row['id']
        pid = openalex2pid.get(oid)
        if pid is None or pid not in corpus_pids:
            continue
        papers[pid] = {
            'title':    str(row['title'])    if row['title']    else '',
            'year':     int(row['publication_year']),
            'venue':    '',
            'abstract': str(row['abstract']) if row['abstract'] else '',
            'bib_refs': sid2bibrefs.get(pid, []),
        }

    logging.info(f'papers.json: {len(papers):,} статей')
    return papers


# ========== ШАГ 7: Сплит ==========
def split_samples(samples: list) -> Tuple[list, list, list]:
    random.shuffle(samples)
    n       = len(samples)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)
    train = samples[:n_train]
    val   = samples[n_train : n_train + n_val]
    test  = samples[n_train + n_val :]
    logging.info(f'Сплит: train={len(train):,}, val={len(val):,}, test={len(test):,}')
    return train, val, test


# ========== ШАГ 8: Сохранение ==========
def save_all(papers, bibref2info, train, val, test):
    def save_json(obj, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(obj, f, ensure_ascii=False, indent=2)
        logging.info(f'Сохранено: {path}')

    def to_fmt(lst):
        return [{'id': s['id'], 'positive_ids': s['positive_ids']} for s in lst]

    save_json(papers,      OUTPUT_DIR / 'papers.json')
    save_json(bibref2info, OUTPUT_DIR / 'bibref2info.json')
    save_json(to_fmt(train), DATA_DIR / 'train.json')
    save_json(to_fmt(val),   DATA_DIR / 'val.json')
    save_json(to_fmt(test),  DATA_DIR / 'test.json')


# ========== ШАГ 9: Проверка целостности ==========
def integrity_check(papers, bibref2info, train, val, test):
    errors = []
    all_samples = train + val + test

    for s in all_samples:
        if s['id'] not in papers:
            errors.append(f'query {s["id"]} не в papers')
        for pos in s['positive_ids']:
            if pos not in papers:
                errors.append(f'positive {pos} не в papers (query {s["id"]})')

    for pid, pinfo in papers.items():
        for bid in pinfo.get('bib_refs', []):
            if bid not in bibref2info:
                errors.append(f'paper {pid}: bib_ref {bid} не в bibref2info')

    for bid, binfo in bibref2info.items():
        if binfo['from_paper'] not in papers:
            errors.append(f'bibref {bid}: from_paper {binfo["from_paper"]} не в papers')

    print('\n=== ИТОГ ===')
    print(f'papers.json:      {len(papers):,}')
    print(f'bibref2info.json: {len(bibref2info):,}')
    print(f'train/val/test:   {len(train):,} / {len(val):,} / {len(test):,}')
    math_cnt = sum(1 for p in papers if p.startswith('MATH-'))
    ref_cnt  = sum(1 for p in papers if p.startswith('REF-'))
    ref_with_bib = sum(1 for p, info in papers.items()
                       if p.startswith('REF-') and info.get('bib_refs'))
    print(f'MATH-* статей:    {math_cnt:,}')
    print(f'REF-*  статей:    {ref_cnt:,}  (с bib_refs: {ref_with_bib:,})')

    if errors:
        print(f'\nОШИБКИ ЦЕЛОСТНОСТИ ({len(errors)}):')
        for e in errors[:20]:
            print(f'  {e}')
    else:
        print('\nПроверка целостности: OK')


# ========== MAIN ==========
def main():
    df_ru, df_ref, ru_ids, corpus_ids = load_corpus()
    df_all = pd.concat([df_ru, df_ref], ignore_index=True)

    l3_lookup    = load_l3(corpus_ids)
    openalex2pid = assign_pids(df_ru, df_ref, ru_ids)
    samples      = build_samples(df_ru, openalex2pid, corpus_ids)

    bibref2info, sid2bibrefs = build_bibref2info(
        samples, df_all, df_ref, openalex2pid, corpus_ids, l3_lookup)

    papers = build_papers(samples, df_all, openalex2pid, sid2bibrefs)
    train, val, test = split_samples(samples)
    save_all(papers, bibref2info, train, val, test)
    integrity_check(papers, bibref2info, train, val, test)


if __name__ == '__main__':
    main()
