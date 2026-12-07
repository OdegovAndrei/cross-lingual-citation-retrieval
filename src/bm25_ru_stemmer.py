"""
BM25 baseline for the 'russian' dataset with Russian stemming/stopwords.

Uses Whoosh's LanguageAnalyzer('ru') (snowball Russian stemmer + Russian stopwords)
instead of the default StandardAnalyzer (Porter / English). Builds a separate index
under experiments/russian/bm25_ru_stemmer/embedding/ so the existing rrs_bm25
baseline and all downstream hybrid experiments are untouched.

Run on the server (requires whoosh + snowballstemmer in the environment):

    python src/bm25_ru_stemmer.py

Writes metrics to experiments/russian/bm25_ru_stemmer/results/metrics_test.json.
After running, regenerate the comparison table:

    python pipeline/collect_results.py russian
"""
import logging
import os
from pathlib import Path
import sys

from tqdm import tqdm
from whoosh.index import create_in

sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.utils.helper import (
    Dict2Class,
    create_folders,
    ensure_dir_exists,
    prepare_config,
)
from src.utils.constants import scripts_folder
from src.evaluating.evaluate import do_evaluate
from src.datautils.dataset import MCDataset
from src.modules.rankers import build_schema, get_bib_titles

logger = logging.getLogger(__name__)

DATASET_NAME = 'russian'
EXPERIMENT_NAME = 'bm25_ru_stemmer'
LANGUAGE = 'ru'
MAX_NUM_REF = 50


def build_index(_dataset: MCDataset, _index_folder: str, _schema, _max_num_ref: int):
    bm25_index = create_in(ensure_dir_exists(_index_folder), _schema)
    writer = bm25_index.writer()
    for pid, paper in tqdm(_dataset.pid2info.items(), desc='Whoosh (ru) indexing'):
        bib_titles = get_bib_titles(_max_num_ref=_max_num_ref,
                                    paper=paper,
                                    bibrefs=_dataset.bibref2info)
        writer.add_document(
            id=pid,
            title=paper['title'],
            abstract=paper['abstract'],
            bib_titles=bib_titles,
        )
    writer.commit()


def evaluate_bm25_ru_stemmer(dataset_name, experiment_name):
    """Callable entry point for pipeline use (parameterized version of main)."""
    config_path = scripts_folder + f'configs/{dataset_name}/bm25.config'
    run_config = prepare_config(config_path, dataset_name, experiment_name)
    run_config['model'] = 'whoosh'
    run_config['dataset'] = dataset_name
    run_config = Dict2Class(run_config)
    paths = Dict2Class(run_config.common_path)

    create_folders(run_config.common_path)
    os.system(f"cp {config_path} {paths.log_folder}config.json")

    dataset = MCDataset(run_config, dataset_name, 'test')

    ru_schema = build_schema(language='ru')
    build_index(_dataset=dataset,
                _index_folder=paths.embedding_folder,
                _schema=ru_schema,
                _max_num_ref=MAX_NUM_REF)

    do_evaluate(_config=run_config,
                _dataset=dataset,
                _ranker_type='whoosh',
                _save_predications=True,
                _print=True,
                _bm25_schema=ru_schema)


def main():
    evaluate_bm25_ru_stemmer(DATASET_NAME, EXPERIMENT_NAME)


if __name__ == '__main__':
    main()
