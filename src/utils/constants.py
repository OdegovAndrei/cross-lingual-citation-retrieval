from pathlib import Path
import os
import time
import sys

# get absolute path of the project
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent) + '/'

data_folder = PROJECT_ROOT + 'data/'
base_folder = data_folder + 'base/'
extended_folder = data_folder + 'extended/'
russian_folder = data_folder + 'russian/'
russian_test_folder = data_folder + 'russian_test/'
russian_translated_folder = data_folder + 'russian_translated/'
russian_translated_test_folder = data_folder + 'russian_translated_test/'
math_folder = data_folder + 'math/'
math_translated_folder = data_folder + 'math_translated/'
experiments_folder = PROJECT_ROOT + 'experiments/'
scripts_folder = PROJECT_ROOT + 'src/'

if os.path.exists(PROJECT_ROOT + 'model_hub/'):
    model_hub_folder = PROJECT_ROOT + 'model_hub/'
else:
    model_hub_folder = 'online or set your path'

default_bert_dim = 768

val_paper_embedding_file = 'val_paper_embedding.pkl'
test_paper_embedding_file = 'test_paper_embedding.pkl'
train_paper_embedding_file = 'train_paper_embedding.pkl'

default_K_list = [1, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]
metrics_names = ['map', 'mrr', 'ndcg', 'recall', 'precision', 'f1']

model2online_path = {
    'specter': 'allenai/specter',
    'scincl': 'malteos/scincl',
    'citebert': 'copenlu/citebert',
    'scibert': 'allenai/scibert_scivocab_uncased',
    'bert': 'bert-base-uncased',
    'linkbert': 'michiyasunaga/LinkBERT-base',
    'rubert': 'ai-forever/ruBert-base',
    'ruscibert': 'ai-forever/ruSciBERT',
    # Modern multilingual models
    'me5-base': 'intfloat/multilingual-e5-base',
    'me5-large': 'intfloat/multilingual-e5-large',
    'bge-m3': 'BAAI/bge-m3',
    'e5-base': 'intfloat/e5-base-v2',
    'e5-large': 'intfloat/e5-large-v2',
    # SPECTER2
    'specter2': 'allenai/specter2_base',
}

# Models that require instruction prefixes (query/passage)
model2query_prefix = {
    'me5-base': 'query: ',
    'me5-large': 'query: ',
    'e5-base': 'query: ',
    'e5-large': 'query: ',
    'bge-m3': '',  # BGE-M3 doesn't require prefix for dense retrieval
}

model2passage_prefix = {
    'me5-base': 'passage: ',
    'me5-large': 'passage: ',
    'e5-base': 'passage: ',
    'e5-large': 'passage: ',
    'bge-m3': '',
}

if __name__ == '__main__':
    print(PROJECT_ROOT)
