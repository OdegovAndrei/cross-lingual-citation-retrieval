# AGENTS.md — Repository Guide for Coding Agents & Contributors

This repository implements a cross-lingual missing-citation recommendation benchmark and two-stage retrieval + LLM reranking pipeline, extending the COLING 2024 **RMC** framework (Long et al., 2024) for Russian and English-translated OpenAlex scientific corpora.

## Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Pre-trained models (`specter`, `scincl`, `rubert`, `ruscibert`, `me5-base`, `me5-large`, `bge-m3`, `specter2`) load from `model_hub/<model_name>/` when present and fall back to Hugging Face Hub paths defined in `src/utils/constants.py` (`model2online_path`).

All scripts expect to be executed from the **repository root**; paths resolve relative to `PROJECT_ROOT` in `src/utils/constants.py`.

## Repository Map

- `src/modules/models.py` — `PLMEncoder` (dynamic hidden dimension, E5 `query:` / `passage:` prefix switching, four bibliography pooling modes: `no`, `concat`, `avg`, `atten`) and `CitationParser`.
- `src/modules/losses.py` — `InfoNCELoss` (symmetric in-batch contrastive cross-entropy with temperature `tau`) and upstream `TripletLoss`.
- `src/datautils/dataset.py` — `MCDataset` (triplet sampling with Jaccard filtering) and `MCPairDataset` (query-positive pairs for InfoNCE).
- `src/modules/rankers.py` — `PLMRanker` (FAISS cosine search) and `BM25Ranker_whoosh` (Whoosh BM25 over title, abstract, and cited titles).
- `src/modules/hybrid_ranker.py` — `HybridRanker` combining dense and BM25 scores via Reciprocal Rank Fusion (`rrf`, `k=60`) or min-max normalized linear interpolation (`alpha`).
- `src/modules/cross_encoder.py` & `src/training/train_cross_encoder.py` — Cross-encoder reranker baseline used for ablation against zero-shot LLM reranking.
- `src/evaluating/metrics.py` — MAP, MRR, NDCG@K, Recall@K, Precision@K, and F1@K across `default_K_list`.
- `pipeline/run_llm_reranking.py` — Stage-2 zero-shot DeepSeek-V3 listwise reranker via OpenRouter (`temperature=0.0`), strict JSON index-array schema validation, up to 3 retries, and deterministic fallback to Stage-1 hybrid order.
- `pipeline/run_benchmark.py`, `run_loss_study.py`, `run_reranking_study.py`, `collect_results.py` — Automated experiment orchestration and metric aggregation.

## Expected Data Layout

```text
data/
  train.json / val.json / test.json      # query splits (3,218 / 689 / 691 on OpenAlex AI corpus)
  russian/
    papers.json                          # pid -> {title, abstract, year, venue, bib_refs}
    bibref2info.json                     # metadata for referenced works
  russian_translated/
    papers.json                          # NLLB-200 English-translated corpus
    bibref2info.json
```

## Standard Commands

```bash
# Lexical BM25 baseline
python src/bm25.py

# Zero-shot dense encoder evaluation
python src/evaluating/direct_plm_evaluating.py \
  --dataset_name russian --model_name me5-base --way_ref avg

# Fine-tune bi-encoder (InfoNCE + iterative 5,000-step FAISS hard-negative refresh)
python src/training/run_training.py \
  --model me5-base --dataset russian \
  --config_name infonce_me5base --way_ref avg

# Stage-2 LLM reranking (smoke test on 10 queries; API key via environment only)
python pipeline/run_llm_reranking.py \
  --dataset russian --n_candidates 50 --top_k 20 \
  --openrouter_key "$OPENROUTER_API_KEY" --limit 10
```

## Experiment & Integrity Rules

1. **Never commit credentials, raw datasets, or model checkpoints.** Pass API keys exclusively via environment variables (`$OPENROUTER_API_KEY`).
2. **Checkpoint selection uses validation `NDCG@10`** (`src/training/run_training.py`).
3. **Never conflate OpenAlex synthetic held-out metrics with CitationR expert-labeled benchmarks.** Keep corpus, label type, and run count explicit in every reported table.
4. **Preserve deterministic fallbacks** in `pipeline/run_llm_reranking.py` whenever modifying prompt templates or JSON schema validators.
