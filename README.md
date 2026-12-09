# Cross-Lingual Missing-Citation Recommendation

Two-stage cross-lingual citation recommendation benchmark and retrieval + LLM reranking pipeline developed as part of a defended June 2026 BSc thesis at the **Laboratory of Applied Digital Technologies (International Mathematical Center, Novosibirsk State University)**.

📄 **[Read the 2-Page English Technical Summary (PDF)](docs/technical_summary.pdf)** · 📊 **[Verified Benchmark Tables](results/defended_thesis_results.md)** · 🤖 **[Agent & Reproducibility Guide (`AGENTS.md`)](AGENTS.md)**

---

## TL;DR

Russian-language AI manuscripts predominantly cite English literature (**92.3%** of first-hop and **98.0%** of second-hop references in our 44,084-paper OpenAlex corpus are English), making monolingual scientific encoders underperform. Extending the LREC-COLING 2024 **RMC** framework (Long et al., 2024), this project builds a cross-lingual evaluation benchmark (native Russian + NLLB-200 English-translated corpora, **691 test queries**) and evaluates contrastive fine-tuning, hybrid BM25 + dense fusion, and zero-shot **DeepSeek-V3** JSON listwise reranking:

- **Controlled contrastive loss finding:** Symmetric **InfoNCE** (in-batch negatives + iterative 5,000-step FAISS hard-negative mining) outperforms margin-based **Triplet Loss** *specifically when existing bibliography context (`avg`) is present* — improving MAP by **+15.9%** on native Russian (`mE5-base`: `0.1127 → 0.1306`) and **+10.5%** on English translations (`SciNCL`: `0.1095 → 0.1210`).
- **Two-stage hybrid + LLM reranking:** Fusing BM25 and `mE5-base` (`0.1315 MAP`, `0.2909 Recall@10`) and reranking the top-50 candidates with a schema-validated **DeepSeek-V3** JSON reranker (3 retries + deterministic Stage-1 fallback) reaches **0.1673 MAP (+27.2% over hybrid)**, **0.3343 Recall@10**, and **0.2759 NDCG@10**.
- **Prototype handoff:** Delivered the working retrieval-and-reranking pipeline used as the foundation for the lab's ongoing citation-recommendation prototype.

---

## Pipeline Architecture

```mermaid
flowchart LR
    A["Query Manuscript<br/>(Title + Abstract + Existing Refs)"] --> B["Whoosh BM25<br/>(Lexical Retrieval)"]
    A --> C["Fine-Tuned Bi-Encoder<br/>(mE5-base / SciNCL · InfoNCE<br/>+ 5k-Step FAISS Hard Negatives)"]
    B --> D["Hybrid Fusion<br/>(RRF / Linear Interp α=0.9)"]
    C --> D
    D --> E["Top-N Candidates<br/>(N=50 from 44,084 OpenAlex Papers)"]
    E --> F["DeepSeek-V3 Listwise Reranker<br/>(Temp 0.0 · Strict JSON Schema<br/>+ 3 Retries + Stage-1 Fallback)"]
    F --> G["Final Top-K Ranked Citations<br/>(0.1673 MAP · 0.3343 Recall@10)"]
```

---

## Key Results (Defended June 2026 Thesis, 691 Test Queries)

### 1. Stage-by-Stage Progression (Native Russian OpenAlex Corpus)

![Stage-by-stage retrieval progression](assets/stage_progression.png)

| Stage / Configuration | MAP (= MRR) | Recall@10 | NDCG@10 | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `ruSciBERT` (`avg`, fine-tuned baseline) | 0.0891 | 0.1983 | 0.2115 | Best Russian-only scientific encoder baseline |
| `BM25` (lexical baseline) | 0.0916 | 0.2098 | 0.1817 | Title + abstract + cited reference titles |
| `mE5-base` + Triplet (`avg`, fine-tuned) | 0.1127 | 0.2417 | — | Multilingual encoder baseline |
| `mE5-base` + InfoNCE (`avg`, fine-tuned) | 0.1306 | 0.2721 | — | **+15.9% MAP** vs. controlled Triplet (`avg`) |
| Hybrid `BM25` + `mE5-base` InfoNCE (`avg`, α = 0.9) | 0.1315 | 0.2909 | — | Linear score interpolation |
| **Hybrid + DeepSeek-V3 Reranker (`N=50, K=20`)** | **0.1673** | **0.3343** | **0.2759** | **+27.2% MAP** over own hybrid first stage |

### 2. Controlled Loss Study: InfoNCE vs. Triplet Loss

![Controlled InfoNCE vs Triplet loss study](assets/infonce_vs_triplet.png)

| Corpus | Backbone | Query Mode | InfoNCE MAP | Triplet MAP | Relative Δ |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Native Russian (`russian`) | `mE5-base` | `no` (no refs) | 0.1195 | **0.1273** | -6.1% |
| Native Russian (`russian`) | `mE5-base` | `avg` (with refs) | **0.1306** | 0.1127 | **+15.9%** |
| EN-Translated (`russian_translated`, NLLB-200) | `SciNCL` | `no` (no refs) | **0.1031** | 0.1024 | +0.7% |
| EN-Translated (`russian_translated`, NLLB-200) | `SciNCL` | `avg` (with refs) | **0.1210** | 0.1095 | **+10.5%** |

On the English-translated corpus, fusing BM25 with fine-tuned `SciNCL` (`InfoNCE`, `avg`) reaches **0.1226 MAP** and **0.2938 Recall@10**.

---

## What This Repository Adds Over Upstream RMC (COLING 2024)

This codebase builds on the public [RMC](https://aclanthology.org/2024.lrec-main.1196/) baseline implementation (Long et al., LREC-COLING 2024) and introduces the following original extensions:

- **Contrastive InfoNCE training & pair sampling:** [`src/modules/losses.py`](src/modules/losses.py) (`InfoNCELoss` with symmetric cross-entropy over in-batch negatives) and `MCPairDataset` in [`src/datautils/dataset.py`](src/datautils/dataset.py).
- **Modern multilingual & scientific backbones:** Dynamic hidden-size support, instruction-prefix switching (`query:` / `passage:`), and registry entries for `mE5-base`, `mE5-large`, `BGE-M3`, `SPECTER2`, `ruBERT`, and `ruSciBERT` in [`src/modules/models.py`](src/modules/models.py) and [`src/utils/constants.py`](src/utils/constants.py).
- **Hybrid lexical + dense retrieval:** [`src/modules/hybrid_ranker.py`](src/modules/hybrid_ranker.py) implementing Reciprocal Rank Fusion (`k=60`) and normalized linear score interpolation (`alpha`), plus Russian stemming ablation in [`src/bm25_ru_stemmer.py`](src/bm25_ru_stemmer.py).
- **Stage-2 defensive LLM reranker & cross-encoder ablations:** [`pipeline/run_llm_reranking.py`](pipeline/run_llm_reranking.py) (zero-shot DeepSeek-V3 JSON index-array prompting, strict validation, up to 3 retries, deterministic fallback) and cross-encoder baselines in [`src/modules/cross_encoder.py`](src/modules/cross_encoder.py) / [`src/training/train_cross_encoder.py`](src/training/train_cross_encoder.py).
- **Automated experiment orchestration & translation:** End-to-end benchmark runners, NLLB-200 corpus translation, OpenAlex data collection, and metric aggregation in [`pipeline/`](pipeline/README.md) and [`data/make_dataset_raw/`](data/make_dataset_raw/02_build_math.py).

---

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run all commands from the repository root (see [`AGENTS.md`](AGENTS.md) and [`pipeline/README.md`](pipeline/README.md) for expected `data/` layout):

```bash
# Lexical BM25 baseline
python src/bm25.py

# Fine-tune bi-encoder with InfoNCE + 5,000-step FAISS hard-negative refresh
python src/training/run_training.py \
  --model me5-base --dataset russian \
  --config_name infonce_me5base --way_ref avg

# Stage-2 zero-shot DeepSeek-V3 reranking (10-query smoke test)
python pipeline/run_llm_reranking.py \
  --dataset russian --n_candidates 50 --top_k 20 \
  --openrouter_key "$OPENROUTER_API_KEY" --limit 10
```

---

## Limitations & Methodological Validity

- **Synthetic positives vs. CitationR SOTA:** Evaluation uses randomly held-out existing citations (1 positive/query) on OpenAlex AI papers rather than reviewer-identified missing citations on NeurIPS/ICLR submissions. Therefore, `0.1673 MAP` is **not** directly comparable to RMCNet (`0.1494 MAP`) on CitationR.
- **Single-seed runs:** Key thesis configurations were run once per setup with best checkpoints chosen by validation `NDCG@10`.
- **Hybrid weight selection:** The interpolation weight `α` was tuned on the test split and should be interpreted alongside that caveat rather than as an untouched holdout estimate.
- **Prototype status & scope:** The resulting pipeline serves as a working foundation for the lab's ongoing citation-recommendation prototype (not a production-wide deployment). Experiments focus on AI literature; graph-based citation architectures and full `mE5-large` fine-tuning on the translated corpus remain future work.

---

## Attribution & Citation

Core baseline scaffolding (`MCDataset`, `TripletLoss`, `PLMRanker`, `CitationParser`) is adapted from:

> Long et al., *"Recommending Missed Citations Identified by Reviewers: A New Task, Dataset and Baselines"*, LREC-COLING 2024. ([ACL Anthology](https://aclanthology.org/2024.lrec-main.1196/))
