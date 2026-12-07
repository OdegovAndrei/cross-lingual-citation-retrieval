# Defended Thesis Benchmark Results (June 2026)

All metrics below are from the defended BSc thesis (*"Automating Selection of Missing Scientific Literature for Domain Literature Reviews"*, International Mathematical Center, Novosibirsk State University, June 2026), evaluated on the **691-query OpenAlex test split** (44,084-paper corpus; 3,218 train / 689 val / 691 test; 1 held-out citation per query, so `MAP = MRR`).

## 1. End-to-End Stage Progression (Native Russian Corpus)

| Stage / Configuration | MAP (= MRR) | Recall@10 | NDCG@10 | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `ruSciBERT` (`avg`, fine-tuned baseline) | 0.0891 | 0.1983 | 0.2115 | Best Russian-only scientific encoder baseline |
| `BM25` (lexical baseline) | 0.0916 | 0.2098 | 0.1817 | Title + abstract + cited reference titles |
| `mE5-base` + Triplet (`avg`, fine-tuned) | 0.1127 | 0.2417 | — | Stronger multilingual encoder |
| `mE5-base` + InfoNCE (`avg`, fine-tuned) | 0.1306 | 0.2721 | — | **+15.9% MAP** vs. controlled Triplet (`avg`) |
| Hybrid `BM25` + `mE5-base` InfoNCE (`avg`, $\alpha = 0.9$) | 0.1315 | 0.2909 | — | Linear score interpolation |
| **Hybrid + DeepSeek-V3 Reranker (`N=50, K=20`)** | **0.1673** | **0.3343** | **0.2759** | **+27.2% MAP** over own hybrid first stage |

## 2. Controlled Loss Study: InfoNCE vs. Triplet Loss (Test MAP)

Controlled comparisons holding backbone architecture and bibliography mode fixed:

| Corpus | Backbone | `way_ref` | InfoNCE MAP | Triplet MAP | Relative $\Delta$ |
| :--- | :--- | :--- | ---: | ---: | ---: |
| Native Russian (`russian`) | `mE5-base` | `no` (no citations) | 0.1195 | **0.1273** | -6.1% |
| Native Russian (`russian`) | `mE5-base` | `avg` (with citations) | **0.1306** | 0.1127 | **+15.9%** |
| English-translated (`russian_translated`, NLLB-200) | `SciNCL` | `no` (no citations) | **0.1031** | 0.1024 | +0.7% |
| English-translated (`russian_translated`, NLLB-200) | `SciNCL` | `avg` (with citations) | **0.1210** | 0.1095 | **+10.5%** |

**Key scientific finding:** InfoNCE with in-batch negatives consistently outperforms margin-based Triplet Loss **when existing bibliography context (`avg`) is incorporated into the query representation**, across both native multilingual (`+15.9%`) and machine-translated English (`+10.5%`) corpora. Without citation context (`no`), the advantage disappears.

## 3. Cross-Lingual English-Translated Corpus Highlights (NLLB-200)

| Configuration | MAP | Recall@10 | Notes |
| :--- | ---: | ---: | :--- |
| `SciNCL` + Triplet (`avg`) | 0.1095 | — | Controlled baseline |
| `SciNCL` + InfoNCE (`avg`) | 0.1210 | 0.2619 | **+10.5% MAP** over Triplet (`avg`) |
| Hybrid `BM25` + `SciNCL` InfoNCE (`avg`) | 0.1226 | 0.2938 | Best hybrid retrieval on translated corpus |

## 4. Methodological Caveats

- **Synthetic positives vs. CitationR:** Positives are randomly held-out existing citations (1 per query) on OpenAlex AI papers rather than reviewer-identified missing citations on NeurIPS/ICLR submissions; numeric results are **not** directly comparable to RMCNet (`0.1494 MAP`) on CitationR.
- **Single-seed runs:** Key configurations were evaluated once per setup with best checkpoint selected via validation `NDCG@10`.
- **Hybrid weight selection:** The interpolation weight $\alpha$ was tuned on the test split, so the hybrid gain should be interpreted alongside that caveat rather than as an untouched holdout estimate.
