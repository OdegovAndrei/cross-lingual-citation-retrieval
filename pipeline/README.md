# Experiment & Evaluation Pipelines

Automation scripts for running retrieval benchmarks, contrastive loss studies, hybrid fusion evaluations, and Stage-2 LLM reranking over OpenAlex corpora.

## Key Scripts

| Script | Purpose |
| :--- | :--- |
| `run_llm_reranking.py` | Stage-2 zero-shot **DeepSeek-V3** listwise reranker via OpenRouter (`temperature=0.0`), strict JSON index-array validation, up to 3 retries, and deterministic fallback to Stage-1 hybrid order. |
| `run_loss_study.py` | Controlled **InfoNCE vs. Triplet Loss** ablation runner across query pooling modes (`no`, `avg`). |
| `run_benchmark.py` / `run_benchmark_translated.py` / `run_benchmark_ruscibert.py` | End-to-end benchmark orchestrators (`--test`, `--skip-training`, `--resume`, `--num-runs`). |
| `run_reranking_study.py` / `run_hybrid_completion.py` | Hybrid fusion (`RRF` and linear score interpolation) and cross-encoder vs. LLM reranking ablations. |
| `translate_russian.py` / `translate_math.py` | Machine translation pipeline (`NLLB-200`) producing parallel English corpora. |
| `collect_results.py` | Scans `experiments/<dataset>/*/results/metrics_test.json` and aggregates summary tables in Markdown and JSON. |
| `sync_experiments.sh` | Selective `rsync` helper (`results`, `prefetched`, `embeddings`, `model`) between local machine and GPU server. |

## Usage Examples

Run all commands from the **repository root**:

```bash
# 1. Smoke test the benchmark pipeline on a tiny subset
python pipeline/run_benchmark.py --test

# 2. Resume an interrupted full benchmark run
python pipeline/run_benchmark.py --resume

# 3. Run Stage-2 DeepSeek-V3 reranking (smoke test on 10 queries)
python pipeline/run_llm_reranking.py \
  --dataset russian \
  --n_candidates 50 --top_k 20 \
  --openrouter_key "$OPENROUTER_API_KEY" \
  --limit 10

# 4. Aggregate metrics across completed runs
python pipeline/collect_results.py russian
```

See [`results/defended_thesis_results.md`](../results/defended_thesis_results.md) for the verified benchmark numbers reported in the defended June 2026 thesis.
