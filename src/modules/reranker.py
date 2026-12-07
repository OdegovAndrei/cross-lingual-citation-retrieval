"""Two-stage reranking: bi-encoder retrieval + cross-encoder reranking.

Wraps a PLMRanker (or HybridRanker) first-stage retriever with a
CrossEncoder second-stage reranker. Compatible with do_evaluate().
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class Reranker:
    def __init__(self, first_stage_ranker, cross_encoder, corpus, rerank_top_k=100,
                 cross_encoder_batch_size=32):
        """
        Args:
            first_stage_ranker: PLMRanker, BM25Ranker_whoosh, or HybridRanker
            cross_encoder: trained CrossEncoder instance
            corpus: dict pid -> paper info (pid2info)
            rerank_top_k: how many candidates to rerank from first stage
            cross_encoder_batch_size: batch size for cross-encoder scoring
        """
        self.first_stage = first_stage_ranker
        self.cross_encoder = cross_encoder
        self.corpus = corpus
        self.rerank_top_k = rerank_top_k
        self.batch_size = cross_encoder_batch_size

    def _get_paper_text(self, pid):
        paper = self.corpus[pid]
        return paper['title'] + ' [SEP] ' + paper['abstract']

    def get_top_n(self, qid, n):
        # Stage 1: retrieve top-K from first stage
        retrieve_n = max(n, self.rerank_top_k)
        first_candidates, first_scores = self.first_stage.get_top_n(qid=qid, n=retrieve_n)

        # Take top rerank_top_k for reranking
        rerank_candidates = first_candidates[:self.rerank_top_k]

        if not rerank_candidates:
            return first_candidates[:n], np.array(first_scores[:n])

        # Stage 2: cross-encoder reranking
        query_text = self._get_paper_text(qid)
        candidate_texts = [self._get_paper_text(cid) for cid in rerank_candidates]

        ce_scores = self.cross_encoder.score_pairs(
            query_text, candidate_texts, batch_size=self.batch_size
        )

        # Sort by cross-encoder scores
        reranked = sorted(zip(rerank_candidates, ce_scores), key=lambda x: x[1], reverse=True)

        # Combine: reranked top-K + remaining from first stage
        reranked_ids = [cid for cid, _ in reranked]
        reranked_scores = [score for _, score in reranked]

        # Append remaining candidates not in reranked set
        remaining = [cid for cid in first_candidates[self.rerank_top_k:] if cid not in set(reranked_ids)]

        final_candidates = reranked_ids + remaining
        final_scores = np.array(reranked_scores + [float('-inf')] * len(remaining))

        return final_candidates[:n], final_scores[:n]
