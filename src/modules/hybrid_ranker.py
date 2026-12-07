"""Hybrid retrieval combining BM25 and neural ranker scores.

Implements:
- Reciprocal Rank Fusion (RRF): Cormack et al. (2009)
- Linear score interpolation with tunable alpha

Usage in evaluation:
    hybrid = HybridRanker(plm_ranker, bm25_ranker, method='rrf')
    candidates, scores = hybrid.get_top_n(qid=query_id, n=1000)
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)


class HybridRanker:
    def __init__(self, neural_ranker, bm25_ranker, method='rrf', alpha=0.5, rrf_k=60):
        """
        Args:
            neural_ranker: PLMRanker instance
            bm25_ranker: BM25Ranker_whoosh instance
            method: 'rrf' for Reciprocal Rank Fusion, 'interpolation' for linear score combo
            alpha: weight for neural scores in interpolation (1-alpha for BM25)
            rrf_k: constant k in RRF formula (default 60, standard value)
        """
        self.neural_ranker = neural_ranker
        self.bm25_ranker = bm25_ranker
        self.method = method
        self.alpha = alpha
        self.rrf_k = rrf_k

    def get_top_n(self, qid, n):
        neural_candidates, neural_scores = self.neural_ranker.get_top_n(qid=qid, n=n)
        bm25_candidates, bm25_scores = self.bm25_ranker.get_top_n(qid=qid, n=n)

        if self.method == 'rrf':
            return self._rrf_fusion(neural_candidates, bm25_candidates, n)
        elif self.method == 'interpolation':
            return self._score_interpolation(
                neural_candidates, neural_scores,
                bm25_candidates, bm25_scores, n
            )
        else:
            raise ValueError(f"Unknown hybrid method: {self.method}")

    def _rrf_fusion(self, neural_candidates, bm25_candidates, n):
        """Reciprocal Rank Fusion: score(d) = sum_over_rankers(1 / (k + rank(d)))"""
        scores = {}

        for rank, cid in enumerate(neural_candidates):
            scores[cid] = scores.get(cid, 0) + 1.0 / (self.rrf_k + rank + 1)

        for rank, cid in enumerate(bm25_candidates):
            scores[cid] = scores.get(cid, 0) + 1.0 / (self.rrf_k + rank + 1)

        sorted_candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        candidates = [cid for cid, _ in sorted_candidates[:n]]
        final_scores = np.array([score for _, score in sorted_candidates[:n]])

        return candidates, final_scores

    def _score_interpolation(self, neural_candidates, neural_scores,
                             bm25_candidates, bm25_scores, n):
        """Linear interpolation: score(d) = alpha * neural_norm(d) + (1-alpha) * bm25_norm(d)"""
        # Normalize scores to [0, 1]
        neural_scores = np.array(neural_scores, dtype=np.float64)
        bm25_scores = np.array(bm25_scores, dtype=np.float64)

        if len(neural_scores) > 0 and neural_scores.max() != neural_scores.min():
            neural_normed = (neural_scores - neural_scores.min()) / (neural_scores.max() - neural_scores.min())
        else:
            neural_normed = np.zeros_like(neural_scores)

        if len(bm25_scores) > 0 and bm25_scores.max() != bm25_scores.min():
            bm25_normed = (bm25_scores - bm25_scores.min()) / (bm25_scores.max() - bm25_scores.min())
        else:
            bm25_normed = np.zeros_like(bm25_scores)

        # Build score dicts
        neural_dict = {cid: score for cid, score in zip(neural_candidates, neural_normed)}
        bm25_dict = {cid: score for cid, score in zip(bm25_candidates, bm25_normed)}

        all_candidates = set(neural_candidates) | set(bm25_candidates)
        combined = {}
        for cid in all_candidates:
            ns = neural_dict.get(cid, 0.0)
            bs = bm25_dict.get(cid, 0.0)
            combined[cid] = self.alpha * ns + (1 - self.alpha) * bs

        sorted_candidates = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        candidates = [cid for cid, _ in sorted_candidates[:n]]
        final_scores = np.array([score for _, score in sorted_candidates[:n]])

        return candidates, final_scores
