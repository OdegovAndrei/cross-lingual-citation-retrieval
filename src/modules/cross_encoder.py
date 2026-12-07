"""Cross-encoder for citation relevance scoring.

Scores (query, candidate) pairs jointly through a single transformer pass.
Much more accurate than bi-encoder but O(n) per query, so used for reranking
the top-K candidates from the bi-encoder stage.

References:
    - Nogueira & Cho (2019) "Multi-Stage Document Ranking with BERT"
    - Hofstatter et al. (2020) "Cross-Architecture Knowledge Distillation"
"""

import logging
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger(__name__)


class CrossEncoder(nn.Module):
    def __init__(self, plm_path, device, max_length=512):
        super().__init__()
        self.device = device
        self.max_length = max_length

        self.encoder = AutoModel.from_pretrained(plm_path)
        self.tokenizer = AutoTokenizer.from_pretrained(plm_path)
        hidden_size = self.encoder.config.hidden_size

        # Classification head: CLS → relevance score
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 1)
        )

        self.to(device)

    def forward(self, query_texts, candidate_texts):
        """Score (query, candidate) pairs.

        Args:
            query_texts: list of str, query papers (title + abstract)
            candidate_texts: list of str, candidate papers (title + abstract)

        Returns:
            scores: (B,) tensor of relevance scores
        """
        inputs = self.tokenizer(
            query_texts, candidate_texts,
            padding=True, truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        ).to(self.device)

        outputs = self.encoder(**inputs)
        cls_output = outputs.last_hidden_state[:, 0, :]  # CLS token

        scores = self.classifier(cls_output).squeeze(-1)
        return scores

    def score_pairs(self, query_text, candidate_texts, batch_size=32):
        """Score one query against multiple candidates in batches.

        Args:
            query_text: str, single query
            candidate_texts: list of str, candidate papers
            batch_size: encoding batch size

        Returns:
            scores: numpy array of scores
        """
        self.eval()
        all_scores = []

        with torch.no_grad():
            for i in range(0, len(candidate_texts), batch_size):
                batch_candidates = candidate_texts[i:i + batch_size]
                batch_queries = [query_text] * len(batch_candidates)
                scores = self.forward(batch_queries, batch_candidates)
                all_scores.extend(scores.cpu().numpy().tolist())

        return all_scores
