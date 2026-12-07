import logging
import pickle
import torch
import torch.nn as nn
from torch import Tensor
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# resolve importing path
from pathlib import Path
import sys

sys.path.append(str(Path().absolute().parent))
sys.path.append(str(Path().absolute().parent.parent))
sys.path.append(str(Path().absolute()))

from src.utils.constants import default_bert_dim, model2query_prefix, model2passage_prefix

logger = logging.getLogger(__name__)


class CitationParser(nn.Module):

    def __init__(self):
        super(CitationParser, self).__init__()

    def forward(self, content_embedding: Tensor, refs_embeddings: Tensor, return_attn_distribution=False):
        # content: 1 x dim
        # refs: num_ref x dim

        # 1 x num_ref (cosine similarity: normalize before dot product)
        content_norm = F.normalize(content_embedding, dim=1)
        refs_norm = F.normalize(refs_embeddings, dim=1)
        sim_scores = torch.matmul(content_norm, refs_norm.T)

        # num_ref x 1
        attn_distrib = F.softmax(sim_scores, dim=1)

        scored_refs = refs_embeddings * attn_distrib.T

        weighted_refs = torch.sum(scored_refs, dim=0).unsqueeze(0)

        if return_attn_distribution:
            return weighted_refs, attn_distrib.T
        else:
            return weighted_refs


class AvgParser(nn.Module):

    def __init__(self):
        super(AvgParser, self).__init__()

    def forward(self, content_embedding: Tensor, refs_embeddings: Tensor):
        # content: 1 x dim
        # refs: num_ref x dim

        # 1 x num_ref
        return torch.mean(refs_embeddings, dim=0).unsqueeze(0)


class PLMEncoder(nn.Module):
    def __init__(self, plm_path, embed_dim, device, way_ref, with_linear=False, max_length=512, ratio_ref=None,
                 model_name=None):
        super().__init__()

        self.embed_dim = embed_dim
        self.device = device
        self.way_ref = way_ref
        self.with_linear = with_linear
        self.max_length = max_length

        self.bert_encoder = AutoModel.from_pretrained(plm_path)
        if torch.cuda.is_available():
            self.bert_encoder.gradient_checkpointing_enable()
        self.bert_encoder.to(self.device)
        self.bert_tokenizer = AutoTokenizer.from_pretrained(plm_path)

        # Dynamic hidden size (supports models with dim != 768, e.g. E5-large=1024)
        self.bert_dim = self.bert_encoder.config.hidden_size

        self.name = plm_path[plm_path.rfind('/') + 1:] + self.way_ref

        # Instruction prefix support for E5/BGE models
        self._model_name = model_name
        self.query_prefix = model2query_prefix.get(model_name, '') if model_name else ''
        self.passage_prefix = model2passage_prefix.get(model_name, '') if model_name else ''
        self._encoding_mode = 'passage'  # default mode; set to 'query' when encoding queries

        if way_ref != 'atten':
            self.citation_parser = AvgParser()
        else:
            self.citation_parser = CitationParser()

        if self.with_linear:
            self.linear = nn.Linear(self.bert_dim, embed_dim)
            self.linear.to(self.device)
        else:
            self.embed_dim = self.bert_dim

        self.ratio_ref = ratio_ref
        if ratio_ref:
            assert 0 <= ratio_ref <= 1

    def forward(self, batch):

        batch_content = [one[0] if type(one) is list else one for one in batch['batch_contents']]
        batch_refs = [one[0] if type(one) is list else one for one in batch['batch_refs']]

        if self.way_ref == 'no':
            # batch_size x 768
            content_embeddings = self.doc_reps_bert(batch_content)
            papers_embeddings = content_embeddings

        elif self.way_ref == 'concat':
            batch_paper = [_content + ' [SEP] ' + _refs for _content, _refs in zip(batch_content, batch_refs)]
            papers_embeddings = self.doc_reps_bert(batch_paper)

        elif self.way_ref in ['atten', 'avg']:
            content_embeddings = self.doc_reps_bert(batch_content)
            assert content_embeddings.shape[0] == len(batch_refs)

            if not self.ratio_ref:
                # batch_size x 2 * embed_dim
                papers_embeddings = torch.zeros([len(batch_refs), 2 * self.embed_dim]).to(self.device)
            else:
                # batch_size x embed_dim
                papers_embeddings = torch.zeros([len(batch_refs), self.embed_dim]).to(self.device)

            for idx, refs_one_paper in enumerate(batch_refs):
                # 1 x 768
                content_embedding = content_embeddings[idx].unsqueeze(0)

                if self.with_linear:
                    content_embedding = self.linear(content_embedding)

                if not refs_one_paper.strip():
                    # No bib_refs: use zero vector for refs part
                    refs_embedding = torch.zeros(1, content_embedding.shape[1]).to(self.device)
                else:
                    # num_ref_paper x 768; encode in chunks to limit peak GPU memory
                    # refs are auxiliary features — no_grad saves activations without
                    # affecting the content embedding gradients or InfoNCE in-batch negatives
                    refs_lst = refs_one_paper.split(' [SEP] ')
                    ref_chunk_size = 4
                    ref_chunks = [refs_lst[i:i + ref_chunk_size]
                                  for i in range(0, len(refs_lst), ref_chunk_size)]
                    with torch.no_grad():
                        refs_embeddings = torch.cat(
                            [self.doc_reps_bert(chunk) for chunk in ref_chunks], dim=0
                        )

                    if self.with_linear:
                        refs_embeddings = self.linear(refs_embeddings)

                    # 1 x 768
                    refs_embedding = self.citation_parser(content_embedding, refs_embeddings)

                if not self.ratio_ref:
                    paper_embedding = torch.cat((content_embedding, refs_embedding), dim=1)
                else:
                    paper_embedding = (1 - self.ratio_ref) * content_embedding + self.ratio_ref * refs_embedding

                papers_embeddings[idx] = paper_embedding
        else:
            raise ValueError(f'Selected way_ref={self.way_ref} is not supported!(no concat atten avg)')

        return papers_embeddings

    def set_query_mode(self, is_query=True):
        """Set encoding mode: 'query' prepends query prefix, 'passage' prepends passage prefix."""
        self._encoding_mode = 'query' if is_query else 'passage'

    def doc_reps_bert(self, bert_batch):
        # Apply instruction prefix if needed (E5, BGE models)
        prefix = self.query_prefix if self._encoding_mode == 'query' else self.passage_prefix
        if prefix:
            bert_batch = [prefix + text for text in bert_batch]

        input_ids = self.bert_tokenizer(bert_batch, padding=True, truncation=True,
                                        return_tensors="pt", max_length=self.max_length)

        input_ids = input_ids.to(self.device)

        bert_outputs = self.bert_encoder(**input_ids)

        cls_doc_reps = bert_outputs.last_hidden_state[:, 0, :]  # cls token

        return cls_doc_reps
