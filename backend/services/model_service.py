"""Model loading helpers for API services."""

from __future__ import annotations

import os
import pickle
from functools import lru_cache

import torch
from transformers import BertTokenizer

import ner_model as ner
from config import settings


@lru_cache(maxsize=1)
def load_ner_resources():
    """Load and cache NER resources for FastAPI requests."""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    with open(os.path.join(settings.TMP_DIR, "tag2idx.npy"), "rb") as f:
        tag2idx = pickle.load(f)
    idx2tag = list(tag2idx)
    rule = ner.rule_find()
    tfidf_r = ner.tfidf_alignment()
    bert_tokenizer = BertTokenizer.from_pretrained(settings.NER_MODEL_NAME)
    bert_model = ner.Bert_Model(
        settings.NER_MODEL_NAME,
        hidden_size=128,
        tag_num=len(tag2idx),
        bi=True,
    )
    bert_model.load_state_dict(
        torch.load(
            os.path.join(settings.MODEL_DIR, f"{settings.NER_CHECKPOINT}.pt"),
            map_location=device,
        )
    )
    bert_model = bert_model.to(device)
    bert_model.eval()
    return bert_tokenizer, bert_model, idx2tag, rule, tfidf_r, device
