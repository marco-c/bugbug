# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import logging
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

logger = logging.getLogger(__name__)


class BugTextEmbedder(BaseEstimator, TransformerMixin):
    """Embed the title and first comment of bugs with a Hugging Face encoder.

    Takes the output of BugExtractor and returns L2-normalized CLS embeddings.
    The encoder is downloaded on first use and then pickled with the model,
    so loading a trained model needs no network access.
    """

    def __init__(
        self,
        model_name: str,
        revision: str,
        max_length: int = 512,
        max_comment_length: int = 1500,
        batch_size: int = 16,
    ) -> None:
        self.model_name = model_name
        self.revision = revision
        self.max_length = max_length
        self.max_comment_length = max_comment_length
        self.batch_size = batch_size
        self.tokenizer_: Any = None
        self.encoder_: Any = None

    def fit(self, X, y=None):
        return self

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.requires_fit = False
        return tags

    def __getstate__(self):
        state = self.__dict__.copy()
        if self.encoder_ is not None:
            # Models trained on a GPU must be loadable on CPU-only machines.
            state["encoder_"] = self.encoder_.to("cpu")
        return state

    def _load(self) -> None:
        if self.encoder_ is not None:
            return

        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer_ = AutoTokenizer.from_pretrained(
            self.model_name, revision=self.revision
        )
        self.encoder_ = AutoModel.from_pretrained(
            self.model_name, revision=self.revision, dtype=torch.float32
        )
        self.encoder_.eval()

    def transform(self, X) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        self._load()

        texts = [
            f"{title}\n{first_comment[: self.max_comment_length]}"
            for title, first_comment in zip(X["title"], X["first_comment"], strict=True)
        ]

        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = self.encoder_.to(device)

        embeddings = np.zeros(
            (len(texts), encoder.config.hidden_size), dtype=np.float32
        )
        # Batching texts of similar length reduces the padding to encode.
        order = np.argsort([len(text) for text in texts], kind="stable")
        with torch.inference_mode():
            for i, start in enumerate(range(0, len(texts), self.batch_size)):
                batch = order[start : start + self.batch_size]
                inputs = self.tokenizer_(
                    [texts[j] for j in batch],
                    truncation=True,
                    max_length=self.max_length,
                    padding=True,
                    return_tensors="pt",
                ).to(device)
                cls = encoder(**inputs).last_hidden_state[:, 0]
                embeddings[batch] = F.normalize(cls, dim=-1).cpu().numpy()

                if i % 1000 == 0 and i > 0:
                    logger.info("Embedded %d/%d texts", start, len(texts))

        return embeddings
