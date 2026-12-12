# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from bugbug.text_embedding import BugTextEmbedder

torch = pytest.importorskip("torch")


class FakeInputs(dict):
    def to(self, device):
        return self


class FakeTokenizer:
    def __call__(self, texts, truncation, max_length, padding, return_tensors):
        assert truncation and padding and return_tensors == "pt"
        lengths = [min(len(text), max_length) for text in texts]
        return FakeInputs(lengths=torch.tensor(lengths, dtype=torch.float32))


class FakeEncoder:
    config = SimpleNamespace(hidden_size=2)

    def to(self, device):
        return self

    def __call__(self, lengths):
        # The CLS position encodes the text length, so the output order can be checked.
        hidden = torch.zeros((len(lengths), 3, 2))
        hidden[:, 0, 0] = lengths
        hidden[:, 0, 1] = 1.0
        return SimpleNamespace(last_hidden_state=hidden)


def test_bug_text_embedder():
    embedder = BugTextEmbedder("model", "revision", max_comment_length=5, batch_size=2)
    embedder.tokenizer_ = FakeTokenizer()
    embedder.encoder_ = FakeEncoder()

    X = pd.DataFrame(
        {
            "title": ["a", "bbbb", "cc"],
            "first_comment": ["0123456789", "", "x"],
        }
    )
    embeddings = embedder.transform(X)

    # "a\n01234", "bbbb\n", "cc\nx": the comment is truncated to 5 characters.
    lengths = np.array([7.0, 5.0, 4.0])
    expected = np.stack([lengths, np.ones(3)], axis=1)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    np.testing.assert_allclose(embeddings, expected, rtol=1e-6)

    restored = pickle.loads(pickle.dumps(embedder))
    np.testing.assert_allclose(restored.transform(X), expected, rtol=1e-6)
