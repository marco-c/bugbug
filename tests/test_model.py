# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import pickle

import numpy as np
import pandas as pd
import pytest
from imblearn.metrics import (
    geometric_mean_score,
    make_index_balanced_accuracy,
    specificity_score,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from bugbug import models
from bugbug.model import Model, classification_report_imbalanced_values


def test_load_unpickles_model_pkl(tmp_path) -> None:
    model_directory = tmp_path / "somemodel"
    model_directory.mkdir()
    with (model_directory / "model.pkl").open("wb") as f:
        pickle.dump({"pickled": True}, f)

    assert Model.load(str(model_directory)) == {"pickled": True}


def test_load_dispatches_to_registered_class_without_model_pkl(
    tmp_path, monkeypatch
) -> None:
    loaded_directories: list[str] = []
    sentinel = object()

    class CheckpointModel(Model):
        @classmethod
        def load(cls, model_directory):
            loaded_directories.append(model_directory)
            return sentinel

    requested_names: list[str] = []

    def get_model_class(model_name):
        requested_names.append(model_name)
        return CheckpointModel

    monkeypatch.setattr(models, "get_model_class", get_model_class)

    # No model.pkl: the directory name identifies the registered class.
    model_directory = tmp_path / "somecustommodel"
    model_directory.mkdir()

    assert Model.load(str(model_directory)) is sentinel
    assert requested_names == ["somecustom"]
    assert loaded_directories == [str(model_directory)]


def test_load_raises_when_registered_class_does_not_override_load(
    tmp_path, monkeypatch
) -> None:
    class PickledModel(Model):
        pass

    monkeypatch.setattr(models, "get_model_class", lambda model_name: PickledModel)

    model_directory = tmp_path / "pickledmodel"
    model_directory.mkdir()

    # The registered class relies on model.pkl too, so there is nothing to
    # dispatch to; the original error is preserved instead of recursing.
    with pytest.raises(FileNotFoundError):
        Model.load(str(model_directory))


def test_load_raises_for_unregistered_model_without_model_pkl(tmp_path) -> None:
    model_directory = tmp_path / "notregisteredmodel"
    model_directory.mkdir()

    with pytest.raises(FileNotFoundError):
        Model.load(str(model_directory))


class SelectRows:
    def __init__(self, X) -> None:
        self.X = X

    def transform(self, X_gen):
        return self.X.iloc[list(X_gen())]


class WeightedEvaluationModel(Model):
    """A model trained on all positives and a tenth of the negatives."""

    def __init__(self, X, y) -> None:
        super().__init__()
        self.X = X
        self.y = y
        self.calculate_importance = False
        self.extraction_pipeline = SelectRows(X)
        self.clf = Pipeline([("estimator", LogisticRegression())])

    def get_labels(self):
        return dict(enumerate(self.y)), [0, 1]

    def items_gen(self, classes):
        return iter(zip(range(len(self.y)), self.y, strict=True))

    def get_evaluation_weights(self, X, y):
        return np.where(y == 1, 1.0, 10.0)


def test_weighted_evaluation(monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)

    rng = np.random.default_rng(0)
    y = np.array([1] * 100 + [0] * 300)
    X = pd.DataFrame({"x": rng.normal(2 * y, 1.0)})
    model = WeightedEvaluationModel(X, y)
    metrics = model.train()

    X_train, X_test, y_train, y_test = model.train_test_split(X, y)
    y_pred = model.clf.predict(X_test)
    tp = ((y_pred == 1) & (y_test == 1)).sum()
    fp = ((y_pred == 1) & (y_test == 0)).sum()
    assert fp > 0
    assert metrics["report"]["targets"]["1"]["precision"] == pytest.approx(
        tp / (tp + 10 * fp)
    )

    # The specificity of a class is the recall of the other one, which is
    # not affected by the weights in the binary case.
    tn = ((y_pred == 0) & (y_test == 0)).sum()
    fn = ((y_pred == 0) & (y_test == 1)).sum()
    targets = metrics["report"]["targets"]
    assert targets["1"]["specificity"] == pytest.approx(tn / (tn + fp))
    assert targets["0"]["specificity"] == pytest.approx(tp / (tp + fn))
    assert targets["1"]["geo_mean"] == pytest.approx(
        np.sqrt(tp / (tp + fn) * tn / (tn + fp))
    )

    # Cross validation precision is also weighted.
    precisions = []
    for train, test in StratifiedKFold(5).split(X_train, y_train):
        clf = LogisticRegression().fit(X_train.iloc[train], y_train[train])
        y_pred = clf.predict(X_train.iloc[test])
        tp = ((y_pred == 1) & (y_train[test] == 1)).sum()
        fp = ((y_pred == 1) & (y_train[test] == 0)).sum()
        precisions.append(tp / (tp + 10 * fp))
    assert metrics["test_precision"]["mean"] == pytest.approx(np.mean(precisions))


def test_classification_report_imbalanced_values_matches_imblearn() -> None:
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 3, 200)
    y_pred = np.where(rng.random(200) < 0.6, y_true, rng.integers(0, 3, 200))

    report = classification_report_imbalanced_values(y_true, y_pred, labels=[0, 1, 2])

    specificity = specificity_score(y_true, y_pred, labels=[0, 1, 2], average=None)
    geo_mean = geometric_mean_score(y_true, y_pred, labels=[0, 1, 2], average=None)
    iba = make_index_balanced_accuracy(alpha=0.1, squared=True)(geometric_mean_score)(
        y_true, y_pred, labels=[0, 1, 2], average=None
    )
    for i, values in enumerate(report["targets"].values()):
        assert values["specificity"] == pytest.approx(specificity[i])
        assert values["geo_mean"] == pytest.approx(geo_mean[i])
        assert values["iba"] == pytest.approx(iba[i])
