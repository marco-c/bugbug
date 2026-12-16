# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import logging
import random
import re

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from bugbug import bug_features, bugzilla
from bugbug.model import BugModel
from bugbug.text_embedding import BugTextEmbedder

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

NEGATIVES_PER_POSITIVE = 2.5

PROFILE_LINK = re.compile(r"profiler\.firefox\.com|share\.firefox\.dev|perfht\.ml")
PERFORMANCE_DATA_FILE = re.compile(
    r"memory-report|profile.*\.json|\.json\.gz$|perf.*\.(?:json|html)", re.IGNORECASE
)


def has_performance_evidence(bug: bugzilla.BugDict) -> bool:
    """Whether the bug is a hang or memory bug, or a profile or memory report was added to it."""
    return (
        "hang" in bug["keywords"]
        or bug_features.is_memory_bug(bug)
        or any(PROFILE_LINK.search(comment["text"]) for comment in bug["comments"])
        or any(
            not attachment["is_patch"]
            and PERFORMANCE_DATA_FILE.search(attachment["file_name"])
            for attachment in bug["attachments"]
        )
    )


class PerformanceBugModel(BugModel):
    def __init__(self, lemmatization=False):
        BugModel.__init__(self, lemmatization)

        self.calculate_importance = False

        self.extraction_pipeline = Pipeline(
            [
                # Only the title and first comment are used, as they were written,
                # without the cleanup functions.
                ("bug_extractor", bug_features.BugExtractor([], [])),
                (
                    "embedder",
                    BugTextEmbedder(
                        model_name="ibm-granite/granite-embedding-english-r2",
                        revision="47ea694b257b703fee9253d75c2b1f2985180498",
                    ),
                ),
            ]
        )

        self.clf = Pipeline(
            [
                (
                    "estimator",
                    LogisticRegression(C=0.3, max_iter=3000, solver="liblinear"),
                ),
            ]
        )
        self.negative_weight = 1.0

    def get_rollback_point(self, item, label):
        return "creation"

    def get_labels(self):
        classes = {}
        is_performance_bug = bug_features.IsPerformanceBug()

        for bug_data in bugzilla.get_bugs():
            bug_id = int(bug_data["id"])

            # The model looks for defects describing a performance problem.
            if bug_data["type"] != "defect":
                continue

            # Bugs pending performance triage have no label yet.
            if bug_data.get("cf_performance_impact") in (None, "?", "pending-needinfo"):
                continue

            # Perf alert bugs (and the bugs which caused them) are handled by
            # the perf sheriffs instead of performance triage.
            if "perf-alert" in bug_data["keywords"]:
                continue

            # Bugs triaged as not being performance problems are negatives, even
            # when they look like ones.
            if bug_data["cf_performance_impact"] == "none":
                classes[bug_id] = 0
                continue

            # Only a minority of the defects describing a performance problem are
            # tagged as such, so evidence collected during the bug's life also
            # counts.
            classes[bug_id] = (
                1
                if is_performance_bug(bug_data) or has_performance_evidence(bug_data)
                else 0
            )

        # Embedding the bugs is the slowest part of training, so only a sample
        # of the negatives is used, weighted to stand for all of them. This
        # makes no difference in quality with a linear classifier. An imblearn
        # sampler in the classifier pipeline can't be used for this, as it
        # would only run after the extraction pipeline embedded all the bugs.
        negatives = sorted(bug_id for bug_id, label in classes.items() if label == 0)
        sample_size = round((len(classes) - len(negatives)) * NEGATIVES_PER_POSITIVE)
        if len(negatives) > sample_size:
            sampled = set(random.Random(0).sample(negatives, sample_size))
            classes = {
                bug_id: label
                for bug_id, label in classes.items()
                if label == 1 or bug_id in sampled
            }
            self.negative_weight = len(negatives) / sample_size

        logger.info(
            "%d performance bugs",
            sum(label == 1 for label in classes.values()),
        )
        logger.info(
            "%d non-performance bugs (sampled from %d, weight %.2f)",
            sum(label == 0 for label in classes.values()),
            len(negatives),
            self.negative_weight,
        )

        return classes, [0, 1]

    def get_sample_weights(self, X, y):
        return np.where(y == 1, 1.0, self.negative_weight)

    def get_evaluation_weights(self, X, y):
        return self.get_sample_weights(X, y)

    def overwrite_classes(self, bugs, classes, probabilities):
        is_performance_bug = bug_features.IsPerformanceBug()

        for i, bug in enumerate(bugs):
            if is_performance_bug(bug):
                classes[i] = [0.0, 1.0] if probabilities else 1

        return classes
