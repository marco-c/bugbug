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

NEGATIVE_SAMPLE_SIZE = 15000

PROFILE_LINK = re.compile(r"profiler\.firefox\.com|share\.firefox\.dev|perfht\.ml")
PERFORMANCE_DATA_FILE = re.compile(
    r"memory-report|profile.*\.json|\.json\.gz$|perf.*\.(?:json|html)", re.IGNORECASE
)


def has_performance_evidence(bug: bugzilla.BugDict) -> bool:
    """Whether a profile, memory report or hang/memory keyword was added to the bug."""
    return (
        any(
            keyword == "hang" or keyword.startswith("memory-")
            for keyword in bug["keywords"]
        )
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
        is_performance_bug = bug_features.IsPerformanceBug()

        performance_bugs = set()
        candidates = {}
        for bug_data in bugzilla.get_bugs():
            bug_id = int(bug_data["id"])

            if is_performance_bug(bug_data):
                performance_bugs.add(bug_id)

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

            candidates[bug_id] = (
                bug_id in performance_bugs or has_performance_evidence(bug_data),
                bug_data["blocks"],
            )

        # Only a minority of the defects describing a performance problem are
        # tagged as such, so evidence collected during the bug's life (and
        # blocking a performance bug) also counts.
        classes = {
            bug_id: int(is_positive or any(b in performance_bugs for b in blocks))
            for bug_id, (is_positive, blocks) in candidates.items()
        }

        # Embedding the bugs is the slowest part of training, so only a sample
        # of the negatives is used, weighted to stand for all of them. This
        # makes no difference in quality with a linear classifier.
        negatives = sorted(bug_id for bug_id, label in classes.items() if label == 0)
        if len(negatives) > NEGATIVE_SAMPLE_SIZE:
            sampled = set(random.Random(0).sample(negatives, NEGATIVE_SAMPLE_SIZE))
            classes = {
                bug_id: label
                for bug_id, label in classes.items()
                if label == 1 or bug_id in sampled
            }
            self.negative_weight = len(negatives) / NEGATIVE_SAMPLE_SIZE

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
