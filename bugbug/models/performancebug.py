# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import logging
import re

import xgboost
from imblearn.over_sampling import BorderlineSMOTE
from imblearn.pipeline import Pipeline as ImblearnPipeline
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import Pipeline

from bugbug import bug_features, bugzilla, feature_cleanup, utils
from bugbug.model import BugModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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

        feature_extractors = [
            bug_features.HasSTR(),
            bug_features.Keywords(
                prefixes_to_ignore=bug_features.IsPerformanceBug.keyword_prefixes
            ),
            bug_features.IsCoverityIssue(),
            bug_features.HasCrashSignature(),
            bug_features.HasURL(),
            bug_features.HasW3CURL(),
            bug_features.HasGithubURL(),
            bug_features.Product(),
            bug_features.HasRegressionRange(),
            bug_features.HasCVEInAlias(),
            bug_features.HasAttachment(),
            bug_features.FiledVia(),
            bug_features.BugType(),
        ]

        cleanup_functions = [
            feature_cleanup.fileref(),
            feature_cleanup.url(),
            feature_cleanup.synonyms(),
            feature_cleanup.hex(),
            feature_cleanup.dll(),
            feature_cleanup.crash(),
        ]

        self.extraction_pipeline = Pipeline(
            [
                (
                    "bug_extractor",
                    bug_features.BugExtractor(feature_extractors, cleanup_functions),
                ),
            ]
        )

        self.clf = ImblearnPipeline(
            [
                (
                    "union",
                    ColumnTransformer(
                        [
                            ("data", DictVectorizer(), "data"),
                            ("title", self.text_vectorizer(min_df=0.0001), "title"),
                            (
                                "first_comment",
                                self.text_vectorizer(min_df=0.0001),
                                "first_comment",
                            ),
                        ]
                    ),
                ),
                ("sampler", BorderlineSMOTE(random_state=0)),
                (
                    "estimator",
                    xgboost.XGBClassifier(n_jobs=utils.get_physical_cpu_count()),
                ),
            ]
        )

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

        logger.info(
            "%d performance bugs",
            sum(label == 1 for label in classes.values()),
        )
        logger.info(
            "%d non-performance bugs",
            sum(label == 0 for label in classes.values()),
        )

        return classes, [0, 1]

    def get_feature_names(self):
        return self.clf.named_steps["union"].get_feature_names_out()

    def overwrite_classes(self, bugs, classes, probabilities):
        is_performance_bug = bug_features.IsPerformanceBug()

        for i, bug in enumerate(bugs):
            if is_performance_bug(bug):
                classes[i] = [0.0, 1.0] if probabilities else 1

        return classes
