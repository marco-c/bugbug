# -*- coding: utf-8 -*-

import argparse
import contextlib
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from logging import getLogger

import dateutil.parser
from dateutil.relativedelta import relativedelta

from bugbug import bug_snapshot, bugzilla, db, labels, repository, test_scheduling
from bugbug.utils import get_secret, zstd_compress

logger = getLogger(__name__)

# Fields of the bugs already in the DB needed to decide which bugs to download.
DB_SUMMARY_FIELDS = (
    "id",
    "product",
    "component",
    "regressed_by",
    "regressions",
    "blocks",
)


class Retriever(object):
    def retrieve_bugs(self, limit: int | None = None) -> None:
        bugzilla.set_token(get_secret("BUGZILLA_TOKEN"))

        # The commits DB is needed later to get the bug IDs linked to recent commits.
        # Download it in the background while we work on the bugs DB.
        # XXX: Temporarily avoid downloading the commits DB when a limit is set, to avoid the integration test fail when the commits DB is bumped.
        executor = ThreadPoolExecutor(1)
        commits_db_download = (
            executor.submit(db.download, repository.COMMITS_DB)
            if limit is None
            else None
        )
        executor.shutdown(wait=False)

        last_modified = None
        db.download(bugzilla.BUGS_DB)

        # Get IDs of bugs changed since last run.
        with contextlib.suppress(db.LastModifiedNotAvailable):
            last_modified = db.last_modified(bugzilla.BUGS_DB)

        if last_modified is not None:
            logger.info(
                "Retrieving IDs of bugs modified since the last run on %s",
                last_modified,
            )
            changed_ids = set(
                bugzilla.get_ids(
                    {
                        "f1": "delta_ts",
                        "o1": "greaterthaneq",
                        "v1": last_modified.date(),
                    }
                )
            )
        else:
            changed_ids = set()

        logger.info("Retrieved %d IDs.", len(changed_ids))

        all_components = set(bugzilla.fetch_components_list())

        # Reading the whole DB is slow, so read the few fields we need in a single pass.
        # The IDs of all bugs are needed, also of those outside of the products we
        # consider, so they are not downloaded and appended again on every run.
        products = set(bugzilla.PRODUCTS + bugzilla.ADDITIONAL_PRODUCTS)
        db_bugs = []
        db_id_counts: Counter[int] = Counter()
        for bug in db.read(bugzilla.BUGS_DB):
            db_id_counts[bug["id"]] += 1
            if bug["product"] in products:
                db_bugs.append(
                    bugzilla.BugDict({field: bug[field] for field in DB_SUMMARY_FIELDS})
                )

        # Earlier runs appended some bugs several times: delete all their copies and
        # download them again.
        duplicated_ids = {bug_id for bug_id, count in db_id_counts.items() if count > 1}
        logger.info("%d bugs are in the DB more than once", len(duplicated_ids))
        changed_ids |= duplicated_ids

        deleted_component_ids = set(
            bug["id"]
            for bug in db_bugs
            if (bug["product"], bug["component"]) not in all_components
        )
        logger.info(
            "%d bugs belonging to deleted components", len(deleted_component_ids)
        )
        changed_ids |= deleted_component_ids

        # Get IDs of bugs between (two years and six months ago) and now.
        # With a limit, only the last N bugs are kept, so a short window is enough.
        timespan_start = datetime.utcnow() - (
            relativedelta(months=1) if limit else relativedelta(years=2, months=6)
        )
        logger.info("Retrieving bug IDs since %s", timespan_start)
        timespan_ids = bugzilla.get_ids_between(timespan_start)
        if limit:
            timespan_ids = timespan_ids[-limit:]
        logger.info("Retrieved %d IDs.", len(timespan_ids))

        # Get IDs of labelled bugs.
        labelled_bug_ids = labels.get_all_bug_ids()
        if limit:
            labelled_bug_ids = labelled_bug_ids[-limit:]
        logger.info("%d labelled bugs to download.", len(labelled_bug_ids))

        if commits_db_download is not None:
            assert commits_db_download.result()

        # Get IDs of bugs linked to commits (used for some commit-based models, e.g. backout and regressor).
        start_date = datetime.now() - relativedelta(years=3)
        commit_bug_ids = list(
            set(
                commit["bug_id"]
                for commit in repository.get_commits()
                if commit["bug_id"]
                and dateutil.parser.parse(commit["pushdate"]) >= start_date
            )
        )
        if limit:
            commit_bug_ids = commit_bug_ids[-limit:]
        logger.info("%d bugs linked to commits to download.", len(commit_bug_ids))

        # Get IDs of bugs which are regressions, bugs which caused regressions (useful for the regressor model),
        # and blocked bugs.
        regression_related_ids = get_regression_related_ids(
            bug for bug in db_bugs if bug["product"] != "Invalid Bugs"
        )
        if limit:
            regression_related_ids = regression_related_ids[-limit:]
        logger.info(
            "%d bugs which caused regressions fixed by commits.",
            len(regression_related_ids),
        )

        # Get IDs of bugs linked to intermittent failures.
        test_failure_bug_ids = [
            item["bug_id"]
            for item in test_scheduling.get_failure_bugs(
                timespan_start, datetime.utcnow()
            )
            if item["bug_id"] is not None
        ]
        if limit:
            test_failure_bug_ids = test_failure_bug_ids[-limit:]
        logger.info("%d bugs about test failures.", len(test_failure_bug_ids))

        all_ids = (
            timespan_ids
            + labelled_bug_ids
            + commit_bug_ids
            + regression_related_ids
            + test_failure_bug_ids
        )
        all_ids_set = set(all_ids)

        # We have to redownload bugs that were changed since the last download.
        # We can remove from the DB the bugs that are outside of the considered timespan and are not labelled.
        bugzilla.delete_bugs(
            lambda bug: bug["id"] in changed_ids or bug["id"] not in all_ids_set
        )
        kept_ids = (db_id_counts.keys() & all_ids_set) - changed_ids
        del db_bugs, db_id_counts

        new_bugs = bugzilla.download_bugs(all_ids, existing_ids=kept_ids)
        downloaded_bugs = list(new_bugs)
        requested_ids = set(all_ids_set)

        # Get regression_related_ids again (the set could have changed after downloading new bugs).
        # With a limit, every round picks the last N IDs of a different set, so it would never
        # converge: a single round is enough to exercise the code.
        for _ in range(1 if limit else 7):
            regression_related_ids = get_regression_related_ids(new_bugs)
            logger.info(
                "%d bugs which caused regressions fixed by commits.",
                len(regression_related_ids),
            )
            if limit:
                regression_related_ids = regression_related_ids[-limit:]

            # If we already requested all bugs we needed, break.
            missing_ids = set(regression_related_ids) - requested_ids
            if not missing_ids:
                break

            requested_ids |= missing_ids
            # The DB only contains bugs we requested, so these are not in the DB
            # and we can avoid scanning it.
            new_bugs = bugzilla.download_bugs(missing_ids, existing_ids=())
            downloaded_bugs += new_bugs

        # Bugzilla sometimes returns bad data, which is correct on another attempt,
        # so re-download inconsistent bugs once.
        # Bugs kept from the previous DB were already checked when they were downloaded,
        # so we only check the bugs downloaded in this run (rollback modifies bugs in
        # place, so this has to happen after we are done reading them above).
        inconsistent_bug_ids = {
            bug["id"] for bug in bug_snapshot.get_inconsistencies(downloaded_bugs)
        }
        del new_bugs
        if inconsistent_bug_ids:
            logger.info(
                "Re-downloading %d bugs, as they were inconsistent",
                len(inconsistent_bug_ids),
            )
            bugzilla.delete_bugs(lambda bug: bug["id"] in inconsistent_bug_ids)
            redownloaded_bugs = bugzilla.download_bugs(
                inconsistent_bug_ids, existing_ids=()
            )
            logger.info(
                "%d bugs are still inconsistent after re-downloading",
                len(bug_snapshot.get_inconsistencies(redownloaded_bugs)),
            )
            # Replace the old copies of the re-downloaded bugs, which are no longer in the DB.
            downloaded_bugs = [
                bug for bug in downloaded_bugs if bug["id"] not in inconsistent_bug_ids
            ] + redownloaded_bugs

        # TODO: Figure out why we have missing fields in the first place.
        # As for inconsistencies, only the bugs downloaded in this run need to be checked.
        handle_missing_fields(downloaded_bugs, ["history", "comments"])

        zstd_compress(bugzilla.BUGS_DB)


def get_regression_related_ids(bugs: Iterable[bugzilla.BugDict]) -> list[int]:
    """Get IDs of bugs which regressed, were regressed by or are blocked by the given bugs."""
    return list(
        {
            bug_id
            for bug in bugs
            for field in ("regressed_by", "regressions", "blocks")
            for bug_id in bug[field]
        }
    )


def handle_missing_fields(
    bugs: list[bugzilla.BugDict], fields: list[str], max_tries: int = 2
) -> int:
    """Handle bugs that are missing a mandatory field.

    This function will try to re-download the given bugs that are missing any of
    the given fields and delete them if they are still missing a field after the
    maximum number of tries.

    Args:
        bugs: The bugs to check.
        fields: The list of field names to check for.
        max_tries: The maximum number of tries to re-download the bugs.

    Returns:
        Number of bugs that were deleted.
    """
    for trial_number in range(1, max_tries + 2):
        missing_field_bug_ids = {
            bug["id"] for bug in bugs if any(field not in bug for field in fields)
        }

        if not missing_field_bug_ids:
            return 0

        bugzilla.delete_bugs(lambda bug, ids=missing_field_bug_ids: bug["id"] in ids)

        if trial_number > max_tries:
            break

        logger.info(
            "Re-downloading %d bugs, as they were missing the fields (re-trial %d of %d)",
            len(missing_field_bug_ids),
            trial_number,
            max_tries,
        )
        bugs = bugzilla.download_bugs(missing_field_bug_ids, existing_ids=())

    logger.info(
        "Deleted %d bugs as we couldn't retrieve their missing fields",
        len(missing_field_bug_ids),
    )

    return len(missing_field_bug_ids)


def main() -> None:
    description = "Retrieve and extract the information from Bugzilla instance"
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--limit",
        type=int,
        help="Only download the N oldest bugs, used mainly for integration tests",
    )

    # Parse args to show the help if `--help` is passed
    args = parser.parse_args()

    retriever = Retriever()
    retriever.retrieve_bugs(args.limit)


if __name__ == "__main__":
    main()
