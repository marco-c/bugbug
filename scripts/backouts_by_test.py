# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.
"""Count backouts by the test manifest/path whose failures were linked to them.

Uses the group-level push data, where each backed-out push carries the revision that
fixed it and the groups (test manifests, or directories for web-platform-tests) whose
failures mozci attributed to it.
"""

import argparse
import collections
import csv
import sys

from bugbug import db, test_scheduling


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--include-possible",
        action="store_true",
        help="Also count groups that are only possible (not likely) regressions.",
    )
    parser.add_argument(
        "--max-groups",
        type=int,
        help="Skip backouts linked to more than this many groups (mass failures).",
    )
    parser.add_argument("--limit", type=int, help="Only print the top N groups.")
    args = parser.parse_args()

    assert db.download(test_scheduling.PUSH_DATA_GROUP_DB)

    # A backout can fix several pushes, so collect the groups by backout revision.
    groups_by_backout: dict[str, set[str]] = collections.defaultdict(set)
    for _, fix_revision, _, possible, likely in db.read(
        test_scheduling.PUSH_DATA_GROUP_DB
    ):
        if not fix_revision:
            continue
        groups_by_backout[fix_revision].update(likely)
        if args.include_possible:
            groups_by_backout[fix_revision].update(possible)

    backouts_by_group: collections.Counter[str] = collections.Counter()
    linked = 0
    for groups in groups_by_backout.values():
        if not groups or (args.max_groups and len(groups) > args.max_groups):
            continue
        linked += 1
        backouts_by_group.update(groups)

    print(
        f"{len(groups_by_backout)} backouts, {linked} linked to test failures",
        file=sys.stderr,
    )

    writer = csv.writer(sys.stdout)
    writer.writerow(["group", "backouts"])
    writer.writerows(backouts_by_group.most_common(args.limit))


if __name__ == "__main__":
    main()
