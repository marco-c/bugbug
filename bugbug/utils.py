# -*- coding: utf-8 -*-
# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this file,
# You can obtain one at http://mozilla.org/MPL/2.0/.

import concurrent.futures
import errno
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import tarfile
import urllib.parse
from collections import deque
from compression import zstd
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import cache, partial
from importlib.metadata import PackageNotFoundError
from time import monotonic
from typing import Any, Callable, Iterator

import boto3
import botocore
import dateutil.parser
import libmozdata
import lmdb
import psutil
import requests
import taskcluster
import tenacity
from requests.packages.urllib3.util.retry import Retry

from bugbug import get_bugbug_version, profiling

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_taskcluster_root_url() -> str:
    """Return the root URL of the Taskcluster deployment we run on.

    Workers set TASKCLUSTER_ROOT_URL in every task. Elsewhere, such as for local
    runs, it must be set explicitly.
    """
    root_url = os.environ.get("TASKCLUSTER_ROOT_URL")
    if not root_url:
        logger.error(
            "TASKCLUSTER_ROOT_URL is not set: set it to the root URL of the "
            "Taskcluster deployment to use"
        )
        raise RuntimeError("TASKCLUSTER_ROOT_URL must be set")
    return root_url.rstrip("/")


def index_url(path: str) -> str:
    """Return the URL of `path` in the Taskcluster index, e.g. of an artifact.

    Indexed artifacts (DBs, models, reports) are read from the deployment we run
    on, unless BUGBUG_INDEX_ROOT_URL names another deployment to read them from.
    """
    root_url = os.environ.get("BUGBUG_INDEX_ROOT_URL") or get_taskcluster_root_url()
    return f"{root_url.rstrip('/')}/api/index/v1/task/{path}"


def lazy_index_url(path: str) -> Callable[[], str]:
    """Return a function that returns `index_url(path)`.

    For URLs that are defined when a module is imported, but only needed once
    it downloads something.
    """
    return partial(index_url, path)


def split_tuple_generator(generator):
    second_filled = False
    q = deque()

    def first_iter():
        nonlocal second_filled

        for first, second in generator():
            yield first
            if not second_filled:
                q.append(second)

        second_filled = True

    return first_iter, q


def numpy_to_dict(array):
    return {name: array[name].squeeze(axis=1) for name in array.dtype.names}


def to_array(val):
    import scipy.sparse

    if isinstance(val, scipy.sparse.csr_matrix):
        return val.toarray()

    return val


def get_taskcluster_options() -> dict:
    """Get the Taskcluster setup options according to current environment.

    The current environment could be local.
    """
    options = taskcluster.optionsFromEnvironment()
    proxy_url = os.environ.get("TASKCLUSTER_PROXY_URL")

    if proxy_url is not None:
        # Always use proxy url when available
        options["rootUrl"] = proxy_url

    if "rootUrl" not in options:
        # Always have a value in root url
        options["rootUrl"] = get_taskcluster_root_url()

    return options


def get_secret(secret_id: str, default_value: str | None = None) -> Any:
    """Return the secret value."""
    env_variable_name = f"BUGBUG_{secret_id}"

    # Try in the environment first
    secret_from_env = os.environ.get(env_variable_name)

    if secret_from_env:
        return secret_from_env

    # If not in env, try with TC if we have the secret id
    tc_secret_id = os.environ.get("TC_SECRET_ID")

    if tc_secret_id:
        secrets = taskcluster.Secrets(get_taskcluster_options())
        secret_bucket = secrets.get(tc_secret_id)

        return secret_bucket["secret"].get(secret_id, default_value)

    elif default_value is not None:
        return default_value

    else:
        raise ValueError("Failed to find secret {}".format(secret_id))


def get_s3_credentials() -> dict:
    auth = taskcluster.Auth(get_taskcluster_options())
    response = auth.awsS3Credentials("read-write", "communitytc-bugbug", "data/")
    return response["credentials"]


def upload_s3(paths: list[str]) -> None:
    credentials = get_s3_credentials()

    client = boto3.client(
        "s3",
        aws_access_key_id=credentials["accessKeyId"],
        aws_secret_access_key=credentials["secretAccessKey"],
        aws_session_token=credentials["sessionToken"],
    )
    transfer = boto3.s3.transfer.S3Transfer(client)

    for path in paths:
        assert path.startswith("data/")
        transfer.upload_file(path, "communitytc-bugbug", path)


def exists_s3(path: str) -> bool:
    credentials = get_s3_credentials()

    client = boto3.client(
        "s3",
        aws_access_key_id=credentials["accessKeyId"],
        aws_secret_access_key=credentials["secretAccessKey"],
        aws_session_token=credentials["sessionToken"],
    )

    try:
        client.head_object(Bucket="communitytc-bugbug", Key=path)
        return True
    except botocore.exceptions.ClientError as e:
        if e.response["Error"]["Code"] == "404":
            return False
        raise


def list_s3(prefix: str) -> set[str]:
    """Return the set of all S3 keys under *prefix* in the bugbug bucket."""
    credentials = get_s3_credentials()

    client = boto3.client(
        "s3",
        aws_access_key_id=credentials["accessKeyId"],
        aws_secret_access_key=credentials["secretAccessKey"],
        aws_session_token=credentials["sessionToken"],
    )

    keys: set[str] = set()
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket="communitytc-bugbug", Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.add(obj["Key"])
    return keys


@profiling.marker("Download", "{url}")
def download_check_etag(url, path=None):
    session = get_session(urllib.parse.urlparse(url).netloc)
    r = session.head(url, allow_redirects=True)
    r.raise_for_status()

    if path is None:
        path = url.split("/")[-1]

    new_etag = r.headers["ETag"]

    try:
        with open(f"{path}.etag", "r") as f:
            old_etag = f.read()
    except IOError:
        old_etag = None

    if old_etag == new_etag:
        return False

    r = session.get(
        url,
        stream=True,
        headers={
            "User-Agent": get_user_agent(),
        },
    )
    r.raise_for_status()

    with open(path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1048576):
            f.write(chunk)

    r.raise_for_status()

    with open(f"{path}.etag", "w") as f:
        f.write(new_etag)

    return True


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def parse_timestamp(value: str | None) -> datetime | None:
    """Parse an ISO 8601 timestamp, treating a missing zone as UTC."""
    if not value:
        return None
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def get_last_modified(url: str) -> datetime | None:
    session = get_session(urllib.parse.urlparse(url).netloc)
    r = session.head(url, allow_redirects=True)

    if r.status_code == 404:
        return None

    r.raise_for_status()

    if "Last-Modified" not in r.headers:
        return None

    return dateutil.parser.parse(r.headers["Last-Modified"])


def _model_artifact_url(model_name: str) -> str | None:
    """Return the model's `artifact_url` if published outside the Taskcluster index."""
    # Imported here to avoid a circular import (model modules import utils).
    from bugbug.models import get_model_class

    try:
        model_class = get_model_class(model_name)
    except ValueError:
        # Models missing from the registry may still exist in the Taskcluster
        # index, so let download_model() try the index.
        return None

    return getattr(model_class, "artifact_url", None)


def download_model(model_name: str) -> str:
    """Download a model and unpack it to a `{model_name}model` directory.

    Models are fetched from the Taskcluster index, unless the registered model
    class declares an `artifact_url`, in which case that URL is used instead.
    """
    path = f"{model_name}model"
    archive = f"{path}.tar.zst"

    url = _model_artifact_url(model_name)
    if url is None:
        version = os.getenv("TAG")
        if not version:
            try:
                version = f"v{get_bugbug_version()}"
            except PackageNotFoundError:
                version = "latest"
        url = index_url(
            f"project.bugbug.train_{model_name}.{version}/artifacts/public/{archive}"
        )

    logger.info("Downloading %s...", url)
    # Save it under our own name; the URL can end in anything.
    updated = download_check_etag(url, archive)
    if updated:
        extract_tar_zst(archive)
        os.remove(archive)
    assert os.path.exists(path), "Decompressed directory exists"
    return path


def zstd_compress(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    try:
        subprocess.run(["zstdmt", "-f", path], check=True)
    except FileNotFoundError as error:
        logger.warning(
            "%s. Falling back to compression.zstd API, which could be slower.", error
        )
        with (
            open(path, "rb") as input_f,
            zstd.ZstdFile(f"{path}.zst", "wb") as output_f,
        ):
            shutil.copyfileobj(input_f, output_f)


@profiling.marker("Extract", "{path}.zst")
def zstd_decompress(path: str) -> None:
    if not os.path.exists(f"{path}.zst"):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    try:
        subprocess.run(["zstdmt", "-df", f"{path}.zst"], check=True)
    except FileNotFoundError as error:
        logger.warning(
            "%s. Falling back to compression.zstd API, which could be slower.", error
        )
        with (
            zstd.ZstdFile(f"{path}.zst", "rb") as input_f,
            open(path, "wb") as output_f,
        ):
            shutil.copyfileobj(input_f, output_f)


@contextmanager
def open_tar_zst(path: str, mode: str) -> Iterator[tarfile.TarFile]:
    if mode == "w":
        # Use one worker per CPU, if libzstd was built with multithreading support.
        _, max_workers = zstd.CompressionParameter.nb_workers.bounds()
        options: dict[int, int] = {
            zstd.CompressionParameter.nb_workers: min(os.cpu_count() or 1, max_workers)
        }
        with (
            zstd.ZstdFile(path, "wb", options=options) as compressor,
            tarfile.open(mode="w|", fileobj=compressor) as tar,
        ):
            yield tar
    elif mode == "r":
        with (
            zstd.ZstdFile(path, "rb") as reader,
            tarfile.open(mode="r|", fileobj=reader) as tar,
        ):
            yield tar
    else:
        raise AssertionError(f"Unexpected mode: {mode}")


# Using tar directly is twice as fast than through Python!
def create_tar_zst(path: str) -> None:
    inner_path = path[: -len(".tar.zst")]

    if not os.path.exists(inner_path):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), inner_path)

    try:
        subprocess.run(["tar", "-I", "zstdmt", "-cf", path, inner_path], check=True)
    except subprocess.CalledProcessError as error:
        logger.warning(
            "%s. Falling back to compression.zstd API, which could be slower.", error
        )
        with open_tar_zst(path, "w") as tar:
            tar.add(inner_path)


@profiling.marker("Extract", "{path}")
def extract_tar_zst(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), path)

    try:
        subprocess.run(["tar", "-I", "zstdmt", "-xf", path], check=True)
    except subprocess.CalledProcessError as error:
        logger.warning(
            "%s. Falling back to compression.zstd API, which could be slower.", error
        )
        with open_tar_zst(path, "r") as tar:
            tar.extractall()


def extract_file(path: str) -> None:
    inner_path, _ = os.path.splitext(path)

    if str(path).endswith(".tar.zst"):
        extract_tar_zst(path)
    elif str(path).endswith(".zst"):
        zstd_decompress(inner_path)
    else:
        raise AssertionError(f"Unexpected compression type for {path}")


class CustomJsonEncoder(json.JSONEncoder):
    """A custom Json Encoder to support Numpy types."""

    def default(self, obj):
        try:
            return obj.item()
        except ValueError, IndexError, AttributeError, TypeError:
            pass

        return super().default(obj)


class ExpQueue:
    def __init__(self, start_day: int, maxlen: int, default: Any) -> None:
        self.list = deque([default] * maxlen, maxlen=maxlen)
        self.start_day = start_day - (maxlen - 1)
        self.default = default

    def __deepcopy__(self, memo):
        result = ExpQueue.__new__(ExpQueue)

        # We don't need to deepcopy the list, as elements in the list are immutable.
        result.list = self.list.copy()
        result.start_day = self.start_day
        result.default = self.default

        return result

    @property
    def last_day(self) -> int:
        assert self.list.maxlen is not None
        return self.start_day + (self.list.maxlen - 1)

    def __getitem__(self, day: int) -> Any:
        assert day >= self.start_day, (
            f"Can't get a day ({day}) from earlier than start day ({self.start_day})"
        )

        if day < 0:
            return self.default

        if day > self.last_day:
            return self.list[-1]

        return self.list[day - self.start_day]

    def __setitem__(self, day: int, value: Any) -> None:
        assert self.list.maxlen is not None
        if day == self.last_day:
            self.list[day - self.start_day] = value
        elif day > self.last_day:
            last_val = self.list[-1]
            # The skipped days have the value of the last day, then the value is
            # added for the new day.
            range_end = min(day - self.last_day, self.list.maxlen) - 1
            if range_end > 0:
                self.list.extend(last_val for _ in range(range_end))

            self.start_day = day - (self.list.maxlen - 1)

            self.list.append(value)
        else:
            raise AssertionError("Can't insert in the past")

        assert day == self.last_day


class ExpCommits:
    """The commits until each of the last days (see ExpQueue), e.g. the ones touching a file.

    Commits are only added on the latest day, so the commits until any day are the first ones
    until the latest day: they are stored once, with their number until each day.
    """

    def __init__(self, start_day: int, maxlen: int) -> None:
        self.commits: list[str] = []
        self.counts = ExpQueue(start_day, maxlen, 0)

    def __deepcopy__(self, memo):
        result = ExpCommits.__new__(ExpCommits)
        # We don't need to deepcopy the commits, as they are immutable.
        result.commits = self.commits.copy()
        result.counts = self.counts.__deepcopy__(memo)
        return result

    def __getitem__(self, day: int) -> list[str]:
        return self.commits[: self.counts[day]]

    def append(self, day: int, commit: str) -> None:
        self.commits.append(commit)
        self.counts[day] = len(self.commits)


class LMDBDict:
    def __init__(self, path: str, readonly: bool = False):
        self.readonly = readonly
        self.db = lmdb.open(
            path,
            map_size=68719476736,
            metasync=False,
            sync=False,
            meminit=False,
            readonly=readonly,
        )
        self.txn = self.db.begin(buffers=True, write=not readonly)
        self.closed = False

    def close(self, commit: bool = True) -> None:
        """Close the DB, committing the changes, or discarding them when `commit` is False.

        Closing a closed DB does nothing, e.g. when a shelve.Shelf closes it after it was aborted.
        """
        if self.closed:
            return
        self.closed = True
        if commit:
            self.txn.commit()
            if not self.readonly:
                self.db.sync()
        else:
            self.txn.abort()
        self.db.close()

    def __contains__(self, key: bytes) -> bool:
        return self.txn.get(key) is not None

    def __getitem__(self, key: bytes) -> Any:
        val = self.txn.get(key)
        if val is None:
            raise KeyError
        return val

    def __setitem__(self, key: bytes, value: Any) -> None:
        self.txn.put(key, value, dupdata=False)

    def keys(self):
        cursor = self.txn.cursor()
        for key, _value in cursor:
            yield key.tobytes()

    def get(self, key: bytes, default: Any = None) -> Any:
        return self.txn.get(key, default)


def get_free_tcp_port() -> int:
    tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tcp.bind(("", 0))
    addr, port = tcp.getsockname()
    tcp.close()
    return port


class ThreadPoolExecutorResult(concurrent.futures.ThreadPoolExecutor):
    def __init__(self, *args, **kwargs):
        self.futures = []
        super(ThreadPoolExecutorResult, self).__init__(*args, **kwargs)

    def submit(self, *args, **kwargs):
        future = super(ThreadPoolExecutorResult, self).submit(*args, **kwargs)
        self.futures.append(future)
        return future

    def __exit__(self, *args):
        try:
            for future in concurrent.futures.as_completed(self.futures):
                future.result()
        except Exception as e:
            for future in self.futures:
                future.cancel()
            raise e
        return super(ThreadPoolExecutorResult, self).__exit__(*args)


@cache
def get_session(name: str) -> requests.Session:
    session = requests.Session()

    retry = Retry(total=9, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])

    # Default HTTPAdapter uses 10 connections. Mount custom adapter to increase
    # that limit. Connections are established as needed, so using a large value
    # should not negatively impact performance.
    http_adapter = requests.adapters.HTTPAdapter(
        pool_connections=50, pool_maxsize=50, max_retries=retry
    )
    session.mount("https://", http_adapter)
    session.mount("http://", http_adapter)

    return session


def get_user_agent():
    return get_secret("USER_AGENT", "bugbug")


def setup_libmozdata():
    libmozdata.config.set_config(libmozdata.config.ConfigEnv())
    os.environ["LIBMOZDATA_CFG_USER-AGENT_NAME"] = get_user_agent()


def setup_mozci():
    from mozci import config

    config.set(user_agent=get_user_agent())


@tenacity.retry(
    stop=tenacity.stop_after_attempt(7),
    wait=tenacity.wait_exponential(multiplier=2, min=2),
    reraise=True,
)
@profiling.marker("hg.mozilla.org", "automationrelevance {branch} {revision}")
def get_automationrelevance(branch: str, revision: str) -> dict:
    response = get_session("hgmo").get(
        f"https://hg.mozilla.org/{branch}/json-automationrelevance/{revision}",
        headers={
            "User-Agent": get_user_agent(),
        },
    )
    response.raise_for_status()
    # Commit messages can contain escaped lone surrogates (e.g. half of an emoji), which
    # orjson refuses to serialize when the data is written to a DB.
    return replace_lone_surrogates(response.json())


def replace_lone_surrogates(obj: Any) -> Any:
    """Replace lone surrogates in the strings of a JSON object with U+FFFD."""
    if isinstance(obj, str):
        return obj.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    if isinstance(obj, list):
        return [replace_lone_surrogates(item) for item in obj]
    if isinstance(obj, dict):
        return {
            replace_lone_surrogates(key): replace_lone_surrogates(value)
            for key, value in obj.items()
        }
    return obj


def get_hgmo_stack_changesets(branch: str, revision: str) -> list[dict]:
    """Load the automationrelevance changesets in the stack for a given revision.

    Each item is the raw hg.mozilla.org changeset object (``node``, ``desc``,
    ``author``, ``parents``, ``backsoutnodes``, ...).
    """
    automation_relevance = get_automationrelevance(branch, revision)

    def should_skip(changeset):
        # Analyze all changesets if we are not on try.
        if branch != "try":
            return False

        # Don't analyze public changesets, as they are not relevant for a try
        # push.
        if changeset["phase"] != "draft":
            return True

        # Don't analyze empty changesets.
        if len(changeset["files"]) == 0:
            return True

        # Don't analyze changesets which simply specify try parameters.
        return changeset["files"] == ["try_task_config.json"]

    return [c for c in automation_relevance["changesets"] if not should_skip(c)]


def get_hgmo_stack(branch: str, revision: str) -> list[bytes]:
    """Load the nodes of patches in the stack for a given revision."""
    return [
        c["node"].encode("ascii") for c in get_hgmo_stack_changesets(branch, revision)
    ]


def get_physical_cpu_count() -> int:
    return psutil.cpu_count(logical=False)


def extract_metadata(body: str) -> dict:
    """Extract metadata as dict from github issue body.

    Extract all metadata items and return a dictionary
    Example metadata format: <!-- @public_url: *** -->
    """
    match_list = re.findall(r"<!--\s@(\w+):\s(.+)\s-->", body)
    return dict(match_list)


def extract_private(issue_body: str) -> tuple | None:
    """Extract private issue information from public issue body.

    Parse public issue body and extract private issue number and
    its owner/repository (webcompat repository usecase)
    """
    private_url = extract_metadata(issue_body).get("private_url", "").strip()
    private_issue_path = urllib.parse.urlparse(private_url).path

    if private_issue_path:
        owner, repo, _, number = tuple(private_issue_path.split("/")[1:])
        return owner, repo, number

    return None


def escape_markdown(text: str) -> str:
    return (
        text.replace("*", "\\*")
        .replace("`", "\\`")
        .replace("_", "\\_")
        .replace("~", "\\~")
        .replace(">", "\\>")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace("(", "\\(")
        .replace(")", "\\)")
        .replace("|", "\\|")
    )


def keep_as_is(x):
    """A tokenizer that does nothing."""
    return x


def hg2git(hash: str) -> str:
    r = get_session("lando").get(f"https://lando.moz.tools/api/hg2git/firefox/{hash}")
    r.raise_for_status()
    return r.json()["git_hash"]


def git2hg(hash: str) -> str:
    r = get_session("lando").get(f"https://lando.moz.tools/api/git2hg/firefox/{hash}")
    r.raise_for_status()
    return r.json()["hg_hash"]


def get_github_try_task_config(repo: str, rev: str, token: str | None = None) -> dict:
    """Get the try_task_config.json of a revision of a GitHub repository (e.g. "mozilla-firefox/firefox-dev").

    The request is authenticated with `token`, if any, e.g. for private repositories.
    """
    headers = {"User-Agent": get_user_agent()}
    if token:
        headers["Authorization"] = f"token {token}"
    r = get_session("github").get(
        f"https://raw.githubusercontent.com/{repo}/{rev}/try_task_config.json",
        headers=headers,
    )
    r.raise_for_status()
    return r.json()


class StepTimer:
    """Log how long each step of a sequence took, to find out which ones are slow."""

    def __init__(self, logger: logging.Logger) -> None:
        self.logger = logger
        self.start = monotonic()

    def done(self, step: str) -> None:
        now = monotonic()
        self.logger.info("%s took %.2f s", step, now - self.start)
        profiling.record_marker("Step", self.start, now, step)
        self.start = now
