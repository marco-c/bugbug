"""Download and install a prebuilt Firefox for the agent to drive."""

import configparser
import logging
import platform
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mozdownload
import mozinstall

INSTALL_DIR = Path.home() / "firefox"
BRANCH = "mozilla-central"

Channel = Literal["nightly", "beta", "release", "esr"]

RELEASE_VERSIONS: dict[str, str] = {
    "beta": "latest-beta",
    "release": "latest",
    "esr": "latest-esr",
}

logger = logging.getLogger("test-plan-generator")


@dataclass
class InstalledFirefox:
    binary: Path
    build: dict[str, str | None]


def read_build(
    binary: Path, channel: Channel, version: str | None
) -> dict[str, str | None]:
    # application.ini's Version drops the beta number and the esr suffix.
    ini = configparser.ConfigParser()
    ini.read(binary.parent / "application.ini")
    app = ini["App"] if ini.has_section("App") else {}
    return {
        "channel": channel,
        "version": version or app.get("Version"),
        "build_id": app.get("BuildID"),
        "repository": app.get("SourceRepository"),
        "revision": app.get("SourceStamp"),
    }


def install_firefox(channel: Channel = "nightly") -> InstalledFirefox:
    mozdownload_platform = (
        "linux-arm64" if platform.machine() in ("aarch64", "arm64") else None
    )

    if INSTALL_DIR.exists():
        shutil.rmtree(INSTALL_DIR)
    INSTALL_DIR.mkdir(parents=True)

    logger.info("downloading Firefox %s...", channel)
    version = None
    if channel == "nightly":
        scraper = mozdownload.FactoryScraper(
            "daily",
            branch=BRANCH,
            platform=mozdownload_platform,
            destination=str(INSTALL_DIR),
        )
    elif mozdownload_platform == "linux-arm64":
        # mozdownload can't find linux-arm64 release builds; swap the x86_64 URL.
        resolved = mozdownload.FactoryScraper(
            "release",
            version=RELEASE_VERSIONS[channel],
            platform="linux64",
            destination=str(INSTALL_DIR),
        )
        version = resolved.version
        url = resolved.url.replace("/linux-x86_64/", "/linux-aarch64/")
        scraper = mozdownload.DirectScraper(url, destination=str(INSTALL_DIR))
    else:
        scraper = mozdownload.FactoryScraper(
            "release",
            version=RELEASE_VERSIONS[channel],
            platform=mozdownload_platform,
            destination=str(INSTALL_DIR),
        )
        version = scraper.version
    archive = scraper.download()

    install_folder = mozinstall.install(archive, str(INSTALL_DIR))
    binary = Path(mozinstall.get_binary(install_folder, "firefox"))
    build = read_build(binary, channel, version)

    logger.info(
        "installed Firefox %s %s (build %s) at %s",
        channel,
        build["version"],
        build["build_id"],
        binary,
    )
    return InstalledFirefox(binary=binary, build=build)
