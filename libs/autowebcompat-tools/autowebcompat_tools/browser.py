import json
import logging
import os
import platform
import stat
import sys
import tempfile
import time
import zipfile
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from urllib.request import urlopen

import mozdownload
import mozinstall
import requests
from claude_agent_sdk.types import McpStdioServerConfig

from . import android_emulator
from .android_emulator import device
from .mcp_servers import (
    build_android_chrome_devtools_server,
    build_android_firefox_devtools_server,
    build_chrome_devtools_server,
    build_firefox_devtools_server,
)
from .setup_profile import setup_profile

logger = logging.getLogger(__name__)

# How many earlier days of Nightly to try if the latest build can't be fetched.
NIGHTLY_FALLBACK_DAYS = 3


def install_firefox(
    channel: Literal["nightly"] | Literal["stable"] | Literal["esr"],
) -> Path:
    install_dir = tempfile.mkdtemp(prefix=f"firefox-{channel}-", dir=Path.home())

    # mozdownload doesn't correctly get arm builds for arm linux
    mozdownload_platform = (
        "linux-arm64" if platform.machine() in ("aarch64", "arm64") else None
    )

    kwargs = {}
    if channel == "nightly":
        scraper_type = "daily"
        kwargs["branch"] = "mozilla-central"
    else:
        scraper_type = "release"
        if channel == "stable":
            version = "latest"
        else:
            assert channel == "esr"
            version = "latest-esr"
        kwargs["version"] = version

    logger.info("downloading Firefox %s...", channel)
    scraper = None
    # The newest Nightly's folder is sometimes not yet listed on the archive,
    # in which case mozdownload raises NotFoundError; fall back to earlier days.
    for days_back in range(NIGHTLY_FALLBACK_DAYS + 1 if channel == "nightly" else 1):
        if days_back:
            day = datetime.now(UTC).date() - timedelta(days=days_back)
            kwargs["date"] = day.isoformat()
            logger.warning("falling back to Firefox nightly from %s", day)
        try:
            scraper = mozdownload.FactoryScraper(
                scraper_type,
                platform=mozdownload_platform,
                destination=str(install_dir),
                **kwargs,
            )
            break
        except mozdownload.errors.NotFoundError:
            if days_back == NIGHTLY_FALLBACK_DAYS or channel != "nightly":
                raise
            logger.exception("could not find Firefox nightly build")
    archive = scraper.download()

    install_path = mozinstall.install(archive, str(install_dir))
    binary = Path(mozinstall.get_binary(install_path, "firefox"))

    logger.info("installed Firefox at %s", binary)
    return binary


class Browser(ABC):
    name: str

    @abstractmethod
    def script_env(self) -> dict[str, str]:
        """Environment variables that point a reproduction script at this browser."""

    @abstractmethod
    def devtools_server(
        self,
        *,
        headless: bool,
        privileged: bool = False,
        extensions: Sequence[str] = (),
    ) -> McpStdioServerConfig: ...

    @abstractmethod
    def reset(self) -> None:
        """Start the next session from a clean profile."""


class LocalBrowser(Browser):
    def __init__(self, name: Literal["firefox", "chrome"], path: Path) -> None:
        self.name = name
        self.path = path

    def __str__(self) -> str:
        return str(self.path)

    def script_env(self) -> dict[str, str]:
        return {"BROWSER": self.name, "BROWSER_BIN": str(self.path)}

    def devtools_server(
        self,
        *,
        headless: bool,
        privileged: bool = False,
        extensions: Sequence[str] = (),
    ) -> McpStdioServerConfig:
        if self.name == "chrome":
            return build_chrome_devtools_server(self.path, headless=headless)
        return build_firefox_devtools_server(
            self.path,
            headless=headless,
            enable_privileged_context=privileged,
            profile_path=setup_profile(self.path, extensions),
        )

    def reset(self) -> None:
        """Nothing to do: every local session launches with a new profile."""


class FirefoxBrowsers:
    def __init__(self) -> None:
        self._nightly: LocalBrowser | None = None
        self._esr: LocalBrowser | None = None
        self._stable: LocalBrowser | None = None

    @property
    def nightly(self) -> LocalBrowser:
        if self._nightly is None:
            self._nightly = LocalBrowser("firefox", install_firefox(channel="nightly"))
        return self._nightly

    @property
    def stable(self) -> LocalBrowser:
        if self._stable is None:
            self._stable = LocalBrowser("firefox", install_firefox(channel="stable"))
        return self._stable

    @property
    def esr(self) -> LocalBrowser:
        if self._esr is None:
            self._esr = LocalBrowser("firefox", install_firefox(channel="esr"))
        return self._esr


def chrome_platform() -> str:
    """Chrome for Testing platform string for the current host."""
    system = platform.system()
    machine = platform.machine().lower()
    if system == "Linux":
        if machine not in {"x86_64", "amd64"}:
            raise RuntimeError(
                "Chrome for Testing has no linux build for "
                f"{platform.machine()}; only x86_64/amd64 is supported. Run the "
                "agent image as linux/amd64, e.g. DOCKER_DEFAULT_PLATFORM=linux/amd64."
            )
        return "linux64"
    if system == "Darwin":
        return "mac-arm64" if machine in {"arm64", "aarch64"} else "mac-x64"
    if system == "Windows":
        return "win64" if machine in {"x86_64", "amd64"} else "win32"
    raise RuntimeError(f"Unsupported platform for Chrome for Testing: {system}")


def resolve_chrome_download_url(channel: str, cft_platform: str) -> str:
    """Look up the Chrome for Testing download URL for a channel + platform."""
    versions_url = (
        "https://googlechromelabs.github.io/chrome-for-testing/"
        "last-known-good-versions-with-downloads.json"
    )
    response = requests.get(versions_url, timeout=120)
    response.raise_for_status()
    data = response.json()

    entry = data["channels"][channel.capitalize()]
    logger.info("Chrome for Testing %s: version %s", channel, entry["version"])

    for download in entry["downloads"]["chrome"]:
        if download["platform"] == cft_platform:
            return download["url"]

    raise RuntimeError(
        f"no Chrome for Testing '{cft_platform}' download in {channel} channel"
    )


def chrome_binary_path(install_dir: Path, cft_platform: str) -> Path:
    """Path to the Chrome for Testing binary within the unpacked archive.

    Chrome for Testing uses a different executable name/layout per platform:
    on macOS it is inside an `.app` bundle, on Windows it is `chrome.exe`,
    and on Linux it is a `chrome`.
    """
    package = install_dir / f"chrome-{cft_platform}"
    if cft_platform.startswith("mac"):
        return (
            package
            / "Google Chrome for Testing.app"
            / "Contents"
            / "MacOS"
            / "Google Chrome for Testing"
        )
    if cft_platform.startswith("win"):
        return package / "chrome.exe"
    return package / "chrome"


def unzip(archive: Path, dest: Path) -> None:
    """Extract a zip, preserving unix permission bits and recreating symlinks.

    This keeps the Chrome binary executable and, on macOS, keeps the ``.app``
    bundle's internal symlinks intact.

    Adapted from wpt's tools/wpt/utils.py::unzip.
    """
    with zipfile.ZipFile(archive) as zip_data:
        for info in zip_data.infolist():
            # external_attr's two high bytes carry the unix st_mode, but only
            # when the archive was created on a unix system (create_system == 3).
            # A DOS/Windows-created archive, or extraction on Windows, carries no
            # useful permission info, so fall back to a plain extract there.
            if info.create_system == 0 or sys.platform == "win32":
                zip_data.extract(info, path=dest)
                continue

            st_mode = info.external_attr >> 16
            dst_path = os.path.join(dest, info.filename)
            if stat.S_ISLNK(st_mode):
                # Symlinks are stored as files whose contents are the target;
                # recreate the link rather than extracting it as a file.
                link_target = zip_data.read(info)
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                if os.path.islink(dst_path):
                    os.unlink(dst_path)
                os.symlink(link_target, dst_path)
            else:
                zip_data.extract(info, path=dest)
                # Preserve the permission bits (rwxrwxrwx) only, dropping the
                # sticky/setuid/setgid bits.
                os.chmod(dst_path, st_mode & 0o777)


def install_chrome(channel: Literal["stable"] = "stable") -> Path:
    """Download Chrome for Testing and return the browser binary path."""
    cft_platform = chrome_platform()
    install_dir = Path(tempfile.mkdtemp(prefix=f"chrome-{channel}-", dir=Path.home()))

    url = resolve_chrome_download_url(channel, cft_platform)
    archive = install_dir / f"chrome-{cft_platform}.zip"

    logger.info("downloading Chrome for Testing from %s", url)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with archive.open("wb") as out:
            for chunk in response.iter_content(chunk_size=1 << 20):
                if chunk:
                    out.write(chunk)

    unzip(archive, install_dir)
    archive.unlink()

    binary = chrome_binary_path(install_dir, cft_platform)
    if not binary.exists():
        raise RuntimeError(f"Chrome binary not found at {binary} after unpacking")

    logger.info("installed Chrome at %s", binary)
    return binary


class ChromeBrowsers:
    def __init__(self) -> None:
        self._stable: LocalBrowser | None = None

    @property
    def stable(self) -> LocalBrowser:
        if self._stable is None:
            self._stable = LocalBrowser("chrome", install_chrome(channel="stable"))
        return self._stable


AndroidChannel = Literal["nightly", "stable"]


class RemoteAndroidBrowser(Browser):
    @property
    @abstractmethod
    def package(self) -> str: ...

    @property
    @abstractmethod
    def endpoint(self) -> str: ...

    @abstractmethod
    def start(self, *, fresh: bool = False) -> None: ...

    @abstractmethod
    def is_ready(self) -> bool: ...

    def __str__(self) -> str:
        return f"android:{self.name}"

    def script_env(self) -> dict[str, str]:
        return {"BROWSER": self.name, "BROWSER_BIN": self.endpoint}

    def reset(self) -> None:
        self.start(fresh=True)

    @staticmethod
    def parse(value: str) -> RemoteAndroidBrowser:
        _, name, *channel = value.split(":")
        if name == "chrome":
            return AndroidChrome()
        return AndroidFirefox("nightly" if channel == ["nightly"] else "stable")

    def is_alive(self) -> bool:
        return bool(device().pidof(self.package))

    def activate(self) -> None:
        """Bring a browser forward, restoring automation if it stopped working."""
        if not self.is_ready():
            # The other browser may have replaced Android's global debug-app
            # selection. Restore it before relaunching so automation flags load.
            self.start()
            return
        android_emulator.start_app(self.package)

    def stop(self) -> None:
        device().stop_application(self.package)


class AndroidFirefox(RemoteAndroidBrowser):
    name = "firefox"
    packages: dict[AndroidChannel, str] = {
        "nightly": "org.mozilla.fenix",
        "stable": "org.mozilla.firefox",
    }
    marionette_port = 2829
    bidi_port = 9223

    def __init__(self, channel: AndroidChannel = "stable") -> None:
        self.channel = channel

    def __str__(self) -> str:
        return f"{super().__str__()}:{self.channel}"

    @property
    def package(self) -> str:
        return self.packages[self.channel]

    @property
    def endpoint(self) -> str:
        return f"ws://127.0.0.1:{self.bidi_port}/session"

    def is_ready(self) -> bool:
        return self.is_alive()

    def devtools_server(
        self,
        *,
        headless: bool,
        privileged: bool = False,
        extensions: Sequence[str] = (),
    ) -> McpStdioServerConfig:
        return build_android_firefox_devtools_server(
            self, enable_privileged_context=privileged, extensions=extensions
        )

    def install(self) -> None:
        if device().is_app_installed(self.package):
            return
        with tempfile.TemporaryDirectory(prefix="fenix-") as tmp:
            options = (
                {"branch": "mozilla-central"}
                if self.channel == "nightly"
                else {"version": "latest"}
            )
            scraper = mozdownload.FactoryScraper(
                "daily" if self.channel == "nightly" else "release",
                application="fenix",
                platform="android-x86_64",
                destination=tmp,
                **options,
            )
            apk = scraper.download()
            logger.info("installing %s", apk)
            device().install_app(apk, timeout=600)

    @classmethod
    def stop_all(cls) -> None:
        for package in cls.packages.values():
            device().stop_application(package)

        deadline = time.monotonic() + 10
        while running := [p for p in cls.packages.values() if device().pidof(p)]:
            if time.monotonic() > deadline:
                raise android_emulator.AndroidError(
                    f"Firefox packages did not stop: {running}"
                )
            time.sleep(0.2)

    def start(self, *, fresh: bool = False) -> None:
        """Launch a browser with automation enabled.

        ``fresh`` wipes Firefox's app data first, giving it a clean profile.
        Relaunches within a task keep the profile.
        """
        self.install()
        # As Nightly and stable listen on the same ports, so before
        # launching, stop any Firefox that is still running to release ports.
        self.stop_all()
        if fresh:
            output = device().shell_output(f"pm clear {self.package}")
            if "Success" not in output:
                raise android_emulator.AndroidError(
                    f"pm clear {self.package} failed: {output.strip()}"
                )
        logger.info("Starting Firefox %s: package=%s", self.channel, self.package)
        config = {
            "env": {"MOZ_REMOTE_ALLOW_SYSTEM_ACCESS": "1"},
            "args": [
                "--marionette",
                "--remote-debugging-port",
                str(self.bidi_port),
                "--remote-allow-hosts",
                "localhost,127.0.0.1",
            ],
            "prefs": {"marionette.port": self.marionette_port},
        }

        destination = f"/data/local/tmp/{self.package}-geckoview-config.yaml"
        device().shell_output(f"echo '{json.dumps(config)}' > {destination}")
        device().chmod(destination, mask="644")
        device().shell_output(f"am set-debug-app --persistent {self.package}")
        for port in (self.marionette_port, self.bidi_port):
            device().forward(f"tcp:{port}", f"tcp:{port}")
        device().launch_application(
            self.package,
            "org.mozilla.fenix.IntentReceiverActivity",
            "android.intent.action.VIEW",
            url="about:blank",
            extras={"automationtest": True},
            fail_if_running=False,
            grant_runtime_permissions=False,
        )


class AndroidChrome(RemoteAndroidBrowser):
    name = "chrome"
    devtools_port = 9222
    devtools_socket = "chrome_devtools_remote"

    @property
    def package(self) -> str:
        return "com.android.chrome"

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.devtools_port}"

    def devtools_server(
        self,
        *,
        headless: bool,
        privileged: bool = False,
        extensions: Sequence[str] = (),
    ) -> McpStdioServerConfig:
        return build_android_chrome_devtools_server(self)

    def is_ready(self) -> bool:
        try:
            with urlopen(f"{self.endpoint}/json/version", timeout=2) as response:
                version = json.load(response)
        except OSError, ValueError:
            return False
        if not version.get("webSocketDebuggerUrl"):
            return False
        logger.info(
            "%s DevTools ready on port %s", version.get("Browser"), self.devtools_port
        )
        return True

    def apply_flags(self) -> None:
        """Configure the mobile Chrome preinstalled in the system image."""
        # Select Chrome as the debug app so it reads our startup flags,
        # which skip welcome screens and configure its remote debugging socket
        destination = "/data/local/tmp/chrome-command-line"
        device().shell_output(
            "echo 'chrome --disable-fre --no-first-run --no-default-browser-check "
            f"--remote-debugging-socket-name={self.devtools_socket}' > {destination}"
        )
        device().chmod(destination, mask="644")
        device().shell_output(f"am set-debug-app --persistent {self.package}")

    def forward_devtools(self) -> None:
        """Expose Chrome's on-device DevTools socket on a host port."""
        device().forward(
            f"tcp:{self.devtools_port}", f"localabstract:{self.devtools_socket}"
        )
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if self.is_ready():
                return
            time.sleep(1)
        raise android_emulator.AndroidError(
            f"Chrome DevTools on port {self.devtools_port} did not become ready"
        )

    def start(self, *, fresh: bool = False) -> None:
        self.apply_flags()
        self.stop()
        android_emulator.start_app(self.package, "about:blank")
        self.forward_devtools()


class AndroidFirefoxBrowsers:
    nightly = AndroidFirefox("nightly")
    stable = AndroidFirefox("stable")


class AndroidChromeBrowsers:
    stable = AndroidChrome()
