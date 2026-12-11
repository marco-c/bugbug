import logging
import os
import shutil
import subprocess
import time
from functools import cache
from pathlib import Path
from typing import Self

import mozdevice
from mozdevice.adb import ADBDEVICES

from .helpers import terminate

logger = logging.getLogger(__name__)
AVD_NAME = "autowebcompat"
EMULATOR_LOG = Path("/tmp/android-emulator.log")
DEVICE_SERIAL = "emulator-5554"
BOOT_TIMEOUT = 300
BOOT_POLL = 5


def available() -> bool:
    return (
        shutil.which("emulator") is not None
        and shutil.which("adb") is not None
        and os.access("/dev/kvm", os.R_OK | os.W_OK)
    )


class AndroidError(Exception):
    """Raised when the emulator or a device operation fails."""


def device() -> mozdevice.ADBDevice:
    """Return the mozdevice object for running adb commands on the emulator.

    mozdevice creates it on the first call and returns the same object after
    that. Creating it waits until Android has finished booting.
    """
    return mozdevice.ADBDeviceFactory(
        device=DEVICE_SERIAL,
        device_ready_retry_wait=BOOT_POLL,
        device_ready_retry_attempts=BOOT_TIMEOUT // BOOT_POLL,
    )


@cache
def launcher_activity(package: str) -> str:
    """Return the activity that opens when the app's icon is tapped.

    Fenix can't be started by package name alone, so we need its activity.
    """
    output = device().shell_output(
        "cmd package query-activities --components "
        "-a android.intent.action.MAIN -c android.intent.category.LAUNCHER "
        f"-p {package}"
    )
    for line in output.split():
        if line.startswith(f"{package}/"):
            return line.removeprefix(f"{package}/")
    raise AndroidError(f"No launcher activity found for {package}: {output.strip()}")


def start_app(package: str, url: str | None = None) -> None:
    """Launch an app or bring it to the foreground, optionally at a URL."""
    device().launch_application(
        package,
        launcher_activity(package),
        "android.intent.action.VIEW"
        if url is not None
        else "android.intent.action.MAIN",
        url=url,
        fail_if_running=False,
        grant_runtime_permissions=False,
    )


def wait_for_boot(
    process: subprocess.Popen, timeout: int = BOOT_TIMEOUT
) -> mozdevice.ADBDevice:
    """Wait until the emulator has booted and return its mozdevice object."""
    host = mozdevice.ADBHost()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # If the emulator process has exited, it will never boot, so stop
        # now instead of waiting for the timeout.
        if process.poll() is not None:
            raise AndroidError(
                f"emulator exited with {process.returncode} before booting"
            )
        states = {d["device_serial"]: d["state"] for d in host.devices()}
        if states.get(DEVICE_SERIAL) == "device":
            emulator_device = device()
            logger.info("emulator booted")
            return emulator_device
        time.sleep(BOOT_POLL)
    raise AndroidError(f"emulator was not listed by adb within {timeout}s")


class AndroidEmulator:
    """The emulator process, which can be restarted if Android stops working.

    Use it as a context manager: the emulator starts on entry and stops on
    exit.
    """

    def __init__(self, logcat_path: Path | None = None) -> None:
        self.logcat_path = logcat_path
        self.process: subprocess.Popen | None = None
        self.logcat_process: subprocess.Popen | None = None
        self.device: mozdevice.ADBDevice | None = None

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()

    def start(self) -> None:
        """Start the emulator and wait for it to boot."""
        mozdevice.ADBHost().start_server()
        cmd = [
            "emulator",
            "-avd",
            AVD_NAME,
            "-no-boot-anim",
            "-no-snapshot",
            "-accel",
            "on",
            "-gpu",
            "swiftshader",
            "-camera-back",
            "emulated",
            "-camera-front",
            "emulated",
        ]
        logger.info("starting emulator %s", AVD_NAME)
        with EMULATOR_LOG.open("a") as log:
            self.process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            self.device = wait_for_boot(self.process)
        except Exception:
            logger.error(
                "Emulator log tail:\n%s",
                EMULATOR_LOG.read_text(errors="replace")[-4000:],
            )
            self.stop()
            raise
        if self.logcat_path is not None:
            self.start_logcat()

    def start_logcat(self) -> None:
        assert self.logcat_path is not None
        with self.logcat_path.open("a") as f:
            f.write(f"--- emulator {AVD_NAME} booted ---\n")
            f.flush()
            self.logcat_process = subprocess.Popen(
                [
                    "adb",
                    "-s",
                    DEVICE_SERIAL,
                    "logcat",
                    "-v",
                    "threadtime",
                    "Trace:S",
                    "StrictMode:S",
                    "ExchangeService:S",
                ],
                stdout=f,
                stderr=subprocess.STDOUT,
            )

    def stop(self) -> None:
        """Stop the logcat stream, then stop the emulator."""
        if self.logcat_process is not None:
            terminate(self.logcat_process)
            self.logcat_process = None
        if self.process is None:
            return
        terminate(self.process)
        self.process = None
        self.device = None
        # mozdevice keeps the device object it created. Remove it, so the
        # next device() call connects to the new emulator.
        ADBDEVICES.pop(DEVICE_SERIAL, None)

    def restart(self) -> None:
        logger.warning("Restarting the Android emulator")
        self.stop()
        self.start()

    def healthy(self) -> bool:
        if self.process is None or self.process.poll() is not None:
            return False
        assert self.device is not None
        try:
            # When Android's core process crashes and doesn't come back,
            # these services are missing and no app can be installed or started.
            output = self.device.shell_output(
                "service check activity; service check package", timeout=30
            )
        except (mozdevice.ADBError, mozdevice.ADBTimeoutError) as e:
            logger.warning("Emulator health check failed: %s", e)
            return False
        if "not found" in output:
            logger.warning("Emulator is missing system services: %s", output)
            return False
        return True
