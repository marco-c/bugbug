import subprocess


def terminate(process: subprocess.Popen, timeout: int = 30) -> None:
    """Ask a process to exit, and kill it if it's still running after ``timeout``."""
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
