import subprocess
import sys
import threading
import time

from .control import RunControl
from .errors import StopRequested, SubfetchError


def popen_flags():
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0


def kill_tree(proc):
    try:
        if sys.platform == "win32":      # ffsubsync spawns ffmpeg; kill the whole tree
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, creationflags=popen_flags())
        else:
            proc.kill()
    except Exception:
        pass


def run_cancellable(cmd, ctl=None, timeout=900):
    """Run a command, return (returncode, combined output). Honours Stop; kills on timeout."""
    ctl = ctl or RunControl()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, creationflags=popen_flags())
    except OSError as e:
        raise SubfetchError(f"could not start {cmd[0]}: {e}")
    chunks = []

    def reader():
        while True:
            b = proc.stdout.read1(4096)
            if not b:
                break
            chunks.append(b)

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    start = time.monotonic()
    while True:
        try:
            rc = proc.wait(timeout=0.3)
            break
        except subprocess.TimeoutExpired:
            if ctl.stopped:
                kill_tree(proc)
                raise StopRequested()
            if time.monotonic() - start > timeout:
                kill_tree(proc)
                raise SubfetchError(f"{cmd[0]} timed out after {timeout}s")
    t.join(2)
    return rc, b"".join(chunks).decode("utf-8", "replace")
