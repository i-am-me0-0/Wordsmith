from contextlib import contextmanager
import threading
import time

from .errors import StopRequested


class RunControl:
    """Pause / continue / stop for the worker thread.

    The worker calls checkpoint() between steps. Pause takes effect at the next
    checkpoint (the step in flight finishes first), so nothing is left half-written.
    """

    def __init__(self):
        self._go = threading.Event()
        self._go.set()
        self._paused = threading.Event()
        self._stop = threading.Event()
        self._on_pause = self._on_resume = None
        self._pause_deferred = 0

    def reset(self):
        self._stop.clear()
        self._paused.clear()
        self._go.set()

    def set_callbacks(self, on_pause=None, on_resume=None):
        self._on_pause, self._on_resume = on_pause, on_resume

    @contextmanager
    def defer_pause(self):
        self._pause_deferred += 1
        try:
            yield
        finally:
            self._pause_deferred -= 1

    def pause(self):
        self._go.clear()

    def resume(self):
        self._paused.clear()
        self._go.set()

    def stop(self):
        self._stop.set()
        self._go.set()          # wake a paused worker so it can exit
        self._paused.clear()

    @property
    def stopped(self):
        return self._stop.is_set()

    @property
    def paused(self):
        return self._paused.is_set()

    @property
    def pause_requested(self):
        return not self._go.is_set() and not self._stop.is_set()

    def checkpoint(self, on_pause=None, on_resume=None, before_pause=None):
        if self._stop.is_set():
            raise StopRequested()
        if not self._go.is_set() and not self._pause_deferred:
            if before_pause:
                before_pause()
            self._paused.set()
            callback = on_pause or self._on_pause
            if callback:
                callback()
            self._go.wait()
            self._paused.clear()
            if self._stop.is_set():
                raise StopRequested()
            callback = on_resume or self._on_resume
            if callback:
                callback()

    def sleep(self, seconds):
        """Interruptible delay that also acknowledges pause requests."""
        end = time.monotonic() + seconds
        while True:
            self.checkpoint()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            if self._stop.wait(min(remaining, 0.1)):
                raise StopRequested()
