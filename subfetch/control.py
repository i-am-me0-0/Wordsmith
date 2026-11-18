import threading

from .errors import StopRequested


class RunControl:
    """Pause / continue / stop for the worker thread.

    The worker calls checkpoint() between steps. Pause takes effect at the next
    checkpoint (the step in flight finishes first), so nothing is left half-written.
    """

    def __init__(self):
        self._go = threading.Event()
        self._go.set()
        self._stop = threading.Event()

    def reset(self):
        self._stop.clear()
        self._go.set()

    def pause(self):
        self._go.clear()

    def resume(self):
        self._go.set()

    def stop(self):
        self._stop.set()
        self._go.set()          # wake a paused worker so it can exit

    @property
    def stopped(self):
        return self._stop.is_set()

    @property
    def paused(self):
        return not self._go.is_set() and not self._stop.is_set()

    def checkpoint(self, on_pause=None, on_resume=None):
        if self._stop.is_set():
            raise StopRequested()
        if not self._go.is_set():
            if on_pause:
                on_pause()
            self._go.wait()
            if self._stop.is_set():
                raise StopRequested()
            if on_resume:
                on_resume()

    def sleep(self, seconds):
        """Interruptible sleep (returns early on stop)."""
        self._stop.wait(seconds)
        if self._stop.is_set():
            raise StopRequested()
