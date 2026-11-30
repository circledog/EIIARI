"""Latest-frame preview, adapted from Project 4's DisplayWorker."""

import threading
import time
import traceback

from .latest_slot import LatestSlot


class PreviewWorker(object):
    """Run a capped render callback outside the inference loop."""

    def __init__(self, render, max_fps=6):
        if not max_fps > 0:
            raise ValueError("max_fps must be positive")
        self._render = render
        self._period = 1.0 / max_fps
        self._slot = LatestSlot()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="project6-preview", daemon=True)
        self.error = None

    def start(self):
        self._thread.start()
        return self

    def publish(self, item):
        """Replace the pending snapshot without waiting for rendering."""
        self._slot.put(item)

    def _run(self):
        seq, next_render = 0, 0.0
        while not self._stop.is_set():
            if self._slot.wait_newer(seq) is None:
                return
            if self._stop.wait(max(0.0, next_render - time.monotonic())):
                return
            # Frames arriving during rendering or the FPS wait supersede older ones.
            seq, item = self._slot.get()
            next_render = time.monotonic() + self._period
            try:
                self._render(item)
            except Exception:
                self.error = traceback.format_exc()
                return

    def stop(self, timeout=0.2):
        """Request shutdown; return False if a render is still in progress."""
        self._stop.set()
        self._slot.close()
        if self._thread.ident is not None:
            self._thread.join(timeout)
        return not self._thread.is_alive()
