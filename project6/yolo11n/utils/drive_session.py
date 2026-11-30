"""Notebook background driving and motor-write guard."""

import threading


class DriveSession(object):
    def __init__(self, robot, run):
        self._robot = robot
        self._run = run
        self._motor_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None

    @property
    def active(self):
        return self._thread is not None and self._thread.is_alive()

    @property
    def stopping(self):
        return self._stop.is_set()

    def start(self):
        if self.active:
            return False
        self._stop.clear()
        self._thread = threading.Thread(target=self._drive, name="project6-drive", daemon=True)
        self._thread.start()
        return True

    def _drive(self):
        try:
            self._run(self)
        finally:
            self.stop()

    def set_motors(self, left, right):
        with self._motor_lock:
            if self.stopping:
                return False
            self._robot.set_motors(left, right)
            return True

    def stop(self):
        self._stop.set()
        with self._motor_lock:
            self._robot.stop()

    def wait(self, timeout=0.5):
        if self._thread is not None:
            self._thread.join(timeout)
        return not self.active
