"""
Graceful, resumable stopping for long runs on time-limited machines (Kaggle sessions).

A run should stop (after saving its resume state) when either
  * the process receives SIGTERM (Linux; e.g. the queue's time budget ran out), or
  * a stop file exists (works everywhere, including Windows where terminate() cannot be caught).
Trainers check `requested()` at safe points and exit with STOPPED_EXIT_CODE, which the queue
treats as "paused, resume later" rather than as a failure.
"""
import os
import signal

STOPPED_EXIT_CODE = 3


class StopSignal:
    def __init__(self, stop_file: str | None = None):
        self.stop_file = stop_file
        self._flag = False
        try:
            signal.signal(signal.SIGTERM, self._handler)
        except (ValueError, AttributeError):   # not in main thread / unsupported platform
            pass

    def _handler(self, signum, frame):
        self._flag = True

    def requested(self) -> bool:
        return self._flag or bool(self.stop_file and os.path.exists(self.stop_file))
