"""Rolling processing latency and observed completion rate, excluding warm-up."""
from collections import deque
import math

import numpy as np


class ProcessingMeasurements:
    def __init__(self, window=100):
        if not isinstance(window, int) or isinstance(window, bool) or window < 2:
            raise ValueError("Measurement window must be an integer of at least 2.")
        self._latencies = deque(maxlen=window)
        self._completed = deque(maxlen=window)

    def reset(self):
        """Start a new measurement window after resuming the preview."""
        self._latencies.clear()
        self._completed.clear()

    def record(self, elapsed_seconds, completed_at, *, warmup=False):
        if not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("Processing duration must be finite and non-negative.")
        if not math.isfinite(completed_at):
            raise ValueError("Completion timestamp must be finite.")
        if warmup:
            return
        if self._completed and completed_at < self._completed[-1]:
            raise ValueError("Completion timestamps must be monotonic.")
        self._latencies.append(float(elapsed_seconds))
        self._completed.append(float(completed_at))

    def summary(self):
        rate = None
        if len(self._completed) >= 2 and self._completed[-1] > self._completed[0]:
            rate = (len(self._completed) - 1) / (self._completed[-1] - self._completed[0])
        return {
            "samples": len(self._latencies),
            "median_ms": float(np.median(self._latencies) * 1000) if self._latencies else None,
            "p95_ms": float(np.percentile(self._latencies, 95) * 1000) if self._latencies else None,
            "processed_fps": rate,
        }
