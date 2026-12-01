"""Rolling frame and control loop timing statistics."""
import collections

import numpy as np


# Rolling window of durations with percentiles
class PeriodStats(object):
    """Keeps the last ``size`` durations (seconds); percentiles in milliseconds."""

    # Empty window
    def __init__(self, size=300):
        # Fixed-size window: old values fall out automatically
        self.values = collections.deque(maxlen=size)

    # Add one duration
    def add(self, seconds):
        # Append to the window
        self.values.append(seconds)

    # Percentile of the window in milliseconds (None when empty)
    def percentile(self, q):
        # Nothing measured yet
        if not self.values:
            # No value
            return None
        # numpy percentile, converted to milliseconds
        return float(np.percentile(np.asarray(self.values), q)) * 1000.0
