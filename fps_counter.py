# =============================================================================
# utils/fps_counter.py
# Utility — Real-time FPS measurement
#
# Uses a rolling window of the last N frame timestamps to compute a
# stable average FPS rather than a single-frame instantaneous value.
#
# Rolling average formula:
#   fps = N / (t_now - t_oldest_in_window)
# =============================================================================

import time
from collections import deque


class FPSCounter:
    """
    Computes real-time FPS using a sliding-window of frame timestamps.

    Args:
        window_size: number of past frames to average over (default 30)
    """

    def __init__(self, window_size: int = 30):
        self._timestamps: deque[float] = deque(maxlen=window_size)

    def tick(self):
        """Call once per processed frame."""
        self._timestamps.append(time.time())

    def get_fps(self) -> float:
        """Return current FPS estimate. Returns 0.0 if not enough frames yet."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        if elapsed <= 0:
            return 0.0
        return (len(self._timestamps) - 1) / elapsed
