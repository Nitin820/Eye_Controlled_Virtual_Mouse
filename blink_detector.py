# =============================================================================
# core/blink_detector.py
# Module 6 — Blink Detection
#
# ALGORITHM — Eye Aspect Ratio (EAR):
#
#   Proposed by Soukupová & Čech (2016) in "Real-Time Eye Blink Detection
#   Using Facial Landmarks".
#
#   The EAR is a dimensionless ratio that measures how "open" an eye is.
#
#   For 6 landmark points around an eye (p1..p6):
#
#        p2 --- p3
#       /           \
#     p1             p4
#       \           /
#        p6 --- p5
#
#   EAR = (||p2-p6|| + ||p3-p5||) / (2 · ||p1-p4||)
#         ─────────────────────────────────────────────
#         vertical distances (numerator) sum ÷ 2×horizontal distance
#
#   When eye is OPEN  : EAR ≈ 0.25-0.35
#   When eye is CLOSED: EAR ≈ 0.0-0.15
#
#   Detection logic:
#       Frame  : compute EAR
#       If EAR < threshold for N consecutive frames → BLINK
#
#   We approximate this with 4 MediaPipe landmarks instead of 6
#   (top, bottom, inner-corner, outer-corner) because MediaPipe's
#   68-point subset has reliable vertical lid points.
#
#   Simplified EAR with 4 points:
#       EAR = ||top - bottom|| / ||inner - outer||
#           = eye_height / eye_width
# =============================================================================

import time
import numpy as np
from config.settings import EAR_THRESHOLD, BLINK_CONSEC_FRAMES, DOUBLE_BLINK_GAP
from core.face_detector import LandmarkResult


class BlinkDetector:
    """
    Detects single blinks and double blinks from landmark data.

    Usage:
        detector = BlinkDetector()
        event = detector.update(result)
        if event == "single_blink":   mouse.click_left()
        if event == "double_blink":   mouse.double_click()
    """

    def __init__(self):
        self._consec_below = 0           # consecutive frames below EAR threshold
        self._last_blink_time: float = 0.0
        self._blink_count_window = 0     # blinks within DOUBLE_BLINK_GAP window

    # ------------------------------------------------------------------
    def update(self, result: LandmarkResult) -> str | None:
        """
        Process one frame.

        Returns:
            "single_blink" | "double_blink" | None
        """
        ear = self._compute_ear(result)

        if ear < EAR_THRESHOLD:
            self._consec_below += 1
        else:
            if self._consec_below >= BLINK_CONSEC_FRAMES:
                # A blink just completed (eye re-opened)
                event = self._classify_blink()
                self._consec_below = 0
                return event
            self._consec_below = 0

        return None

    # ------------------------------------------------------------------
    def _compute_ear(self, result: LandmarkResult) -> float:
        """
        Compute the average Eye Aspect Ratio for both eyes.

        EAR = eye_height / eye_width

        All coordinates are in normalised [0,1] space so the ratio
        is frame-size independent.
        """
        left_ear  = self._single_ear(
            top    = result.left_eye_top,
            bottom = result.left_eye_bottom,
            inner  = result.left_eye_inner,
            outer  = result.left_eye_outer,
        )
        right_ear = self._single_ear(
            top    = result.right_eye_top,
            bottom = result.right_eye_bottom,
            inner  = result.right_eye_inner,
            outer  = result.right_eye_outer,
        )
        return (left_ear + right_ear) / 2.0

    def _single_ear(self, top, bottom, inner, outer) -> float:
        height = np.linalg.norm(top - bottom)
        width  = np.linalg.norm(outer - inner)
        if width < 1e-6:
            return 0.3   # safe default
        return float(height / width)

    # ------------------------------------------------------------------
    def _classify_blink(self) -> str:
        """Classify whether this is a single or double blink."""
        now = time.time()
        gap = now - self._last_blink_time
        self._last_blink_time = now

        if gap < DOUBLE_BLINK_GAP:
            # Second blink within the time window → double blink
            return "double_blink"
        else:
            return "single_blink"
