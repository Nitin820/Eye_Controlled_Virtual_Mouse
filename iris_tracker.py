# =============================================================================
# core/iris_tracker.py
# Module 2 — Iris Tracking & Gaze Ratio Computation
#
# CORE CONCEPT — "Gaze Ratio":
#
#   We want to know WHERE inside the eye socket the iris is sitting.
#   We do NOT need to know the absolute pixel position — we need the
#   RELATIVE position inside the eye bounding box.
#
#   Gaze Ratio X  =  (iris_center_x - eye_left_corner_x)
#                    ─────────────────────────────────────
#                    (eye_right_corner_x - eye_left_corner_x)
#
#   Result: 0.0 → iris is at the inner corner (looking toward nose)
#           0.5 → iris is centred (looking straight ahead)
#           1.0 → iris is at the outer corner (looking away from nose)
#
#   We do the same for the Y axis (top lid → bottom lid).
#
# WHY USE RATIO INSTEAD OF RAW PIXEL?
#   Because the face moves in the frame. If the user shifts their head,
#   the raw pixel position of the iris changes even though gaze direction
#   is the same. The ratio is HEAD-POSE INVARIANT (mostly) because
#   both numerator and denominator shift together.
#
# AVERAGING BOTH EYES:
#   We compute gaze ratio for both eyes and average them.
#   This improves robustness — if one eye is partially occluded,
#   the other still gives a valid reading.
# =============================================================================

import numpy as np
from config.settings import DEAD_ZONE
from core.face_detector import LandmarkResult


class IrisTracker:
    """
    Computes a normalised gaze vector (gaze_x, gaze_y) in [0, 1] space
    from a LandmarkResult.

    gaze_x: 0 = looking left, 0.5 = centre, 1 = looking right
    gaze_y: 0 = looking up,   0.5 = centre, 1 = looking down
    """

    def __init__(self):
        # Store the previous gaze so we can apply dead-zone logic
        self._prev_gaze = np.array([0.5, 0.5], dtype=np.float64)

    # ------------------------------------------------------------------
    def compute_gaze(self, result: LandmarkResult) -> np.ndarray:
        """
        Compute normalised gaze vector from landmark data.

        Returns:
            np.ndarray shape (2,): [gaze_x, gaze_y]  in [0, 1]
        """
        left_gaze  = self._eye_gaze(
            iris   = result.left_iris_norm,
            inner  = result.left_eye_inner,
            outer  = result.left_eye_outer,
            top    = result.left_eye_top,
            bottom = result.left_eye_bottom,
        )
        right_gaze = self._eye_gaze(
            iris   = result.right_iris_norm,
            inner  = result.right_eye_inner,
            outer  = result.right_eye_outer,
            top    = result.right_eye_top,
            bottom = result.right_eye_bottom,
        )

        # Average left and right eye readings
        gaze = (left_gaze + right_gaze) / 2.0

        # Clamp to [0, 1] to handle edge cases
        gaze = np.clip(gaze, 0.0, 1.0)

        # Apply dead-zone: ignore tiny movements to reduce jitter
        delta = gaze - self._prev_gaze
        if np.linalg.norm(delta) < DEAD_ZONE:
            gaze = self._prev_gaze.copy()
        else:
            self._prev_gaze = gaze.copy()

        return gaze

    # ------------------------------------------------------------------
    def _eye_gaze(
        self,
        iris:   np.ndarray,   # [x_norm, y_norm] iris center
        inner:  np.ndarray,   # [x, y] inner corner
        outer:  np.ndarray,   # [x, y] outer corner
        top:    np.ndarray,   # [x, y] upper lid
        bottom: np.ndarray,   # [x, y] lower lid
    ) -> np.ndarray:
        """
        Compute gaze ratio for a single eye.

        MATHEMATICS:
        ─────────────────────────────────────────────────────────────────
        Horizontal axis (left/right gaze):

            The "eye width" in normalised coords is the distance between
            the outer corner and the inner corner along x:

                eye_width  = |outer_x - inner_x|

            For the LEFT eye:
                outer corner = landmark 33  (leftmost point)
                inner corner = landmark 133 (rightmost point, near nose)

            The iris sits somewhere between them. We measure how far it
            is from the outer corner as a fraction of eye_width:

                gaze_x = (iris_x - outer_x) / eye_width

            After this, gaze_x ≈ 0.0 when looking hard left,
                                  ≈ 0.5 when centred,
                                  ≈ 1.0 when looking hard right.

            NOTE: For the RIGHT eye the inner/outer labels are flipped
            (inner corner is on the left side), so we take:
                gaze_x = (inner_x - iris_x) / eye_width
            But since we unify both eyes before this method is called
            by passing them consistently, we just use:
                gaze_x = (iris_x - min(outer_x, inner_x)) / eye_width

        ─────────────────────────────────────────────────────────────────
        Vertical axis (up/down gaze):

            eye_height = |top_y - bottom_y|

            gaze_y = (iris_y - top_y) / eye_height

            0.0 = iris near upper lid (looking up)
            1.0 = iris near lower lid (looking down)
        ─────────────────────────────────────────────────────────────────
        """
        # --- Horizontal ---
        eye_width = abs(outer[0] - inner[0])
        if eye_width < 1e-6:
            gaze_x = 0.5
        else:
            left_x  = min(outer[0], inner[0])
            gaze_x  = (iris[0] - left_x) / eye_width

        # --- Vertical ---
        eye_height = abs(bottom[1] - top[1])
        if eye_height < 1e-6:
            gaze_y = 0.5
        else:
            top_y  = min(top[1], bottom[1])
            gaze_y = (iris[1] - top_y) / eye_height

        return np.array([gaze_x, gaze_y], dtype=np.float64)

    # ------------------------------------------------------------------
    def reset(self):
        """Reset tracker state (call after calibration or re-init)."""
        self._prev_gaze = np.array([0.5, 0.5], dtype=np.float64)
