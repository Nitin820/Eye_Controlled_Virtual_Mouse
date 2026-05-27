# =============================================================================
# calibration/calibration.py
# Module 4 — Calibration System
#
# WHY CALIBRATION IS NECESSARY:
#   Different people have differently shaped eyes, sit at different distances
#   from the camera, and tilt their heads at different angles. A fixed linear
#   mapping from gaze ratio → screen coordinates will be wrong for everyone.
#
#   Calibration records where the iris sits (gaze_x, gaze_y) when the user
#   is known to be looking at specific screen locations. From these paired
#   samples we fit a coordinate transformation.
#
# CALIBRATION TRANSFORM — Affine Least Squares:
#
#   We want to find a 2×3 matrix A such that:
#       [screen_x]   [a00 a01 a02] [gaze_x]
#       [screen_y] = [a10 a11 a12] [gaze_y]
#                                  [  1.0 ]
#
#   Given N calibration points we stack them into matrices:
#       G = (N × 3) matrix of [gaze_x, gaze_y, 1] rows
#       S = (N × 2) matrix of [screen_x, screen_y] rows
#
#   Least-squares solution:  A = (GᵀG)⁻¹ Gᵀ S   → built-in via np.linalg.lstsq
#
#   This affine mapping handles:
#       - Linear stretch / scale differences per axis
#       - Translation offset (user sitting off-centre)
#       - Skew (head tilt causing diagonal coupling)
#
#   It does NOT handle non-linear distortion (perspective, lens), but for
#   typical webcam + face distances it is accurate enough.
# =============================================================================

import os
import time
import numpy as np
import cv2
from config.settings import (
    CALIBRATION_POINTS, CALIBRATION_HOLD_FRAMES, CALIBRATION_FILE
)


class CalibrationSystem:
    """
    Manages the 5-point calibration routine and affine mapping.

    Usage:
        cal = CalibrationSystem(screen_w, screen_h)

        # During calibration loop:
        gaze = iris_tracker.compute_gaze(face_result)
        done, point_idx = cal.collect(gaze, frame)

        # After calibration:
        screen_xy = cal.transform(gaze)
    """

    def __init__(self, screen_w: int, screen_h: int):
        self.screen_w = screen_w
        self.screen_h = screen_h

        # Calibration target positions in screen pixels
        self.screen_targets = [
            (int(px * screen_w), int(py * screen_h))
            for (px, py) in CALIBRATION_POINTS
        ]

        # Collected samples: list of (gaze_vector, screen_target) pairs
        self._gaze_samples:   list[np.ndarray] = []
        self._screen_samples: list[np.ndarray] = []

        # Per-point accumulator
        self._current_point_idx    = 0
        self._current_point_gazes: list[np.ndarray] = []
        self._hold_start_frame     = 0
        self._frame_counter        = 0

        # Fitted transform matrix (3×2): gaze_homogeneous @ A = screen
        self._transform_matrix: np.ndarray | None = None

        # Try to load previously saved calibration
        self._load()

    # ------------------------------------------------------------------
    # CALIBRATION COLLECTION
    # ------------------------------------------------------------------

    def collect(self, gaze: np.ndarray, frame: np.ndarray) -> tuple[bool, int]:
        """
        Call once per frame during calibration mode.

        Args:
            gaze:  [gaze_x, gaze_y] from IrisTracker
            frame: current BGR frame (we draw UI onto it in-place)

        Returns:
            (is_complete, current_point_index)
        """
        self._frame_counter += 1

        if self._current_point_idx >= len(self.screen_targets):
            return True, self._current_point_idx   # already done

        target_px = self.screen_targets[self._current_point_idx]

        # Draw calibration UI on the frame
        self._draw_calibration_ui(frame, target_px)

        # Accumulate gaze samples for this point
        self._current_point_gazes.append(gaze.copy())
        frames_held = len(self._current_point_gazes)

        # Progress arc around the dot
        progress = frames_held / CALIBRATION_HOLD_FRAMES

        # Once enough frames collected, record the average and advance
        if frames_held >= CALIBRATION_HOLD_FRAMES:
            avg_gaze = np.mean(self._current_point_gazes, axis=0)
            self._gaze_samples.append(avg_gaze)
            self._screen_samples.append(np.array(target_px, dtype=np.float64))
            self._current_point_gazes = []
            self._current_point_idx  += 1

            if self._current_point_idx >= len(self.screen_targets):
                self._fit()
                self._save()
                return True, self._current_point_idx

        return False, self._current_point_idx

    # ------------------------------------------------------------------
    # COORDINATE TRANSFORM
    # ------------------------------------------------------------------

    def transform(self, gaze: np.ndarray) -> tuple[int, int]:
        """
        Map a normalised gaze vector → screen (x, y) pixel coordinates.

        If calibration has been fitted, uses the affine transform.
        Falls back to simple linear mapping if not calibrated.

        MATHEMATICS (affine transform):
            homogeneous = [gaze_x, gaze_y, 1.0]    (shape: 3,)
            [sx, sy] = homogeneous @ A              (shape: 2,)

            A is the (3, 2) matrix fitted by least-squares during calibration.
        """
        if self._transform_matrix is not None:
            h = np.array([gaze[0], gaze[1], 1.0])
            result = h @ self._transform_matrix
            sx = int(np.clip(result[0], 0, self.screen_w  - 1))
            sy = int(np.clip(result[1], 0, self.screen_h - 1))
            return sx, sy
        else:
            # Fallback: simple linear mapping (uncalibrated)
            sx = int(gaze[0] * self.screen_w)
            sy = int(gaze[1] * self.screen_h)
            sx = int(np.clip(sx, 0, self.screen_w  - 1))
            sy = int(np.clip(sy, 0, self.screen_h - 1))
            return sx, sy

    # ------------------------------------------------------------------
    def is_calibrated(self) -> bool:
        return self._transform_matrix is not None

    def reset(self):
        """Reset all collected data — forces re-calibration."""
        self._gaze_samples        = []
        self._screen_samples      = []
        self._current_point_idx   = 0
        self._current_point_gazes = []
        self._transform_matrix    = None

    # ------------------------------------------------------------------
    # INTERNAL: AFFINE FIT
    # ------------------------------------------------------------------

    def _fit(self):
        """
        Fit the affine transform using least squares.

        G @ A = S
        G shape: (N, 3) — each row [gx, gy, 1]
        A shape: (3, 2) — the transform we solve for
        S shape: (N, 2) — screen target pixels

        np.linalg.lstsq solves:  min ||G @ A - S||²
        """
        if len(self._gaze_samples) < 3:
            print("[Calibration] Need at least 3 points — using identity.")
            return

        G = np.column_stack([
            self._gaze_samples,
            np.ones(len(self._gaze_samples))
        ])   # (N, 3)
        S = np.array(self._screen_samples)   # (N, 2)

        A, _, _, _ = np.linalg.lstsq(G, S, rcond=None)
        self._transform_matrix = A   # (3, 2)
        print("[Calibration] Affine transform fitted successfully.")

    # ------------------------------------------------------------------
    # INTERNAL: PERSISTENCE
    # ------------------------------------------------------------------

    def _save(self):
        os.makedirs(os.path.dirname(CALIBRATION_FILE), exist_ok=True)
        np.save(CALIBRATION_FILE, self._transform_matrix)
        print(f"[Calibration] Saved to {CALIBRATION_FILE}")

    def _load(self):
        if os.path.exists(CALIBRATION_FILE):
            self._transform_matrix = np.load(CALIBRATION_FILE)
            print(f"[Calibration] Loaded from {CALIBRATION_FILE}")

    # ------------------------------------------------------------------
    # INTERNAL: UI DRAWING (draws to camera preview window, not screen)
    # ------------------------------------------------------------------

    def _draw_calibration_ui(self, frame: np.ndarray, target_px: tuple):
        """Draw current calibration point and progress on camera frame."""
        h, w = frame.shape[:2]
        n    = self._current_point_idx + 1
        total = len(self.screen_targets)

        # Scale the screen target to the camera frame for preview
        tx = int(target_px[0] / self.screen_w * w)
        ty = int(target_px[1] / self.screen_h * h)

        # Outer circle
        cv2.circle(frame, (tx, ty), 20, (0, 255, 255), 2)
        # Inner dot
        cv2.circle(frame, (tx, ty), 5, (0, 0, 255), -1)

        # Progress bar
        progress = len(self._current_point_gazes) / CALIBRATION_HOLD_FRAMES
        bar_w    = int(progress * 200)
        cv2.rectangle(frame, (10, h - 40), (210, h - 20), (50, 50, 50), -1)
        cv2.rectangle(frame, (10, h - 40), (10 + bar_w, h - 20), (0, 255, 0), -1)

        cv2.putText(frame, f"Calibration: Point {n}/{total} — Look at the dot",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
