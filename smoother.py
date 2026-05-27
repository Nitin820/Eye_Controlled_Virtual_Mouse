# =============================================================================
# core/smoother.py
# Module 3 — Motion Smoothing & Filtering
#
# PROBLEM:
#   Raw iris tracking produces jittery, noisy signals even when the eye
#   is perfectly still. Sources of noise include:
#     - Camera sensor noise
#     - JPEG compression artefacts
#     - MediaPipe landmark micro-jitter
#     - Natural involuntary eye micro-tremors (~70 Hz in real humans)
#
# SOLUTION — Two complementary techniques:
#
#   1. Exponential Moving Average (EMA) — simple, low-latency smoothing
#   2. Kalman Filter               — state-space filter, optimal for linear systems
#
# Both are selectable via the USE_KALMAN flag. EMA is default (simpler, fast).
#
# =============================================================================
# EXPONENTIAL MOVING AVERAGE (EMA)
# ─────────────────────────────────────────────────────────────────────────────
#   Formula:   S_t = α · x_t + (1 - α) · S_{t-1}
#
#   S_t   = smoothed output at time t
#   x_t   = raw input  at time t
#   α     = smoothing factor  (0 < α < 1)
#
#   Intuition:
#     α = 0.2 → new sample contributes 20%, history contributes 80%
#     The effective "memory window" is approximately 1/α frames.
#     With α=0.2 and 30 fps, the filter remembers ~5 frames = ~167 ms lag.
#
#   Properties:
#     + O(1) memory (just store last output)
#     + No calibration needed
#     - Fixed trade-off: fast response OR smooth signal, not both
#
# =============================================================================
# KALMAN FILTER (1-D applied independently on x and y)
# ─────────────────────────────────────────────────────────────────────────────
#   A Kalman filter models the cursor as a moving point with state:
#       state = [position, velocity]
#
#   Each cycle:
#     PREDICT:
#       x̂_k|k-1 = F · x̂_{k-1|k-1}       (state transition)
#       P_k|k-1  = F · P_{k-1|k-1} · Fᵀ + Q   (covariance prediction)
#
#     UPDATE:
#       K   = P_k|k-1 · Hᵀ · (H · P_k|k-1 · Hᵀ + R)⁻¹   (Kalman gain)
#       x̂_k = x̂_k|k-1 + K · (z_k - H · x̂_k|k-1)         (state update)
#       P_k  = (I - K · H) · P_k|k-1                       (covariance update)
#
#   where:
#     F = state transition matrix  [[1, dt], [0, 1]]
#     H = observation matrix       [1, 0]   (we only observe position)
#     Q = process noise covariance  (how much we trust the model)
#     R = measurement noise variance (how noisy the sensor is)
#     K = Kalman gain               (blend factor between prediction & measurement)
#
#   Properties:
#     + Adapts to signal dynamics (handles acceleration)
#     + Theoretically optimal for Gaussian noise
#     - Requires tuning Q and R
#     - Slightly more complex
# =============================================================================

import numpy as np
from config.settings import EMA_ALPHA, KALMAN_PROCESS_NOISE, KALMAN_MEASUREMENT_NOISE


# ---------------------------------------------------------------------------
# 1. EMA Smoother
# ---------------------------------------------------------------------------

class EMASmoother:
    """
    Exponential Moving Average smoother for 2-D gaze coordinates.

    Args:
        alpha: smoothing factor in (0, 1].  Lower = smoother but laggier.
    """

    def __init__(self, alpha: float = EMA_ALPHA):
        self.alpha  = alpha
        self._state = None   # lazily initialised on first call

    def smooth(self, value: np.ndarray) -> np.ndarray:
        """
        Apply EMA to a new (x, y) measurement.

        Args:
            value: np.ndarray shape (2,)
        Returns:
            smoothed np.ndarray shape (2,)
        """
        if self._state is None:
            # First frame — initialise with the raw measurement
            self._state = value.astype(np.float64).copy()
            return self._state.copy()

        # S_t = α * x_t + (1 - α) * S_{t-1}
        self._state = self.alpha * value + (1.0 - self.alpha) * self._state
        return self._state.copy()

    def reset(self):
        self._state = None


# ---------------------------------------------------------------------------
# 2. Kalman Filter Smoother (1-D, applied per axis)
# ---------------------------------------------------------------------------

class Kalman1D:
    """
    Scalar Kalman filter tracking [position, velocity] for a single axis.

    State vector:  x = [position, velocity]ᵀ
    Observation:   z = position (scalar)
    """

    def __init__(self, q: float = KALMAN_PROCESS_NOISE,
                       r: float = KALMAN_MEASUREMENT_NOISE):
        # State and covariance
        self.x = np.zeros((2, 1), dtype=np.float64)   # [pos, vel]
        self.P = np.eye(2,        dtype=np.float64)   # error covariance

        # Model matrices
        dt       = 1.0   # one time-step (frame interval)
        self.F   = np.array([[1, dt], [0, 1]], dtype=np.float64)   # transition
        self.H   = np.array([[1,  0]],         dtype=np.float64)   # observation
        self.Q   = np.array([[q, 0], [0, q]],  dtype=np.float64)   # process noise
        self.R   = np.array([[r]],             dtype=np.float64)   # measurement noise
        self.I   = np.eye(2,                   dtype=np.float64)

    def update(self, measurement: float) -> float:
        """Run one predict-update cycle and return filtered position."""
        # --- PREDICT ---
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

        # --- UPDATE ---
        z  = np.array([[measurement]])
        S  = self.H @ self.P @ self.H.T + self.R          # innovation covariance
        K  = self.P @ self.H.T @ np.linalg.inv(S)         # Kalman gain
        y  = z - self.H @ self.x                           # innovation
        self.x = self.x + K @ y
        self.P = (self.I - K @ self.H) @ self.P

        return float(self.x[0, 0])   # return filtered position

    def reset(self, pos: float = 0.0):
        self.x = np.array([[pos], [0.0]])
        self.P = np.eye(2, dtype=np.float64)


class KalmanSmoother2D:
    """
    Applies two independent Kalman1D filters — one per axis (x, y).
    """

    def __init__(self):
        self.kx = Kalman1D()
        self.ky = Kalman1D()

    def smooth(self, value: np.ndarray) -> np.ndarray:
        """
        Args:
            value: np.ndarray shape (2,)  [gaze_x, gaze_y]
        Returns:
            filtered np.ndarray shape (2,)
        """
        fx = self.kx.update(float(value[0]))
        fy = self.ky.update(float(value[1]))
        return np.array([fx, fy])

    def reset(self, pos: np.ndarray = None):
        px = float(pos[0]) if pos is not None else 0.5
        py = float(pos[1]) if pos is not None else 0.5
        self.kx.reset(px)
        self.ky.reset(py)


# ---------------------------------------------------------------------------
# 3. Composite Smoother — EMA + Kalman in cascade
# ---------------------------------------------------------------------------

class CompositeSmoother:
    """
    Pipeline: raw → EMA → Kalman → output

    Running EMA first reduces high-frequency spikes so the Kalman filter
    doesn't have to chase large outliers. The result is both smooth AND
    responsive to real gaze direction changes.
    """

    def __init__(self, alpha: float = EMA_ALPHA):
        self.ema    = EMASmoother(alpha)
        self.kalman = KalmanSmoother2D()

    def smooth(self, value: np.ndarray) -> np.ndarray:
        ema_out = self.ema.smooth(value)
        return self.kalman.smooth(ema_out)

    def reset(self):
        self.ema.reset()
        self.kalman.reset()
