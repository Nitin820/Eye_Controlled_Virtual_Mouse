# =============================================================================
# utils/debug_overlay.py
# Utility — Draws diagnostic information onto the camera preview frame
# =============================================================================

import cv2
import numpy as np


def draw_debug_overlay(
    frame: np.ndarray,
    fps: float,
    gaze_raw: np.ndarray,
    gaze_smooth: np.ndarray,
    screen_xy: tuple[int, int],
    ear: float | None = None,
    blink_event: str | None = None,
    mode: str = "TRACKING",
    is_calibrated: bool = False,
):
    """
    Render a semi-transparent HUD panel in the top-left corner of frame.

    Parameters:
        frame       : BGR frame to draw onto (in-place)
        fps         : current FPS float
        gaze_raw    : [gaze_x, gaze_y] before smoothing
        gaze_smooth : [gaze_x, gaze_y] after  smoothing
        screen_xy   : final (x, y) cursor position on screen
        ear         : Eye Aspect Ratio (optional)
        blink_event : "single_blink" / "double_blink" / None
        mode        : "CALIBRATING" | "TRACKING"
        is_calibrated: whether affine transform is loaded
    """
    h, w = frame.shape[:2]

    # --- Background panel ---
    panel_h, panel_w = 200, 300
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    # --- Status indicator dot ---
    colour = (0, 255, 0) if mode == "TRACKING" else (0, 200, 255)
    cv2.circle(frame, (15, 15), 7, colour, -1)

    lines = [
        f"Mode : {mode}",
        f"FPS  : {fps:5.1f}",
        f"Gaze : ({gaze_raw[0]:.3f}, {gaze_raw[1]:.3f})",
        f"Smooth:({gaze_smooth[0]:.3f}, {gaze_smooth[1]:.3f})",
        f"Cursor: {screen_xy}",
        f"Calib : {'YES' if is_calibrated else 'NO — press C'}",
    ]
    if ear is not None:
        lines.append(f"EAR  : {ear:.3f}")
    if blink_event:
        lines.append(f"BLINK: {blink_event.upper()}")

    for i, line in enumerate(lines):
        cv2.putText(
            frame, line,
            (8, 30 + i * 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52,
            (200, 230, 255), 1, cv2.LINE_AA,
        )

    # --- Gaze direction mini-compass in bottom-right ---
    cx, cy = w - 50, h - 50
    cv2.circle(frame, (cx, cy), 35, (60, 60, 60), -1)
    cv2.circle(frame, (cx, cy), 35, (120, 120, 120), 1)
    dx = int((gaze_smooth[0] - 0.5) * 50)
    dy = int((gaze_smooth[1] - 0.5) * 50)
    dot_x = int(np.clip(cx + dx, cx - 30, cx + 30))
    dot_y = int(np.clip(cy + dy, cy - 30, cy + 30))
    cv2.line(frame, (cx, cy), (dot_x, dot_y), (0, 255, 100), 2)
    cv2.circle(frame, (dot_x, dot_y), 6, (0, 200, 255), -1)

    # --- Keybind hint bar at bottom ---
    hints = "[C] Calibrate   [R] Reset   [Q] Quit   [D] Toggle Debug"
    cv2.putText(frame, hints, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1, cv2.LINE_AA)
