# =============================================================================
# main.py
# Eye Controlled Virtual Mouse — Main Application Entry Point
#
# ARCHITECTURE OVERVIEW:
# ┌─────────────────────────────────────────────────────────────────┐
# │  Webcam → FaceDetector → IrisTracker → Smoother → Calibration  │
# │                                                    ↓            │
# │                               MouseController ← screen (x,y)   │
# │                                    ↓                            │
# │                              BlinkDetector → Click events       │
# └─────────────────────────────────────────────────────────────────┘
#
# APPLICATION MODES:
#   CALIBRATING — User looks at 5 screen dots to build affine transform
#   TRACKING    — Eye gaze controls mouse cursor in real time
#
# KEYBOARD SHORTCUTS (camera window must be in focus):
#   C — Start / restart calibration
#   R — Reset smoother + blink detector
#   D — Toggle debug overlay
#   Q — Quit
# =============================================================================

import sys
import cv2
import numpy as np
import pyautogui

# ---------- Project modules ----------
from config.settings import (
    CAMERA_INDEX, FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS,
    SHOW_DEBUG_INFO, WINDOW_NAME,
)
from core.face_detector   import FaceDetector
from core.iris_tracker    import IrisTracker
from core.smoother        import CompositeSmoother
from core.mouse_controller import MouseController
from core.blink_detector  import BlinkDetector
from calibration.calibration import CalibrationSystem
from utils.fps_counter    import FPSCounter
from utils.debug_overlay  import draw_debug_overlay
from utils.logger         import get_logger


log = get_logger("EyeMouse.main")


# =============================================================================
# Application class
# =============================================================================

class EyeMouseApp:
    """
    Orchestrates all subsystems in the main processing loop.

    State machine:
        IDLE → CALIBRATING → TRACKING
                    ↑____________|  (press C to recalibrate)
    """

    MODE_TRACKING    = "TRACKING"
    MODE_CALIBRATING = "CALIBRATING"

    def __init__(self):
        log.info("Initialising Eye Controlled Virtual Mouse …")

        # --- Screen dimensions ---
        self.screen_w, self.screen_h = pyautogui.size()
        log.info(f"Screen resolution: {self.screen_w}×{self.screen_h}")

        # --- Camera ---
        self.cap = cv2.VideoCapture(CAMERA_INDEX)
        if not self.cap.isOpened():
            log.error(f"Cannot open camera (index {CAMERA_INDEX}). "
                      "Check CAMERA_INDEX in config/settings.py")
            sys.exit(1)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)
        log.info(f"Camera opened: {FRAME_WIDTH}×{FRAME_HEIGHT} @ {TARGET_FPS} fps")

        # --- Subsystems ---
        self.face_detector = FaceDetector()
        self.iris_tracker  = IrisTracker()
        self.smoother      = CompositeSmoother()
        self.mouse         = MouseController(self.screen_w, self.screen_h)
        self.blink         = BlinkDetector()
        self.calibration   = CalibrationSystem(self.screen_w, self.screen_h)
        self.fps_counter   = FPSCounter(window_size=30)

        # --- App state ---
        self.mode          = self.MODE_TRACKING
        self.show_debug    = SHOW_DEBUG_INFO
        self._gaze_raw     = np.array([0.5, 0.5])
        self._gaze_smooth  = np.array([0.5, 0.5])
        self._screen_xy    = (self.screen_w // 2, self.screen_h // 2)
        self._blink_event  = None

        log.info("All subsystems ready.")
        if not self.calibration.is_calibrated():
            log.info("No calibration found. Press 'C' to calibrate for best accuracy.")

    # ------------------------------------------------------------------
    def run(self):
        """Main processing loop."""
        log.info("Starting main loop. Press 'Q' in the camera window to quit.")
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW_NAME, FRAME_WIDTH, FRAME_HEIGHT)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                log.warning("Failed to read frame — skipping.")
                continue

            # Mirror the frame so it acts like a mirror (more intuitive)
            frame = cv2.flip(frame, 1)

            self.fps_counter.tick()
            fps = self.fps_counter.get_fps()

            # ── Face detection & landmark extraction ──────────────────
            result = self.face_detector.process(frame)

            if result is not None:
                # Draw landmarks / iris circles
                self.face_detector.draw_landmarks(frame, result)

                # ── Iris tracking → raw gaze ──────────────────────────
                self._gaze_raw = self.iris_tracker.compute_gaze(result)

                # ── Smoothing ─────────────────────────────────────────
                self._gaze_smooth = self.smoother.smooth(self._gaze_raw)

                # ── Mode-specific logic ───────────────────────────────
                if self.mode == self.MODE_CALIBRATING:
                    done, _ = self.calibration.collect(
                        self._gaze_smooth, frame
                    )
                    if done:
                        log.info("Calibration complete. Switching to TRACKING.")
                        self.mode = self.MODE_TRACKING

                elif self.mode == self.MODE_TRACKING:
                    # Map gaze → screen coordinates
                    self._screen_xy = self.calibration.transform(self._gaze_smooth)
                    # Move mouse
                    self.mouse.move(*self._screen_xy)

                    # ── Blink detection ───────────────────────────────
                    self._blink_event = self.blink.update(result)
                    if self._blink_event == "single_blink":
                        log.info("Single blink → left click")
                        self.mouse.click_left()
                    elif self._blink_event == "double_blink":
                        log.info("Double blink → double click")
                        self.mouse.double_click()

            else:
                # No face detected — draw warning
                cv2.putText(frame, "No face detected — look at the camera",
                            (10, FRAME_HEIGHT // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                            (0, 80, 255), 2, cv2.LINE_AA)

            # ── Debug HUD ─────────────────────────────────────────────
            if self.show_debug:
                draw_debug_overlay(
                    frame        = frame,
                    fps          = fps,
                    gaze_raw     = self._gaze_raw,
                    gaze_smooth  = self._gaze_smooth,
                    screen_xy    = self._screen_xy,
                    blink_event  = self._blink_event,
                    mode         = self.mode,
                    is_calibrated= self.calibration.is_calibrated(),
                )

            cv2.imshow(WINDOW_NAME, frame)

            # ── Keyboard handling ─────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:          # Q or Esc → quit
                break
            elif key == ord('c'):                      # C → calibrate
                log.info("Starting calibration …")
                self.calibration.reset()
                self.smoother.reset()
                self.mode = self.MODE_CALIBRATING
            elif key == ord('r'):                      # R → reset smoothers
                self.smoother.reset()
                self.iris_tracker.reset()
                log.info("Smoothers reset.")
            elif key == ord('d'):                      # D → toggle debug
                self.show_debug = not self.show_debug

        self._shutdown()

    # ------------------------------------------------------------------
    def _shutdown(self):
        log.info("Shutting down …")
        self.cap.release()
        self.face_detector.release()
        cv2.destroyAllWindows()
        log.info("Goodbye.")


# =============================================================================
# Entry point
# =============================================================================

if __name__ == "__main__":
    app = EyeMouseApp()
    app.run()
