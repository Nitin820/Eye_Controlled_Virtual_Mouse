# =============================================================================
# core/face_detector.py
# Module 1 — Face Detection & Landmark Extraction
#
# WHAT THIS MODULE DOES:
#   Wraps MediaPipe FaceMesh to detect facial landmarks and iris positions
#   from a raw BGR frame captured by OpenCV.
#
# HOW MEDIAPIPE FACEMESH WORKS (simplified):
#   1. A lightweight face-detection model finds the face bounding box.
#   2. A second network regresses 468 3-D landmarks in normalised [0,1] space.
#   3. Additionally 10 iris landmarks (5 per eye) are added → indices 468-477.
#   4. All coordinates are normalised: x ∈ [0,1], y ∈ [0,1], z (depth).
#
# LANDMARK COORDINATE SYSTEM:
#   origin (0,0) = top-left of the frame
#   x increases left → right
#   y increases top  → bottom
#   z is relative depth (negative = closer to camera)
# =============================================================================

import cv2
import mediapipe as mp
import numpy as np
from config.settings import (
    MAX_FACES, DETECTION_CONFIDENCE, TRACKING_CONFIDENCE,
    LEFT_IRIS_CENTER_IDX, RIGHT_IRIS_CENTER_IDX,
    LEFT_EYE_INNER_CORNER, LEFT_EYE_OUTER_CORNER,
    RIGHT_EYE_INNER_CORNER, RIGHT_EYE_OUTER_CORNER,
    LEFT_EYE_TOP, LEFT_EYE_BOTTOM,
    RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM,
    SHOW_LANDMARKS, SHOW_IRIS,
)


class FaceDetector:
    """
    Detects facial landmarks and iris positions using MediaPipe FaceMesh.

    Usage:
        detector = FaceDetector()
        results  = detector.process(frame)   # returns LandmarkResult or None
    """

    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing   = mp.solutions.drawing_utils
        self.mp_styles    = mp.solutions.drawing_styles

        # Initialise FaceMesh with iris tracking enabled (refine_landmarks=True)
        # refine_landmarks adds the 10 extra iris landmarks (indices 468-477)
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces         = MAX_FACES,
            refine_landmarks      = True,          # ← enables iris detection
            min_detection_confidence = DETECTION_CONFIDENCE,
            min_tracking_confidence  = TRACKING_CONFIDENCE,
        )

        # Drawing spec for the tessellation (the wire-mesh overlay)
        self._tessellation_spec = self.mp_drawing.DrawingSpec(
            color=(0, 255, 0), thickness=1, circle_radius=1
        )

    # ------------------------------------------------------------------
    def process(self, bgr_frame: np.ndarray) -> "LandmarkResult | None":
        """
        Run FaceMesh on a single BGR frame.

        Args:
            bgr_frame: OpenCV BGR image (uint8, HxWx3)

        Returns:
            LandmarkResult  — if a face is detected
            None            — if no face found
        """
        h, w = bgr_frame.shape[:2]

        # MediaPipe expects RGB; OpenCV gives BGR → convert
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        # Mark as non-writeable to save a copy → slight speed-up
        rgb_frame.flags.writeable = False
        mp_result = self.face_mesh.process(rgb_frame)
        rgb_frame.flags.writeable = True

        if not mp_result.multi_face_landmarks:
            return None  # No face detected this frame

        # Take the first detected face
        face_landmarks = mp_result.multi_face_landmarks[0]

        # Build a flat numpy array of shape (N_LANDMARKS, 3)
        # Each row: [x_norm, y_norm, z_norm]  (normalised 0-1)
        lm_array = np.array(
            [(lm.x, lm.y, lm.z) for lm in face_landmarks.landmark],
            dtype=np.float32,
        )

        return LandmarkResult(lm_array, w, h, face_landmarks)

    # ------------------------------------------------------------------
    def draw_landmarks(self, frame: np.ndarray, result: "LandmarkResult"):
        """Overlay mesh and iris circles onto frame for visualisation."""
        if SHOW_LANDMARKS:
            self.mp_drawing.draw_landmarks(
                image          = frame,
                landmark_list  = result.raw_landmarks,
                connections    = self.mp_face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec = None,
                connection_drawing_spec = self.mp_styles.get_default_face_mesh_tesselation_style(),
            )
            # Draw eye contours
            self.mp_drawing.draw_landmarks(
                image          = frame,
                landmark_list  = result.raw_landmarks,
                connections    = self.mp_face_mesh.FACEMESH_LEFT_EYE,
                landmark_drawing_spec = None,
                connection_drawing_spec = self.mp_drawing.DrawingSpec(
                    color=(0, 255, 255), thickness=1),
            )
            self.mp_drawing.draw_landmarks(
                image          = frame,
                landmark_list  = result.raw_landmarks,
                connections    = self.mp_face_mesh.FACEMESH_RIGHT_EYE,
                landmark_drawing_spec = None,
                connection_drawing_spec = self.mp_drawing.DrawingSpec(
                    color=(0, 255, 255), thickness=1),
            )

        if SHOW_IRIS:
            # Draw iris circles using the pixel coordinates
            for center_px, radius in [
                (result.left_iris_px,  result.left_iris_radius_px),
                (result.right_iris_px, result.right_iris_radius_px),
            ]:
                cv2.circle(frame, center_px, radius, (0, 0, 255), 2)
                cv2.circle(frame, center_px, 2,      (0, 0, 255), -1)

    # ------------------------------------------------------------------
    def release(self):
        self.face_mesh.close()


# =============================================================================
# LandmarkResult — a clean data-class holding all extracted information
# =============================================================================

class LandmarkResult:
    """
    Holds processed landmark data for one frame.

    MATHEMATICS — Converting normalised → pixel coordinates:
        pixel_x = normalised_x * frame_width
        pixel_y = normalised_y * frame_height

    Iris radius is approximated as half the horizontal iris width:
        left_iris_landmarks  = indices 468-472 (5 points)
        right_iris_landmarks = indices 473-477 (5 points)
        index 0 = center, indices 1-4 = top/bottom/left/right edge points

        radius ≈ distance(center, right_edge) = |lm[469].x - lm[468].x| * W / 2
    """

    def __init__(self, lm_array: np.ndarray, w: int, h: int, raw_landmarks):
        self.raw_landmarks = raw_landmarks   # original MediaPipe object (for drawing)
        self.lm            = lm_array        # (N, 3) normalised
        self.frame_w       = w
        self.frame_h       = h

        # ---- Iris centres (normalised) ----
        self.left_iris_norm  = lm_array[LEFT_IRIS_CENTER_IDX,  :2]   # [x, y]
        self.right_iris_norm = lm_array[RIGHT_IRIS_CENTER_IDX, :2]

        # ---- Iris centres (pixel) ----
        self.left_iris_px  = self._to_px(self.left_iris_norm)
        self.right_iris_px = self._to_px(self.right_iris_norm)

        # ---- Iris radii (pixel) — for drawing ----
        # Index 470 = right edge of left iris; 469 = top
        l_edge = self._to_px(lm_array[470, :2])
        self.left_iris_radius_px = max(
            1, abs(self.left_iris_px[0] - l_edge[0])
        )
        r_edge = self._to_px(lm_array[475, :2])
        self.right_iris_radius_px = max(
            1, abs(self.right_iris_px[0] - r_edge[0])
        )

        # ---- Eye corner positions (normalised, for gaze ratio computation) ----
        self.left_eye_inner  = lm_array[LEFT_EYE_INNER_CORNER,  :2]
        self.left_eye_outer  = lm_array[LEFT_EYE_OUTER_CORNER,  :2]
        self.right_eye_inner = lm_array[RIGHT_EYE_INNER_CORNER, :2]
        self.right_eye_outer = lm_array[RIGHT_EYE_OUTER_CORNER, :2]

        # ---- Lid landmarks (for EAR — Eye Aspect Ratio — blink detection) ----
        self.left_eye_top    = lm_array[LEFT_EYE_TOP,    :2]
        self.left_eye_bottom = lm_array[LEFT_EYE_BOTTOM, :2]
        self.right_eye_top   = lm_array[RIGHT_EYE_TOP,   :2]
        self.right_eye_bottom= lm_array[RIGHT_EYE_BOTTOM,:2]

    # ------------------------------------------------------------------
    def _to_px(self, norm_xy: np.ndarray) -> tuple:
        """Convert normalised [x,y] → (pixel_x, pixel_y) integer tuple."""
        return (int(norm_xy[0] * self.frame_w), int(norm_xy[1] * self.frame_h))

    # ------------------------------------------------------------------
    def get_landmark_px(self, idx: int) -> tuple:
        """Return pixel coords of any landmark by index."""
        return self._to_px(self.lm[idx, :2])
