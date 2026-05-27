# =============================================================================
# config/settings.py
# Central configuration file for Eye Controlled Virtual Mouse
# All tunable parameters live here — change them without touching core logic.
# =============================================================================

# ---------------------------------------------------------------------------
# CAMERA SETTINGS
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0          # 0 = default laptop webcam; change to 1 for external
FRAME_WIDTH  = 640        # Capture resolution width  (pixels)
FRAME_HEIGHT = 480        # Capture resolution height (pixels)
TARGET_FPS   = 30         # Target frames per second

# ---------------------------------------------------------------------------
# MEDIAPIPE FACE MESH SETTINGS
# ---------------------------------------------------------------------------
# max_num_faces: how many faces to track simultaneously (1 is fastest)
MAX_FACES              = 1
DETECTION_CONFIDENCE   = 0.7   # Min confidence for initial face detection
TRACKING_CONFIDENCE    = 0.7   # Min confidence for landmark tracking

# ---------------------------------------------------------------------------
# EYE LANDMARK INDICES (MediaPipe 468-point Face Mesh)
#
# MediaPipe provides 468 3-D landmarks per face, numbered 0-467.
# The iris landmarks are a separate set of 5 points per eye.
#
# LEFT EYE  iris center index  : 468
# RIGHT EYE iris center index  : 473
#
# We use these to get the raw iris position in normalised [0,1] coords.
# ---------------------------------------------------------------------------
LEFT_IRIS_CENTER_IDX  = 468   # Landmark index for left  iris center
RIGHT_IRIS_CENTER_IDX = 473   # Landmark index for right iris center

# Eye corner landmarks — used to build the eye bounding box
LEFT_EYE_INNER_CORNER  = 133
LEFT_EYE_OUTER_CORNER  = 33
RIGHT_EYE_INNER_CORNER = 362
RIGHT_EYE_OUTER_CORNER = 263

# Upper / lower lid landmarks (for blink detection)
LEFT_EYE_TOP    = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP   = 386
RIGHT_EYE_BOTTOM = 374

# ---------------------------------------------------------------------------
# SMOOTHING / FILTERING
# ---------------------------------------------------------------------------
# Exponential Moving Average (EMA) — α controls how much weight is given
# to the latest sample vs history.
#   α → 1.0 : cursor follows eye instantly (very jittery)
#   α → 0.0 : cursor barely moves   (very laggy)
# Sweet spot: 0.10 – 0.25
EMA_ALPHA = 0.15

# Dead-zone threshold (normalised, 0-1).
# Eye movements smaller than this fraction of the eye width are IGNORED.
# Prevents micro-tremors from causing cursor drift.
DEAD_ZONE = 0.02

# Kalman filter process / measurement noise (advanced smoothing)
KALMAN_PROCESS_NOISE      = 1e-3
KALMAN_MEASUREMENT_NOISE  = 1e-1

# ---------------------------------------------------------------------------
# CALIBRATION SETTINGS
# ---------------------------------------------------------------------------
# The calibration routine shows a dot at 5 screen positions.
# The user looks at each dot while we record the iris position.
# These recorded positions map [iris space] → [screen space].
CALIBRATION_POINTS = [
    (0.1, 0.1),   # Top-left
    (0.9, 0.1),   # Top-right
    (0.5, 0.5),   # Center
    (0.1, 0.9),   # Bottom-left
    (0.9, 0.9),   # Bottom-right
]
CALIBRATION_HOLD_FRAMES = 45   # Frames user must hold gaze on each point
CALIBRATION_FILE        = "calibration/calibration_data.npy"

# ---------------------------------------------------------------------------
# MOUSE CONTROL SETTINGS
# ---------------------------------------------------------------------------
MOUSE_SPEED_MULTIPLIER = 1.2   # Scale factor applied after coordinate mapping
MOUSE_MOVE_FAIL_SAFE   = False  # PyAutoGUI failsafe (move to corner to stop)

# ---------------------------------------------------------------------------
# BLINK DETECTION
# ---------------------------------------------------------------------------
EAR_THRESHOLD     = 0.21   # Eye Aspect Ratio below this = blink
BLINK_CONSEC_FRAMES = 3    # How many consecutive frames below EAR = confirmed blink
DOUBLE_BLINK_GAP  = 0.4    # Max seconds between two blinks for a "double blink"

# ---------------------------------------------------------------------------
# DISPLAY / DEBUG
# ---------------------------------------------------------------------------
SHOW_LANDMARKS    = True   # Draw facial landmark mesh overlay
SHOW_IRIS         = True   # Highlight iris circles
SHOW_DEBUG_INFO   = True   # Print EAR, gaze vector, FPS on frame
WINDOW_NAME       = "Eye Controlled Virtual Mouse"
