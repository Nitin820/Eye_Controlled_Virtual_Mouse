# =============================================================================
# core/mouse_controller.py
# Module 5 — Mouse Movement Controller
#
# RESPONSIBILITIES:
#   - Receive smoothed screen (x, y) coordinates
#   - Move the OS mouse cursor via PyAutoGUI
#   - Apply velocity-based acceleration (optional)
#   - Handle blink-triggered click events
#
# DESIGN DECISION — ABSOLUTE vs RELATIVE movement:
#   We use ABSOLUTE positioning (moveTo) rather than relative (moveRel).
#   Reason: if a frame is dropped or the tracker hiccups, relative movement
#   accumulates error. Absolute movement self-corrects every frame.
#
# PyAutoGUI PERFORMANCE:
#   pyautogui.moveTo() has an optional `duration` parameter. Setting it to 0
#   makes movement instant. We instead let our smoother handle the feel.
#   FAILSAFE: moving the physical mouse to the top-left corner (0,0) raises
#   a FailSafeException — useful as an emergency stop. We disable it because
#   the eye controller might accidentally trigger it.
# =============================================================================

import time
import pyautogui
import numpy as np
from config.settings import MOUSE_MOVE_FAIL_SAFE, MOUSE_SPEED_MULTIPLIER

# Disable PyAutoGUI's built-in fail-safe (eye controller may move to corner)
pyautogui.FAILSAFE = MOUSE_MOVE_FAIL_SAFE
# Remove PyAutoGUI's built-in pause between actions (we manage timing ourselves)
pyautogui.PAUSE = 0.0


class MouseController:
    """
    Translates smoothed screen (x, y) → actual mouse cursor position.

    Methods:
        move(x, y)          — move cursor to absolute screen position
        click_left()        — left mouse click
        click_right()       — right mouse click
        double_click()      — double-click
    """

    def __init__(self, screen_w: int, screen_h: int):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self._last_move_time = time.time()
        self._last_pos = (screen_w // 2, screen_h // 2)

    # ------------------------------------------------------------------
    def move(self, x: int, y: int):
        """
        Move the cursor to absolute screen position (x, y).

        We clip to valid screen bounds to avoid OS-level clamping artefacts.

        Args:
            x: horizontal pixel position (0 = left edge)
            y: vertical   pixel position (0 = top  edge)
        """
        x = int(np.clip(x, 0, self.screen_w  - 1))
        y = int(np.clip(y, 0, self.screen_h - 1))

        # Only move if position changed enough to matter (reduces USB/OS overhead)
        dx = abs(x - self._last_pos[0])
        dy = abs(y - self._last_pos[1])
        if dx > 1 or dy > 1:
            pyautogui.moveTo(x, y)
            self._last_pos = (x, y)

        self._last_move_time = time.time()

    # ------------------------------------------------------------------
    def click_left(self):
        """Perform a left mouse button click at the current cursor position."""
        pyautogui.click()

    def click_right(self):
        """Perform a right mouse button click at the current cursor position."""
        pyautogui.rightClick()

    def double_click(self):
        """Perform a double-click at the current cursor position."""
        pyautogui.doubleClick()

    def scroll(self, clicks: int):
        """
        Scroll the mouse wheel.
        Positive clicks = scroll up; negative = scroll down.
        """
        pyautogui.scroll(clicks)

    # ------------------------------------------------------------------
    def get_position(self) -> tuple[int, int]:
        """Return current cursor position (may differ from last move if user moved mouse)."""
        return pyautogui.position()
