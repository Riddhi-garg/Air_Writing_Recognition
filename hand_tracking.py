"""
hand_tracking.py
----------------
Real-time hand detection, 21-landmark tracking, index finger tip localization,
and robust gesture recognition using MediaPipe.

Supports BOTH modern MediaPipe Tasks API (HandLandmarker, used in MediaPipe
0.10.30+ / 1.x) and the legacy mp.solutions.hands API as a fallback.

Gestures:
    - WRITE : Only Index finger raised (point to draw in the air).
    - PAUSE : Index + Middle raised (peace sign) or closed fist (lift pen).
    - CLEAR : All 5 fingers raised (open palm) held steady for 1.5 seconds.
"""

from __future__ import annotations

import math
import ssl
import time
import urllib.request
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


# Standard 21-landmark MediaPipe hand connections for drawing the skeleton
HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),# Pinky
    (0, 17),                               # Palm base
]

DEFAULT_TASK_MODEL_PATH = (
    Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
)
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


@dataclass
class HandTrackingResult:
    """Structured result for a single processed webcam frame."""

    annotated_frame: np.ndarray
    status: str = "no_hand"          # "ok", "no_hand", "multiple_hands", "error"
    gesture: str = "IDLE"            # "WRITE", "PAUSE", "CLEAR_HOLD", "CLEAR_TRIGGER", "IDLE"
    index_tip: Optional[Tuple[int, int]] = None
    num_hands: int = 0
    fingers_up: List[bool] = field(default_factory=lambda: [False] * 5)
    clear_progress: float = 0.0      # 0.0 -> 1.0 progress during open-palm hold
    message: str = "No hand detected"
    tracking_ms: float = 0.0


class HandTracker:
    """Tracks hand landmarks and interprets writing/pause/clear gestures."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.65,
        min_tracking_confidence: float = 0.60,
        clear_hold_seconds: float = 1.5,
        enable_clear_gesture: bool = True,
        pen_down_confirm_frames: int = 2,
        task_model_path: str | Path = DEFAULT_TASK_MODEL_PATH,
    ) -> None:
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.clear_hold_seconds = clear_hold_seconds
        self.enable_clear_gesture = enable_clear_gesture
        self.pen_down_confirm_frames = max(1, int(pen_down_confirm_frames))
        self.task_model_path = Path(task_model_path)

        self._backend: str = "none"  # "solutions" or "tasks"
        self._mp = None
        self._hands = None
        self._landmarker = None
        self._last_timestamp_ms: int = 0
        self.init_error: Optional[str] = None

        # Temporal smoothing & anti-glitch state
        self._gesture_history: deque[str] = deque(maxlen=5)
        self._write_streak: int = 0
        self._clear_hold_start: Optional[float] = None
        self._clear_cooldown_until: float = 0.0

        self._initialize_backend()

    @property
    def is_ready(self) -> bool:
        return self._backend in ("solutions", "tasks")

    def _download_task_model(self) -> None:
        """Download MediaPipe's hand_landmarker.task model into models/ if missing."""
        self.task_model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe hand landmarker model to {self.task_model_path} ...")
        req = urllib.request.Request(
            HAND_LANDMARKER_URL,
            headers={"User-Agent": "Mozilla/5.0 (AirWritingRecognition)"},
        )
        try:
            import certifi

            ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        except Exception:
            ssl_ctx = ssl.create_default_context()
        with urllib.request.urlopen(req, timeout=30, context=ssl_ctx) as resp:
            data = resp.read()
        with open(self.task_model_path, "wb") as f:
            f.write(data)
        print("[OK] Downloaded hand_landmarker.task")

    def _initialize_backend(self) -> None:
        """Initialize MediaPipe HandLandmarker (Tasks API) or Solutions Hands."""
        try:
            import mediapipe as mp

            self._mp = mp
        except ImportError as exc:
            self.init_error = f"MediaPipe is not installed: {exc}"
            return

        # Prefer legacy mp.solutions.hands if present (no extra task file needed)
        if hasattr(self._mp, "solutions") and hasattr(self._mp.solutions, "hands"):
            try:
                self._hands = self._mp.solutions.hands.Hands(
                    static_image_mode=False,
                    max_num_hands=self.max_num_hands,
                    min_detection_confidence=self.min_detection_confidence,
                    min_tracking_confidence=self.min_tracking_confidence,
                )
                self._backend = "solutions"
                self.init_error = None
                return
            except Exception as exc:
                self.init_error = f"Failed to initialize MediaPipe Solutions Hands: {exc}"

        # Modern MediaPipe Tasks API (0.10.30+ / 1.x)
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            if not self.task_model_path.exists():
                self._download_task_model()

            base_options = mp_python.BaseOptions(
                model_asset_path=str(self.task_model_path)
            )
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.VIDEO,
                num_hands=self.max_num_hands,
                min_hand_detection_confidence=self.min_detection_confidence,
                min_hand_presence_confidence=self.min_detection_confidence,
                min_tracking_confidence=self.min_tracking_confidence,
            )
            self._landmarker = vision.HandLandmarker.create_from_options(options)
            self._backend = "tasks"
            self.init_error = None
        except Exception as exc:
            self._backend = "none"
            self.init_error = (
                f"Failed to initialize MediaPipe HandLandmarker: {exc}\n"
                f"Ensure '{self.task_model_path}' exists and is valid."
            )

    def _detect_landmarks(self, frame_bgr: np.ndarray) -> List[List[Tuple[float, float]]]:
        """
        Run MediaPipe on a BGR frame and return a list of hands.
        Each hand is a list of 21 normalized (x, y) landmark tuples.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        hands_out: List[List[Tuple[float, float]]] = []

        if self._backend == "solutions":
            res = self._hands.process(rgb)
            if res.multi_hand_landmarks:
                for hand_lms in res.multi_hand_landmarks:
                    hands_out.append([(lm.x, lm.y) for lm in hand_lms.landmark])

        elif self._backend == "tasks":
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            now_ms = int(time.monotonic() * 1000)
            if now_ms <= self._last_timestamp_ms:
                now_ms = self._last_timestamp_ms + 1
            self._last_timestamp_ms = now_ms

            res = self._landmarker.detect_for_video(mp_image, now_ms)
            if res.hand_landmarks:
                for hand_lms in res.hand_landmarks:
                    hands_out.append([(lm.x, lm.y) for lm in hand_lms])

        return hands_out

    @staticmethod
    def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
        return math.hypot(p1[0] - p2[0], p1[1] - p2[1])

    def _fingers_up(self, landmarks: List[Tuple[float, float]]) -> List[bool]:
        """
        Determine which fingers are extended [thumb, index, middle, ring, pinky].
        Uses orientation-robust distance ratios from palm anchors.
        """
        wrist = landmarks[0]
        pinky_mcp = landmarks[17]

        # Thumb: tip further from pinky MCP than IP joint
        thumb_up = (
            self._dist(pinky_mcp, landmarks[4])
            > self._dist(pinky_mcp, landmarks[3]) * 1.12
        )

        # Other 4 fingers: tip further from wrist than PIP joint
        # (tip_idx, pip_idx)
        finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
        others = [
            self._dist(wrist, landmarks[tip]) > self._dist(wrist, landmarks[pip]) * 1.10
            for tip, pip in finger_pairs
        ]

        return [thumb_up, *others]

    def _classify_raw_gesture(self, fingers: List[bool]) -> str:
        """Map [thumb, index, middle, ring, pinky] states to a high-level gesture."""
        thumb, index, middle, ring, pinky = fingers
        raised_count = sum(fingers)

        # Writing: ONLY index finger raised (thumb allowed neutral/tucked or relaxed)
        if index and not middle and not ring and not pinky:
            return "WRITE"

        # Clear: Open palm (all 5 fingers extended)
        if self.enable_clear_gesture and raised_count == 5:
            return "CLEAR"

        # Pause / hover: peace sign (index+middle) or 3-4 fingers or closed fist
        if index and middle:
            return "PAUSE"

        return "IDLE"

    def _draw_landmarks(
        self,
        frame: np.ndarray,
        landmarks: List[Tuple[float, float]],
        gesture: str,
        clear_progress: float = 0.0,
    ) -> Tuple[int, int]:
        """Draw crisp hand skeleton and color-coded fingertip cursor onto frame."""
        h, w = frame.shape[:2]
        pts = [(int(lm[0] * w), int(lm[1] * h)) for lm in landmarks]

        # Draw bone connections
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (100, 180, 220), 2, lineType=cv2.LINE_AA)

        # Draw landmark dots
        for i, pt in enumerate(pts):
            radius = 5 if i in (4, 8, 12, 16, 20) else 3
            color = (255, 255, 255) if i != 8 else (0, 255, 160)
            cv2.circle(frame, pt, radius, color, -1, lineType=cv2.LINE_AA)

        # Cursor highlight on index finger tip (landmark 8)
        tip = pts[8]
        if gesture == "WRITE":
            cv2.circle(frame, tip, 14, (50, 229, 94), 3, lineType=cv2.LINE_AA)
            cv2.circle(frame, tip, 5, (50, 229, 94), -1, lineType=cv2.LINE_AA)
        elif gesture == "PAUSE":
            cv2.circle(frame, tip, 13, (0, 210, 255), 2, lineType=cv2.LINE_AA)
        elif gesture == "CLEAR_HOLD":
            palm = pts[9]
            radius = 36
            cv2.circle(frame, palm, radius, (70, 70, 90), 4, lineType=cv2.LINE_AA)
            angle = int(360 * min(1.0, clear_progress))
            cv2.ellipse(
                frame, palm, (radius, radius), -90, 0, angle, (60, 80, 255), 5, cv2.LINE_AA
            )
            cv2.putText(
                frame,
                "HOLD TO CLEAR",
                (palm[0] - 62, palm[1] - radius - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (80, 95, 255),
                2,
                cv2.LINE_AA,
            )

        return tip

    def process_frame(self, frame_bgr: np.ndarray, inplace: bool = True) -> HandTrackingResult:
        """
        Process a BGR webcam frame (already mirrored for natural writing).
        Uses in-place drawing by default to eliminate a full-frame copy per frame.
        """
        t0 = time.perf_counter()
        annotated = frame_bgr if inplace else frame_bgr.copy()

        if not self.is_ready:
            return HandTrackingResult(
                annotated_frame=annotated,
                status="error",
                gesture="IDLE",
                message=self.init_error or "Hand tracker is not initialized.",
            )

        try:
            hands = self._detect_landmarks(frame_bgr)
        except Exception as exc:
            return HandTrackingResult(
                annotated_frame=annotated,
                status="error",
                gesture="IDLE",
                message=f"Hand tracking error: {exc}",
            )

        track_ms = (time.perf_counter() - t0) * 1000.0
        num_hands = len(hands)

        if num_hands == 0:
            self._gesture_history.clear()
            self._write_streak = 0
            self._clear_hold_start = None
            return HandTrackingResult(
                annotated_frame=annotated,
                status="no_hand",
                gesture="IDLE",
                num_hands=0,
                message="No hand detected — show one hand in front of the camera",
                tracking_ms=track_ms,
            )

        if num_hands > 1:
            # Draw all hands faintly & warn user without drawing erratic strokes
            h, w = annotated.shape[:2]
            for hand_lms in hands:
                for a, b in HAND_CONNECTIONS:
                    pa = (int(hand_lms[a][0] * w), int(hand_lms[a][1] * h))
                    pb = (int(hand_lms[b][0] * w), int(hand_lms[b][1] * h))
                    cv2.line(annotated, pa, pb, (60, 75, 235), 2, lineType=cv2.LINE_AA)
            self._gesture_history.clear()
            self._write_streak = 0
            self._clear_hold_start = None
            return HandTrackingResult(
                annotated_frame=annotated,
                status="multiple_hands",
                gesture="IDLE",
                num_hands=num_hands,
                message=f"Multiple hands detected ({num_hands}) — please show only 1 hand",
                tracking_ms=track_ms,
            )

        # Exactly 1 hand detected
        landmarks = hands[0]
        fingers = self._fingers_up(landmarks)
        raw_gesture = self._classify_raw_gesture(fingers)
        self._gesture_history.append(raw_gesture)

        # Debounce with majority vote
        smoothed_gesture = Counter(self._gesture_history).most_common(1)[0][0]

        # Confirm pen-down across consecutive frames to prevent accidental stray dots
        if smoothed_gesture == "WRITE":
            self._write_streak += 1
            if self._write_streak < self.pen_down_confirm_frames:
                smoothed_gesture = "PAUSE"
        else:
            self._write_streak = 0

        clear_progress = 0.0
        final_gesture = smoothed_gesture
        now = time.monotonic()

        if smoothed_gesture == "CLEAR" and now >= self._clear_cooldown_until:
            if self._clear_hold_start is None:
                self._clear_hold_start = now
            elapsed = now - self._clear_hold_start
            clear_progress = min(1.0, elapsed / self.clear_hold_seconds)
            if elapsed >= self.clear_hold_seconds:
                final_gesture = "CLEAR_TRIGGER"
                self._clear_hold_start = None
                self._clear_cooldown_until = now + 2.0
            else:
                final_gesture = "CLEAR_HOLD"
        else:
            self._clear_hold_start = None
            if smoothed_gesture == "CLEAR":
                final_gesture = "PAUSE"

        index_tip = self._draw_landmarks(annotated, landmarks, final_gesture, clear_progress)

        status_msg_map = {
            "WRITE": "WRITING — move index finger to draw",
            "PAUSE": "PAUSED — lift pen (show index only to write)",
            "CLEAR_HOLD": f"HOLD OPEN PALM — clearing ({int(clear_progress * 100)}%)",
            "CLEAR_TRIGGER": "CANVAS CLEARED",
            "IDLE": "HAND READY — raise index finger to write",
        }

        return HandTrackingResult(
            annotated_frame=annotated,
            status="ok",
            gesture=final_gesture,
            index_tip=index_tip,
            num_hands=1,
            fingers_up=fingers,
            clear_progress=clear_progress,
            message=status_msg_map.get(final_gesture, "Hand detected"),
            tracking_ms=track_ms,
        )

    def close(self) -> None:
        """Release underlying MediaPipe resources safely."""
        try:
            if self._hands is not None:
                self._hands.close()
                self._hands = None
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None
        except Exception:
            pass
