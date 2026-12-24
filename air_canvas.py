"""
air_canvas.py
-------------
Optimized virtual air-writing canvas with:
  - Adaptive velocity-based smoothing (low jitter when slow, low lag when fast).
  - Jitter deadzone and optional writing-zone bounds guard.
  - Dirty-flag display caching (avoids redrawing guide text every idle frame).
  - Fast tight-ROI ink overlay on live webcam frames (skips full-frame addWeighted).
  - Separate display canvas (colored ink) and recognition mask (white-on-black).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np


# Preset vibrant drawing colors (Name, BGR tuple for OpenCV)
DRAW_COLORS: dict[str, Tuple[int, int, int]] = {
    "Cyan": (255, 229, 0),
    "Green": (94, 229, 50),
    "Yellow": (0, 225, 255),
    "White": (255, 255, 255),
    "Magenta": (255, 70, 235),
    "Orange": (0, 145, 255),
}


@dataclass
class Stroke:
    """Stores a single continuous drawn stroke for lossless redraw & undo."""

    points: List[Tuple[int, int]] = field(default_factory=list)
    color_bgr: Tuple[int, int, int] = (255, 229, 0)
    thickness: int = 12


class AirCanvas:
    """Virtual drawing canvas supporting smooth air writing and mouse fallback."""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        color_name: str = "Cyan",
        thickness: int = 12,
        smoothing_alpha: float = 0.45,
        min_move_px: float = 1.6,
    ) -> None:
        self.width = width
        self.height = height
        self.color_name = color_name if color_name in DRAW_COLORS else "Cyan"
        self.color_bgr: Tuple[int, int, int] = DRAW_COLORS[self.color_name]
        self.thickness = int(np.clip(thickness, 3, 30))
        self.smoothing_alpha = float(np.clip(smoothing_alpha, 0.1, 1.0))
        self.min_move_px = float(max(0.0, min_move_px))

        self.display_canvas = np.zeros((height, width, 3), dtype=np.uint8)
        self.recognition_canvas = np.zeros((height, width), dtype=np.uint8)

        self._strokes: List[Stroke] = []
        self._active_stroke: Optional[Stroke] = None
        self._smoothed_point: Optional[Tuple[float, float]] = None

        # Incremental ink bounding box for fast ROI-only overlay compositing
        self._ink_bbox: Optional[Tuple[int, int, int, int]] = None  # (x0, y0, x1, y1)
        self._ink_pixels: int = 0

        # Version counter & cache so GUI avoids unnecessary redraws when unchanged
        self.version: int = 0
        self._dirty: bool = True
        self._guide_bg_cache: Optional[np.ndarray] = None
        self._empty_guide_cache: Optional[np.ndarray] = None
        self._display_cache: Optional[np.ndarray] = None
        self._display_cache_guide: bool = True
        self._rebuild_guide_caches()

    @property
    def is_dirty(self) -> bool:
        """True if canvas changed since last display render."""
        return self._dirty

    def _rebuild_guide_caches(self) -> None:
        """Pre-render guide box and empty prompt once per resize."""
        h, w = self.height, self.width
        guide = np.zeros((h, w, 3), dtype=np.uint8)
        margin_x = int(w * 0.14)
        margin_y = int(h * 0.12)
        cv2.rectangle(guide, (margin_x, margin_y), (w - margin_x, h - margin_y), (38, 48, 66), 1)
        cv2.line(guide, (w // 2, margin_y), (w // 2, h - margin_y), (26, 33, 46), 1)
        cv2.line(guide, (margin_x, h // 2), (w - margin_x, h // 2), (26, 33, 46), 1)
        self._guide_bg_cache = guide

        empty = guide.copy()
        t1 = "Write 1 character here"
        (tw1, _), _ = cv2.getTextSize(t1, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)
        cv2.putText(
            empty, t1, ((w - tw1) // 2, h // 2 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (78, 95, 122), 1, cv2.LINE_AA,
        )
        t2 = "(Air-write with index finger or drag mouse)"
        (tw2, _), _ = cv2.getTextSize(t2, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(
            empty, t2, ((w - tw2) // 2, h // 2 + 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.44, (62, 76, 98), 1, cv2.LINE_AA,
        )
        self._empty_guide_cache = empty
        self._dirty = True

    def _expand_bbox(self, x: int, y: int, radius: int) -> None:
        r = radius + 2
        x0 = max(0, x - r)
        y0 = max(0, y - r)
        x1 = min(self.width, x + r + 1)
        y1 = min(self.height, y + r + 1)
        if self._ink_bbox is None:
            self._ink_bbox = (x0, y0, x1, y1)
        else:
            bx0, by0, bx1, by1 = self._ink_bbox
            self._ink_bbox = (min(bx0, x0), min(by0, y0), max(bx1, x1), max(by1, y1))

    def resize(self, width: int, height: int) -> None:
        """Resize canvas dimensions while preserving existing strokes."""
        if width == self.width and height == self.height:
            return
        scale_x = width / float(max(1, self.width))
        scale_y = height / float(max(1, self.height))
        self.width = width
        self.height = height
        for stroke in self._strokes:
            stroke.points = [
                (int(round(px * scale_x)), int(round(py * scale_y)))
                for px, py in stroke.points
            ]
        self._rebuild_guide_caches()
        self._redraw_all()

    def set_color(self, color_name: str) -> None:
        """Change drawing color for future strokes (does not affect CNN mask)."""
        if color_name in DRAW_COLORS:
            self.color_name = color_name
            self.color_bgr = DRAW_COLORS[color_name]

    def set_thickness(self, thickness: int) -> None:
        """Update brush thickness in pixels (clamped to [3, 30])."""
        self.thickness = int(np.clip(thickness, 3, 30))

    def is_inside_canvas(self, x: int, y: int, margin: int = 2) -> bool:
        """Check whether a finger coordinate lies inside the active canvas bounds."""
        return margin <= x < (self.width - margin) and margin <= y < (self.height - margin)

    def draw_point(self, x: int, y: int, smooth: bool = True) -> Tuple[int, int]:
        """
        Add a point to the active stroke. Uses adaptive velocity-based smoothing
        when smooth=True: strong smoothing when slow (reduces jitter), lighter
        smoothing when fast (minimizes lag and keeps sharp corners).
        """
        x = int(np.clip(x, 0, self.width - 1))
        y = int(np.clip(y, 0, self.height - 1))

        if smooth and self._smoothed_point is not None:
            px, py = self._smoothed_point
            dist = math.hypot(x - px, y - py)
            # Suppress microscopic hand jitter (< min_move_px)
            if dist < self.min_move_px and self._active_stroke is not None:
                return self._active_stroke.points[-1]
            # Adaptive alpha: smooth heavily when slow, respond snappily when fast
            adaptive_alpha = float(
                np.clip(self.smoothing_alpha * 0.65 + (dist / 26.0) * 0.55, 0.25, 0.88)
            )
            sx = adaptive_alpha * x + (1.0 - adaptive_alpha) * px
            sy = adaptive_alpha * y + (1.0 - adaptive_alpha) * py
            pt = (int(round(sx)), int(round(sy)))
            self._smoothed_point = (sx, sy)
        else:
            pt = (x, y)
            self._smoothed_point = (float(x), float(y))

        rad = max(2, self.thickness // 2)
        if self._active_stroke is None:
            self._active_stroke = Stroke(
                points=[pt],
                color_bgr=self.color_bgr,
                thickness=self.thickness,
            )
            self._strokes.append(self._active_stroke)
            cv2.circle(self.display_canvas, pt, rad, self.color_bgr, -1, lineType=cv2.LINE_AA)
            cv2.circle(self.recognition_canvas, pt, rad, 255, -1, lineType=cv2.LINE_AA)
            self._expand_bbox(pt[0], pt[1], rad)
            self._ink_pixels += rad * rad
            self.version += 1
            self._dirty = True
        else:
            prev_pt = self._active_stroke.points[-1]
            if prev_pt != pt:
                self._active_stroke.points.append(pt)
                cv2.line(
                    self.display_canvas,
                    prev_pt,
                    pt,
                    self._active_stroke.color_bgr,
                    self._active_stroke.thickness,
                    lineType=cv2.LINE_AA,
                )
                cv2.line(
                    self.recognition_canvas,
                    prev_pt,
                    pt,
                    255,
                    self._active_stroke.thickness,
                    lineType=cv2.LINE_AA,
                )
                self._expand_bbox(pt[0], pt[1], rad)
                self._expand_bbox(prev_pt[0], prev_pt[1], rad)
                self._ink_pixels += max(1, int(math.hypot(pt[0] - prev_pt[0], pt[1] - prev_pt[1])) * self.thickness)
                self.version += 1
                self._dirty = True

        return pt

    def end_stroke(self) -> None:
        """Lift the virtual pen so subsequent points begin a new stroke."""
        self._active_stroke = None
        self._smoothed_point = None

    def undo_last_stroke(self) -> bool:
        """Remove the most recent stroke and redraw. Returns True if undone."""
        self.end_stroke()
        if not self._strokes:
            return False
        self._strokes.pop()
        self._redraw_all()
        return True

    def clear(self) -> None:
        """Erase all strokes from both display and recognition canvases."""
        self._strokes.clear()
        self.end_stroke()
        self.display_canvas[:] = 0
        self.recognition_canvas[:] = 0
        self._ink_bbox = None
        self._ink_pixels = 0
        self.version += 1
        self._dirty = True

    def has_drawing(self, min_pixels: int = 20) -> bool:
        """Return True if at least min_pixels of ink exist on the canvas."""
        if self._ink_bbox is None:
            return False
        if self._ink_pixels >= min_pixels * 2:
            return True
        x0, y0, x1, y1 = self._ink_bbox
        return int(cv2.countNonZero(self.recognition_canvas[y0:y1, x0:x1])) >= min_pixels

    def get_recognition_image(self) -> np.ndarray:
        """Return a copy of the clean white-on-black mask for CNN prediction."""
        return self.recognition_canvas.copy()

    def get_display_image(self, show_guide: bool = True) -> np.ndarray:
        """Return cached display image (colored ink + optional subtle guide)."""
        if (
            not self._dirty
            and self._display_cache is not None
            and self._display_cache_guide == show_guide
        ):
            return self._display_cache

        if not show_guide:
            out = self.display_canvas.copy()
        elif not self.has_drawing():
            out = self._empty_guide_cache.copy()
        else:
            out = self._guide_bg_cache.copy()
            if self._ink_bbox is not None:
                x0, y0, x1, y1 = self._ink_bbox
                roi_mask = self.recognition_canvas[y0:y1, x0:x1] > 10
                out[y0:y1, x0:x1][roi_mask] = self.display_canvas[y0:y1, x0:x1][roi_mask]

        self._display_cache = out
        self._display_cache_guide = show_guide
        self._dirty = False
        return out

    def overlay_on_frame(
        self, frame_bgr: np.ndarray, alpha: float = 0.82, inplace: bool = True
    ) -> np.ndarray:
        """
        Composite drawn ink strokes directly onto the webcam frame using ONLY
        the tight ink bounding box (avoids full-frame copy and addWeighted).
        """
        if self._ink_bbox is None:
            return frame_bgr

        out = frame_bgr if inplace else frame_bgr.copy()
        fh, fw = out.shape[:2]

        if (fh, fw) != (self.height, self.width):
            overlay = cv2.resize(self.display_canvas, (fw, fh))
            mask = cv2.resize(self.recognition_canvas, (fw, fh))
            ink_mask = mask > 20
            if np.any(ink_mask):
                inv = 1.0 - alpha
                out[ink_mask] = (
                    out[ink_mask].astype(np.float32) * inv
                    + overlay[ink_mask].astype(np.float32) * alpha
                ).astype(np.uint8)
            return out

        x0, y0, x1, y1 = self._ink_bbox
        roi_mask = self.recognition_canvas[y0:y1, x0:x1] > 20
        if not np.any(roi_mask):
            return out

        roi_dst = out[y0:y1, x0:x1]
        roi_src = self.display_canvas[y0:y1, x0:x1]
        roi_dst[roi_mask] = cv2.addWeighted(
            roi_dst, 1.0 - alpha, roi_src, alpha, 0
        )[roi_mask]
        return out

    def _redraw_all(self) -> None:
        """Rebuild display and recognition canvases from stored stroke history."""
        self.display_canvas[:] = 0
        self.recognition_canvas[:] = 0
        self._ink_bbox = None
        self._ink_pixels = 0

        for stroke in self._strokes:
            if not stroke.points:
                continue
            rad = max(2, stroke.thickness // 2)
            if len(stroke.points) == 1:
                pt = stroke.points[0]
                cv2.circle(self.display_canvas, pt, rad, stroke.color_bgr, -1, lineType=cv2.LINE_AA)
                cv2.circle(self.recognition_canvas, pt, rad, 255, -1, lineType=cv2.LINE_AA)
                self._expand_bbox(pt[0], pt[1], rad)
                self._ink_pixels += rad * rad
                continue

            for i in range(1, len(stroke.points)):
                p0, p1 = stroke.points[i - 1], stroke.points[i]
                cv2.line(self.display_canvas, p0, p1, stroke.color_bgr, stroke.thickness, lineType=cv2.LINE_AA)
                cv2.line(self.recognition_canvas, p0, p1, 255, stroke.thickness, lineType=cv2.LINE_AA)
                self._expand_bbox(p0[0], p0[1], rad)
                self._expand_bbox(p1[0], p1[1], rad)
                self._ink_pixels += max(1, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1])) * stroke.thickness)

        self.version += 1
        self._dirty = True
