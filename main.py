"""
main.py
-------
Modern Tkinter GUI application for:
    AI-Based Real-Time Air Writing Recognition System
    Using Computer Vision and Deep Learning

Run:
    python3 main.py
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageTk

from air_canvas import DRAW_COLORS, AirCanvas
from hand_tracking import HandTracker
from prediction import CharacterPredictor, PredictionResult


# ---------------------------------------------------------------------------
# Color Palette (Soft Light Purple / Lavender Theme)
# ---------------------------------------------------------------------------
BG_DARK = "#e9d5ff"       # Light purple main background
BG_CARD = "#f5efff"       # Pale lavender card surface
BG_CARD_ALT = "#e2ccf7"   # Soft purple secondary surface
BORDER_COLOR = "#c4a3e8"  # Muted purple border
INPUT_BG = "#ede2ff"      # Soft lavender text/list/track background
TEXT_PRIMARY = "#2e1065"  # Deep purple primary text
TEXT_MUTED = "#5b3b8c"    # Medium purple secondary text
ACCENT_CYAN = "#0284c7"
ACCENT_GREEN = "#16a34a"
ACCENT_AMBER = "#d97706"
ACCENT_RED = "#dc2626"
ACCENT_PURPLE = "#7e22ce"
ACCENT_INDIGO = "#4f46e5"

# Canvas / Webcam render dimensions (fits cleanly on 13"+ laptops)
CAM_WIDTH = 440
CAM_HEIGHT = 330


class FlatButton(tk.Label):
    """
    Cross-platform flat colored button that renders reliably on macOS Aqua Tk
    (where standard tk.Button ignores custom background colors).
    """

    def __init__(
        self,
        master: tk.Widget,
        text: str,
        command: Callable[[], None],
        bg: str = ACCENT_INDIGO,
        fg: str = "#ffffff",
        hover_bg: Optional[str] = None,
        disabled_bg: str = "#d8c3ee",
        disabled_fg: str = "#7e6899",
        font: Tuple = ("Helvetica", 10, "bold"),
        padx: int = 12,
        pady: int = 7,
        width: int = 0,
        **kwargs,
    ) -> None:
        self._base_bg = bg
        self._base_fg = fg
        self._hover_bg = hover_bg or self._lighten(bg)
        self._disabled_bg = disabled_bg
        self._disabled_fg = disabled_fg
        self._command = command
        self._enabled = True

        super().__init__(
            master,
            text=text,
            bg=bg,
            fg=fg,
            font=font,
            padx=padx,
            pady=pady,
            width=width,
            cursor="pointinghand",
            relief="flat",
            bd=0,
            **kwargs,
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<ButtonRelease-1>", self._on_click)

    @staticmethod
    def _lighten(hex_color: str, factor: float = 0.14) -> str:
        hex_color = hex_color.lstrip("#")
        if len(hex_color) != 6:
            return f"#{hex_color}"
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        r = min(255, int(r + (255 - r) * factor))
        g = min(255, int(g + (255 - g) * factor))
        b = min(255, int(b + (255 - b) * factor))
        return f"#{r:02x}{g:02x}{b:02x}"

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if enabled:
            self.configure(bg=self._base_bg, fg=self._base_fg, cursor="pointinghand")
        else:
            self.configure(bg=self._disabled_bg, fg=self._disabled_fg, cursor="arrow")

    def _on_enter(self, _event=None) -> None:
        if self._enabled:
            self.configure(bg=self._hover_bg)

    def _on_leave(self, _event=None) -> None:
        if self._enabled:
            self.configure(bg=self._base_bg)

    def _on_click(self, _event=None) -> None:
        if self._enabled and self._command:
            self._command()


class AirWritingApp:
    """Main desktop application tying together Webcam, Hand Tracking, Canvas, and CNN."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Air Writing Recognition System")
        self.root.configure(bg=BG_DARK)
        self.root.minsize(1180, 720)

        # Core modules
        self.canvas_model = AirCanvas(
            width=CAM_WIDTH,
            height=CAM_HEIGHT,
            color_name="Cyan",
            thickness=12,
            smoothing_alpha=0.45,
        )
        self.predictor = CharacterPredictor(confidence_threshold=0.50, top_k=3)
        self.tracker: Optional[HandTracker] = None

        # Camera / loop state
        self.cap: Optional[cv2.VideoCapture] = None
        self.camera_running: bool = False
        self._frame_after_id: Optional[str] = None
        self._last_fps_time: float = time.monotonic()
        self._fps_counter: int = 0
        self._current_fps: float = 0.0

        # Text / prediction state
        self.recognized_text: str = ""
        self.history: List[Tuple[str, str, float]] = []
        self._last_prediction: Optional[PredictionResult] = None
        self._last_recognized_version: int = -1
        self._mouse_drawing: bool = False
        self._tracking_loss_frames: int = 0
        self._max_tracking_loss_grace: int = 3
        self._last_badge_state: Tuple[str, str] = ("", "")
        self._last_gesture_state: Tuple[str, str] = ("", "")
        self._model_metrics: dict = self._load_training_metrics()

        # Tk image references (prevent garbage collection)
        self._cam_photo: Optional[ImageTk.PhotoImage] = None
        self._canvas_photo: Optional[ImageTk.PhotoImage] = None
        self._preview_photo: Optional[ImageTk.PhotoImage] = None

        # Clear gesture toggle
        self.clear_gesture_var = tk.BooleanVar(value=True)
        self.show_overlay_var = tk.BooleanVar(value=True)

        # Build UI & bind shortcuts
        self._build_ui()
        self._bind_shortcuts()
        self._render_canvas_panel()
        self._render_camera_placeholder("Camera Stopped\nClick 'Start Camera' to begin air writing")

        # Inform user cleanly if CNN model is not yet trained
        if not self.predictor.is_ready:
            self._set_status_badge("MODEL MISSING", ACCENT_RED)
            self._set_feedback(
                "CNN model not found. Run 'python3 train_model.py' to train it.",
                ACCENT_RED,
            )
            self.root.after(
                250,
                lambda: messagebox.showwarning(
                    "Model File Missing",
                    self.predictor.load_error
                    or "models/character_model.keras was not found.\n\n"
                    "Train the model first using:\npython3 train_model.py",
                ),
            )
        else:
            self._set_status_badge("READY", ACCENT_GREEN)
            self._set_feedback(
                "System ready! Start the camera or draw directly on the canvas.",
                ACCENT_CYAN,
            )

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        # Header Bar
        header = tk.Frame(self.root, bg=BG_CARD, height=66, highlightthickness=1, highlightbackground=BORDER_COLOR)
        header.pack(fill="x", padx=12, pady=(10, 6))
        header.pack_propagate(False)

        title_wrap = tk.Frame(header, bg=BG_CARD)
        title_wrap.pack(side="left", padx=16, pady=8)

        tk.Label(
            title_wrap,
            text="AI-Based Real-Time Air Writing Recognition",
            font=("Helvetica", 17, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
            anchor="w",
        ).pack(anchor="w")

        tk.Label(
            title_wrap,
            text="Computer Vision (MediaPipe + OpenCV)  •  Deep Learning CNN (TensorFlow / Keras)  •  Classes: A–Z, a–z, 0–9",
            font=("Helvetica", 10),
            fg=TEXT_MUTED,
            bg=BG_CARD,
            anchor="w",
        ).pack(anchor="w")

        self.status_badge = tk.Label(
            header,
            text="● INITIALIZING",
            font=("Helvetica", 10, "bold"),
            fg="#ffffff",
            bg=ACCENT_INDIGO,
            padx=14,
            pady=6,
        )
        self.status_badge.pack(side="right", padx=16)

        # Main Body (Left: Feeds & Controls | Right: Prediction, Settings, History, Guide)
        body = tk.Frame(self.root, bg=BG_DARK)
        body.pack(fill="both", expand=True, padx=12, pady=4)

        left_col = tk.Frame(body, bg=BG_DARK)
        left_col.pack(side="left", fill="both", expand=True, padx=(0, 8))

        right_col = tk.Frame(body, bg=BG_DARK, width=285)
        right_col.pack(side="right", fill="y")
        right_col.pack_propagate(False)

        # ---- Left: Camera + Canvas side-by-side ----
        feeds_row = tk.Frame(left_col, bg=BG_DARK)
        feeds_row.pack(fill="x", pady=(0, 6))

        # Webcam Card
        cam_card = tk.Frame(feeds_row, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        cam_card.pack(side="left", fill="both", expand=True, padx=(0, 6))

        cam_hdr = tk.Frame(cam_card, bg=BG_CARD)
        cam_hdr.pack(fill="x", padx=10, pady=(7, 4))
        tk.Label(
            cam_hdr,
            text="LIVE WEBCAM FEED",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_CYAN,
            bg=BG_CARD,
        ).pack(side="left")
        self.fps_label = tk.Label(
            cam_hdr,
            text="FPS: --",
            font=("Helvetica", 9),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        )
        self.fps_label.pack(side="right")

        self.cam_label = tk.Label(cam_card, bg=INPUT_BG, width=CAM_WIDTH, height=CAM_HEIGHT)
        self.cam_label.pack(padx=8, pady=(0, 6))

        self.gesture_label = tk.Label(
            cam_card,
            text="Gesture: IDLE  |  Camera stopped",
            font=("Helvetica", 9, "bold"),
            fg=TEXT_MUTED,
            bg=BG_CARD_ALT,
            pady=5,
            anchor="center",
        )
        self.gesture_label.pack(fill="x", padx=8, pady=(0, 8))

        # Air Canvas Card
        canvas_card = tk.Frame(feeds_row, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        canvas_card.pack(side="left", fill="both", expand=True, padx=(6, 0))

        canvas_hdr = tk.Frame(canvas_card, bg=BG_CARD)
        canvas_hdr.pack(fill="x", padx=10, pady=(7, 4))
        tk.Label(
            canvas_hdr,
            text="AIR WRITING CANVAS",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_GREEN,
            bg=BG_CARD,
        ).pack(side="left")
        tk.Label(
            canvas_hdr,
            text="Air-write or drag mouse",
            font=("Helvetica", 9),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(side="right")

        self.canvas_label = tk.Label(
            canvas_card,
            bg="#000000",
            width=CAM_WIDTH,
            height=CAM_HEIGHT,
            cursor="crosshair",
        )
        self.canvas_label.pack(padx=8, pady=(0, 6))
        self.canvas_label.bind("<ButtonPress-1>", self._on_canvas_mouse_down)
        self.canvas_label.bind("<B1-Motion>", self._on_canvas_mouse_drag)
        self.canvas_label.bind("<ButtonRelease-1>", self._on_canvas_mouse_up)

        self.feedback_label = tk.Label(
            canvas_card,
            text="Ready to write.",
            font=("Helvetica", 9, "bold"),
            fg=ACCENT_CYAN,
            bg=BG_CARD_ALT,
            pady=5,
            anchor="center",
        )
        self.feedback_label.pack(fill="x", padx=8, pady=(0, 8))

        # ---- Left: Action Buttons Bar (2 clean rows for zero clipping) ----
        btn_card = tk.Frame(left_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        btn_card.pack(fill="x", pady=(0, 6))

        btn_row1 = tk.Frame(btn_card, bg=BG_CARD)
        btn_row1.pack(fill="x", padx=8, pady=(8, 4))

        self.btn_start = FlatButton(btn_row1, "▶ Start Camera", self.start_camera, bg=ACCENT_GREEN, padx=14, pady=7)
        self.btn_start.pack(side="left", padx=4)

        self.btn_stop = FlatButton(btn_row1, "■ Stop Camera", self.stop_camera, bg=ACCENT_RED, padx=14, pady=7)
        self.btn_stop.set_enabled(False)
        self.btn_stop.pack(side="left", padx=4)

        self.btn_recognize = FlatButton(
            btn_row1, "✦ Recognize Character [R]", self.recognize_character, bg=ACCENT_CYAN, fg="#ffffff", padx=16, pady=7
        )
        self.btn_recognize.pack(side="left", padx=6)

        FlatButton(btn_row1, "Clear Canvas [C]", self.clear_canvas, bg="#6d5691", padx=12, pady=7).pack(side="left", padx=4)
        FlatButton(btn_row1, "Undo Stroke", self.undo_stroke, bg="#6d5691", padx=12, pady=7).pack(side="left", padx=4)

        btn_row2 = tk.Frame(btn_card, bg=BG_CARD)
        btn_row2.pack(fill="x", padx=8, pady=(2, 8))

        FlatButton(btn_row2, "␣ Add Space [S]", self.add_space, bg=ACCENT_INDIGO, padx=14, pady=6).pack(side="left", padx=4)
        FlatButton(btn_row2, "⌫ Delete Last Char", self.delete_last_char, bg="#b45309", padx=14, pady=6).pack(side="left", padx=4)
        FlatButton(btn_row2, "Clear All Text", self.clear_text, bg="#7c689c", padx=14, pady=6).pack(side="left", padx=4)
        FlatButton(btn_row2, "🔊 Speak Text", self.speak_text, bg=ACCENT_PURPLE, padx=14, pady=6).pack(side="right", padx=4)
        FlatButton(btn_row2, "💾 Save .txt", self.save_text_to_file, bg="#0284c7", padx=14, pady=6).pack(side="right", padx=4)

        # ---- Left: Recognized Text Panel ----
        text_card = tk.Frame(left_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        text_card.pack(fill="both", expand=True)

        text_hdr = tk.Frame(text_card, bg=BG_CARD)
        text_hdr.pack(fill="x", padx=12, pady=(8, 4))
        tk.Label(
            text_hdr,
            text="RECOGNIZED TEXT OUTPUT",
            font=("Helvetica", 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
        ).pack(side="left")

        self.char_count_label = tk.Label(
            text_hdr,
            text="0 chars",
            font=("Helvetica", 9),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        )
        self.char_count_label.pack(side="right")

        self.text_display = tk.Text(
            text_card,
            height=4,
            font=("Courier New", 22, "bold"),
            bg=INPUT_BG,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief="flat",
            padx=12,
            pady=10,
            wrap="word",
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.text_display.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        self.text_display.bind("<KeyRelease>", self._sync_text_from_widget)

        # ---- Left: Live Performance Monitor Strip ----
        perf_card = tk.Frame(left_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        perf_card.pack(fill="x", pady=(6, 0))

        perf_row = tk.Frame(perf_card, bg=BG_CARD)
        perf_row.pack(fill="x", padx=10, pady=5)

        tk.Label(
            perf_row,
            text="PERFORMANCE",
            font=("Helvetica", 8, "bold"),
            fg=ACCENT_PURPLE,
            bg=BG_CARD,
        ).pack(side="left", padx=(0, 8))

        def _make_stat(label_text: str, init_val: str) -> tk.Label:
            wrap = tk.Frame(perf_row, bg=BG_CARD_ALT, padx=7, pady=2)
            wrap.pack(side="left", padx=3)
            tk.Label(wrap, text=f"{label_text}: ", font=("Helvetica", 8), fg=TEXT_MUTED, bg=BG_CARD_ALT).pack(side="left")
            val_lbl = tk.Label(wrap, text=init_val, font=("Courier New", 8, "bold"), fg=TEXT_PRIMARY, bg=BG_CARD_ALT)
            val_lbl.pack(side="left")
            return val_lbl

        val_acc = self._model_metrics.get("best_val_accuracy")
        test_acc = self._model_metrics.get("test_accuracy")
        val_str = f"{val_acc * 100:.1f}%" if isinstance(val_acc, (int, float)) else "N/A"
        test_str = f"{test_acc * 100:.1f}%" if isinstance(test_acc, (int, float)) else "N/A"

        self.perf_fps_lbl = _make_stat("FPS", "--")
        self.perf_avg_lbl = _make_stat("Avg Pred", "-- ms")
        self.perf_inf_lbl = _make_stat("Infer", "-- ms")
        self.perf_pre_lbl = _make_stat("Preproc", "-- ms")
        self.perf_val_lbl = _make_stat("Val Acc", val_str)
        self.perf_test_lbl = _make_stat("Test Acc", test_str)
        self.perf_count_lbl = _make_stat("Recognized", "0")

        # ---- Right Column: Prediction Card ----
        pred_card = tk.Frame(right_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        pred_card.pack(fill="x", pady=(0, 6))

        tk.Label(
            pred_card,
            text="AI PREDICTION",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_CYAN,
            bg=BG_CARD,
        ).pack(anchor="w", padx=12, pady=(8, 4))

        pred_top = tk.Frame(pred_card, bg=BG_CARD)
        pred_top.pack(fill="x", padx=12, pady=(0, 6))

        # Large predicted char box
        self.pred_char_label = tk.Label(
            pred_top,
            text="?",
            font=("Helvetica", 48, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD_ALT,
            width=3,
            height=1,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.pred_char_label.pack(side="left", padx=(0, 10))

        # 28x28 CNN input preview
        preview_wrap = tk.Frame(pred_top, bg=BG_CARD)
        preview_wrap.pack(side="left", fill="both", expand=True)
        tk.Label(
            preview_wrap,
            text="CNN Input (28×28)",
            font=("Helvetica", 8, "bold"),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(anchor="w")
        self.preview_label = tk.Label(
            preview_wrap,
            bg="#000000",
            width=74,
            height=74,
            highlightthickness=1,
            highlightbackground=BORDER_COLOR,
        )
        self.preview_label.pack(anchor="w", pady=(3, 0))
        self._render_blank_preview()

        # Confidence meter
        conf_row = tk.Frame(pred_card, bg=BG_CARD)
        conf_row.pack(fill="x", padx=12, pady=(2, 2))
        tk.Label(conf_row, text="Confidence", font=("Helvetica", 9), fg=TEXT_MUTED, bg=BG_CARD).pack(side="left")
        self.conf_pct_label = tk.Label(
            conf_row, text="0.0%", font=("Helvetica", 10, "bold"), fg=TEXT_PRIMARY, bg=BG_CARD
        )
        self.conf_pct_label.pack(side="right")

        self.conf_canvas = tk.Canvas(pred_card, height=12, bg=INPUT_BG, highlightthickness=0)
        self.conf_canvas.pack(fill="x", padx=12, pady=(0, 8))

        # Top-3 clickable alternatives
        tk.Label(
            pred_card,
            text="Top-3 Candidates (click to replace last)",
            font=("Helvetica", 8),
            fg=TEXT_MUTED,
            bg=BG_CARD,
        ).pack(anchor="w", padx=12)

        self.alt_frame = tk.Frame(pred_card, bg=BG_CARD)
        self.alt_frame.pack(fill="x", padx=12, pady=(4, 10))
        self._update_alternatives([])

        # ---- Right Column: Drawing Controls ----
        ctrl_card = tk.Frame(right_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        ctrl_card.pack(fill="x", pady=(0, 6))

        tk.Label(
            ctrl_card,
            text="DRAWING SETTINGS",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_GREEN,
            bg=BG_CARD,
        ).pack(anchor="w", padx=12, pady=(8, 4))

        swatch_row = tk.Frame(ctrl_card, bg=BG_CARD)
        swatch_row.pack(fill="x", padx=12, pady=(2, 6))
        self._color_swatches: dict[str, tk.Label] = {}
        for name, bgr in DRAW_COLORS.items():
            hex_c = f"#{bgr[2]:02x}{bgr[1]:02x}{bgr[0]:02x}"
            sw = tk.Label(
                swatch_row,
                text="",
                bg=hex_c,
                width=3,
                height=1,
                cursor="pointinghand",
                highlightthickness=2,
                highlightbackground=TEXT_PRIMARY if name == "Cyan" else BORDER_COLOR,
            )
            sw.pack(side="left", padx=3)
            sw.bind("<Button-1>", lambda _e, n=name: self._select_color(n))
            self._color_swatches[name] = sw

        thick_row = tk.Frame(ctrl_card, bg=BG_CARD)
        thick_row.pack(fill="x", padx=12, pady=(0, 4))
        tk.Label(thick_row, text="Thickness", font=("Helvetica", 9), fg=TEXT_MUTED, bg=BG_CARD).pack(side="left")
        self.thickness_val_label = tk.Label(
            thick_row, text="12 px", font=("Helvetica", 9, "bold"), fg=TEXT_PRIMARY, bg=BG_CARD
        )
        self.thickness_val_label.pack(side="right")

        self.thickness_scale = tk.Scale(
            ctrl_card,
            from_=4,
            to=24,
            orient="horizontal",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            troughcolor=INPUT_BG,
            highlightthickness=0,
            showvalue=False,
            command=self._on_thickness_change,
        )
        self.thickness_scale.set(12)
        self.thickness_scale.pack(fill="x", padx=12, pady=(0, 4))

        conf_thr_row = tk.Frame(ctrl_card, bg=BG_CARD)
        conf_thr_row.pack(fill="x", padx=12, pady=(2, 2))
        tk.Label(conf_thr_row, text="Confidence Threshold", font=("Helvetica", 9), fg=TEXT_MUTED, bg=BG_CARD).pack(side="left")
        self.conf_thr_val_label = tk.Label(
            conf_thr_row, text="50%", font=("Helvetica", 9, "bold"), fg=TEXT_PRIMARY, bg=BG_CARD
        )
        self.conf_thr_val_label.pack(side="right")

        self.conf_thr_scale = tk.Scale(
            ctrl_card,
            from_=30,
            to=90,
            orient="horizontal",
            bg=BG_CARD,
            fg=TEXT_PRIMARY,
            troughcolor=INPUT_BG,
            highlightthickness=0,
            showvalue=False,
            command=self._on_confidence_threshold_change,
        )
        self.conf_thr_scale.set(50)
        self.conf_thr_scale.pack(fill="x", padx=12, pady=(0, 4))

        chk_style = dict(
            bg=BG_CARD,
            fg=TEXT_MUTED,
            selectcolor=BG_CARD_ALT,
            activebackground=BG_CARD,
            activeforeground=TEXT_PRIMARY,
            font=("Helvetica", 8),
        )
        tk.Checkbutton(
            ctrl_card,
            text="Enable open-palm hold to clear canvas",
            variable=self.clear_gesture_var,
            command=self._toggle_clear_gesture,
            **chk_style,
        ).pack(anchor="w", padx=10)
        tk.Checkbutton(
            ctrl_card,
            text="Overlay strokes on live webcam feed",
            variable=self.show_overlay_var,
            **chk_style,
        ).pack(anchor="w", padx=10, pady=(0, 8))

        # ---- Right Column: Recognition History ----
        hist_card = tk.Frame(right_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        hist_card.pack(fill="x", pady=(0, 6))

        tk.Label(
            hist_card,
            text="RECOGNITION HISTORY",
            font=("Helvetica", 10, "bold"),
            fg=ACCENT_AMBER,
            bg=BG_CARD,
        ).pack(anchor="w", padx=12, pady=(8, 4))

        self.history_list = tk.Listbox(
            hist_card,
            height=5,
            font=("Courier New", 10),
            bg=INPUT_BG,
            fg=TEXT_PRIMARY,
            selectbackground=ACCENT_INDIGO,
            relief="flat",
            highlightthickness=0,
            bd=0,
        )
        self.history_list.pack(fill="x", padx=10, pady=(0, 8))

        # ---- Right Column: Quick Instructions ----
        guide_card = tk.Frame(right_col, bg=BG_CARD, highlightthickness=1, highlightbackground=BORDER_COLOR)
        guide_card.pack(fill="both", expand=True)

        tk.Label(
            guide_card,
            text="HOW TO USE",
            font=("Helvetica", 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=BG_CARD,
        ).pack(anchor="w", padx=12, pady=(8, 4))

        instructions = (
            "1. Click 'Start Camera' and show 1 hand.\n"
            "2. ☝ Index finger ONLY → Write in air.\n"
            "3. ✌ Index + Middle (or fist) → Pause.\n"
            "4. ✋ Hold open palm (1.5s) → Clear.\n"
            "5. Click 'Recognize' (or press R).\n"
            "6. Build words with Space / Delete / Save.\n"
            "Tip: Write 1 clear letter (A–Z, a–z)\n"
            "     or digit (0–9) inside the guide box."
        )
        tk.Label(
            guide_card,
            text=instructions,
            font=("Helvetica", 9),
            fg=TEXT_MUTED,
            bg=BG_CARD,
            justify="left",
            anchor="nw",
        ).pack(fill="both", expand=True, padx=12, pady=(0, 8))

    def _bind_shortcuts(self) -> None:
        self.root.bind("<r>", lambda e: self._shortcut_guard(e, self.recognize_character))
        self.root.bind("<R>", lambda e: self._shortcut_guard(e, self.recognize_character))
        self.root.bind("<c>", lambda e: self._shortcut_guard(e, self.clear_canvas))
        self.root.bind("<C>", lambda e: self._shortcut_guard(e, self.clear_canvas))
        self.root.bind("<s>", lambda e: self._shortcut_guard(e, self.add_space))
        self.root.bind("<S>", lambda e: self._shortcut_guard(e, self.add_space))
        self.root.bind("<Return>", lambda e: self._shortcut_guard(e, self.recognize_character))

    def _shortcut_guard(self, event, callback: Callable[[], None]) -> None:
        """Ignore single-key shortcuts when the user is typing directly inside the text box."""
        if event.widget is self.text_display:
            return
        callback()

    # ------------------------------------------------------------------
    # Camera & Hand Tracking Loop
    # ------------------------------------------------------------------
    def start_camera(self) -> None:
        if self.camera_running:
            return

        # Lazy-initialize HandTracker so startup is instant
        if self.tracker is None:
            self._set_feedback("Initializing MediaPipe hand tracker...", ACCENT_AMBER)
            self.root.update_idletasks()
            self.tracker = HandTracker(
                max_num_hands=2,
                clear_hold_seconds=1.5,
                enable_clear_gesture=self.clear_gesture_var.get(),
            )
            if not self.tracker.is_ready:
                messagebox.showerror(
                    "Hand Tracker Error",
                    self.tracker.init_error or "Could not initialize MediaPipe hand tracker.",
                )
                self._set_feedback("Hand tracker initialization failed.", ACCENT_RED)
                return

        # Try opening camera index 0 (and fallback index 1)
        cap = None
        for idx in (0, 1):
            candidate = cv2.VideoCapture(idx)
            if candidate.isOpened():
                # Verify we can actually read a frame (catches macOS permission blocks!)
                ret, _ = candidate.read()
                if ret:
                    cap = candidate
                    break
                candidate.release()
            else:
                candidate.release()

        if cap is None:
            hint = ""
            if platform.system() == "Darwin":
                hint = (
                    "\n\nOn macOS, check:\n"
                    "System Settings → Privacy & Security → Camera\n"
                    "and allow access for Terminal / Python / your IDE."
                )
            messagebox.showerror(
                "Webcam Unavailable",
                "Could not open the webcam or permission was denied."
                f"{hint}\n\nYou can still draw directly on the Air Writing Canvas with your mouse!",
            )
            self._set_status_badge("NO CAMERA", ACCENT_RED)
            self._set_feedback("Webcam unavailable. Mouse drawing is enabled.", ACCENT_RED)
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.cap = cap
        self.camera_running = True
        self._last_fps_time = time.monotonic()
        self._fps_counter = 0
        self._tracking_loss_frames = 0

        self.btn_start.set_enabled(False)
        self.btn_stop.set_enabled(True)
        self._set_status_badge("TRACKING", ACCENT_GREEN)
        self._set_feedback("Show 1 hand. Point with your index finger to write!", ACCENT_CYAN)

        self._update_camera_frame()

    def stop_camera(self) -> None:
        self.camera_running = False
        if self._frame_after_id is not None:
            try:
                self.root.after_cancel(self._frame_after_id)
            except Exception:
                pass
            self._frame_after_id = None

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        self.canvas_model.end_stroke()
        self.btn_start.set_enabled(True)
        self.btn_stop.set_enabled(False)
        self.fps_label.configure(text="FPS: --")
        self.perf_fps_lbl.configure(text="--")
        self._set_gesture_text("Gesture: IDLE  |  Camera stopped", TEXT_MUTED)
        self._set_status_badge("READY" if self.predictor.is_ready else "MODEL MISSING", ACCENT_GREEN if self.predictor.is_ready else ACCENT_RED)
        self._render_camera_placeholder("Camera Stopped\nClick 'Start Camera' to resume")

    def _update_camera_frame(self) -> None:
        if not self.camera_running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret or frame is None:
            self._set_feedback("Lost webcam frame. Stopping camera safely.", ACCENT_RED)
            self.stop_camera()
            return

        # Mirror horizontally & resize to lightweight display size
        frame = cv2.flip(frame, 1)
        if frame.shape[1] != CAM_WIDTH or frame.shape[0] != CAM_HEIGHT:
            frame = cv2.resize(frame, (CAM_WIDTH, CAM_HEIGHT), interpolation=cv2.INTER_LINEAR)

        # Run hand detection & gesture recognition in-place (avoids extra frame copy)
        result = self.tracker.process_frame(frame, inplace=True)
        display_frame = result.annotated_frame

        if result.status == "ok":
            self._tracking_loss_frames = 0
            if result.gesture == "WRITE" and result.index_tip is not None:
                tx, ty = result.index_tip
                if self.canvas_model.is_inside_canvas(tx, ty, margin=2):
                    self.canvas_model.draw_point(tx, ty, smooth=True)
                    self._set_status_badge("WRITING", ACCENT_GREEN)
                    self._set_gesture_text(f"● {result.message}", ACCENT_GREEN)
                else:
                    self.canvas_model.end_stroke()
                    self._set_status_badge("OUT OF BOX", ACCENT_AMBER)
                    self._set_gesture_text("○ Move finger inside frame to write", ACCENT_AMBER)
            elif result.gesture == "CLEAR_TRIGGER":
                self.canvas_model.clear()
                self._last_recognized_version = -1
                self._set_feedback("Canvas cleared by open-palm gesture.", ACCENT_AMBER)
                self._set_status_badge("CLEARED", ACCENT_AMBER)
                self._set_gesture_text("● CANVAS CLEARED", ACCENT_AMBER)
            elif result.gesture == "CLEAR_HOLD":
                self.canvas_model.end_stroke()
                self._set_status_badge("CLEARING...", ACCENT_RED)
                self._set_gesture_text(f"● {result.message}", ACCENT_RED)
            else:
                self.canvas_model.end_stroke()
                self._set_status_badge("HOVERING", ACCENT_CYAN)
                self._set_gesture_text(f"● {result.message}", ACCENT_CYAN)

        elif result.status == "multiple_hands":
            self._tracking_loss_frames = 0
            self.canvas_model.end_stroke()
            self._set_status_badge("MULTI-HAND", ACCENT_RED)
            self._set_gesture_text(f"⚠ {result.message}", ACCENT_RED)
            self._draw_banner(display_frame, "Multiple hands detected — show only 1 hand", (40, 60, 220))

        elif result.status == "no_hand":
            # Brief tracking-loss grace prevents broken strokes on momentary glitches
            self._tracking_loss_frames += 1
            if self._tracking_loss_frames > self._max_tracking_loss_grace:
                self.canvas_model.end_stroke()
            self._set_status_badge("NO HAND", ACCENT_AMBER)
            self._set_gesture_text("○ No hand detected", ACCENT_AMBER)

        else:
            self.canvas_model.end_stroke()
            self._set_status_badge("TRACK ERR", ACCENT_RED)
            self._set_gesture_text(f"⚠ {result.message}", ACCENT_RED)

        # Optional tight-ROI ink overlay directly on webcam feed (zero full-frame copy)
        if self.show_overlay_var.get():
            display_frame = self.canvas_model.overlay_on_frame(display_frame, alpha=0.80, inplace=True)

        # Update FPS counter
        self._fps_counter += 1
        now = time.monotonic()
        if now - self._last_fps_time >= 0.5:
            self._current_fps = self._fps_counter / (now - self._last_fps_time)
            self.fps_label.configure(text=f"FPS: {self._current_fps:.1f}")
            self.perf_fps_lbl.configure(text=f"{self._current_fps:.1f}")
            self._fps_counter = 0
            self._last_fps_time = now

        # Push webcam frame to Tk; only re-render canvas panel when ink actually changed!
        self._render_bgr_to_label(display_frame, self.cam_label, attr_name="_cam_photo")
        if self.canvas_model.is_dirty:
            self._render_canvas_panel()

        # Lightweight scheduling keeps GUI fully responsive on macOS
        self._frame_after_id = self.root.after(10, self._update_camera_frame)

    @staticmethod
    def _draw_banner(frame: np.ndarray, text: str, bgr_color: Tuple[int, int, int]) -> None:
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 34), bgr_color, -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
        cv2.putText(
            frame,
            text,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # ------------------------------------------------------------------
    # Mouse Drawing Fallback (direct on Air Writing Canvas)
    # ------------------------------------------------------------------
    def _on_canvas_mouse_down(self, event) -> None:
        self._mouse_drawing = True
        self.canvas_model.end_stroke()
        self.canvas_model.draw_point(event.x, event.y, smooth=False)
        self._render_canvas_panel()

    def _on_canvas_mouse_drag(self, event) -> None:
        if not self._mouse_drawing:
            return
        self.canvas_model.draw_point(event.x, event.y, smooth=False)
        self._render_canvas_panel()

    def _on_canvas_mouse_up(self, _event) -> None:
        self._mouse_drawing = False
        self.canvas_model.end_stroke()

    # ------------------------------------------------------------------
    # Recognition & Text Actions
    # ------------------------------------------------------------------
    def recognize_character(self) -> None:
        if not self.predictor.is_ready:
            messagebox.showwarning(
                "Model Not Loaded",
                self.predictor.load_error
                or "Train the model first by running: python3 train_model.py",
            )
            return

        if not self.canvas_model.has_drawing():
            self._set_feedback("Canvas is empty! Write a character before recognizing.", ACCENT_AMBER)
            return

        # Guard against unnecessary repeated predictions on the exact same drawing
        if self.canvas_model.version == self._last_recognized_version:
            self._set_feedback("Draw a new stroke before recognizing again.", TEXT_MUTED)
            return

        mask = self.canvas_model.get_recognition_image()
        result = self.predictor.predict_canvas(mask)
        self._last_prediction = result
        self._last_recognized_version = self.canvas_model.version
        self._update_perf_metrics(result)

        # Always show preprocessed 28x28 thumbnail when available
        if result.preprocessed_preview is not None:
            self._render_preview(result.preprocessed_preview)

        if result.status in ("empty", "error", "model_missing"):
            self._set_feedback(result.message, ACCENT_RED)
            self.pred_char_label.configure(text="?", fg=ACCENT_RED)
            self._draw_confidence_bar(0.0, ACCENT_RED)
            self._update_alternatives([])
            return

        # We have a prediction (normal or uncertain/low confidence)
        char = result.character or "?"
        conf = result.confidence
        bar_color = ACCENT_GREEN if conf >= 0.75 else (ACCENT_AMBER if not result.is_uncertain else ACCENT_RED)

        if result.is_uncertain:
            self.pred_char_label.configure(text="?", fg=ACCENT_RED)
            self._draw_confidence_bar(conf, ACCENT_RED)
            self._update_alternatives(result.top_k)
            self._set_feedback(result.message, ACCENT_AMBER)
            add_anyway = messagebox.askyesno(
                "Uncertain Character",
                f"Uncertain Character ({conf * 100:.1f}% confidence, below "
                f"{int(self.predictor.confidence_threshold * 100)}% threshold).\n\n"
                f"Best guess: '{char}'\n"
                f"Top-3: {', '.join(f'{c} ({p*100:.0f}%)' for c, p in result.top_k)}\n\n"
                f"Append '{char}' anyway?",
            )
            if not add_anyway:
                return
            self.pred_char_label.configure(text=char, fg=ACCENT_AMBER)
        else:
            self.pred_char_label.configure(text=char, fg=bar_color)
            self._draw_confidence_bar(conf, bar_color)
            self._update_alternatives(result.top_k)
            self._set_feedback(result.message, ACCENT_GREEN)

        # Append recognized character & record history (preserves exact letter case!)
        self.recognized_text += char
        self._refresh_text_widget()
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.history.insert(0, (timestamp, char, conf))
        self.history_list.insert(0, f"[{timestamp}]  '{char}'  ({conf * 100:5.1f}%)")
        if self.history_list.size() > 30:
            self.history_list.delete(30)

        # Clear canvas automatically so the user can immediately write the next character
        self.canvas_model.clear()
        self._last_recognized_version = -1
        self._render_canvas_panel()

    def _replace_last_with_alternative(self, char: str, conf: float) -> None:
        if not self.recognized_text:
            self.recognized_text = char
        elif self.recognized_text[-1] == " ":
            self.recognized_text += char
        else:
            self.recognized_text = self.recognized_text[:-1] + char
        self._refresh_text_widget()
        self.pred_char_label.configure(text=char, fg=ACCENT_CYAN)
        self._draw_confidence_bar(conf, ACCENT_CYAN)
        self._set_feedback(f"Replaced last character with '{char}' ({conf * 100:.1f}%).", ACCENT_CYAN)

    def clear_canvas(self) -> None:
        self.canvas_model.clear()
        self._last_recognized_version = -1
        self._render_canvas_panel()
        self._set_feedback("Canvas cleared.", TEXT_MUTED)

    def undo_stroke(self) -> None:
        if self.canvas_model.undo_last_stroke():
            self._last_recognized_version = -1
            self._render_canvas_panel()
            self._set_feedback("Last stroke removed.", TEXT_MUTED)
        else:
            self._set_feedback("Nothing to undo.", TEXT_MUTED)

    def add_space(self) -> None:
        self.recognized_text += " "
        self._refresh_text_widget()
        self._set_feedback("Space added.", TEXT_MUTED)

    def delete_last_char(self) -> None:
        if self.recognized_text:
            self.recognized_text = self.recognized_text[:-1]
            self._refresh_text_widget()
            self._set_feedback("Deleted last character.", TEXT_MUTED)
        else:
            self._set_feedback("Text box is already empty.", TEXT_MUTED)

    def clear_text(self) -> None:
        if not self.recognized_text.strip():
            self.recognized_text = ""
            self._refresh_text_widget()
            return
        if messagebox.askyesno("Clear Text", "Clear all recognized text?"):
            self.recognized_text = ""
            self._refresh_text_widget()
            self._set_feedback("All recognized text cleared.", TEXT_MUTED)

    def _sync_text_from_widget(self, _event=None) -> None:
        self.recognized_text = self.text_display.get("1.0", "end-1c")
        if hasattr(self, "char_count_label"):
            n = len(self.recognized_text)
            self.char_count_label.configure(text=f"{n} char{'s' if n != 1 else ''}")

    def _refresh_text_widget(self) -> None:
        self.text_display.delete("1.0", "end")
        self.text_display.insert("1.0", self.recognized_text)
        self.text_display.see("end")
        if hasattr(self, "char_count_label"):
            n = len(self.recognized_text)
            self.char_count_label.configure(text=f"{n} char{'s' if n != 1 else ''}")

    # ------------------------------------------------------------------
    # Bonus Features: TTS & Save .txt
    # ------------------------------------------------------------------
    def speak_text(self) -> None:
        text = self.text_display.get("1.0", "end-1c").strip()
        if not text:
            self._set_feedback("Nothing to speak. Recognize some text first.", ACCENT_AMBER)
            return

        self._set_feedback("Speaking recognized text...", ACCENT_PURPLE)

        def _worker() -> None:
            try:
                if platform.system() == "Darwin" and shutil.which("say"):
                    subprocess.run(["say", text], check=True)
                else:
                    import pyttsx3

                    engine = pyttsx3.init()
                    engine.say(text)
                    engine.runAndWait()
                self.root.after(0, lambda: self._set_feedback("Finished speaking.", ACCENT_GREEN))
            except Exception as exc:
                self.root.after(
                    0,
                    lambda: self._set_feedback(f"TTS unavailable: {exc}", ACCENT_AMBER),
                )

        threading.Thread(target=_worker, daemon=True).start()

    def save_text_to_file(self) -> None:
        text = self.text_display.get("1.0", "end-1c")
        if not text.strip():
            messagebox.showinfo("Nothing to Save", "Recognized text is empty.")
            return

        default_name = f"air_writing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        filepath = filedialog.asksaveasfilename(
            title="Save Recognized Text",
            defaultextension=".txt",
            initialfile=default_name,
            filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")],
        )
        if not filepath:
            return

        try:
            Path(filepath).write_text(text, encoding="utf-8")
            self._set_feedback(f"Saved text to {Path(filepath).name}", ACCENT_GREEN)
        except Exception as exc:
            messagebox.showerror("Save Error", f"Could not save file:\n{exc}")

    # ------------------------------------------------------------------
    # Drawing Settings Controls
    # ------------------------------------------------------------------
    def _select_color(self, color_name: str) -> None:
        self.canvas_model.set_color(color_name)
        for name, sw in self._color_swatches.items():
            sw.configure(
                highlightbackground=TEXT_PRIMARY if name == color_name else BORDER_COLOR,
                highlightthickness=2,
            )
        self._set_feedback(f"Drawing color: {color_name}", TEXT_MUTED)

    def _on_thickness_change(self, val: str) -> None:
        t = int(float(val))
        self.canvas_model.set_thickness(t)
        self.thickness_val_label.configure(text=f"{t} px")

    def _on_confidence_threshold_change(self, val: str) -> None:
        pct = int(float(val))
        self.predictor.set_confidence_threshold(pct / 100.0)
        self.conf_thr_val_label.configure(text=f"{pct}%")

    @staticmethod
    def _load_training_metrics() -> dict:
        metrics_path = Path(__file__).resolve().parent / "results" / "training_metrics.json"
        if not metrics_path.exists():
            return {}
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _update_perf_metrics(self, result: PredictionResult) -> None:
        if hasattr(self, "perf_avg_lbl"):
            self.perf_avg_lbl.configure(text=f"{self.predictor.avg_total_ms:.1f} ms")
            self.perf_inf_lbl.configure(text=f"{result.inference_ms:.1f} ms")
            self.perf_pre_lbl.configure(text=f"{result.preprocessing_ms:.1f} ms")
            self.perf_count_lbl.configure(text=str(self.predictor.successful_predictions))

    def _toggle_clear_gesture(self) -> None:
        if self.tracker is not None:
            self.tracker.enable_clear_gesture = self.clear_gesture_var.get()

    # ------------------------------------------------------------------
    # Rendering Helpers
    # ------------------------------------------------------------------
    def _render_bgr_to_label(self, frame_bgr: np.ndarray, label: tk.Label, attr_name: str) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image=img)
        setattr(self, attr_name, photo)
        label.configure(image=photo)

    def _render_canvas_panel(self) -> None:
        canvas_img = self.canvas_model.get_display_image(show_guide=True)
        self._render_bgr_to_label(canvas_img, self.canvas_label, attr_name="_canvas_photo")

    def _render_camera_placeholder(self, message: str) -> None:
        frame = np.zeros((CAM_HEIGHT, CAM_WIDTH, 3), dtype=np.uint8)
        frame[:] = (255, 226, 237)  # Soft light purple BGR (#ede2ff)
        lines = message.split("\n")
        y0 = CAM_HEIGHT // 2 - (len(lines) - 1) * 16
        for i, line in enumerate(lines):
            font_scale = 0.68 if i == 0 else 0.50
            color = (101, 16, 46) if i == 0 else (140, 59, 91)  # Deep/medium purple BGR
            (tw, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.putText(
                frame,
                line,
                ((CAM_WIDTH - tw) // 2, y0 + i * 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale,
                color,
                1,
                cv2.LINE_AA,
            )
        self._render_bgr_to_label(frame, self.cam_label, attr_name="_cam_photo")

    def _render_blank_preview(self) -> None:
        blank = np.zeros((28, 28), dtype=np.uint8)
        self._render_preview(blank)

    def _render_preview(self, img_28: np.ndarray) -> None:
        upscaled = cv2.resize(img_28, (72, 72), interpolation=cv2.INTER_NEAREST)
        pil_img = Image.fromarray(upscaled).convert("RGB")
        self._preview_photo = ImageTk.PhotoImage(image=pil_img)
        self.preview_label.configure(image=self._preview_photo)

    def _draw_confidence_bar(self, conf: float, color: str) -> None:
        self.conf_pct_label.configure(text=f"{conf * 100:.1f}%", fg=color)
        self.conf_canvas.delete("all")
        width = max(240, self.conf_canvas.winfo_width())
        fill_w = int(width * max(0.0, min(1.0, conf)))
        self.conf_canvas.create_rectangle(0, 0, width, 12, fill=INPUT_BG, outline="")
        if fill_w > 0:
            self.conf_canvas.create_rectangle(0, 0, fill_w, 12, fill=color, outline="")

    def _update_alternatives(self, top_k: List[Tuple[str, float]]) -> None:
        for child in self.alt_frame.winfo_children():
            child.destroy()

        if not top_k:
            tk.Label(
                self.alt_frame,
                text="—",
                font=("Helvetica", 9),
                fg=TEXT_MUTED,
                bg=BG_CARD,
            ).pack(side="left")
            return

        for idx, (ch, prob) in enumerate(top_k):
            bg = ACCENT_INDIGO if idx == 0 else BG_CARD_ALT
            fg = "#ffffff" if idx == 0 else TEXT_PRIMARY
            btn = FlatButton(
                self.alt_frame,
                text=f"{ch}  {prob * 100:.0f}%",
                command=lambda c=ch, p=prob: self._replace_last_with_alternative(c, p),
                bg=bg,
                fg=fg,
                padx=8,
                pady=4,
                font=("Courier New", 10, "bold"),
            )
            btn.pack(side="left", padx=(0, 6))

    def _set_status_badge(self, text: str, color: str) -> None:
        state = (text, color)
        if state == self._last_badge_state:
            return
        self._last_badge_state = state
        self.status_badge.configure(text=f"● {text}", bg=color, fg="#ffffff")

    def _set_gesture_text(self, text: str, color: str) -> None:
        state = (text, color)
        if state == self._last_gesture_state:
            return
        self._last_gesture_state = state
        self.gesture_label.configure(text=text, fg=color)

    def _set_feedback(self, message: str, color: str = ACCENT_CYAN) -> None:
        self.feedback_label.configure(text=message, fg=color)

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------
    def on_close(self) -> None:
        self.stop_camera()
        if self.tracker is not None:
            self.tracker.close()
            self.tracker = None
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    app = AirWritingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
