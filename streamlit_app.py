"""
streamlit_app.py
----------------
Public, responsive web application for:
    AI-Based Real-Time Air Writing Recognition System
    (Computer Vision + Deep Learning CNN — 62 classes: A-Z, a-z, 0-9)

Reuses ALL existing core modules directly:
    - hand_tracking.py  (MediaPipe 21-landmark tracker & gesture engine)
    - air_canvas.py     (Adaptive smoothing, color/thickness, undo & ROI overlay)
    - preprocessing.py  (Contour denoising, polarity guard & 28x28 EMNIST format)
    - prediction.py     (Compiled @tf.function inference on trained 62-class CNN)

Multi-visitor safety:
    - CNN weights are loaded ONCE via @st.cache_resource (read-only inference).
    - Each visitor gets their OWN isolated AirCanvas, HandTracker, and Lock
      inside their WebRTC VideoProcessor instance, plus per-session text/history
      in st.session_state. No webcam frames or drawings are shared across users.

Run locally:
    streamlit run streamlit_app.py
"""

from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import av
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from streamlit_webrtc import (
    RTCConfiguration,
    VideoProcessorBase,
    WebRtcMode,
    webrtc_streamer,
)

from air_canvas import DRAW_COLORS, AirCanvas
from hand_tracking import HandTracker
from prediction import CharacterPredictor, PredictionResult
from preprocessing import CLASSES

# ---------------------------------------------------------------------------
# Page Config & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "character_model.keras"
METRICS_PATH = BASE_DIR / "results" / "training_metrics.json"

FRAME_W = 480
FRAME_H = 360

st.set_page_config(
    page_title="AI Air Writing Recognition (A–Z, a–z, 0–9)",
    page_icon="✍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Responsive Dark Slate + Purple Accent CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1220;
        color: #f1f5f9;
    }
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 1.5rem;
        max-width: 1440px;
    }
    .hero-card {
        background: linear-gradient(135deg, #131c31 0%, #1d1738 100%);
        border: 1px solid #2b3556;
        border-radius: 14px;
        padding: 16px 22px;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.90rem;
        color: #94a3b8;
        margin: 4px 0 0 0;
    }
    .badge-pill {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        background: #2e1065;
        color: #d8b4fe;
        border: 1px solid #7e22ce;
        margin-left: 8px;
    }
    .panel-card {
        background-color: #131c31;
        border: 1px solid #253352;
        border-radius: 12px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .panel-title {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #38bdf8;
        margin-bottom: 8px;
    }
    .pred-big {
        background: #080f1d;
        border: 1px solid #253352;
        border-radius: 12px;
        text-align: center;
        font-size: 3.4rem;
        font-weight: 800;
        line-height: 1.25;
        padding: 6px 0;
        font-family: "Courier New", monospace;
    }
    .perf-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        background: #131c31;
        border: 1px solid #253352;
        border-radius: 10px;
        padding: 8px 12px;
        margin-top: 8px;
    }
    .perf-chip {
        background: #1b2640;
        border-radius: 8px;
        padding: 4px 10px;
        font-size: 0.78rem;
        color: #94a3b8;
    }
    .perf-chip strong {
        color: #f1f5f9;
        font-family: "Courier New", monospace;
    }
    .history-box {
        background: #080f1d;
        border: 1px solid #253352;
        border-radius: 8px;
        padding: 8px 10px;
        max-height: 160px;
        overflow-y: auto;
        font-family: "Courier New", monospace;
        font-size: 0.85rem;
    }
    .history-row {
        padding: 2px 0;
        border-bottom: 1px solid #162036;
        color: #e2e8f0;
    }
    .conf-track {
        width: 100%;
        height: 10px;
        background: #080f1d;
        border-radius: 999px;
        overflow: hidden;
        margin: 4px 0 8px 0;
    }
    .conf-fill {
        height: 100%;
        border-radius: 999px;
        transition: width 0.2s ease;
    }
    /* Make buttons crisp and responsive */
    .stButton > button, .stDownloadButton > button {
        border-radius: 8px;
        font-weight: 600;
        width: 100%;
    }
    /* Responsive adjustments for mobile / narrow viewports */
    @media (max-width: 768px) {
        .hero-title { font-size: 1.2rem; }
        .pred-big { font-size: 2.5rem; }
        .perf-chip { font-size: 0.72rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# WebRTC ICE / STUN / TURN Configuration (HTTPS & NAT traversal ready)
# ---------------------------------------------------------------------------
def build_rtc_configuration() -> RTCConfiguration:
    """
    Build ICE server list for WebRTC browser streaming.
    Uses Google public STUN servers by default and automatically adds TURN
    relay credentials if provided via Streamlit secrets or environment variables.
    """
    ice_servers: List[Dict] = [
        {"urls": ["stun:stun.l.google.com:19302"]},
        {"urls": ["stun:stun1.l.google.com:19302"]},
        {"urls": ["stun:stun2.l.google.com:19302"]},
    ]

    turn_url = os.environ.get("TURN_URL")
    turn_user = os.environ.get("TURN_USERNAME")
    turn_cred = os.environ.get("TURN_CREDENTIAL")

    # Safely check st.secrets if configured on Streamlit Community Cloud
    try:
        if "TURN_URL" in st.secrets:
            turn_url = st.secrets["TURN_URL"]
            turn_user = st.secrets.get("TURN_USERNAME", "")
            turn_cred = st.secrets.get("TURN_CREDENTIAL", "")
    except Exception:
        pass

    if turn_url:
        ice_servers.append(
            {
                "urls": [turn_url],
                "username": turn_user or "",
                "credential": turn_cred or "",
            }
        )

    return RTCConfiguration({"iceServers": ice_servers})


# ---------------------------------------------------------------------------
# Cached Global Model Loader (Loaded ONCE across all visitors)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading 62-class CNN model...")
def load_shared_predictor() -> CharacterPredictor:
    """Load the trained Keras CNN + traced @tf.function graph once per server."""
    return CharacterPredictor(model_path=MODEL_PATH, confidence_threshold=0.50, top_k=3)


@st.cache_data(show_spinner=False)
def load_training_metrics() -> Dict:
    """Load measured validation/test accuracy metrics from results/."""
    if not METRICS_PATH.exists():
        return {}
    try:
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


# ---------------------------------------------------------------------------
# Per-Visitor Isolated WebRTC Video Processor
# ---------------------------------------------------------------------------
class AirWritingProcessor(VideoProcessorBase):
    """
    Thread-safe, per-visitor MediaPipe + AirCanvas processor.
    Each browser connection gets its own instance, so webcam frames and
    hand-drawn strokes are NEVER shared between visitors.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.canvas = AirCanvas(
            width=FRAME_W,
            height=FRAME_H,
            color_name="Cyan",
            thickness=12,
            smoothing_alpha=0.45,
        )
        self.tracker = HandTracker(
            max_num_hands=2,
            clear_hold_seconds=1.5,
            enable_clear_gesture=True,
        )

        # Settings synced safely from Streamlit controls
        self.show_overlay: bool = True
        self.show_pip_canvas: bool = True
        self.enable_clear_gesture: bool = True

        # Live telemetry & snapshots
        self.latest_status: str = "no_hand"
        self.latest_gesture: str = "IDLE"
        self.latest_message: str = "Show one hand in front of the camera"
        self.latest_tracking_ms: float = 0.0
        self.fps: float = 0.0
        self._fps_count: int = 0
        self._fps_t0: float = time.monotonic()
        self._loss_grace: int = 0
        self._max_loss_grace: int = 3

    def update_settings(
        self,
        color_name: str,
        thickness: int,
        show_overlay: bool,
        show_pip_canvas: bool,
        enable_clear_gesture: bool,
    ) -> None:
        with self._lock:
            self.canvas.set_color(color_name)
            self.canvas.set_thickness(thickness)
            self.show_overlay = show_overlay
            self.show_pip_canvas = show_pip_canvas
            self.enable_clear_gesture = enable_clear_gesture
            self.tracker.enable_clear_gesture = enable_clear_gesture

    def get_canvas_snapshot(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """Return (recognition_mask_copy, display_image_copy, canvas_version)."""
        with self._lock:
            mask = self.canvas.get_recognition_image()
            disp = self.canvas.get_display_image(show_guide=True).copy()
            ver = self.canvas.version
            return mask, disp, ver

    def clear_canvas(self) -> None:
        with self._lock:
            self.canvas.clear()

    def undo_stroke(self) -> bool:
        with self._lock:
            return self.canvas.undo_last_stroke()

    def get_telemetry(self) -> Dict:
        with self._lock:
            return {
                "fps": self.fps,
                "tracking_ms": self.latest_tracking_ms,
                "status": self.latest_status,
                "gesture": self.latest_gesture,
                "message": self.latest_message,
                "has_drawing": self.canvas.has_drawing(),
            }

    @staticmethod
    def _draw_status_bar(frame: np.ndarray, text: str, bgr: Tuple[int, int, int]) -> None:
        w = frame.shape[1]
        cv2.rectangle(frame, (0, 0), (w, 28), bgr, -1)
        cv2.putText(
            frame,
            text[:62],
            (10, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        img = cv2.flip(img, 1)
        if img.shape[1] != FRAME_W or img.shape[0] != FRAME_H:
            img = cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_LINEAR)

        with self._lock:
            res = self.tracker.process_frame(img, inplace=True)
            out = res.annotated_frame

            if res.status == "ok":
                self._loss_grace = 0
                if res.gesture == "WRITE" and res.index_tip is not None:
                    tx, ty = res.index_tip
                    if self.canvas.is_inside_canvas(tx, ty, margin=2):
                        self.canvas.draw_point(tx, ty, smooth=True)
                        bar_color = (34, 139, 34)
                    else:
                        self.canvas.end_stroke()
                        bar_color = (0, 140, 220)
                elif res.gesture == "CLEAR_TRIGGER":
                    self.canvas.clear()
                    bar_color = (0, 140, 220)
                elif res.gesture == "CLEAR_HOLD":
                    self.canvas.end_stroke()
                    bar_color = (40, 55, 210)
                else:
                    self.canvas.end_stroke()
                    bar_color = (160, 110, 20)
            elif res.status == "multiple_hands":
                self._loss_grace = 0
                self.canvas.end_stroke()
                bar_color = (40, 55, 210)
            elif res.status == "no_hand":
                self._loss_grace += 1
                if self._loss_grace > self._max_loss_grace:
                    self.canvas.end_stroke()
                bar_color = (30, 95, 165)
            else:
                self.canvas.end_stroke()
                bar_color = (40, 55, 210)

            # Overlay live air-writing strokes directly on the webcam feed
            if self.show_overlay:
                out = self.canvas.overlay_on_frame(out, alpha=0.82, inplace=True)

            # Optional compact corner preview of the clean drawing canvas (zero lag!)
            if self.show_pip_canvas:
                pw, ph = 128, 96
                pip = cv2.resize(
                    self.canvas.display_canvas, (pw, ph), interpolation=cv2.INTER_AREA
                )
                y0, x0 = FRAME_H - ph - 8, FRAME_W - pw - 8
                out[y0 : y0 + ph, x0 : x0 + pw] = pip
                cv2.rectangle(out, (x0, y0), (x0 + pw, y0 + ph), (168, 85, 247), 1)

            self._draw_status_bar(out, f"{res.gesture} | {res.message}", bar_color)

            self.latest_status = res.status
            self.latest_gesture = res.gesture
            self.latest_message = res.message
            self.latest_tracking_ms = res.tracking_ms

            self._fps_count += 1
            now = time.monotonic()
            if now - self._fps_t0 >= 0.5:
                self.fps = self._fps_count / (now - self._fps_t0)
                self._fps_count = 0
                self._fps_t0 = now

        return av.VideoFrame.from_ndarray(out, format="bgr24")

    def on_ended(self) -> None:
        """Release per-visitor MediaPipe resources cleanly when stream ends."""
        with self._lock:
            self.tracker.close()


# ---------------------------------------------------------------------------
# Browser-Side Text-to-Speech (Runs on Visitor's Device, Not Cloud Server)
# ---------------------------------------------------------------------------
def speak_in_browser(text: str) -> None:
    safe_json = json.dumps(text)
    components.html(
        f"""
        <script>
        (function() {{
            const text = {safe_json};
            if ('speechSynthesis' in window) {{
                window.speechSynthesis.cancel();
                const msg = new SpeechSynthesisUtterance(text);
                msg.rate = 0.95;
                window.speechSynthesis.speak(msg);
            }} else {{
                alert('Text-to-speech is not supported in this browser.');
            }}
        }})();
        </script>
        """,
        height=0,
    )


# ---------------------------------------------------------------------------
# Per-Visitor Session State Initialization
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    defaults = {
        "recognized_text": "",
        "history": [],  # list of (timestamp, char, conf)
        "last_pred": None,  # PredictionResult
        "last_canvas_disp": None,  # np.ndarray BGR
        "last_preview_28": None,  # np.ndarray uint8 (28,28)
        "last_canvas_version": -1,
        "feedback_msg": "Start the webcam, point with your index finger to write, then click Recognize.",
        "feedback_level": "info",
        "draw_color": "Cyan",
        "draw_thickness": 12,
        "conf_threshold": 50,
        "show_overlay": True,
        "show_pip": True,
        "enable_clear_gesture": True,
        "tts_trigger": "",
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_prediction(
    predictor: CharacterPredictor,
    mask: np.ndarray,
    canvas_disp: Optional[np.ndarray],
    canvas_version: Optional[int] = None,
) -> None:
    """Run real CNN inference (pure softmax, case-preserving) and update state."""
    if not predictor.is_ready:
        st.session_state["feedback_msg"] = (
            predictor.load_error or "Model file is missing. Run train_model.py first."
        )
        st.session_state["feedback_level"] = "error"
        return

    if canvas_version is not None and canvas_version == st.session_state["last_canvas_version"]:
        st.session_state["feedback_msg"] = "Draw a new character before recognizing again."
        st.session_state["feedback_level"] = "info"
        return

    res: PredictionResult = predictor.predict_canvas(mask)
    st.session_state["last_pred"] = res
    if canvas_disp is not None:
        st.session_state["last_canvas_disp"] = canvas_disp
    if res.preprocessed_preview is not None:
        st.session_state["last_preview_28"] = res.preprocessed_preview
    if canvas_version is not None:
        st.session_state["last_canvas_version"] = canvas_version

    if res.status in ("empty", "error", "model_missing"):
        st.session_state["feedback_msg"] = res.message
        st.session_state["feedback_level"] = "error"
        return

    if res.is_uncertain:
        st.session_state["feedback_msg"] = res.message
        st.session_state["feedback_level"] = "warning"
        return

    # Valid confident prediction — append exact case to text & history
    ch = res.character or ""
    st.session_state["recognized_text"] += ch
    ts = datetime.now().strftime("%H:%M:%S")
    st.session_state["history"].insert(0, (ts, ch, res.confidence))
    st.session_state["history"] = st.session_state["history"][:30]
    st.session_state["feedback_msg"] = res.message
    st.session_state["feedback_level"] = "success"


# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------
def main() -> None:
    init_session_state()
    predictor = load_shared_predictor()
    metrics = load_training_metrics()

    # Keep global predictor's threshold synced cleanly per prediction call
    predictor.set_confidence_threshold(st.session_state["conf_threshold"] / 100.0)

    # ---- Header ----
    model_badge = (
        '<span class="badge-pill">62 Classes • Model Ready</span>'
        if predictor.is_ready
        else '<span class="badge-pill" style="background:#450a0a;border-color:#dc2626;color:#fca5a5;">Model Missing</span>'
    )
    st.markdown(
        f"""
        <div class="hero-card">
            <p class="hero-title">✍️ AI-Based Real-Time Air Writing Recognition {model_badge}</p>
            <p class="hero-sub">
                Computer Vision (MediaPipe + OpenCV + WebRTC) &nbsp;•&nbsp;
                Deep Learning CNN (TensorFlow / Keras) &nbsp;•&nbsp;
                Classes: <strong>A–Z, a–z, 0–9</strong>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not predictor.is_ready:
        st.error(
            predictor.load_error
            or "Trained CNN model (models/character_model.keras) not found."
        )

    # ---- Main Responsive Grid ----
    col_cam, col_canvas, col_side = st.columns([1.35, 1.10, 1.00], gap="medium")

    # ---- Column 1: Live WebRTC Webcam Stream ----
    with col_cam:
        st.markdown('<div class="panel-title">Live Webcam Feed (WebRTC)</div>', unsafe_allow_html=True)
        webrtc_ctx = webrtc_streamer(
            key="air-writing-stream",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=build_rtc_configuration(),
            media_stream_constraints={
                "video": {
                    "width": {"ideal": 640},
                    "height": {"ideal": 480},
                    "facingMode": "user",
                },
                "audio": False,
            },
            video_processor_factory=AirWritingProcessor,
            async_processing=True,
        )

        # Push current visitor's drawing settings into their isolated processor
        processor: Optional[AirWritingProcessor] = webrtc_ctx.video_processor
        if processor is not None:
            processor.update_settings(
                color_name=st.session_state["draw_color"],
                thickness=st.session_state["draw_thickness"],
                show_overlay=st.session_state["show_overlay"],
                show_pip_canvas=st.session_state["show_pip"],
                enable_clear_gesture=st.session_state["enable_clear_gesture"],
            )

        if not webrtc_ctx.state.playing:
            st.caption(
                "Click **START** above and allow browser camera access to begin writing in the air. "
                "No webcam? Use the **Upload Image** tab next to the canvas."
            )

        # Primary Webcam & Canvas Controls
        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("✦ Recognize", type="primary", width="stretch"):
                if processor is None:
                    st.session_state["feedback_msg"] = (
                        "Start the webcam first (or use Upload Image tab)."
                    )
                    st.session_state["feedback_level"] = "warning"
                else:
                    mask, disp, ver = processor.get_canvas_snapshot()
                    apply_prediction(predictor, mask, disp, canvas_version=ver)
                    # Auto-clear canvas after a confident recognition for smooth continuous writing
                    last_p = st.session_state["last_pred"]
                    if last_p is not None and last_p.status == "ok":
                        processor.clear_canvas()
                        st.session_state["last_canvas_version"] = -1
        with b2:
            if st.button("Clear Canvas", width="stretch"):
                if processor is not None:
                    processor.clear_canvas()
                st.session_state["last_canvas_disp"] = None
                st.session_state["last_canvas_version"] = -1
                st.session_state["feedback_msg"] = "Canvas cleared."
                st.session_state["feedback_level"] = "info"
        with b3:
            if st.button("Undo Stroke", width="stretch"):
                if processor is not None and processor.undo_stroke():
                    _, disp, _ = processor.get_canvas_snapshot()
                    st.session_state["last_canvas_disp"] = disp
                    st.session_state["last_canvas_version"] = -1
                    st.session_state["feedback_msg"] = "Last stroke removed."
                    st.session_state["feedback_level"] = "info"
                else:
                    st.session_state["feedback_msg"] = "Nothing to undo."
                    st.session_state["feedback_level"] = "info"

    # ---- Column 2: Air Writing Canvas + Image Upload Fallback ----
    with col_canvas:
        tab_canvas, tab_upload = st.tabs(["Air Writing Canvas", "Upload Character Image"])
        with tab_canvas:
            if processor is not None and st.button("Refresh Canvas Snapshot", width="stretch"):
                _, disp, _ = processor.get_canvas_snapshot()
                st.session_state["last_canvas_disp"] = disp

            disp_img = st.session_state["last_canvas_disp"]
            if disp_img is not None:
                st.image(
                    cv2.cvtColor(disp_img, cv2.COLOR_BGR2RGB),
                    caption="Captured Air Writing Canvas (corner preview on webcam updates live)",
                    width="stretch",
                )
            else:
                empty_preview = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
                cv2.rectangle(empty_preview, (66, 44), (FRAME_W - 66, FRAME_H - 44), (45, 58, 84), 1)
                msg1 = "Live strokes appear on your webcam"
                msg2 = "& bottom-right corner preview"
                cv2.putText(empty_preview, msg1, (68, FRAME_H // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (130, 148, 178), 1, cv2.LINE_AA)
                cv2.putText(empty_preview, msg2, (100, FRAME_H // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (100, 118, 148), 1, cv2.LINE_AA)
                st.image(empty_preview, width="stretch")

            # Inline feedback banner
            lvl = st.session_state["feedback_level"]
            msg = st.session_state["feedback_msg"]
            if lvl == "success":
                st.success(msg)
            elif lvl == "warning":
                st.warning(msg)
            elif lvl == "error":
                st.error(msg)
            else:
                st.info(msg)

        with tab_upload:
            st.caption("No camera? Upload a clear image of a single character (white-on-black or black-on-white).")
            uploaded = st.file_uploader(
                "Choose image", type=["png", "jpg", "jpeg", "webp"], label_visibility="collapsed"
            )
            if uploaded is not None:
                file_bytes = np.frombuffer(uploaded.read(), dtype=np.uint8)
                img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                if img_bgr is not None:
                    st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width="stretch")
                    if st.button("✦ Recognize Uploaded Image", type="primary", width="stretch"):
                        apply_prediction(predictor, img_bgr, img_bgr, canvas_version=None)
                        st.rerun()
                else:
                    st.error("Could not decode the uploaded image file.")

    # ---- Column 3: Prediction Card, Confidence, Drawing Settings & History ----
    with col_side:
        st.markdown('<div class="panel-title">AI Prediction</div>', unsafe_allow_html=True)
        last_pred: Optional[PredictionResult] = st.session_state["last_pred"]

        p_left, p_right = st.columns([1, 1])
        with p_left:
            if last_pred is None:
                char_txt, char_color = "?", "#64748b"
            elif last_pred.is_uncertain:
                char_txt, char_color = "?", "#ef4444"
            elif last_pred.success:
                char_txt = last_pred.character or "?"
                char_color = "#22c55e" if last_pred.confidence >= 0.75 else "#f59e0b"
            else:
                char_txt, char_color = "?", "#ef4444"
            st.markdown(
                f'<div class="pred-big" style="color:{char_color};">{char_txt}</div>',
                unsafe_allow_html=True,
            )
        with p_right:
            st.caption("CNN Input (28×28)")
            prev_28 = st.session_state["last_preview_28"]
            if prev_28 is None:
                prev_28 = np.zeros((28, 28), dtype=np.uint8)
            st.image(
                cv2.resize(prev_28, (112, 112), interpolation=cv2.INTER_NEAREST),
                clamp=True,
                width=96,
            )

        # Confidence bar
        conf_val = float(last_pred.confidence) if last_pred is not None else 0.0
        conf_pct = conf_val * 100.0
        bar_col = "#22c55e" if conf_val >= 0.75 else ("#f59e0b" if conf_val >= predictor.confidence_threshold else "#ef4444")
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;font-size:0.82rem;margin-top:6px;">
                <span style="color:#94a3b8;">Confidence</span>
                <span style="color:{bar_col};font-weight:700;">{conf_pct:.1f}%</span>
            </div>
            <div class="conf-track">
                <div class="conf-fill" style="width:{min(100.0, conf_pct):.1f}%;background:{bar_col};"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Clickable Top-3 Candidates (especially useful for C/c, O/o, P/p, S/s, V/v, X/x, Z/z, I/l/1)
        if last_pred is not None and last_pred.top_k:
            st.caption("Top-3 Candidates (click to use / replace last)")
            tc = st.columns(len(last_pred.top_k))
            for idx, (cand_ch, cand_prob) in enumerate(last_pred.top_k):
                with tc[idx]:
                    if st.button(
                        f"{cand_ch} {cand_prob * 100:.0f}%",
                        key=f"cand_{idx}_{cand_ch}",
                        width="stretch",
                    ):
                        txt = st.session_state["recognized_text"]
                        if last_pred.is_uncertain:
                            st.session_state["recognized_text"] = txt + cand_ch
                            ts = datetime.now().strftime("%H:%M:%S")
                            st.session_state["history"].insert(0, (ts, cand_ch, cand_prob))
                            if processor is not None:
                                processor.clear_canvas()
                            st.session_state["last_canvas_version"] = -1
                        elif not txt or txt[-1] == " ":
                            st.session_state["recognized_text"] = txt + cand_ch
                        else:
                            st.session_state["recognized_text"] = txt[:-1] + cand_ch
                        st.session_state["feedback_msg"] = (
                            f"Selected '{cand_ch}' ({cand_prob * 100:.1f}%)"
                        )
                        st.session_state["feedback_level"] = "info"
                        st.rerun()

        # Drawing Settings (Collapsible on mobile, expanded by default)
        with st.expander("🎨 Drawing Settings", expanded=False):
            st.session_state["draw_color"] = st.selectbox(
                "Ink Color",
                list(DRAW_COLORS.keys()),
                index=list(DRAW_COLORS.keys()).index(st.session_state["draw_color"]),
            )
            st.session_state["draw_thickness"] = st.slider(
                "Brush Thickness (px)", 4, 24, st.session_state["draw_thickness"]
            )
            st.session_state["conf_threshold"] = st.slider(
                "Confidence Threshold (%)", 30, 90, st.session_state["conf_threshold"]
            )
            st.session_state["show_overlay"] = st.checkbox(
                "Overlay strokes on webcam", value=st.session_state["show_overlay"]
            )
            st.session_state["show_pip"] = st.checkbox(
                "Show corner canvas preview", value=st.session_state["show_pip"]
            )
            st.session_state["enable_clear_gesture"] = st.checkbox(
                "Open-palm hold (1.5s) to clear", value=st.session_state["enable_clear_gesture"]
            )

        # Recognition History
        st.markdown('<div class="panel-title" style="margin-top:8px;">Recognition History</div>', unsafe_allow_html=True)
        hist = st.session_state["history"]
        if hist:
            rows = "".join(
                f'<div class="history-row">[{ts}] <strong>\'{ch}\'</strong> — {cf * 100:5.1f}%</div>'
                for ts, ch, cf in hist[:15]
            )
            st.markdown(f'<div class="history-box">{rows}</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="history-box" style="color:#64748b;">No characters recognized yet.</div>', unsafe_allow_html=True)

    # ---- Recognized Text Output & Formation Controls ----
    st.markdown('<div class="panel-title" style="margin-top:8px;">Recognized Text Output</div>', unsafe_allow_html=True)
    edited_text = st.text_area(
        "Recognized Text",
        value=st.session_state["recognized_text"],
        height=92,
        label_visibility="collapsed",
        placeholder="Air-written characters and numbers will appear here (preserving A–Z / a–z case)...",
    )
    if edited_text != st.session_state["recognized_text"]:
        st.session_state["recognized_text"] = edited_text

    t1, t2, t3, t4, t5 = st.columns(5)
    with t1:
        if st.button("␣ Add Space", width="stretch"):
            st.session_state["recognized_text"] += " "
            st.rerun()
    with t2:
        if st.button("⌫ Delete Last", width="stretch"):
            st.session_state["recognized_text"] = st.session_state["recognized_text"][:-1]
            st.rerun()
    with t3:
        if st.button("Clear All Text", width="stretch"):
            st.session_state["recognized_text"] = ""
            st.rerun()
    with t4:
        if st.button("🔊 Speak Text", width="stretch"):
            txt_to_speak = st.session_state["recognized_text"].strip()
            if txt_to_speak:
                speak_in_browser(txt_to_speak)
            else:
                st.toast("Recognized text is empty.")
    with t5:
        st.download_button(
            "💾 Save .txt",
            data=st.session_state["recognized_text"] or "",
            file_name=f"air_writing_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            width="stretch",
        )

    # ---- Real-Time Performance Monitoring Strip ----
    tel = processor.get_telemetry() if processor is not None else {}
    fps_val = f"{tel.get('fps', 0.0):.1f}" if tel.get("fps", 0.0) > 0 else "--"
    trk_val = f"{tel.get('tracking_ms', 0.0):.1f} ms" if tel.get("tracking_ms", 0.0) > 0 else "-- ms"
    avg_val = f"{predictor.avg_total_ms:.1f} ms" if predictor.avg_total_ms > 0 else "-- ms"
    inf_val = f"{last_pred.inference_ms:.1f} ms" if last_pred is not None and last_pred.inference_ms > 0 else "-- ms"
    pre_val = f"{last_pred.preprocessing_ms:.1f} ms" if last_pred is not None and last_pred.preprocessing_ms > 0 else "-- ms"
    val_acc = metrics.get("best_val_accuracy")
    test_acc = metrics.get("test_accuracy")
    val_str = f"{val_acc * 100:.1f}%" if isinstance(val_acc, (int, float)) else "N/A"
    test_str = f"{test_acc * 100:.1f}%" if isinstance(test_acc, (int, float)) else "N/A"

    st.markdown(
        f"""
        <div class="perf-strip">
            <span class="perf-chip">Webcam FPS: <strong>{fps_val}</strong></span>
            <span class="perf-chip">Tracking: <strong>{trk_val}</strong></span>
            <span class="perf-chip">Avg Pred: <strong>{avg_val}</strong></span>
            <span class="perf-chip">Inference: <strong>{inf_val}</strong></span>
            <span class="perf-chip">Preproc: <strong>{pre_val}</strong></span>
            <span class="perf-chip">Val Acc: <strong>{val_str}</strong></span>
            <span class="perf-chip">Test Acc: <strong>{test_str}</strong></span>
            <span class="perf-chip">Recognized: <strong>{len(st.session_state["history"])}</strong></span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Compact Instructions ----
    with st.expander("📖 How to Use & Gesture Guide", expanded=False):
        st.markdown(
            """
            1. Click **START** in the webcam panel and allow camera permission in your browser.
            2. **☝ Index finger only** → Write one character (`A–Z`, `a–z`, or `0–9`) in the air.
            3. **✌ Index + Middle (or fist)** → Pause / lift the virtual pen.
            4. **✋ Hold open palm for 1.5s** → Clear the canvas (or press **Clear Canvas**).
            5. Click **✦ Recognize** to run the trained 62-class CNN (`models/character_model.keras`).
            6. For visually similar twins (`C/c`, `O/o`, `P/p`, `S/s`, `V/v`, `X/x`, `Z/z`, `I/l/1`), click any pill under **Top-3 Candidates**.
            7. Use **Add Space**, **Delete Last**, **Speak Text**, and **Save .txt** to build and export sentences.
            """
        )


if __name__ == "__main__":
    main()
