# AI-Based Real-Time Air Writing Recognition System

A complete B.Tech-level Computer Vision and Deep Learning application that lets you write **English uppercase letters (`A–Z`), lowercase letters (`a–z`), and digits (`0–9`)** in the air using your index finger in front of a webcam and converts them into digital text in real time using a trained Convolutional Neural Network (CNN).

---

## Key Features

- **Real-Time Hand Tracking (MediaPipe + OpenCV):** Tracks all 21 hand landmarks, highlights the index finger tip, overlays the skeleton and ink strokes directly onto the mirrored webcam feed, and supports both the modern MediaPipe Tasks API (`HandLandmarker`) and legacy `mp.solutions.hands`.
- **Intuitive Air-Writing Gestures (with Debouncing):**
  - **Write:** Raise **only your index finger** (`☝`).
  - **Pause / Hover:** Raise **index + middle fingers** (`✌`) or make a fist to lift the virtual pen without drawing stray lines.
  - **Clear Canvas:** Hold an **open palm (all 5 fingers)** for `1.5 seconds` (with an on-screen circular progress indicator).
- **Trained Deep Learning CNN (`models/character_model.keras`):** Trained on the **EMNIST ByClass** dataset across all **62 classes (`0–9`, `A–Z`, `a–z`)** with balanced per-class sampling (`2,000` max/class) — achieving **80.84% test accuracy** (`77.05%` balanced macro accuracy, `0.816` weighted F1) across **116,323** unseen test samples.
- **Desktop GUI (Tkinter + Pillow, Soft Light Purple Theme):**
  - Live webcam feed + standalone air-writing canvas (mouse drawing fallback also works without a camera!).
  - Large predicted character display, confidence meter, **28×28 CNN input preview**, and **clickable Top-3 alternatives** (handy for visually similar case twins like `C/c`, `O/o`, `P/p`, `S/s`, `V/v`, `X/x`, `Z/z`, and `0/O`, `1/I/l`).
  - Color swatches (6 colors), adjustable brush thickness slider, stroke undo, recognition history, text-to-speech (`Speak Text`), and `.txt` export (`Save .txt`).
- **Robust Error Handling:** Gracefully handles missing/busy webcam, macOS camera permission blocks, no hand detected, multiple hands detected, missing model file, empty/too-small drawings, and low-confidence predictions.

---

## Project Folder Structure

```text
Air_Writing_Recognition/
├── main.py                  # Modern Tkinter GUI & real-time application loop
├── hand_tracking.py         # MediaPipe hand landmark tracking & gesture recognition
├── air_canvas.py            # Smooth virtual canvas, colors, undo & webcam overlay
├── preprocessing.py         # Shared EMNIST & canvas 28x28 preprocessing pipeline
├── train_model.py           # Downloads EMNIST, trains CNN, evaluates & saves plots
├── prediction.py            # Loads saved CNN & returns structured top-K predictions
├── requirements.txt         # Compatible Python package dependencies
├── README.md                # Complete beginner setup & technical guide
├── models/
│   ├── character_model.keras   # Trained 36-class Keras CNN (20 MB)
│   └── hand_landmarker.task    # MediaPipe hand landmark model (7.5 MB)
├── dataset/                 # EMNIST Balanced IDX .gz files (auto-downloaded)
├── results/
│   ├── accuracy.png         # Training vs validation accuracy curve
│   ├── loss.png             # Training vs validation loss curve
│   ├── confusion_matrix.png # Normalized 36x36 confusion matrix
│   ├── sample_emnist_characters.png # Verified upright 0-9, A-Z sample grid
│   └── training_metrics.json # Final metrics summary
└── assets/                  # Extra project media/assets
```

---

## Quick Start (Already Set Up on This Machine)

A virtual environment (`.venv/`) with all dependencies, the MediaPipe `hand_landmarker.task` model, the EMNIST dataset, and the trained CNN (`models/character_model.keras`) are already ready.

To launch the application:

```bash
cd /Users/riddhigarg/Desktop/Air_Writing_Recognition
source .venv/bin/activate
python3 main.py
```

---

## Full Setup from Scratch (For Beginners / Another Computer)

### 1. Create and Activate a Virtual Environment

```bash
cd /Users/riddhigarg/Desktop/Air_Writing_Recognition
python3 -m venv .venv
source .venv/bin/activate      # macOS / Linux
# .venv\Scripts\activate       # Windows
```

### 2. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On macOS with Python.org installers, if automatic downloads show an SSL certificate error, this project already uses `certifi` automatically inside `hand_tracking.py` and `train_model.py`.

### 3. Download EMNIST & Train the CNN Model

You only need to do this once (the trained model is saved to `models/character_model.keras`):

```bash
python3 train_model.py --epochs 12 --batch-size 256 --max-per-class 2000
```

What `train_model.py` does automatically:
1. Extracts the 4 `byclass` IDX `.gz` files and `emnist-byclass-mapping.txt` from `dataset/emnist_gzip.zip` (downloading automatically if missing).
2. Verifies exact ASCII order across all **62 classes** (`0–9`, `A–Z`, `a–z`) and balances training via a per-class cap (`2,000`/class max, avoiding the raw 20× imbalance between `'1'` and `'j'`):
   - **Training:** `109,028` images (`88%` stratified split)
   - **Validation:** `14,868` images (`12%` stratified split)
   - **Test:** `116,323` unseen official EMNIST ByClass test images
3. Fixes EMNIST's raw transposed orientation so every letter is upright, and saves `results/sample_emnist_characters.png` (8×8 grid) for visual verification.
4. Trains a regularized 3-block CNN (`Dense(384) -> Dense(62, softmax)`) with Batch Normalization, Dropout, and gentle geometric augmentation (rotation, shift, zoom).
5. Saves the best model to `models/character_model.keras` and generates `accuracy.png`, `loss.png`, `confusion_matrix.png`, and `training_metrics.json`.

### 4. Run the Application

```bash
python3 main.py
```

---

## How Air Writing Matches the EMNIST Training Format

This is the most important technical reason the system achieves accurate real-world predictions (`preprocessing.py`):

1. **Color-Independent Mask (`air_canvas.py`):** Even if you draw in Cyan, Green, Magenta, or Yellow on screen, a separate pure **white-on-black** recognition mask is maintained internally.
2. **EMNIST Orientation Fix:** Raw EMNIST IDX files store images transposed (`(row, col)` swapped). We apply `np.transpose(images, (0, 2, 1))` during training so all characters are upright.
3. **Noise Removal & Tight Cropping:** Faint pixels are thresholded out and a tight bounding box is computed around the drawn strokes.
4. **Adaptive Stroke Thickening:** Thin air-written strokes relative to a large bounding box are gently dilated so they do not vanish when resized down.
5. **Aspect-Ratio Preserving Resize to `20×20`:** Matching the MNIST/EMNIST convention, the longest side is scaled to `20 px` while preserving proportions, then placed on a `28×28` black frame.
6. **Center-of-Mass Alignment & Smoothing:** Image moments (`cv2.moments`) shift the character's center of mass to the center of the `28×28` image, followed by light Gaussian blur so edges resemble handwritten ink.
7. **Normalization:** Pixel values are scaled to `float32` in `[0.0, 1.0]` and reshaped to `(1, 28, 28, 1)` for CNN inference.

---

## CNN Architecture & Achieved Results

```text
Input (28 × 28 × 1)
  → Conv2D(32, 3×3) → BN → ReLU → Conv2D(32, 3×3) → BN → ReLU → MaxPool(2×2) → Dropout(0.20)
  → Conv2D(64, 3×3) → BN → ReLU → Conv2D(64, 3×3) → BN → ReLU → MaxPool(2×2) → Dropout(0.25)
  → Conv2D(128, 3×3) → BN → ReLU → Dropout(0.30)
  → Flatten → Dense(384) → BN → ReLU → Dropout(0.40) → Dense(62, Softmax)
```

- **Best Validation Accuracy:** `77.11%` (Epoch 12/12)
- **Unseen Test Accuracy (`116,323` samples):** **`80.84%`** (`Test Loss: 0.4677`)
- **Balanced (Macro) Test Accuracy:** **`77.05%`**
- **Weighted Avg F1-Score:** **`0.816`** (precision `0.849`)
- **Note on Visually Similar Case Twins:** Because EMNIST normalizes every isolated glyph to fill `20×20`, scale-only pairs (`C/c`, `O/o`, `P/p`, `S/s`, `V/v`, `X/x`, `Z/z`, plus `0/O`, `1/I/l`) share nearly identical shapes. The prediction module keeps 100% pure CNN softmax output (no hardcoded case conversions or if-else overrides), flags close case-twin pairs in the status message, and lets you click the preferred case under **Top-3 Candidates**.

---

## Controls & Keyboard Shortcuts

| Action | Button / Gesture | Shortcut |
|---|---|---|
| Write in air | Raise **only Index finger** (`☝`) | Drag mouse on canvas |
| Pause / lift pen | **Index + Middle** (`✌`) or fist | Release mouse button |
| Clear canvas | Hold **Open Palm** (`✋`) for 1.5s | `C` |
| Recognize character | **✦ Recognize Character** | `R` or `Enter` |
| Add space | **␣ Add Space** | `S` |
| Undo last stroke | **Undo Stroke** | — |
| Delete last char | **⌫ Delete Last Char** | Edit directly in text box |
| Speak text (TTS) | **🔊 Speak Text** | — |
| Save text file | **💾 Save .txt** | — |

---

## Troubleshooting

- **Camera permission denied on macOS:** Open **System Settings → Privacy & Security → Camera** and enable access for **Terminal** (or VS Code / your IDE). Then restart the app.
- **No webcam attached:** You can still test the full CNN recognition pipeline by dragging your mouse directly on the **Air Writing Canvas**.
- **"Model file not found" warning:** Run `python3 train_model.py` from the project root to generate `models/character_model.keras`.
- **Multiple hands warning:** Keep only **one hand** visible in front of the camera so tracking stays locked cleanly.
- **Low confidence prediction:** Write one large, bold character centered inside the canvas guide box, and adjust the **Thickness** slider if strokes appear too thin in the `28×28` CNN preview.

---

## Public Website Deployment (`streamlit_app.py`)

This repository includes a responsive **Streamlit + `streamlit-webrtc`** web app (`streamlit_app.py`) that reuses the exact same `hand_tracking.py`, `air_canvas.py`, `preprocessing.py`, `prediction.py`, and trained `models/character_model.keras` (62 classes: `A–Z`, `a–z`, `0–9`).

### Multi-Visitor Safety
- The trained CNN is loaded **once** globally via `@st.cache_resource` (read-only inference).
- Each visitor gets their **own isolated `AirCanvas` + `HandTracker` + lock** inside their WebRTC processor and their own `st.session_state` (`recognized_text`, `history`, settings).
- Text-to-speech runs **client-side in the visitor's browser** (`window.speechSynthesis`).

### 1. Test the Website Locally

```bash
cd /Users/riddhigarg/Desktop/Air_Writing_Recognition
source .venv/bin/activate
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser, click **START** in the webcam box, and allow camera access.

### 2. Deploy Publicly on Streamlit Community Cloud

Your repository is already pushed to:
`https://github.com/Riddhi-garg/Air_Writing_Recognition`

1. Go to [https://share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
2. Click **Create app** → **Yup, I have an app**.
3. Select:
   - **Repository:** `Riddhi-garg/Air_Writing_Recognition`
   - **Branch:** `main`
   - **Main file path:** `streamlit_app.py`
4. Open **Advanced settings** → choose **Python 3.11**.
5. Click **Deploy!** — Streamlit Cloud installs `packages.txt` + `requirements.txt`, starts your app over **HTTPS** (required for browser webcam access), and gives you a public URL like `https://<your-app-name>.streamlit.app`.

### 3. WebRTC Networking (STUN / TURN)

- Google public STUN servers (`stun.l.google.com:19302`) are configured by default and work on most home/office Wi-Fi networks.
- If visitors on strict corporate/mobile networks experience a stuck **"CONNECTING..."** state, add a TURN relay (e.g., Metered / Twilio / coturn) in Streamlit Cloud → **App Settings → Secrets**:

```toml
TURN_URL = "turn:your-turn-server:3478"
TURN_USERNAME = "your-username"
TURN_CREDENTIAL = "your-credential"
```

### 4. Update the Live Website After Code Changes

```bash
git add .
git commit -m "Describe your update"
git push
```

Streamlit Community Cloud automatically detects every push to `main` and redeploys the live website.
