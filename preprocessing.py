"""
preprocessing.py
----------------
Optimized shared preprocessing pipeline for both EMNIST ByClass training data
and real-time air-written canvas drawings.

Key improvements:
    - Single-pass validation + bounding-box extraction (avoids redundant full-frame scans).
    - Contour-based noise removal to drop tiny stray specks while preserving
      legitimate multi-stroke components (e.g., dots on 'i'/'j', bars on 't'/'H'/'E').
    - Automatic foreground/background polarity guard so characters are always
      bright ink on a dark background matching EMNIST.
    - Adaptive elliptical stroke thickening so thin or small characters are
      never distorted or lost when downscaled to 20x20 inside 28x28.
    - Aspect-ratio preserving resize + center-of-mass alignment + light Gaussian blur.
    - Correct EMNIST IDX transpose orientation handling.

Target classes (62 total, matching EMNIST ByClass official ASCII mapping):
    0-9  -> indices 0..9
    A-Z  -> indices 10..35
    a-z  -> indices 36..61
"""

from __future__ import annotations

import string
from typing import Tuple

import cv2
import numpy as np

# 62 character classes: digits '0'-'9', uppercase 'A'-'Z', lowercase 'a'-'z'
CLASSES: list[str] = list(string.digits + string.ascii_uppercase + string.ascii_lowercase)
NUM_CLASSES: int = len(CLASSES)
IMAGE_SIZE: int = 28

# Mapping helpers
INDEX_TO_CHAR: dict[int, str] = {idx: ch for idx, ch in enumerate(CLASSES)}
CHAR_TO_INDEX: dict[str, int] = {ch: idx for idx, ch in enumerate(CLASSES)}

# Default quality checks for canvas drawings
MIN_INK_PIXELS = 35
MIN_BBOX_SIDE = 12


def fix_emnist_orientation(images: np.ndarray) -> np.ndarray:
    """
    Correct raw EMNIST IDX image orientation.

    In the official EMNIST binary IDX files, images are stored transposed
    (rows and columns swapped). Transposing axes (1, 2) restores upright
    digits and letters matching normal human handwriting.
    """
    if images.ndim == 2:
        return np.transpose(images, (1, 0)).copy()
    if images.ndim == 3:
        return np.transpose(images, (0, 2, 1)).copy()
    raise ValueError(f"Expected 2D or 3D EMNIST array, got shape {images.shape}")


def preprocess_dataset(
    images: np.ndarray,
    labels: np.ndarray,
    fix_orientation: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Prepare EMNIST images and integer labels for CNN training/evaluation.

    Steps:
        1. Optionally fix raw EMNIST transpose orientation.
        2. Convert pixel values to float32 and scale to [0.0, 1.0].
        3. Add channel dimension -> (N, 28, 28, 1).
        4. Convert labels to int64.
    """
    x = fix_emnist_orientation(images) if fix_orientation else images.copy()
    x = x.astype("float32") * (1.0 / 255.0)
    if x.ndim == 3:
        x = np.expand_dims(x, axis=-1)
    y = labels.astype("int64")
    return x, y


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR, BGRA, or grayscale image to single-channel uint8."""
    if image is None or image.size == 0:
        raise ValueError("Input canvas image is empty.")
    if image.ndim == 2:
        return image if image.dtype == np.uint8 else image.astype(np.uint8)
    if image.ndim == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported image shape: {image.shape}")


def _ensure_dark_background(gray: np.ndarray) -> np.ndarray:
    """
    Ensure foreground/background polarity matches EMNIST (white ink on black bg).
    If the image border/overall mean is predominantly bright (> 127), invert it.
    """
    if float(gray.mean()) > 127.0:
        return cv2.bitwise_not(gray)
    return gray


def _filter_noise_contours(binary: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """
    Remove tiny stray pixel specks using external contours while keeping all
    legitimate character strokes (including dots of 'i'/'j' and crossbars).

    Returns:
        (cleaned_mask, (x, y, w, h)) bounding box of valid ink.
    """
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Canvas is empty. Please write a character in the air.")

    areas = [cv2.contourArea(c) for c in contours]
    max_area = max(areas)

    # Keep contours that are either meaningful in absolute size or at least
    # 2% of the largest contour (preserves dots above 'i'/'j' and short bars).
    min_keep_area = max(12.0, max_area * 0.02)
    kept = [c for c, a in zip(contours, areas) if a >= min_keep_area]
    if not kept:
        kept = [contours[int(np.argmax(areas))]]

    # Build cleaned mask and tight union bounding box
    mask = np.zeros_like(binary)
    cv2.drawContours(mask, kept, -1, 255, thickness=cv2.FILLED)

    xs, ys, x2s, y2s = [], [], [], []
    for c in kept:
        x, y, w, h = cv2.boundingRect(c)
        xs.append(x)
        ys.append(y)
        x2s.append(x + w)
        y2s.append(y + h)

    x0, y0 = min(xs), min(ys)
    x1, y1 = max(x2s), max(y2s)
    return mask, (x0, y0, x1 - x0, y1 - y0)


def is_valid_drawing(
    canvas: np.ndarray,
    min_ink_pixels: int = MIN_INK_PIXELS,
    min_bbox_side: int = MIN_BBOX_SIDE,
) -> Tuple[bool, str]:
    """Validate that the canvas contains a meaningful drawn character."""
    if canvas is None or canvas.size == 0:
        return False, "Canvas is empty. Please draw a character first."

    gray = _ensure_dark_background(to_grayscale(canvas))
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    ink_pixels = int(cv2.countNonZero(binary))

    if ink_pixels < min_ink_pixels:
        return False, "Too little drawing detected. Write a clearer, larger character."

    coords = cv2.findNonZero(binary)
    if coords is None:
        return False, "Canvas is empty. Please write a character in the air."

    _, _, w, h = cv2.boundingRect(coords)
    if max(w, h) < min_bbox_side:
        return False, "Character is too small. Please draw it larger on the canvas."

    return True, "OK"


def _center_by_mass(img_28: np.ndarray) -> np.ndarray:
    """
    Center a 28x28 grayscale character image using its center of mass
    (image moments), matching the preprocessing convention of MNIST/EMNIST.
    """
    moments = cv2.moments(img_28)
    if moments["m00"] <= 1e-5:
        return img_28

    cx = moments["m10"] / moments["m00"]
    cy = moments["m01"] / moments["m00"]
    target = (IMAGE_SIZE - 1) * 0.5
    shift_x = float(np.clip(target - cx, -4.0, 4.0))
    shift_y = float(np.clip(target - cy, -4.0, 4.0))

    if abs(shift_x) < 0.15 and abs(shift_y) < 0.15:
        return img_28

    transform = np.float32([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]])
    return cv2.warpAffine(
        img_28,
        transform,
        (IMAGE_SIZE, IMAGE_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def preprocess_canvas_image(
    canvas: np.ndarray,
    inner_box_size: int = 20,
    apply_blur: bool = True,
    min_ink_pixels: int = MIN_INK_PIXELS,
    min_bbox_side: int = MIN_BBOX_SIDE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert a full-size air-writing canvas into the exact CNN input tensor format
    matching EMNIST ByClass (single pass, contour-denoised, polarity-safe).

    Returns:
        model_input: float32 numpy array of shape (1, 28, 28, 1) in [0.0, 1.0].
        preview_28:  uint8 numpy array of shape (28, 28) for GUI visualization.

    Raises:
        ValueError: If the canvas is empty or the drawing is invalid.
    """
    # 1. Grayscale conversion + polarity guard (white ink on black bg)
    gray = _ensure_dark_background(to_grayscale(canvas))

    # 2. Single-pass thresholding + validation
    _, binary = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
    ink_pixels = int(cv2.countNonZero(binary))
    if ink_pixels < min_ink_pixels:
        raise ValueError("Too little drawing detected. Write a clearer, larger character.")

    # 3. Contour-based noise removal + tight bounding box extraction
    clean_mask, (x, y, w, h) = _filter_noise_contours(binary)
    max_dim = max(w, h)
    if max_dim < min_bbox_side:
        raise ValueError("Character is too small. Please draw it larger on the canvas.")

    # 4. Crop tightly with safe padding (prevents clipping during dilation/blur)
    pad = max(6, int(max_dim * 0.08))
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(gray.shape[1], x + w + pad)
    y1 = min(gray.shape[0], y + h + pad)

    crop = cv2.bitwise_and(gray[y0:y1, x0:x1], clean_mask[y0:y1, x0:x1])
    crop_mask = clean_mask[y0:y1, x0:x1]

    # 5. Adaptive stroke thickening for thin/large drawings so strokes stay
    #    ~2-3 pixels wide after downscaling to 20x20 inside 28x28.
    ink_ratio = cv2.countNonZero(crop_mask) / float(max(1, max_dim * max_dim))
    if max_dim > 55 and ink_ratio < 0.085:
        k_size = max(3, int(round(max_dim / 30.0)))
        if k_size % 2 == 0:
            k_size += 1
        k_size = min(k_size, 15)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        crop = cv2.dilate(crop, kernel, iterations=1)
        crop_mask = cv2.dilate(crop_mask, kernel, iterations=1)

    # 6. Tight re-crop on ROI only (fast)
    coords = cv2.findNonZero(crop_mask)
    if coords is None:
        raise ValueError("Unable to extract character strokes from canvas.")
    cx, cy, cw, ch = cv2.boundingRect(coords)
    crop = crop[cy : cy + ch, cx : cx + cw]

    # 7. Aspect-ratio preserving resize to fit inside inner_box_size (20x20)
    scale = inner_box_size / float(max(cw, ch))
    new_w = max(1, int(round(cw * scale)))
    new_h = max(1, int(round(ch * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(crop, (new_w, new_h), interpolation=interp)

    # 8. Pad onto 28x28 black canvas
    canvas_28 = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    y_offset = (IMAGE_SIZE - new_h) // 2
    x_offset = (IMAGE_SIZE - new_w) // 2
    canvas_28[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized

    # 9. Center by mass (matching MNIST/EMNIST convention)
    centered = _center_by_mass(canvas_28)

    # 10. Subtle Gaussian blur to match natural handwritten EMNIST ink edges
    if apply_blur:
        centered = cv2.GaussianBlur(centered, (3, 3), sigmaX=0.55)

    # 11. Contrast normalize peak intensity to 255, then scale to [0.0, 1.0]
    max_val = float(centered.max())
    if max_val <= 1e-5:
        raise ValueError("Processed image contains no ink pixels.")
    normalized_u8 = np.clip((centered.astype(np.float32) * (255.0 / max_val)), 0, 255).astype(np.uint8)
    model_input = (normalized_u8.astype(np.float32) * (1.0 / 255.0)).reshape(
        1, IMAGE_SIZE, IMAGE_SIZE, 1
    )
    return model_input, normalized_u8
