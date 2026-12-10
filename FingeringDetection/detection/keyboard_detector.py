from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np

# Pixel bounding box in original image coordinates: (x1, y1, x2, y2)
BBox = Tuple[int, int, int, int]

# Optional external detector callback: takes RGB/BGR frame -> optional (x1, y1, x2, y2) in pixels
DetectorFn = Callable[[np.ndarray], Optional[Sequence[float]]]


@dataclass(frozen=True)
class CropConfig:
    """Configuration for keyboard crop padding and full-frame fallback."""

    pad_top_ratio: float = 0.75      # Expand upward toward wrists/fingers above keys
    pad_bottom_ratio: float = 0.15   # Small margin below front edge of keys
    pad_left_ratio: float = 0.05     # Small horizontal left margin
    pad_right_ratio: float = 0.05    # Small horizontal right margin
    min_box_area_ratio: float = 0.03 # Reject tiny false-positive boxes (<3% of frame)
    max_box_area_ratio: float = 0.95 # Reject near-full-frame boxes (>95% of frame)


def full_frame_bbox(frame_shape: Tuple[int, ...]) -> BBox:
    """Return full-frame bounding box (0, 0, width, height) for an HxWxC image."""
    height, width = frame_shape[:2]
    return (0, 0, int(width), int(height))


def clip_and_validate_bbox(
    bbox: Optional[Sequence[float]],
    frame_shape: Tuple[int, ...],
    config: CropConfig = CropConfig(),
) -> Optional[BBox]:
    """Clamp bounding box to frame bounds and verify basic size sanity."""
    if bbox is None or len(bbox) != 4:
        return None

    height, width = frame_shape[:2]
    if width <= 0 or height <= 0:
        return None

    x1 = max(0, min(width - 1, int(round(float(bbox[0])))))
    y1 = max(0, min(height - 1, int(round(float(bbox[1])))))
    x2 = max(1, min(width, int(round(float(bbox[2])))))
    y2 = max(1, min(height, int(round(float(bbox[3])))))

    if x2 <= x1 or y2 <= y1:
        return None

    box_area = float((x2 - x1) * (y2 - y1))
    frame_area = float(width * height)
    area_ratio = box_area / frame_area

    if area_ratio < config.min_box_area_ratio or area_ratio > config.max_box_area_ratio:
        return None

    return (x1, y1, x2, y2)


def pad_bbox(
    bbox: BBox,
    frame_shape: Tuple[int, ...],
    config: CropConfig = CropConfig(),
) -> BBox:
    """Pad a keyboard bounding box (especially upward for hands) and clamp to frame."""
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = bbox

    box_w = max(1, x2 - x1)
    box_h = max(1, y2 - y1)

    px1 = x1 - int(round(box_w * config.pad_left_ratio))
    px2 = x2 + int(round(box_w * config.pad_right_ratio))
    py1 = y1 - int(round(box_h * config.pad_top_ratio))
    py2 = y2 + int(round(box_h * config.pad_bottom_ratio))

    clamped_x1 = max(0, min(width - 1, px1))
    clamped_y1 = max(0, min(height - 1, py1))
    clamped_x2 = max(clamped_x1 + 1, min(width, px2))
    clamped_y2 = max(clamped_y1 + 1, min(height, py2))

    return (clamped_x1, clamped_y1, clamped_x2, clamped_y2)


def heuristic_keyboard_bbox(
    frame: np.ndarray,
    config: CropConfig = CropConfig(),
) -> Optional[BBox]:
    """
    Lightweight fallback detector looking for a wide bright/key-like band in the
    lower half of the frame. Returns None if no clear candidate is found.
    """
    height, width = frame.shape[:2]
    if height < 32 or width < 32:
        return None

    # Focus search on lower 70% of the frame where keyboards typically sit
    roi_y0 = int(height * 0.30)
    roi = frame[roi_y0:height, 0:width]

    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY) if roi.ndim == 3 else roi
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # Highlight bright key regions and strong horizontal/vertical key edges
    _, bright_mask = cv2.threshold(blur, 175, 255, cv2.THRESH_BINARY)
    edges = cv2.Canny(blur, 50, 150)
    combined = cv2.bitwise_or(bright_mask, edges)
    combined = cv2.dilate(combined, np.ones((7, 15), np.uint8), iterations=2)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_score = 0.0
    best_box: Optional[BBox] = None

    for cnt in contours:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        aspect_ratio = bw / max(1.0, float(bh))
        width_ratio = bw / max(1.0, float(width))
        area_ratio = (bw * bh) / float(width * height)

        # Piano keyboards are wide relative to height and span a meaningful horizontal width
        if aspect_ratio < 2.0 or width_ratio < 0.35 or area_ratio < 0.03:
            continue

        score = width_ratio * min(aspect_ratio, 10.0) * (bw * bh)
        if score > best_score:
            best_score = score
            best_box = (bx, roi_y0 + by, bx + bw, roi_y0 + by + bh)

    return clip_and_validate_bbox(best_box, frame.shape, config=config)


def detect_padded_keyboard_bbox(
    frame: np.ndarray,
    detector_fn: Optional[DetectorFn] = None,
    config: CropConfig = CropConfig(),
    use_heuristic_fallback: bool = True,
) -> BBox:
    """
    Compute a padded keyboard bounding box for `frame`, falling back to full frame
    when no valid keyboard box is detected.
    """
    raw_box: Optional[Sequence[float]] = None

    if detector_fn is not None:
        raw_box = detector_fn(frame)

    valid_box = clip_and_validate_bbox(raw_box, frame.shape, config=config)

    if valid_box is None and use_heuristic_fallback:
        valid_box = heuristic_keyboard_bbox(frame, config=config)

    if valid_box is None:
        return full_frame_bbox(frame.shape)

    return pad_bbox(valid_box, frame.shape, config=config)


def compute_stable_video_bbox(
    frames: Sequence[np.ndarray],
    detector_fn: Optional[DetectorFn] = None,
    config: CropConfig = CropConfig(),
    sample_stride: int = 15,
    use_heuristic_fallback: bool = True,
) -> BBox:
    """
    Compute a single median-smoothed padded bbox across sampled frames to reduce
    per-frame crop jitter on static-camera videos. Falls back to full frame if empty.
    """
    if not frames:
        raise ValueError("`frames` must not be empty.")

    stride = max(1, int(sample_stride))
    sampled_indices = list(range(0, len(frames), stride))
    if (len(frames) - 1) not in sampled_indices:
        sampled_indices.append(len(frames) - 1)

    boxes: list[BBox] = []
    for idx in sampled_indices:
        box = detect_padded_keyboard_bbox(
            frames[idx],
            detector_fn=detector_fn,
            config=config,
            use_heuristic_fallback=use_heuristic_fallback,
        )
        boxes.append(box)

    arr = np.asarray(boxes, dtype=np.float32)
    median_box = np.median(arr, axis=0)
    validated = clip_and_validate_bbox(median_box, frames[0].shape, config=config)
    return validated if validated is not None else full_frame_bbox(frames[0].shape)


def crop_frame(frame: np.ndarray, bbox: BBox) -> np.ndarray:
    """Slice `frame` (HxWxC) using `bbox = (x1, y1, x2, y2)`."""
    x1, y1, x2, y2 = bbox
    return frame[y1:y2, x1:x2]


def map_landmark_to_full_frame(
    lm_x: float,
    lm_y: float,
    lm_z: float,
    bbox: BBox,
    frame_shape: Tuple[int, ...],
    clamp: bool = False,
) -> Tuple[float, float, float]:
    """
    Map a MediaPipe landmark normalized relative to `bbox` ([0, 1] within crop)
    back to full-frame [0, 1] normalized coordinates (preserving z).
    """
    frame_h, frame_w = frame_shape[:2]
    x1, y1, x2, y2 = bbox
    crop_w = max(1.0, float(x2 - x1))
    crop_h = max(1.0, float(y2 - y1))

    full_x_px = float(x1) + float(lm_x) * crop_w
    full_y_px = float(y1) + float(lm_y) * crop_h

    norm_x = full_x_px / max(1.0, float(frame_w))
    norm_y = full_y_px / max(1.0, float(frame_h))

    if clamp:
        norm_x = max(0.0, min(1.0, norm_x))
        norm_y = max(0.0, min(1.0, norm_y))

    return (norm_x, norm_y, float(lm_z))


def map_hand_landmarks_to_full_frame(
    landmarks: Iterable[object],
    bbox: BBox,
    frame_shape: Tuple[int, ...],
    clamp: bool = False,
) -> list[list[float]]:
    """
    Map an iterable of MediaPipe NormalizedLandmark objects (with `.x`, `.y`, `.z`)
    from crop-normalized space to full-frame [0, 1] `[x, y, z]` lists.
    """
    mapped: list[list[float]] = []
    for lm in landmarks:
        nx, ny, nz = map_landmark_to_full_frame(
            lm_x=getattr(lm, "x"),
            lm_y=getattr(lm, "y"),
            lm_z=getattr(lm, "z", 0.0),
            bbox=bbox,
            frame_shape=frame_shape,
            clamp=clamp,
        )
        mapped.append([nx, ny, nz])
    return mapped