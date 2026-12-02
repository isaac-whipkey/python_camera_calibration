#!/usr/bin/env python3
"""camcal - camera calibration in one command.

Everyday use (only the board's inner-corner count is required):

    python camcal.py capture --board 10x7            # guided capture, then calibrates
    python camcal.py calibrate video.avi --board 10x7
    python camcal.py inspect                         # show the latest calibration

Also: `record` (plain video), `board` (printable checkerboard), `sweep` (advanced).
Run `python camcal.py <command> --help` for details. See README.md for the full guide.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import csv
import dataclasses
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import calib_io as cio
import calib_uncertainty as cu
from calib_io import (
    CAMCAL_VERSION,
    CalibrationFailed,
    CalibrationResult,
    CamcalError,
    ConfigError,
    ImageSizeError,
    InputError,
)

# --------------------------------------------------------------------------- constants
# These are deliberately not config keys: they are tuned defaults, not user choices.
VAL_CHUNK_S = 2.0  # time-chunk length for the held-out split
VAL_EVERY = 5  # hold out every 5th chunk (~20%)
VAL_OFFSETS = (2, 3, 1, 4, 0)  # which chunk in each group of 5 to try first (avoid start/end)
VAL_GUARD_S = 0.5  # drop training frames this close to a held-out frame
MIN_FRAMES_FOR_VALIDATION = 25
MIN_TRAIN = 10
MIN_BOARDS = 10
RANDOM_VAL_FRAC = 0.20
OUTLIER_MIN_PX = 1.0
OUTLIER_MEDIAN_MULT = 3.0
OUTLIER_MAX_DROP_FRAC = 0.10
OUTLIER_MAX_PASSES = 2
CHECK_COND_MAX_RETRIES = 10
AUTO_FISHEYE_GAIN = 0.95  # equidistant must be at least 5% better to beat plumb_bob
AUTO_TANGENTIAL_GAIN = 0.98  # free tangential distortion must be at least 2% better to be kept
SANITY_ASPECT = (0.95, 1.05)
SANITY_PP_FRAC = 0.10
STABILITY_F_FRAC = 0.005
STABILITY_C_PX = 5.0
GRID_COLS, GRID_ROWS = 8, 6
COVERAGE_MIN_FRAMES = 3
TILT_DEG = 25.0
RMS_GOOD, RMS_OK = 0.5, 1.0
COV_GOOD, COV_OK = 0.80, 0.60
TILT_GOOD, TILT_OK = 0.50, 0.20
LOW_DETECTION_FRAC = 0.05
SWEEP_STEP = 5
SWEEP_TRIALS = 3
SEED = 42

# guided capture
CAPTURE_GOAL = 40  # views needed before auto-finish (plus coverage + tilt goals)
CAPTURE_MAX = 80
CAPTURE_MIN = 15
CAPTURE_NOVELTY = 0.10  # pose-feature distance a new view must have from every saved one
CAPTURE_STILL_PX = 2.0  # mean corner motion per frame below which the board counts as still
CAPTURE_MIN_GAP_S = 0.3
CAPTURE_SCREEN_MIN = 12  # from this many views on, each new view is checked with a quick fit
LIVE_DETECT_WIDTH = 800
DETECT_VERSION = 2  # bump when corner detection changes, so saved detections are not reused

CLASSIC_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK
SB_FLAGS = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_ACCURACY
SUBPIX_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
CALIB_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)

# colours (reference data-viz palette); BGR versions for OpenCV drawing
C_BLUE, C_ORANGE, C_RED, C_GREEN = "#257de0", "#f47230", "#ec4647", "#008a17"
C_TEXT, C_TEXT2 = "#191919", "#666666"
BGR_GREEN, BGR_YELLOW, BGR_RED, BGR_BLUE = (23, 138, 0), (0, 166, 242), (71, 70, 236), (224, 125, 37)
BGR_WHITE, BGR_BLACK = (255, 255, 255), (0, 0, 0)


# --------------------------------------------------------------------------- small utilities
def _err(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _info(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class _Progress:
    """tqdm when installed, otherwise a quiet line every ~10%."""

    def __init__(self, total: Optional[int], desc: str, enabled: bool = True, unit: str = "frame"):
        self.n = 0
        self.total = total
        self.desc = desc
        self.enabled = enabled
        self._bar = None
        self._next = 0.1
        if enabled:
            try:
                from tqdm import tqdm  # type: ignore

                self._bar = tqdm(total=total, desc=desc, unit=unit, leave=False, file=sys.stderr)
            except ImportError:
                _info(f"{desc}...")

    def update(self, k: int = 1) -> None:
        self.n += k
        if self._bar is not None:
            self._bar.update(k)
        elif self.enabled and self.total:
            if self.n / self.total >= self._next:
                _info(f"  {self.desc}: {int(100 * self.n / self.total)}%")
                self._next += 0.1

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()


def _ordinal(n: int) -> str:
    if n == 1:
        return "every"
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"every {n}{suffix}"


def default_workers() -> int:
    return max(1, min(8, os.cpu_count() or 1))


# --------------------------------------------------------------------------- detection
@dataclasses.dataclass
class Detection:
    index: int  # frame position in the source
    frame_id: str
    timestamp: Optional[float]
    corners: np.ndarray  # (P, 2) float64, canonical order (first row points right)
    edge_width: Optional[float]  # board edge blur in px (lower is sharper); None if unknown


def make_object_points(cols: int, rows: int, square: float = 1.0) -> np.ndarray:
    """Board corner positions (P, 3) float64, row by row, in the board's own units."""
    obj = np.zeros((rows * cols, 3), np.float64)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square)
    return obj


def shortest_edge_px(c: np.ndarray, cols: int, rows: int) -> float:
    """Shortest distance between neighbouring corners (tilted boards have short squares)."""
    g = np.asarray(c, dtype=np.float64).reshape(rows, cols, 2)
    dx = np.linalg.norm(np.diff(g, axis=1), axis=2).ravel()
    dy = np.linalg.norm(np.diff(g, axis=0), axis=2).ravel()
    return float(np.min(np.concatenate([dx, dy])))


def subpix_window(edge_px: float) -> int:
    """Half-window for cornerSubPix: a third of the SHORTEST square edge, clamped to 2..11 px.

    Using the median edge instead lets the window reach the next corner on tilted boards;
    on the reference video that raised held-out error from 0.67 to 1.30 px.
    """
    return int(max(2, min(11, math.floor(edge_px / 3.0))))


def canonicalize_corners(c: np.ndarray, cols: int) -> np.ndarray:
    """Reverse the corner order if the first row points left, so features never flip sign."""
    v = c[cols - 1] - c[0]
    if abs(math.atan2(float(v[1]), float(v[0]))) > math.pi / 2:
        return c[::-1].copy()
    return c


def detect_board(gray: np.ndarray, cols: int, rows: int, detector: str = "classic") -> Optional[np.ndarray]:
    """Find the board's inner corners (P,2) float64, or None."""
    pattern = (cols, rows)
    if detector == "sb":
        ok, c = cv2.findChessboardCornersSB(gray, pattern, SB_FLAGS)
        if not ok or c is None:
            return None
        c = c.reshape(-1, 2).astype(np.float64)  # SB corners are already sub-pixel
    else:
        ok, c = cv2.findChessboardCorners(gray, pattern, CLASSIC_FLAGS)
        if not ok or c is None:
            # Retry on a downscaled copy (finds ~3% more boards, and every view `capture` saved).
            return detect_board_fast(gray, cols, rows) if gray.shape[1] > LIVE_DETECT_WIDTH else None
        win = subpix_window(shortest_edge_px(c.reshape(-1, 2), cols, rows))
        c = cv2.cornerSubPix(gray, c.astype(np.float32), (win, win), (-1, -1), SUBPIX_CRITERIA)
        c = c.reshape(-1, 2).astype(np.float64)
    return canonicalize_corners(c, cols)


def detect_board_fast(gray: np.ndarray, cols: int, rows: int, max_width: int = LIVE_DETECT_WIDTH) -> Optional[np.ndarray]:
    """Live-preview detector: find on a downscaled image, refine on the full image."""
    h, w = gray.shape[:2]
    s = min(1.0, max_width / float(w))
    small = cv2.resize(gray, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else gray
    ok, c = cv2.findChessboardCorners(small, (cols, rows), CLASSIC_FLAGS)
    if not ok or c is None:
        return None
    c = (c.reshape(-1, 2).astype(np.float64) + 0.5) / s - 0.5
    win = subpix_window(shortest_edge_px(c, cols, rows))
    c = cv2.cornerSubPix(gray, c.reshape(-1, 1, 2).astype(np.float32), (win, win), (-1, -1), SUBPIX_CRITERIA)
    return canonicalize_corners(c.reshape(-1, 2).astype(np.float64), cols)


def board_edge_width(gray: np.ndarray, cols: int, rows: int, corners: np.ndarray) -> Optional[float]:
    """Mean black-to-white edge width in px from cv2.estimateChessboardSharpness (lower = sharper)."""
    try:
        res = cv2.estimateChessboardSharpness(gray, (cols, rows), corners.reshape(-1, 1, 2).astype(np.float32))
        v = float(res[0][0])
    except (cv2.error, TypeError, IndexError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def _to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def detect_all_frames(
    source: cio.FrameSource,
    cols: int,
    rows: int,
    detector: str = "classic",
    workers: Optional[int] = None,
    progress: bool = True,
) -> Tuple[List[Detection], Dict[str, Any], Tuple[int, int]]:
    """Detect the board in every (strided) frame once, in parallel, with bounded memory."""
    workers = int(workers or default_workers())
    counts = {"frames_read": 0, "board_found": 0, "sharpness_failed": 0}
    image_size: Optional[Tuple[int, int]] = None
    dets: List[Detection] = []

    def work(frame: cio.Frame) -> Optional[Detection]:
        gray = _to_gray(frame.image)
        c = detect_board(gray, cols, rows, detector)
        if c is None:
            return None
        return Detection(frame.index, frame.frame_id, frame.timestamp, c, board_edge_width(gray, cols, rows, c))

    def collect(d: Optional[Detection]) -> None:
        if d is not None:
            dets.append(d)

    prev_threads = cv2.getNumThreads()
    if workers > 1:
        cv2.setNumThreads(1)  # one OpenCV thread per worker; avoids oversubscription
    bar = _Progress(source.estimated_reads, "Finding the board", progress)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            pending: collections.deque = collections.deque()
            for frame in source:
                h, w = frame.image.shape[:2]
                if image_size is None:
                    image_size = (w, h)
                elif (w, h) != image_size:
                    raise InputError(
                        f"Image size changed: {frame.frame_id} is {w}x{h} but earlier frames are "
                        f"{image_size[0]}x{image_size[1]}. Calibrate one camera at one resolution at a time."
                    )
                counts["frames_read"] += 1
                pending.append(ex.submit(work, frame))
                while len(pending) >= 4 * workers:
                    collect(pending.popleft().result())
                bar.update()
            while pending:
                collect(pending.popleft().result())
    finally:
        bar.close()
        cv2.setNumThreads(prev_threads)
    dets.sort(key=lambda d: d.index)
    counts["board_found"] = len(dets)
    counts["sharpness_failed"] = sum(1 for d in dets if d.edge_width is None)
    counts["unreadable"] = source.unreadable
    if image_size is None:
        raise InputError(f"No readable frames in {source.describe()}.")
    return dets, counts, image_size


COMMON_BOARD_SIZES = [
    (9, 6), (10, 7), (8, 6), (7, 5), (11, 8), (7, 6), (8, 5), (6, 4), (9, 7), (12, 9),
    (13, 9), (11, 7), (6, 5), (5, 4), (7, 4), (8, 7), (10, 6), (12, 8), (5, 3), (4, 3),
]


def suggest_board_size(
    source: cio.FrameSource, exclude: Tuple[int, int], n_frames: int = 10, budget_s: float = 45.0
) -> Optional[Tuple[int, int]]:
    """Try common inner-corner counts on a few frames; return the one that clearly matches."""
    sizes = list(COMMON_BOARD_SIZES)
    for c in range(3, 16):
        for r in range(3, min(c, 12) + 1):
            if (c, r) not in sizes:
                sizes.append((c, r))
    ex = {exclude, (exclude[1], exclude[0])}
    sizes = [s for s in sizes if s not in ex]
    total = source.total or 0
    if total <= 0:
        return None
    picks = sorted({int(round(x)) for x in np.linspace(0, total - 1, n_frames)})
    hits: collections.Counter = collections.Counter()
    t0 = time.monotonic()
    frames = source.read_frames(picks)
    for idx in picks:
        img = frames.get(idx)
        if img is None:
            continue
        gray = _to_gray(img)
        s = min(1.0, float(LIVE_DETECT_WIDTH) / gray.shape[1])
        if s < 1:
            gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        for size in sizes:
            ok, _ = cv2.findChessboardCorners(gray, size, CLASSIC_FLAGS)
            if ok:
                hits[size] += 1
        if time.monotonic() - t0 > budget_s:
            break
    if not hits:
        return None
    ranked = hits.most_common(2)
    best, n_best = ranked[0]
    n_second = ranked[1][1] if len(ranked) > 1 else 0
    if n_best >= 2 and n_best >= 2 * n_second:
        return best
    return None


# --------------------------------------------------------------------------- pose features, FPS, coverage
def pose_features(corners: np.ndarray, cols: int, rows: int, W: int, H: int) -> np.ndarray:
    """7-D descriptor at fixed scales: position, log size, two tilt ratios, roll as (cos 2t, sin 2t)."""
    c = np.asarray(corners, dtype=np.float64)
    tl, tr, bl, br = c[0], c[cols - 1], c[(rows - 1) * cols], c[-1]
    eps = 1e-6
    Lt = max(float(np.linalg.norm(tr - tl)), eps)
    Lb = max(float(np.linalg.norm(br - bl)), eps)
    Ll = max(float(np.linalg.norm(bl - tl)), eps)
    Lr = max(float(np.linalg.norm(br - tr)), eps)
    u, v = c.mean(axis=0)
    scale = math.sqrt(0.25 * (Lt + Lb) * (Ll + Lr)) / math.sqrt(W * H)
    th = math.atan2(float(tr[1] - tl[1]), float(tr[0] - tl[0]))
    return np.array(
        [u / W, v / H, math.log(max(scale, eps)), math.log(Lt / Lb), math.log(Ll / Lr),
         0.5 * math.cos(2 * th), 0.5 * math.sin(2 * th)],
        dtype=np.float64,
    )


def farthest_point_sample(
    F: np.ndarray, pool: Sequence[int], n: int, seed: Optional[int] = None, selected: Sequence[int] = ()
) -> List[int]:
    """Greedy farthest-point sampling over rows of F restricted to `pool`.

    With `selected`, picks `n` new items far from those (used for backfilling).
    """
    pool = list(pool)
    if n <= 0 or not pool:
        return []
    P = F[pool]
    chosen: List[int] = []
    if selected:
        S = F[list(selected)]
        dmin = np.min(np.linalg.norm(P[:, None, :] - S[None, :, :], axis=2), axis=1)
    else:
        j = pool.index(seed) if seed in pool else 0
        chosen.append(pool[j])
        dmin = np.linalg.norm(P - P[j], axis=1)
        dmin[j] = -1.0
    while len(chosen) < n:
        j = int(np.argmax(dmin))
        if dmin[j] < 0:
            break
        chosen.append(pool[j])
        dmin = np.minimum(dmin, np.linalg.norm(P - P[j], axis=1))
        dmin[j] = -1.0
    return chosen


def cell_frame_counts(corner_sets: Sequence[np.ndarray], W: int, H: int) -> np.ndarray:
    """(GRID_ROWS, GRID_COLS) number of frames that put at least one corner in each cell."""
    counts = np.zeros((GRID_ROWS, GRID_COLS), np.int64)
    for c in corner_sets:
        gx = np.clip((c[:, 0] / W * GRID_COLS).astype(int), 0, GRID_COLS - 1)
        gy = np.clip((c[:, 1] / H * GRID_ROWS).astype(int), 0, GRID_ROWS - 1)
        hit = np.zeros_like(counts, dtype=bool)
        hit[gy, gx] = True
        counts += hit
    return counts


def _cell_region(r: int, c: int) -> str:
    v = "top" if r < GRID_ROWS / 3 else ("bottom" if r >= 2 * GRID_ROWS / 3 else "middle")
    h = "left" if c < 3 else ("right" if c >= GRID_COLS - 3 else "center")
    if v == "middle" and h == "center":
        return "center"
    if v == "middle":
        return f"{h} side"
    return f"{v}-{h}"


_EDGE_REGIONS = {
    "top edge": {"top-left", "top-center", "top-right"},
    "bottom edge": {"bottom-left", "bottom-center", "bottom-right"},
    "left edge": {"top-left", "left side", "bottom-left"},
    "right edge": {"top-right", "right side", "bottom-right"},
}


def describe_sparse(sparse: np.ndarray) -> Optional[str]:
    """Plain English for under-covered grid cells, e.g. 'the top-left and the top-right of the image'."""
    if not sparse.any():
        return None
    if sparse.mean() > 0.5:
        return "most of the image"
    names: List[str] = []
    implied: set = set()
    edges = [
        ("top edge", (0, slice(None))),
        ("bottom edge", (GRID_ROWS - 1, slice(None))),
        ("left edge", (slice(None), 0)),
        ("right edge", (slice(None), GRID_COLS - 1)),
    ]
    for name, sl in edges:
        if sparse[sl].mean() >= 0.75:
            names.append(name)
            implied |= _EDGE_REGIONS[name]
    order = ["top-left", "top-center", "top-right", "left side", "center", "right side",
             "bottom-left", "bottom-center", "bottom-right"]
    regions = {_cell_region(int(r), int(c)) for r, c in zip(*np.nonzero(sparse))}
    names += [o for o in order if o in regions and o not in implied]
    if len(names) > 3:
        names = names[:3] + [f"{len(names) - 3} other area{'s' if len(names) > 4 else ''}"]
    names = [f"the {n}" if not n[0].isdigit() else n for n in names]
    text = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    return text + " of the image"


def view_angles(rvecs: Sequence[np.ndarray], tvecs: Sequence[np.ndarray], board_center: np.ndarray) -> np.ndarray:
    """Degrees between each board's normal and the line of sight to its center."""
    out = []
    for r, t in zip(rvecs, tvecs):
        R, _ = cv2.Rodrigues(np.asarray(r, dtype=np.float64).reshape(3, 1))
        c = R @ board_center + np.asarray(t, dtype=np.float64).reshape(3)
        n = R[:, 2]
        denom = float(np.linalg.norm(c)) or 1e-12
        out.append(math.degrees(math.acos(min(1.0, abs(float(n @ c)) / denom))))
    return np.asarray(out)


# --------------------------------------------------------------------------- solvers
@dataclasses.dataclass
class Fit:
    model: str
    K: np.ndarray
    D: np.ndarray
    rvecs: List[np.ndarray]
    tvecs: List[np.ndarray]
    rms: float  # exact global RMS over all corners: sqrt(mean(|u - u_hat|^2))
    opencv_rms: float  # what OpenCV returned (should match rms)
    per_image: np.ndarray  # per-frame RMS, aligned with `used`
    used: List[int]  # dataset positions in the solve
    ill_conditioned: List[int]  # positions removed by fisheye CHECK_COND recovery
    notes: List[str]


class Dataset:
    """Detections plus everything the solvers need, addressed by integer position."""

    def __init__(self, dets: List[Detection], cols: int, rows: int, square: Optional[float], image_size: Tuple[int, int]):
        self.dets = dets
        self.cols, self.rows = cols, rows
        self.square = float(square) if square else 1.0
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.obj = make_object_points(cols, rows, self.square)
        W, H = self.image_size
        self.F = (
            np.stack([pose_features(d.corners, cols, rows, W, H) for d in dets]) if dets else np.zeros((0, 7))
        )
        self.edge = np.array([d.edge_width if d.edge_width is not None else np.inf for d in dets], dtype=np.float64)

    def corners(self, i: int) -> np.ndarray:
        return self.dets[i].corners

    def sharpest(self, pool: Sequence[int]) -> int:
        pool = list(pool)
        return pool[int(np.argmin(self.edge[pool]))] if pool else -1

    @property
    def board_center(self) -> np.ndarray:
        return np.array([(self.cols - 1) / 2.0 * self.square, (self.rows - 1) / 2.0 * self.square, 0.0])


PLUMB_BOB_NO_TANGENTIAL = cu.NOTAN  # internal candidate: p1 = p2 = 0


def saved_model(model: str) -> str:
    """The ROS distortion_model a candidate is written as."""
    return "plumb_bob" if model == PLUMB_BOB_NO_TANGENTIAL else model


def model_label(model: str) -> str:
    if model == PLUMB_BOB_NO_TANGENTIAL:
        return "plumb_bob, tangential off"
    return model


def _cv_fisheye_calibrate(*args: Any, **kwargs: Any) -> Any:
    """Indirection so tests can simulate OpenCV failures."""
    return cv2.fisheye.calibrate(*args, **kwargs)


def _fisheye_flags(check_cond: bool) -> int:
    f = cio.get_calib_flag("CALIB_RECOMPUTE_EXTRINSIC") | cio.get_calib_flag("CALIB_FIX_SKEW")
    if check_cond:
        f |= cio.get_calib_flag("CALIB_CHECK_COND")
    return f


def _solve(model: str, ds: Dataset, used: Sequence[int], check_cond: bool = True) -> Tuple[float, np.ndarray, np.ndarray, list, list]:
    n = len(used)
    if model in ("plumb_bob", PLUMB_BOB_NO_TANGENTIAL, "rational_polynomial"):
        flags = {"rational_polynomial": cv2.CALIB_RATIONAL_MODEL,
                 PLUMB_BOB_NO_TANGENTIAL: cv2.CALIB_ZERO_TANGENT_DIST}.get(model, 0)
        op = [ds.obj.astype(np.float32)] * n
        ip = [ds.corners(i).reshape(-1, 1, 2).astype(np.float32) for i in used]
        rms, K, D, rv, tv = cv2.calibrateCamera(op, ip, ds.image_size, None, None, flags=flags, criteria=CALIB_CRITERIA)
        return float(rms), np.asarray(K, np.float64), np.asarray(D, np.float64).reshape(1, -1), list(rv), list(tv)
    op = [ds.obj.reshape(1, -1, 3).astype(np.float64)] * n
    ip = [ds.corners(i).reshape(1, -1, 2).astype(np.float64) for i in used]
    rms, K, D, rv, tv = _cv_fisheye_calibrate(
        op, ip, ds.image_size, np.zeros((3, 3)), np.zeros((4, 1)),
        flags=_fisheye_flags(check_cond), criteria=CALIB_CRITERIA,
    )
    return float(rms), np.asarray(K, np.float64), np.asarray(D, np.float64).reshape(4, 1), list(rv), list(tv)


def project_points(model: str, obj: np.ndarray, rvec: Any, tvec: Any, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    if model == "equidistant":
        p, _ = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3).astype(np.float64), rvec, tvec, K, D)
    else:
        p, _ = cv2.projectPoints(obj.astype(np.float64), rvec, tvec, K, D)
    return np.asarray(p, dtype=np.float64).reshape(-1, 2)


def squared_errors(model: str, ds: Dataset, used: Sequence[int], K: np.ndarray, D: np.ndarray, rvecs: list, tvecs: list) -> List[np.ndarray]:
    out = []
    for i, r, t in zip(used, rvecs, tvecs):
        d = project_points(model, ds.obj, r, t, K, D) - ds.corners(i)
        out.append(np.sum(d * d, axis=1))
    return out


def _make_fit(model: str, ds: Dataset, used: List[int], solved: tuple, ill: List[int], notes: List[str]) -> Fit:
    ocv_rms, K, D, rv, tv = solved
    sq = squared_errors(model, ds, used, K, D, rv, tv)
    per = np.array([math.sqrt(float(np.mean(s))) for s in sq])
    allsq = np.concatenate(sq) if sq else np.zeros(1)
    return Fit(model, K, D, rv, tv, math.sqrt(float(np.mean(allsq))), ocv_rms, per, list(used), list(ill), list(notes))


def fit_model(model: str, ds: Dataset, positions: Sequence[int]) -> Fit:
    """One solve. For equidistant, recovers from CALIB_CHECK_COND failures (R8)."""
    used = list(positions)
    if len(used) < 3:
        raise CalibrationFailed(f"Need at least 3 views to solve, have {len(used)}.")
    if model != "equidistant":
        return _make_fit(model, ds, used, _solve(model, ds, used), [], [])
    ill: List[int] = []
    notes: List[str] = []
    for _attempt in range(CHECK_COND_MAX_RETRIES + 1):
        try:
            return _make_fit(model, ds, used, _solve(model, ds, used, check_cond=True), ill, notes)
        except cv2.error as e:
            m = re.search(r"input array (\d+)", str(e))
            k = int(m.group(1)) if m else -1
            if 0 <= k < len(used) and len(used) > MIN_TRAIN:
                bad = used.pop(k)
                ill.append(bad)
                notes.append(f"dropped ill-conditioned view {ds.dets[bad].frame_id}")
                continue
            break
    # Fallback: solve without CHECK_COND, prune the worst views, then try CHECK_COND again.
    solved = _solve(model, ds, used, check_cond=False)
    tmp = _make_fit(model, ds, used, solved, ill, notes)
    thr = max(OUTLIER_MIN_PX, OUTLIER_MEDIAN_MULT * float(np.median(tmp.per_image)))
    cap = max(1, int(math.floor(OUTLIER_MAX_DROP_FRAC * len(used))))
    cap = min(cap, max(0, len(used) - MIN_TRAIN))
    worst = [j for j in np.argsort(-tmp.per_image) if tmp.per_image[j] > thr][:cap]
    if not worst:
        tmp.notes.append("solved without the fisheye conditioning check")
        return tmp
    for j in sorted(worst, reverse=True):
        ill.append(used.pop(int(j)))
    notes.append(f"CHECK_COND failed; dropped {len(worst)} high-error view(s)")
    try:
        return _make_fit(model, ds, used, _solve(model, ds, used, check_cond=True), ill, notes)
    except cv2.error:
        notes.append("solved without the fisheye conditioning check")
        return _make_fit(model, ds, used, _solve(model, ds, used, check_cond=False), ill, notes)


@dataclasses.dataclass
class SelectedFit:
    fit: Fit
    selected: List[int]
    pruned: List[int]
    coverage_lost: Optional[str]


def occupied_cells(ds: Dataset, positions: Sequence[int]) -> np.ndarray:
    W, H = ds.image_size
    return cell_frame_counts([ds.corners(i) for i in positions], W, H) > 0


def fit_with_pruning(model: str, ds: Dataset, pool: Sequence[int], max_frames: int,
                     seed: Optional[int] = None) -> SelectedFit:
    """FPS-select up to max_frames views, solve, gently prune outliers, backfill (R7)."""
    pool = list(pool)
    sel = farthest_point_sample(ds.F, pool, max_frames, seed=ds.sharpest(pool) if seed is None else seed)
    fit = fit_model(model, ds, sel)
    pruned = list(fit.ill_conditioned)
    sel = list(fit.used)
    cells_before = occupied_cells(ds, sel)
    for _pass in range(OUTLIER_MAX_PASSES):
        cap = max(1, int(math.floor(OUTLIER_MAX_DROP_FRAC * len(sel))))
        dropped = 0
        while dropped < cap and len(sel) > MIN_TRAIN:
            e = fit.per_image
            thr = max(OUTLIER_MIN_PX, OUTLIER_MEDIAN_MULT * float(np.median(e)))
            j = int(np.argmax(e))
            if e[j] <= thr:
                break
            trial = sel[:j] + sel[j + 1:]
            try:
                new_fit = fit_model(model, ds, trial)
            except (cv2.error, np.linalg.LinAlgError, CalibrationFailed):
                break  # keep the last good fit
            pruned.append(sel[j])
            fit = new_fit
            pruned += [p for p in fit.ill_conditioned if p not in pruned]
            sel = list(fit.used)
            dropped += 1
        if dropped == 0:
            break
        if _pass == OUTLIER_MAX_PASSES - 1:
            break  # no backfill after the last check, so every frame kept has been checked
        taken = set(sel) | set(pruned)
        remaining = [p for p in pool if p not in taken]
        need = max_frames - len(sel)
        if remaining and need > 0:
            extra = farthest_point_sample(ds.F, remaining, need, selected=sel)
            if extra:
                try:
                    new_fit = fit_model(model, ds, sel + extra)
                except (cv2.error, np.linalg.LinAlgError, CalibrationFailed):
                    break
                fit = new_fit
                pruned += [p for p in fit.ill_conditioned if p not in pruned]
                sel = list(fit.used)
    lost_mask = cells_before & ~occupied_cells(ds, sel)
    return SelectedFit(fit, sel, pruned, describe_sparse(lost_mask) if lost_mask.any() else None)


def _refine_pose_pixels(model: str, obj: np.ndarray, corners: np.ndarray, K: np.ndarray, D: np.ndarray,
                        r: np.ndarray, t: np.ndarray, iters: int = 20) -> Tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on pixel reprojection error (what validation measures), numeric Jacobian."""
    x = np.concatenate([np.asarray(r, np.float64).ravel(), np.asarray(t, np.float64).ravel()])

    def resid(v: np.ndarray) -> np.ndarray:
        return (project_points(model, obj, v[:3], v[3:], K, D) - corners).ravel()

    e = resid(x)
    cost = float(e @ e)
    lam = 1e-3
    for _ in range(iters):
        J = np.empty((e.size, 6))
        for k in range(6):
            h = 1e-6 * max(1.0, abs(x[k]))
            xp = x.copy()
            xp[k] += h
            J[:, k] = (resid(xp) - e) / h
        A, g = J.T @ J, J.T @ e
        improved = False
        while lam < 1e8:
            try:
                dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            except np.linalg.LinAlgError:
                break
            en = resid(x + dx)
            cn = float(en @ en)
            if math.isfinite(cn) and cn < cost:
                x, e, cost, improved = x + dx, en, cn, True
                lam = max(lam / 10.0, 1e-9)
                break
            lam *= 10.0
        if not improved or float(np.linalg.norm(dx)) < 1e-10:
            break
    return x[:3].reshape(3, 1), x[3:].reshape(3, 1)


def solve_pose(model: str, ds: Dataset, corners: np.ndarray, K: np.ndarray, D: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Board pose for a held-out frame with K, D fixed (IPPE start, then refined on pixel error)."""
    obj = ds.obj
    try:
        if model == "equidistant":
            calib = CalibrationResult("v", ds.image_size[0], ds.image_size[1], model, K, D.reshape(4, 1))
            und = cio.undistort_normalized(corners, calib)  # tight convergence criteria
            if not np.all(np.isfinite(und)):
                return None
            I, z = np.eye(3), np.zeros((1, 5))
            ok, r, t = cv2.solvePnP(obj, und, I, z, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                return None
            r, t = cv2.solvePnPRefineLM(obj, und, I, z, r, t)
            r, t = _refine_pose_pixels(model, obj, corners.astype(np.float64), K, D, r, t)
        else:
            ok, r, t = cv2.solvePnP(obj, corners.astype(np.float64), K, D, flags=cv2.SOLVEPNP_IPPE)
            if not ok:
                return None
            r, t = cv2.solvePnPRefineLM(obj, corners.astype(np.float64), K, D, r, t)
    except cv2.error:
        return None
    return r, t


@dataclasses.dataclass
class Validation:
    rms: float  # graded number: RMS over held-out views, outlier views left out (same rule as training)
    rms_all: float  # RMS over every held-out view that could be posed
    typical: float  # median per-view RMS
    n_used: int
    n_posed: int
    n_total: int
    left_out: List[Tuple[str, float]]  # (frame_id, per-view RMS) of held-out views not counted
    # per-corner residuals (detected - projected) of every posed view, and which views were left out
    residuals: Dict[int, np.ndarray] = dataclasses.field(default_factory=dict)
    left_out_positions: List[int] = dataclasses.field(default_factory=list)


def robust_validation(model: str, ds: Dataset, positions: Sequence[int], K: np.ndarray, D: np.ndarray) -> Optional[Validation]:
    """Held-out error that one bad view cannot dominate.

    Views failing the training outlier rule (above max(1 px, 3 x median)) are left out, at most 10%
    of them, worst first, and listed so the summary can say so.
    """
    errs = []  # (position, squared errors per corner, detected - projected)
    for i in positions:
        pose = solve_pose(model, ds, ds.corners(i), K, D)
        if pose is None:
            continue
        d = project_points(model, ds.obj, pose[0], pose[1], K, D) - ds.corners(i)
        e = np.sum(d * d, axis=1)
        if np.all(np.isfinite(e)):
            errs.append((i, e, -d))
    if not errs:
        return None
    per = np.array([math.sqrt(float(np.mean(e))) for _, e, _ in errs])
    thr = max(OUTLIER_MIN_PX, OUTLIER_MEDIAN_MULT * float(np.median(per)))
    cap = max(1, int(math.floor(OUTLIER_MAX_DROP_FRAC * len(errs))))
    drop = [j for j in np.argsort(-per) if per[j] > thr][:cap]
    keep = [j for j in range(len(errs)) if j not in set(drop)]
    rms_of = lambda idx: math.sqrt(float(np.mean(np.concatenate([errs[j][1] for j in idx]))))  # noqa: E731
    return Validation(
        rms=rms_of(keep), rms_all=rms_of(range(len(errs))), typical=float(np.median(per)),
        n_used=len(keep), n_posed=len(errs), n_total=len(list(positions)),
        left_out=[(ds.dets[errs[j][0]].frame_id, float(per[j])) for j in sorted(drop, key=lambda j: -per[j])],
        residuals={i: r for i, _e, r in errs},
        left_out_positions=[errs[j][0] for j in drop],
    )


def validation_rms(model: str, ds: Dataset, positions: Sequence[int], K: np.ndarray, D: np.ndarray) -> Tuple[Optional[float], int]:
    """RMS over all held-out corners, with each held-out board's pose estimated from K, D."""
    sq = []
    for i in positions:
        pose = solve_pose(model, ds, ds.corners(i), K, D)
        if pose is None:
            continue
        p = project_points(model, ds.obj, pose[0], pose[1], K, D)
        d = p - ds.corners(i)
        e = np.sum(d * d, axis=1)
        if np.all(np.isfinite(e)):
            sq.append(e)
    if not sq:
        return None, 0
    return math.sqrt(float(np.mean(np.concatenate(sq)))), len(sq)


def sanity_problems(K: np.ndarray, D: np.ndarray, W: int, H: int) -> List[str]:
    if not (np.all(np.isfinite(K)) and np.all(np.isfinite(D))):
        return ["the solver returned invalid numbers"]
    p = []
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    if fx <= 0 or fy <= 0:
        return ["negative focal length"]
    if not (SANITY_ASPECT[0] <= fx / fy <= SANITY_ASPECT[1]):
        p.append(f"fx/fy = {fx / fy:.3f} (expected {SANITY_ASPECT[0]}-{SANITY_ASPECT[1]})")
    if abs(cx - W / 2) > SANITY_PP_FRAC * W:
        p.append(f"principal point x = {cx:.0f} px is far from the image center ({W / 2:.0f})")
    if abs(cy - H / 2) > SANITY_PP_FRAC * H:
        p.append(f"principal point y = {cy:.0f} px is far from the image center ({H / 2:.0f})")
    return p


# --------------------------------------------------------------------------- held-out split (R1)
@dataclasses.dataclass
class Split:
    train: List[int]
    val: List[int]
    guard: List[int]
    method: str  # "time", "random" or "none"
    note: Optional[str]


def split_train_val(pool: Sequence[int], timestamps: Sequence[Optional[float]], ordered: bool) -> Split:
    """Hold out every 5th 2-second chunk and drop training frames within 0.5 s of it."""
    pool = list(pool)
    n = len(pool)
    if n < MIN_FRAMES_FOR_VALIDATION:
        return Split(pool, [], [], "none", f"only {n} sharp boards, so none were held out for checking (need {MIN_FRAMES_FOR_VALIDATION})")
    need_val = max(5, int(math.ceil(0.15 * n)))
    ts = [timestamps[i] for i in pool]
    if ordered and all(t is not None for t in ts):
        t = np.asarray(ts, dtype=np.float64)
        chunk = np.floor((t - t.min()) / VAL_CHUNK_S).astype(np.int64)
        for off in VAL_OFFSETS:
            vmask = (chunk % VAL_EVERY) == off
            if vmask.sum() < need_val:
                continue
            vt = np.sort(t[vmask])
            k = np.searchsorted(vt, t)
            left = vt[np.clip(k - 1, 0, len(vt) - 1)]
            right = vt[np.clip(k, 0, len(vt) - 1)]
            near = np.minimum(np.abs(t - left), np.abs(t - right))
            gmask = (~vmask) & (near <= VAL_GUARD_S)
            tmask = (~vmask) & (~gmask)
            if tmask.sum() < MIN_TRAIN:
                continue
            pick = lambda m: [pool[i] for i in np.nonzero(m)[0]]  # noqa: E731
            return Split(pick(tmask), pick(vmask), pick(gmask), "time", None)
        note = ("the recording is too short to hold out whole 2-second chunks, so a random 20% was held out; "
                "neighbouring frames look alike, so the held-out RMS may be slightly optimistic")
        return _random_split(pool, need_val, note)
    return _random_split(pool, need_val, "frames have no time order, so a random 20% was held out")


def _random_split(pool: List[int], need_val: int, note: str) -> Split:
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(pool))
    nv = max(need_val, int(round(RANDOM_VAL_FRAC * len(pool))))
    val = sorted(pool[i] for i in perm[:nv])
    train = sorted(pool[i] for i in perm[nv:])
    return Split(train, val, [], "random", note)


# --------------------------------------------------------------------------- calibration pipeline
@dataclasses.dataclass
class Candidate:
    model: str
    sf: Optional[SelectedFit]
    val: Optional[Validation]
    problems: List[str]

    @property
    def val_rms(self) -> Optional[float]:
        return self.val.rms if self.val is not None else None

    @property
    def ok(self) -> bool:
        return self.sf is not None and not self.problems

    @property
    def score(self) -> float:
        if self.val_rms is not None:
            return self.val_rms
        return self.sf.fit.rms if self.sf else float("inf")


def evaluate_candidate(model: str, ds: Dataset, split: Split, max_frames: int) -> Candidate:
    try:
        sf = fit_with_pruning(model, ds, split.train, max_frames)
    except (cv2.error, np.linalg.LinAlgError, CalibrationFailed) as e:
        msg = str(e).strip().splitlines()[-1] if str(e).strip() else type(e).__name__
        return Candidate(model, None, None, [f"solver failed ({msg[:120]})"])
    val = robust_validation(model, ds, split.val, sf.fit.K, sf.fit.D) if split.val else None
    problems = sanity_problems(sf.fit.K, sf.fit.D, *ds.image_size)
    if split.val and val is None:
        problems.append("could not be checked against the held-out frames")
    return Candidate(model, sf, val, problems)


def choose_model(requested: str, ds: Dataset, split: Split, max_frames: int, log: Callable[[str], None] = _info) -> Tuple[Candidate, str, Dict[str, Candidate]]:
    """Fit the candidate model(s) and pick one. Returns (winner, reason, all candidates)."""
    models = [PLUMB_BOB_NO_TANGENTIAL, "plumb_bob", "equidistant"] if requested == "auto" else [requested]
    cands: Dict[str, Candidate] = {}
    for m in models:
        log(f"Fitting the {model_label(m)} lens model...")
        cands[m] = evaluate_candidate(m, ds, split, max_frames)
    if requested != "auto":
        c = cands[requested]
        if c.sf is None:
            raise CalibrationFailed(f"The {requested} model could not be fitted: {'; '.join(c.problems)}.")
        return c, "set by you", cands
    pb0, pb, eq = cands[PLUMB_BOB_NO_TANGENTIAL], cands["plumb_bob"], cands["equidistant"]
    what = "held-out" if split.val else "training"
    # 1. Pinhole: keep tangential distortion only if the data clearly supports it.
    if pb0.ok and pb.ok:
        if pb.score <= AUTO_TANGENTIAL_GAIN * pb0.score:
            pin, tan_why = pb, f"tangential terms lowered {what} RMS by {100.0 * (1 - pb.score / pb0.score):.1f}%"
        else:
            pin, tan_why = pb0, "tangential terms did not help"
    elif pb.ok or pb0.ok:
        pin, tan_why = (pb, "") if pb.ok else (pb0, "")
    else:
        pin, tan_why = None, ""
    tail = f"; {tan_why}" if tan_why else ""
    # 2. Fisheye only if it is clearly better than the pinhole choice.
    if pin is not None and eq.ok:
        if eq.score <= AUTO_FISHEYE_GAIN * pin.score:
            gain = 100.0 * (1 - eq.score / pin.score)
            return eq, f"auto: {gain:.1f}% lower {what} RMS than plumb_bob", cands
        worse = 100.0 * (eq.score / pin.score - 1)
        if abs(worse) < 0.5:
            return pin, f"auto: fisheye model no better{tail}", cands
        if worse > 0:
            return pin, f"auto: equidistant was {worse:.1f}% worse{tail}", cands
        return pin, f"auto: equidistant only {-worse:.1f}% better{tail}", cands
    if pin is not None:
        return pin, f"auto: equidistant rejected ({'; '.join(eq.problems)}){tail}", cands
    if eq.ok:
        return eq, f"auto: plumb_bob rejected ({'; '.join(pb.problems)})", cands
    detail = "; ".join(f"{c.model}: {', '.join(c.problems)}" for c in (pb, eq))
    raise CalibrationFailed(
        "Neither lens model gave a believable result (" + detail + "). "
        "Usually the views are too similar: capture again with the board tilted 30-50 degrees "
        "and moved into every corner of the image."
    )


def _grade(value: Optional[float], good: float, ok: float, higher_is_better: bool) -> str:
    if value is None or not math.isfinite(value):
        return "N/A"
    if higher_is_better:
        return "GOOD" if value >= good else ("OK" if value >= ok else "POOR")
    return "GOOD" if value < good else ("OK" if value <= ok else "POOR")


@dataclasses.dataclass
class RunOutcome:
    result: CalibrationResult
    run_dir: Path
    yaml_path: Path
    latest_path: Path
    summary: str
    rms_grade: str
    coverage_grade: str
    tilt_grade: str
    stable: Optional[bool]


def _source_label(path: Path) -> str:
    try:
        return os.path.relpath(path, Path.cwd())
    except ValueError:
        return str(path)


def _make_run_dir(output_dir: str, camera_name: str, suffix: str = "") -> Path:
    base = Path(output_dir) / camera_name
    stamp = cio.run_stamp() + suffix
    d = base / stamp
    k = 2
    while d.exists():
        d = base / f"{stamp}_{k}"
        k += 1
    d.mkdir(parents=True)
    return d


def load_or_detect(cfg: Dict[str, Any], source: cio.FrameSource, use_cache: bool, progress: bool = True) -> Tuple[List[Detection], Dict[str, Any], Tuple[int, int], Optional[Path], Dict[str, Any]]:
    """Detections for this source/board/detector/stride: from cache when they match, else detected."""
    b, a = cfg["board"], cfg["advanced"]
    key_src = {
        "source": source.fingerprint(),
        "cols": b["cols"],
        "rows": b["rows"],
        "detector": a["detector"],
        "stride": source.stride,
        "opencv": cio.opencv_version(),
        "detect_version": DETECT_VERSION,
    }
    if a.get("fps"):
        key_src["fps"] = a["fps"]  # frame times are stored with the detections
    cache_key = json.dumps(key_src, sort_keys=True)
    if use_cache:
        hit = cio.find_cached_detections(cfg["output_dir"], cache_key)
        if hit is not None:
            arrays, meta = cio.load_detections(hit)
            dets = []
            for k in range(len(arrays["frame_index"])):
                ts = float(arrays["timestamp"][k])
                ew = float(arrays["edge_width"][k])
                dets.append(Detection(
                    int(arrays["frame_index"][k]), str(arrays["frame_id"][k]),
                    ts if math.isfinite(ts) else None,
                    np.asarray(arrays["corners"][k], dtype=np.float64),
                    ew if math.isfinite(ew) else None,
                ))
            _info(f"Using saved board detections from {hit} (delete it or pass --no-cache to re-scan).")
            return dets, meta["counts"], tuple(meta["image_size"]), hit, {"cache_key": cache_key}
    dets, counts, size = detect_all_frames(source, b["cols"], b["rows"], a["detector"], a["workers"], progress)
    return dets, counts, size, None, {"cache_key": cache_key}


def _save_cache(path: Path, dets: List[Detection], counts: Dict[str, Any], size: Tuple[int, int], cache_key: str, source: cio.FrameSource) -> None:
    P = dets[0].corners.shape[0] if dets else 0
    arrays = {
        "frame_index": np.array([d.index for d in dets], dtype=np.int64),
        "frame_id": np.array([d.frame_id for d in dets], dtype=str) if dets else np.array([], dtype=str),
        "timestamp": np.array([np.nan if d.timestamp is None else d.timestamp for d in dets], dtype=np.float64),
        "corners": np.stack([d.corners for d in dets]) if dets else np.zeros((0, P, 2)),
        "edge_width": np.array([np.nan if d.edge_width is None else d.edge_width for d in dets], dtype=np.float64),
    }
    meta = {
        "cache_key": cache_key,
        "counts": counts,
        "image_size": list(size),
        "source": str(source.path),
        "ordered": bool(source.ordered),
        "created": cio.now_iso(),
    }
    cio.save_detections(path, arrays, meta)


def estimate_uncertainty(cfg: Dict[str, Any], ds: Dataset, model: str, final: SelectedFit, winner: Candidate,
                         calib: CalibrationResult, progress: bool = True) -> cu.UncertaintyReport:
    """Covariance of the saved intrinsics, residual statistics and angle accuracy (see calib_uncertainty)."""
    a = cfg["advanced"]
    fit = final.fit
    W, H = ds.image_size
    corners = [ds.corners(i) for i in final.selected]
    lay = cu.ParamLayout.for_model(model, fit.D)
    notes: List[str] = []
    analytic = cu.analytic_covariance(model, ds.obj, corners, fit.K, fit.D, fit.rvecs, fit.tvecs)
    if analytic is None:
        notes.append("The analytic covariance could not be computed (the views do not pin every parameter down).")
    boot = None
    groups, unit = cu.time_groups([ds.dets[i].timestamp for i in final.selected], VAL_CHUNK_S)
    n_boot = int(a["bootstrap_resamples"])
    if n_boot > 0:
        bar = _Progress(n_boot, "Estimating uncertainty", progress, unit="refit")
        try:
            boot, why = cu.bootstrap_covariance(model, ds.obj, corners, ds.image_size, fit.K, fit.D, groups, n_boot,
                                                seed=SEED, workers=a["workers"] or default_workers(),
                                                on_done=bar.update)
        finally:
            bar.close()
        if why:
            notes.append(why[0].upper() + why[1:] + ".")

    final_res = cu.ResidualSet(
        "final_fit", [ds.dets[i].frame_id for i in final.selected], corners,
        [ds.corners(i) - project_points(model, ds.obj, r, t, fit.K, fit.D) for i, r, t in zip(final.selected, fit.rvecs, fit.tvecs)],
        [False] * len(final.selected),
    )
    sets = [final_res]
    v = winner.val
    if v is not None and v.residuals:
        pos = list(v.residuals)
        sets.append(cu.ResidualSet("held_out", [ds.dets[i].frame_id for i in pos], [ds.corners(i) for i in pos],
                                   [v.residuals[i] for i in pos], [i in set(v.left_out_positions) for i in pos]))
    cx, cy = float(fit.K[0, 2]), float(fit.K[1, 2])
    r_max = max(math.hypot(x - cx, y - cy) for x in (0.0, W - 1.0) for y in (0.0, H - 1.0))
    stats = {s.name: cu.residual_stats(s, (cx, cy), r_max) for s in sets}
    if stats.get("held_out"):
        sig_uv = (stats["held_out"]["rms_du"], stats["held_out"]["rms_dv"])
        sig_from = "held-out corner residuals, RMS per axis"
    elif analytic is not None:
        sig_uv = (analytic["pixel_sigma"], analytic["pixel_sigma"])
        sig_from = "final-fit residuals, corrected for the fitted parameters (no views were held out)"
    else:
        sig_uv = (stats["final_fit"]["rms_du"], stats["final_fit"]["rms_dv"])
        sig_from = "final-fit residuals (no views were held out; optimistic)"
    cov = boot["cov"] if boot is not None else (analytic["cov"] if analytic is not None else None)
    angles = cu.angle_uncertainty(calib, lay, cov, sig_uv) if cov is not None else None
    rep = cu.UncertaintyReport(calib, model, lay, lay.pack(fit.K, fit.D), analytic, boot, unit, notes, sets, stats,
                               sig_uv, sig_from, angles)
    ratio_note = cu.compute_ratio_note(rep)
    if ratio_note:
        rep.notes.append(ratio_note)
    return rep


def write_uncertainty_files(rep: cu.UncertaintyReport, run_dir: Path, make_plot: bool,
                            mat_extra: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """Writes the CSV, MATLAB and plot files. Returns (file names written, notes)."""
    files: List[str] = []
    notes: List[str] = []
    rep.write_intrinsics_csv(run_dir / cu.FILES["intrinsics"])
    files.append(cu.FILES["intrinsics"])
    if rep.angles is not None:
        rep.write_angles_csv(run_dir / cu.FILES["angles"])
        files.append(cu.FILES["angles"])
    rep.write_residuals_csv(run_dir / cu.FILES["residuals"])
    files.append(cu.FILES["residuals"])
    mat_note = rep.write_mat(run_dir / cu.FILES["mat"], mat_extra)
    if mat_note:
        notes.append(mat_note)
    else:
        files.append(cu.FILES["mat"])
    if make_plot and rep.angles is not None:
        try:
            rep.plot(run_dir / cu.FILES["plot"], _pyplot(), text=C_TEXT, text2=C_TEXT2, accent=C_BLUE)
            files.append(cu.FILES["plot"])
        except Exception as e:  # a nice-to-have; never fail the run for it
            _err(f"Note: could not draw {cu.FILES['plot']} ({type(e).__name__}: {e}).")
    return files, notes


def run_calibration(
    cfg: Dict[str, Any],
    source_path: os.PathLike,
    use_cache: bool = True,
    make_report: bool = True,
    progress: bool = True,
) -> RunOutcome:
    """The whole `calibrate` command. Never writes outside cfg['output_dir']."""
    b, a = cfg["board"], cfg["advanced"]
    cols, rows = b["cols"], b["rows"]
    source = cio.FrameSource(source_path, a["frame_stride"], a["fps"])
    dets, counts, image_size, cache_hit, cache_info = load_or_detect(cfg, source, use_cache, progress)
    run_dir = _make_run_dir(cfg["output_dir"], cfg["camera_name"])
    _save_cache(run_dir / cio.CACHE_FILE, dets, counts, image_size, cache_info["cache_key"], source)
    W, H = image_size

    read, found = int(counts["frames_read"]), len(dets)
    if found == 0:
        _info(f"No {cols}x{rows} board found in {read} frames. Checking whether the board has a different size...")
        guess = suggest_board_size(source, (cols, rows))
        hint = (
            f"It looks like a {guess[0]}x{guess[1]} board: rerun with --board {guess[0]}x{guess[1]}."
            if guess
            else "Check that the whole board is visible and that --board counts INNER corners (squares minus 1 each way)."
        )
        msg = f"No {cols}x{rows} board found in {read} frames. {hint}"
        (run_dir / "summary.txt").write_text(msg + "\n", encoding="utf-8")
        raise CalibrationFailed(msg)

    max_edge = a["max_edge_width_px"]
    sharp = [i for i, d in enumerate(dets) if max_edge is None or d.edge_width is None or d.edge_width <= max_edge]
    n_blurry = found - len(sharp)
    if len(sharp) < MIN_BOARDS:
        if found < MIN_BOARDS:
            msg = (f"Only {found} usable boards found (need at least {MIN_BOARDS}). "
                   "Capture more views: python camcal.py capture")
        else:
            msg = (f"Only {len(sharp)} of {found} boards are sharp enough (edge width <= {max_edge} px). "
                   "Add light and hold the board still, or relax the limit with --max-edge-width 6.")
        (run_dir / "summary.txt").write_text(msg + "\n", encoding="utf-8")
        raise CalibrationFailed(msg)

    ds = Dataset(dets, cols, rows, b["square_size_m"], image_size)
    split = split_train_val(sharp, [d.timestamp for d in dets], source.ordered)
    max_frames = a["max_frames"]
    winner, reason, cands = choose_model(cfg["model"], ds, split, max_frames)
    model = winner.model

    final_note = None
    final = winner.sf
    if split.val:
        final_pool = [p for p in sharp if p not in set(winner.sf.pruned)]
        _info("Final fit on all sharp boards...")
        try:
            refit = fit_with_pruning(model, ds, final_pool, max_frames)
            bad = sanity_problems(refit.fit.K, refit.fit.D, W, H)
            if bad and not sanity_problems(winner.sf.fit.K, winner.sf.fit.D, W, H):
                final_note = ("The final refit was not believable (" + "; ".join(bad) + "); "
                              "saved the validated training fit instead.")
            else:
                final = refit
        except (cv2.error, np.linalg.LinAlgError, CalibrationFailed) as e:
            final_note = f"The final refit failed ({type(e).__name__}); saved the validated training fit instead."
    fit = final.fit

    # ---------------- diagnostics
    corner_sets = [ds.corners(i) for i in final.selected]
    cell_counts = cell_frame_counts(corner_sets, W, H)
    coverage = float(np.mean(cell_counts >= COVERAGE_MIN_FRAMES))
    sparse_desc = describe_sparse(cell_counts < COVERAGE_MIN_FRAMES)
    empty_desc = describe_sparse(cell_counts == 0)
    thin_desc = describe_sparse((cell_counts > 0) & (cell_counts < COVERAGE_MIN_FRAMES))
    dropped_views = [p for p in dict.fromkeys(winner.sf.pruned + final.pruned) if p not in set(final.selected)]
    coverage_before = coverage
    if dropped_views:
        before = cell_frame_counts(corner_sets + [ds.corners(i) for i in dropped_views], W, H)
        coverage_before = float(np.mean(before >= COVERAGE_MIN_FRAMES))
    angles = view_angles(fit.rvecs, fit.tvecs, ds.board_center)
    tilt_share = float(np.mean(angles >= TILT_DEG)) if len(angles) else 0.0
    stability = None
    if split.val and final is not winner.sf:
        K1, K2 = winner.sf.fit.K, fit.K
        dfx = abs(K1[0, 0] - K2[0, 0]) / max(abs(K2[0, 0]), 1e-9)
        dfy = abs(K1[1, 1] - K2[1, 1]) / max(abs(K2[1, 1]), 1e-9)
        dcx, dcy = abs(K1[0, 2] - K2[0, 2]), abs(K1[1, 2] - K2[1, 2])
        stability = {"dfx": dfx, "dfy": dfy, "dcx": dcx, "dcy": dcy,
                     "stable": bool(max(dfx, dfy) <= STABILITY_F_FRAC and max(dcx, dcy) <= STABILITY_C_PX)}

    rms_value = winner.val_rms if winner.val_rms is not None else fit.rms
    rms_grade = _grade(rms_value, RMS_GOOD, RMS_OK, higher_is_better=False)
    cov_grade = _grade(coverage, COV_GOOD, COV_OK, higher_is_better=True)
    tilt_grade = _grade(tilt_share, TILT_GOOD, TILT_OK, higher_is_better=True)
    final_problems = sanity_problems(fit.K, fit.D, W, H)

    # ---------------- save
    meta = {
        "frames_used": [ds.dets[i].frame_id for i in final.selected],
        "model_selected_by": reason,
        "tangential_distortion_fixed": model == PLUMB_BOB_NO_TANGENTIAL,
        "board": {"cols": cols, "rows": rows, "square_size_m": b["square_size_m"]},
        "source": _source_label(source.path),
        "opencv_version": cio.opencv_version(),
        "camcal_version": CAMCAL_VERSION,
        "created": cio.now_iso(),
    }
    result = CalibrationResult(
        camera_name=cfg["camera_name"], image_width=W, image_height=H, model=saved_model(model),
        K=fit.K, D=cio.normalize_distortion(fit.D, saved_model(model)),
        reprojection_error_rms=fit.rms, validation_rms=winner.val_rms,
        images_used=len(final.selected), metadata=meta,
    )
    if source.fps:
        meta["frame_rate_fps"] = round(float(source.fps), 6)
    if winner.val is not None:
        meta["validation_views"] = winner.val.n_used
        if winner.val.left_out:
            meta["validation_rms_all_views"] = round(winner.val.rms_all, 6)
            meta["validation_views_left_out"] = [f for f, _ in winner.val.left_out]

    # ---------------- uncertainty (never fails the run)
    unc: Optional[cu.UncertaintyReport] = None
    unc_files: List[str] = []
    unc_notes: List[str] = []
    try:
        unc = estimate_uncertainty(cfg, ds, model, final, winner, result, progress)
        mat_extra = {
            "reprojection_rms_px": fit.rms,
            "validation_rms_px": np.nan if winner.val_rms is None else winner.val_rms,
            "model_selected_by": reason,
            "frames_used": np.array(meta["frames_used"], dtype=object),
            "source": meta["source"],
            "created": meta["created"],
            "camcal_version": CAMCAL_VERSION,
            "opencv_version": cio.opencv_version(),
            "frame_rate_fps": float(source.fps) if source.fps else np.nan,
        }
        unc_files, unc_notes = write_uncertainty_files(unc, run_dir, make_report, mat_extra)
        meta["uncertainty"] = unc.yaml_section(unc_files)
        meta["uncertainty"]["folder"] = _source_label(run_dir)
        unc_notes = unc.notes + unc_notes
    except Exception as e:  # report it, keep the calibration
        unc = None
        unc_notes = [f"Uncertainty could not be estimated ({type(e).__name__}: {e})."]

    yaml_path = cio.save_calibration(result, run_dir / "calibration.yaml", a["yaml_matrix_format"], a["strict_ros"])
    latest = Path(cfg["output_dir"]) / cfg["camera_name"] / "latest.yaml"
    shutil.copyfile(yaml_path, latest)
    if cu.FILES["mat"] in unc_files:
        shutil.copyfile(run_dir / cu.FILES["mat"], latest.with_name("latest.mat"))

    # ---------------- summary
    lines: List[str] = []
    lines.append(f"camcal {CAMCAL_VERSION} | OpenCV {cio.opencv_version()} | {_source_label(source.path)} | board {cols}x{rows}")
    total = source.total
    unit = "images" if source.kind == "folder" else "frames"
    if total:
        how = f"all {total:,} {unit}" if source.stride == 1 else f"{_ordinal(source.stride)} of {total:,} {unit}"
    else:
        how = f"{_ordinal(source.stride)} frame"
    lines.append(f"Frames read           {read:5d}  ({how})")
    if counts.get("unreadable"):
        lines.append(f"Unreadable files      {counts['unreadable']:5d}  (skipped)")
    lines.append(f"Board found           {found:5d}  ({100.0 * found / max(read, 1):.0f}%)")
    blur_txt = f"{n_blurry} blurry: edge width > {max_edge:g} px" if max_edge is not None else "blur check off"
    lines.append(f"Sharp enough          {len(sharp):5d}  ({blur_txt})")
    if split.val:
        split_txt = "2 s time chunks" if split.method == "time" else "random 20%"
        lines.append(f"  Held out to check   {len(split.val):5d}  ({split_txt})")
        if split.guard:
            lines.append(f"  Guard band          {len(split.guard):5d}  (within {VAL_GUARD_S:g} s of held-out frames; not used)")
        lines.append(f"  Training pool       {len(split.train):5d}")
    w_pruned = len(winner.sf.pruned)
    lines.append(f"Training fit          {len(winner.sf.selected):5d}  (most varied views; {w_pruned} outlier{'s' if w_pruned != 1 else ''} dropped)")
    if final is not winner.sf:
        lines.append(f"Final fit             {len(final.selected):5d}  (re-selected from all sharp boards; {len(final.pruned)} dropped)")
    lines.append("")
    lines.append(f"Model         {model_label(model)}  ({reason})")
    if winner.val is not None:
        v = winner.val
        lines.append(f"Held-out RMS  {v.rms:.2f} px  -> {rms_grade:<5} (GOOD < {RMS_GOOD}, OK {RMS_GOOD}-{RMS_OK}, POOR > {RMS_OK})")
        lines.append(f"  typical view {v.typical:.2f} px, over {v.n_used} views the fit never saw")
        if v.left_out:
            shown = ", ".join(f"{f} ({e:.2f} px)" for f, e in v.left_out)
            lines.append(f"  left out as outliers: {shown}; {v.rms_all:.2f} px with them")
        if v.n_posed < v.n_total:
            lines.append(f"  ({v.n_total - v.n_posed} held-out view(s) could not be posed and were skipped)")
    else:
        lines.append(f"Training RMS  {fit.rms:.2f} px  -> {rms_grade:<5} (no frames held out; this number is optimistic)")
    cov_txt = f"Coverage      {coverage:.0%} of image grid -> {cov_grade}"
    if coverage_before > coverage + 1e-9:
        cov_txt += f"  ({coverage_before:.0%} before {len(dropped_views)} outlier view(s) were dropped)"
    lines.append(cov_txt)
    warnings: List[str] = []
    fixes: List[str] = []
    if sparse_desc and cov_grade != "GOOD":
        if empty_desc:
            lines.append(f"  ! No views at all in {empty_desc}.")
        if thin_desc:
            lines.append(f"  ! Only 1-2 views in {thin_desc} (3+ wanted).")
        if sparse_desc == "most of the image":
            lines.append("    Next capture: move the board over the whole image, especially the corners and edges.")
            fixes.append("move the board over the whole image, especially the corners and edges")
        else:
            lines.append("    Next capture: hold the board there.")
            fixes.append(f"hold the board in {sparse_desc}")
    elif sparse_desc:
        lines.append(f"  Weakest area: {sparse_desc}.")
    lines.append(f"Tilt          {tilt_share:.0%} of views tilted >= {TILT_DEG:g} deg -> {tilt_grade}")
    if tilt_grade != "GOOD":
        lines.append("  ! Tilt the board 30-50 degrees left, right, up and down.")
        fixes.append("tilt the board 30-50 degrees")
    if stability is not None:
        sg = "GOOD" if stability["stable"] else "WARNING"
        lines.append(
            f"Stability     focal length changed {100 * max(stability['dfx'], stability['dfy']):.1f}%, principal point "
            f"{max(stability['dcx'], stability['dcy']):.1f} px between fits -> {sg}"
        )
        if not stability["stable"]:
            lines.append("  ! Unstable: capture more varied views.")
            fixes.append("capture more varied views")
    if unc is not None:
        lines.extend(unc.summary_lines())
    for lost in dict.fromkeys(x for x in (winner.sf.coverage_lost, final.coverage_lost) if x):
        warnings.append(f"Outlier pruning removed every view in {lost}.")
    if final_problems:
        warnings.append("Sanity check: " + "; ".join(final_problems) + ".")
    if read and found / read < LOW_DETECTION_FRAC:
        warnings.append(
            f"The board was found in only {100.0 * found / read:.1f}% of frames. board.cols and board.rows must count "
            f"INNER corners (squares minus 1). Current: {cols}x{rows}."
        )
    if counts.get("sharpness_failed"):
        warnings.append(f"Sharpness could not be measured on {counts['sharpness_failed']} board(s); they were kept.")
    if split.note:
        warnings.append(split.note[0].upper() + split.note[1:] + ".")
    if source.timing_note:
        warnings.append(source.timing_note)
    if final_note:
        warnings.append(final_note)
    if b["square_size_m"] is None:
        warnings.append("No square size given: K and D are unaffected; board poses are in square units.")
    for n in dict.fromkeys(winner.sf.fit.notes + fit.notes):
        warnings.append("Fisheye solver: " + n + ".")
    warnings.extend(unc_notes)
    if warnings:
        lines.append("")
        lines.extend(f"Note: {w}" for w in warnings)
    lines.append("")
    grades = {rms_grade, cov_grade, tilt_grade}
    if "POOR" in grades or final_problems:
        nxt = "Not reliable yet. Capture again with `python camcal.py capture`" + (f" and {fixes[0]}." if fixes else ".")
    elif fixes:
        nxt = f"Usable as is. For better accuracy, {fixes[0]} and capture again (`python camcal.py capture`)."
    elif rms_grade == "OK":
        extra = f", adding views in {sparse_desc}" if sparse_desc else ""
        nxt = ("Usable as is. To get below 0.5 px, capture again with `python camcal.py capture` "
               f"(it saves sharp, uncompressed views){extra}.")
    else:
        nxt = f"Ready to use: load {latest} with calib_io.load_calibration()."
    lines.append(f"Next step: {nxt}")
    lines.append(f"Saved {yaml_path}")
    if unc_files:
        lines.append(f"Uncertainty files in {run_dir}: {', '.join(unc_files)}")
    lines.append(f"Latest copy {latest}" + (" (and latest.mat)" if cu.FILES["mat"] in unc_files else ""))
    summary = "\n".join(lines) + "\n"
    (run_dir / "summary.txt").write_text(summary, encoding="utf-8")

    if make_report:
        try:
            idx = _preview_index(ds, final.selected)
            raw = source.read_frame(ds.dets[idx].index)
            save_report_png(run_dir / "report.png", ds, final, cell_counts, coverage, result, raw)
        except Exception as e:  # the report is a nice-to-have; never fail the run for it
            _err(f"Note: could not draw report.png ({type(e).__name__}: {e}).")
        try:
            save_poses_png(run_dir / "poses.png", ds.obj, cols, fit.rvecs, fit.tvecs, fit.K, ds.image_size,
                           "m" if b["square_size_m"] else "board squares", "Calibration views")
        except Exception as e:
            _err(f"Note: could not draw poses.png ({type(e).__name__}: {e}).")

    return RunOutcome(result, run_dir, yaml_path, latest, summary, rms_grade, cov_grade, tilt_grade,
                      None if stability is None else stability["stable"])


def _preview_index(ds: Dataset, positions: Sequence[int]) -> int:
    """A sharp view whose board is far from the image center (shows the correction best)."""
    pos = list(positions)
    W, H = ds.image_size
    sharp_half = [p for p in pos if ds.edge[p] <= np.median(ds.edge[pos])] or pos
    dist = [np.hypot(*(ds.corners(p).mean(axis=0) - [W / 2.0, H / 2.0])) for p in sharp_half]
    return sharp_half[int(np.argmax(dist))]


def _pyplot() -> Any:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        raise InputError("This needs matplotlib: pip install matplotlib") from None
    return plt


def save_report_png(path: Path, ds: Dataset, final: SelectedFit, cell_counts: np.ndarray, coverage: float,
                    calib: CalibrationResult, raw: Optional[np.ndarray]) -> None:
    plt = _pyplot()

    W, H = ds.image_size
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), gridspec_kw={"width_ratios": [1.0, 0.9, 1.6]})
    fig.patch.set_facecolor("white")

    ax = axes[0]
    ax.imshow(cell_counts, cmap="Blues", extent=(0, W, H, 0), vmin=0, vmax=max(6, int(cell_counts.max())),
              interpolation="nearest", alpha=0.85)
    pts = np.concatenate([ds.corners(i) for i in final.selected])
    ax.scatter(pts[:, 0], pts[:, 1], s=1.5, color=C_TEXT, alpha=0.35, linewidths=0)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            n = int(cell_counts[r, c])
            x, y = (c + 0.5) * W / GRID_COLS, (r + 0.5) * H / GRID_ROWS
            if n < COVERAGE_MIN_FRAMES:
                ax.add_patch(plt.Rectangle((c * W / GRID_COLS, r * H / GRID_ROWS), W / GRID_COLS, H / GRID_ROWS,
                                           fill=False, edgecolor=C_RED, linewidth=1.5))
            ax.text(x, y, str(n), ha="center", va="center", fontsize=9,
                    color="white" if n >= 0.6 * max(6, cell_counts.max()) else C_TEXT)
    for k in range(1, GRID_COLS):
        ax.axvline(k * W / GRID_COLS, color="white", linewidth=0.8)
    for k in range(1, GRID_ROWS):
        ax.axhline(k * H / GRID_ROWS, color="white", linewidth=0.8)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"Where the board was seen: {coverage:.0%} of cells have 3+ views\n(red outline = needs more views)",
                 fontsize=10, color=C_TEXT)

    ax = axes[1]
    e = np.sort(final.fit.per_image)[::-1]
    ax.bar(np.arange(len(e)), e, width=0.8, color=C_BLUE, edgecolor="white", linewidth=0.5)
    med = float(np.median(e))
    cut = max(OUTLIER_MIN_PX, OUTLIER_MEDIAN_MULT * med)
    ax.axhline(med, color=C_TEXT2, linestyle="--", linewidth=1)
    ax.text(len(e) - 0.5, med, f" median {med:.2f}", va="bottom", ha="right", fontsize=8, color=C_TEXT2)
    if cut < max(e.max() * 1.5, cut + 0.1):
        ax.axhline(cut, color=C_RED, linestyle=":", linewidth=1)
        ax.text(len(e) - 0.5, cut, f" outlier cut {cut:.2f}", va="bottom", ha="right", fontsize=8, color=C_RED)
    ax.set_xlabel("frames in the final fit (worst to best)", fontsize=9, color=C_TEXT2)
    ax.set_ylabel("reprojection RMS (px)", fontsize=9, color=C_TEXT2)
    ax.set_title(f"Error per frame: overall {final.fit.rms:.2f} px", fontsize=10, color=C_TEXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=C_TEXT2)

    ax = axes[2]
    if raw is not None:
        und = cio.Undistorter(calib, balance=0.0).undistort(raw)
        gap = np.full((raw.shape[0], 12, 3), 255, np.uint8)
        both = np.hstack([raw, gap, und])
        ax.imshow(cv2.cvtColor(both, cv2.COLOR_BGR2RGB))
        ax.set_title("Original (left) and undistorted (right)", fontsize=10, color=C_TEXT)
    else:
        ax.text(0.5, 0.5, "preview unavailable", ha="center", va="center", color=C_TEXT2)
    ax.axis("off")
    rms_txt = f"held-out {calib.validation_rms:.2f} px" if calib.validation_rms is not None else f"training {calib.reprojection_error_rms:.2f} px"
    fig.suptitle(f"{calib.camera_name}: {calib.model}, {rms_txt}, {calib.images_used} frames", fontsize=12, color=C_TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- sweep (advanced)
def run_sweep(cfg: Dict[str, Any], source_path: os.PathLike, use_cache: bool = True, progress: bool = True) -> Tuple[Path, int, str]:
    """Validation RMS vs number of frames. Diagnostic only: never writes a calibration file."""
    b, a = cfg["board"], cfg["advanced"]
    source = cio.FrameSource(source_path, a["frame_stride"], a["fps"])
    dets, counts, image_size, _hit, info = load_or_detect(cfg, source, use_cache, progress)
    run_dir = _make_run_dir(cfg["output_dir"], cfg["camera_name"], "_sweep")
    _save_cache(run_dir / cio.CACHE_FILE, dets, counts, image_size, info["cache_key"], source)
    max_edge = a["max_edge_width_px"]
    sharp = [i for i, d in enumerate(dets) if max_edge is None or d.edge_width is None or d.edge_width <= max_edge]
    if len(sharp) < MIN_FRAMES_FOR_VALIDATION:
        raise CalibrationFailed(f"Sweep needs at least {MIN_FRAMES_FOR_VALIDATION} sharp boards; found {len(sharp)}.")
    ds = Dataset(dets, b["cols"], b["rows"], b["square_size_m"], image_size)
    split = split_train_val(sharp, [d.timestamp for d in dets], source.ordered)
    if not split.val:
        raise CalibrationFailed(f"Sweep needs held-out frames, but {split.note}.")
    model = cfg["model"]
    if model == "auto":
        model = choose_model("auto", ds, split, a["max_frames"])[0].model
    top = min(len(split.train), 2 * a["max_frames"])
    ns = [n for n in range(SWEEP_STEP, top + 1, SWEEP_STEP) if n >= MIN_TRAIN] or [top]
    ranked = sorted(split.train, key=lambda i: ds.edge[i])
    seeds = [ranked[int(k * len(ranked) / SWEEP_TRIALS)] for k in range(SWEEP_TRIALS)]
    rows_out = []
    _info(f"Sweeping {len(ns)} sizes x {SWEEP_TRIALS} trials with the {model} model...")
    for n in ns:
        tr, va = [], []
        for s in seeds:
            try:
                f = fit_with_pruning(model, ds, split.train, n, seed=s).fit
            except (cv2.error, np.linalg.LinAlgError, CalibrationFailed):
                continue
            v, _ = validation_rms(model, ds, split.val, f.K, f.D)
            if v is not None:
                tr.append(f.rms)
                va.append(v)
        if va:
            rows_out.append((n, float(np.mean(tr)), float(np.mean(va)), float(np.min(va)), float(np.max(va))))
    if not rows_out:
        raise CalibrationFailed("No sweep point could be fitted.")
    best = min(r[2] for r in rows_out)
    rec = next(r[0] for r in rows_out if r[2] <= 1.02 * best)
    with open(run_dir / "sweep.csv", "w", encoding="utf-8") as fh:
        fh.write("frames,train_rms_px,heldout_rms_px,heldout_min_px,heldout_max_px\n")
        for r in rows_out:
            fh.write(",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) + "\n")
    _plot_sweep(run_dir / "sweep.png", rows_out, rec, model_label(model))
    text = (
        f"Sweep ({model_label(model)}, {len(split.val)} held-out frames): held-out RMS levels off at {best:.3f} px.\n"
        f"Recommended max_frames: {rec} (smallest count within 2% of the best).\n"
        f"Plot: {run_dir / 'sweep.png'}   Data: {run_dir / 'sweep.csv'}\n"
        "No calibration file was written; run `calibrate` for that.\n"
    )
    (run_dir / "summary.txt").write_text(text, encoding="utf-8")
    return run_dir, rec, text


def _plot_sweep(path: Path, rows: List[tuple], rec: int, model: str) -> None:
    plt = _pyplot()

    n = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(n, [r[1] for r in rows], color=C_BLUE, linewidth=2, marker="o", markersize=4, label="training RMS")
    ax.fill_between(n, [r[3] for r in rows], [r[4] for r in rows], color=C_ORANGE, alpha=0.18, linewidth=0)
    ax.plot(n, [r[2] for r in rows], color=C_ORANGE, linewidth=2, marker="o", markersize=4, label="held-out RMS")
    ax.axvline(rec, color=C_TEXT2, linestyle="--", linewidth=1)
    ax.text(rec, ax.get_ylim()[1], f" recommended {rec}", va="top", fontsize=9, color=C_TEXT2)
    ax.set_xlabel("frames used in the fit", color=C_TEXT2)
    ax.set_ylabel("RMS (px)", color=C_TEXT2)
    ax.set_title(f"How many frames are enough? ({model})", color=C_TEXT)
    ax.legend(frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- camera helpers
def _mac_camera_hint() -> str:
    if sys.platform == "darwin":
        return (
            " On macOS: System Settings -> Privacy & Security -> Camera -> turn on your terminal app "
            "(Terminal, iTerm or VS Code), then quit and reopen it."
        )
    return " Check that no other app is using the camera."


def open_camera(device: Any, width: int, height: int) -> Tuple[Any, np.ndarray, bool, float]:
    """Open a camera index (live) or a video file (replayed as if live, for testing).

    Returns (capture, first_frame, is_live, source_fps).
    """
    is_file = isinstance(device, str) and not device.strip().isdigit()
    if is_file:
        p = Path(device).expanduser()
        if not p.is_file():
            raise InputError(f"Video file not found: {p}")
        cap = cv2.VideoCapture(str(p))
    else:
        cap = cv2.VideoCapture(int(device))
    if not cap.isOpened():
        cap.release()
        raise InputError(f"Could not open camera {device}." + ("" if is_file else _mac_camera_hint()))
    if not is_file:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        try:
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)  # focus changes the calibration; lock it when the camera allows
        except cv2.error:
            pass
    ok, first = cap.read()
    tries = 0
    while (not ok or first is None) and not is_file and tries < 30:  # webcams often need a moment to start
        time.sleep(0.1)
        ok, first = cap.read()
        tries += 1
    if not ok or first is None:
        cap.release()
        raise InputError(f"Camera {device} opened but sent no image." + ("" if is_file else _mac_camera_hint()))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not math.isfinite(fps) or fps <= 0 or fps > 1000:
        fps = 30.0
    return cap, first, not is_file, fps


NO_WINDOW_HELP = (
    "This OpenCV build cannot open windows (probably opencv-python-headless). Fix: "
    "pip uninstall -y opencv-python-headless opencv-python && pip install opencv-python. "
    "Or add --no-window."
)


def _check_display() -> None:
    """Fail with a clear message instead of letting a GUI toolkit abort the process."""
    if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        raise InputError("No display found (over SSH?). Run this on the computer with the camera, or add --no-window.")


def _gui_error(e: Exception) -> Exception:
    msg = str(e).lower()
    if "not implemented" in msg or "gui" in msg or "window" in msg:
        return InputError(NO_WINDOW_HELP)
    return e


def _show(win: str, img: np.ndarray) -> None:
    try:
        cv2.imshow(win, img)
    except cv2.error as e:
        raise _gui_error(e) from None


def _wait_key(ms: int = 1) -> int:
    try:
        return cv2.waitKey(ms) & 0xFF
    except cv2.error as e:
        raise _gui_error(e) from None


def _close_windows() -> None:
    try:
        cv2.destroyAllWindows()
        cv2.waitKey(1)
    except cv2.error:
        pass


def _put_text(img: np.ndarray, text: str, org: Tuple[int, int], color: Tuple[int, int, int] = BGR_WHITE,
              scale: float = 0.6, bg: Optional[Tuple[int, int, int]] = (0, 0, 0)) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, 1)
    x, y = org
    if bg is not None:
        cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + base + 3), bg, -1)
    cv2.putText(img, text, (x, y), font, scale, color, 1, cv2.LINE_AA)


def _draw_grid(img: np.ndarray, counts: np.ndarray, target: Optional[Tuple[int, int]] = None) -> None:
    H, W = img.shape[:2]
    overlay = img.copy()
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            x0, y0 = int(c * W / GRID_COLS), int(r * H / GRID_ROWS)
            x1, y1 = int((c + 1) * W / GRID_COLS), int((r + 1) * H / GRID_ROWS)
            n = counts[r, c]
            if n >= COVERAGE_MIN_FRAMES:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), BGR_GREEN, -1)
            elif n > 0:
                cv2.rectangle(overlay, (x0, y0), (x1, y1), BGR_YELLOW, -1)
    cv2.addWeighted(overlay, 0.22, img, 0.78, 0, dst=img)
    for c in range(1, GRID_COLS):
        x = int(c * W / GRID_COLS)
        cv2.line(img, (x, 0), (x, H), (200, 200, 200), 1)
    for r in range(1, GRID_ROWS):
        y = int(r * H / GRID_ROWS)
        cv2.line(img, (0, y), (W, y), (200, 200, 200), 1)
    if target is not None:
        r, c = target
        x0, y0 = int(c * W / GRID_COLS), int(r * H / GRID_ROWS)
        x1, y1 = int((c + 1) * W / GRID_COLS), int((r + 1) * H / GRID_ROWS)
        cv2.rectangle(img, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), BGR_BLUE, 3)


# --------------------------------------------------------------------------- guided capture
class CaptureSession:
    """Decides, frame by frame, which views to keep. Has no window code, so it is testable."""

    def __init__(self, cols: int, rows: int, image_size: Tuple[int, int], out_dir: Path,
                 max_edge_width: Optional[float], goal: int = CAPTURE_GOAL, cap: int = CAPTURE_MAX):
        self.cols, self.rows = cols, rows
        self.W, self.H = image_size
        self.out_dir = Path(out_dir)  # created when the first view is saved
        self.max_edge = max_edge_width
        self.goal, self.cap = goal, cap
        self.obj = make_object_points(cols, rows, 1.0)
        f = 0.8 * self.W  # rough focal length, only for the live tilt estimate
        self.K_guess = np.array([[f, 0, self.W / 2.0], [0, f, self.H / 2.0], [0, 0, 1.0]])
        self.center = np.array([(cols - 1) / 2.0, (rows - 1) / 2.0, 0.0])
        self.feats: List[np.ndarray] = []
        self.tilted: List[bool] = []
        self.corner_sets: List[np.ndarray] = []
        self.times: Dict[str, float] = {}
        self.prev: Optional[np.ndarray] = None
        self.last_save_t = -1e9
        self.still_px = CAPTURE_STILL_PX * max(1.0, self.W / 1280.0)  # scale with resolution
        self.first_t: Optional[float] = None
        self.ever_seen = False
        self.good: List[bool] = []  # False = this saved view looks like an outlier and does not count
        self.screen_model = "plumb_bob"

    @property
    def n_saved(self) -> int:
        return len(self.feats)

    @property
    def n_good(self) -> int:
        return int(sum(self.good))

    @property
    def n_rejected(self) -> int:
        return self.n_saved - self.n_good

    def _good(self) -> List[int]:
        return [i for i, g in enumerate(self.good) if g]

    def counts(self) -> np.ndarray:
        """Views per grid cell, counting only views that calibrate is expected to keep."""
        return cell_frame_counts([self.corner_sets[i] for i in self._good()], self.W, self.H)

    def coverage(self) -> float:
        return float(np.mean(self.counts() >= COVERAGE_MIN_FRAMES))

    def tilt_share(self) -> float:
        good = self._good()
        return float(np.mean([self.tilted[i] for i in good])) if good else 0.0

    @property
    def done(self) -> bool:
        if self.n_saved >= self.cap:
            return True
        return self.n_good >= self.goal and self.coverage() >= COV_GOOD and self.tilt_share() >= TILT_GOOD

    def _screen(self) -> None:
        """Quick fit over all saved views; mark the ones calibrate would drop as outliers.

        Uses the same rule as calibrate (above max(1 px, 3 x median)), so the live coverage
        and tilt numbers match what the final summary will report.
        """
        n = self.n_saved
        self.good = [True] * n
        if n < CAPTURE_SCREEN_MIN:
            return
        ds = Dataset([Detection(i, str(i), None, c, None) for i, c in enumerate(self.corner_sets)],
                     self.cols, self.rows, None, (self.W, self.H))
        try:
            fit = fit_model(self.screen_model, ds, list(range(n)))
            if self.screen_model == "plumb_bob" and float(np.median(fit.per_image)) > 0.8:
                alt = fit_model("equidistant", ds, list(range(n)))  # maybe a fisheye lens
                if float(np.median(alt.per_image)) < float(np.median(fit.per_image)):
                    self.screen_model, fit = "equidistant", alt
        except (cv2.error, np.linalg.LinAlgError, CalibrationFailed):
            return
        per = dict(zip(fit.used, fit.per_image))
        thr = max(OUTLIER_MIN_PX, OUTLIER_MEDIAN_MULT * float(np.median(fit.per_image)))
        cap = max(1, int(math.floor(OUTLIER_MAX_PASSES * OUTLIER_MAX_DROP_FRAC * n)))
        worst = sorted((i for i in fit.used if per[i] > thr), key=lambda i: -per[i])[:cap]
        bad = set(range(n)) - set(fit.used) | set(worst)
        self.good = [i not in bad for i in range(n)]

    def target_cell(self) -> Tuple[int, int]:
        counts = self.counts().astype(float)
        rr, cc = np.mgrid[0:GRID_ROWS, 0:GRID_COLS]
        dist = np.hypot(rr - (GRID_ROWS - 1) / 2.0, cc - (GRID_COLS - 1) / 2.0)
        score = counts - 0.01 * dist  # fewest views first; corners and edges win ties
        r, c = np.unravel_index(int(np.argmin(score)), counts.shape)
        return int(r), int(c)

    def hint(self, mirror: bool = False) -> str:
        if self.coverage() < COV_GOOD:
            r, c = self.target_cell()
            if mirror:
                c = GRID_COLS - 1 - c
            return f"Next: move the board to the {_cell_region(r, c).upper()} of the screen (blue box)"
        if self.tilt_share() < TILT_GOOD:
            return "Next: tilt the board 30-50 degrees (left, right, up, down)"
        if self.n_good < self.goal:
            return "Next: keep varying distance and angle"
        return "All set! Finishing..."

    def _tilt_deg(self, corners: np.ndarray) -> float:
        try:
            ok, r, t = cv2.solvePnP(self.obj, corners, self.K_guess, None, flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return 0.0
        if not ok:
            return 0.0
        return float(view_angles([r], [t], self.center)[0])

    def process(self, bgr: np.ndarray, t: float, force: bool = False) -> Dict[str, Any]:
        """Look at one frame; save it if it is sharp, still and a new view."""
        gray = _to_gray(bgr)
        corners = detect_board_fast(gray, self.cols, self.rows)
        state: Dict[str, Any] = {"corners": corners, "saved": False, "edge": None, "tilt": None}
        if self.first_t is None:
            self.first_t = t
        if corners is None:
            self.prev = None
            if not self.ever_seen and t - self.first_t > 8.0:
                state["status"] = (f"No {self.cols}x{self.rows} board seen yet. Is --board right? "
                                   "Count INNER corners (squares minus 1).")
            else:
                state["status"] = "Show the whole board to the camera"
            return state
        self.ever_seen = True
        motion = None
        if self.prev is not None:
            # corner order can flip when the board is held near vertical; compare both orders
            motion = float(min(np.mean(np.linalg.norm(corners - self.prev, axis=1)),
                               np.mean(np.linalg.norm(corners[::-1] - self.prev, axis=1))))
        self.prev = corners
        edge = board_edge_width(gray, self.cols, self.rows, corners)
        feat = pose_features(corners, self.cols, self.rows, self.W, self.H)
        tilt = self._tilt_deg(corners)
        state.update(edge=edge, tilt=tilt, motion=motion)
        sharp = self.max_edge is None or edge is None or edge <= self.max_edge
        still = motion is not None and motion <= self.still_px
        good_feats = [self.feats[i] for i in self._good()]
        novel = not good_feats or float(np.min(np.linalg.norm(np.stack(good_feats) - feat, axis=1))) >= CAPTURE_NOVELTY
        if not force:
            if not sharp:
                state["status"] = f"Too blurry ({edge:.1f} px): hold still or add light"
                return state
            if not still:
                state["status"] = "Hold still..."
                return state
            if not novel:
                state["status"] = "Already have this view: move or tilt the board"
                return state
            if t - self.last_save_t < CAPTURE_MIN_GAP_S:
                state["status"] = "Hold still..."
                return state
        name = f"view_{self.n_saved + 1:03d}.png"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(self.out_dir / name), bgr):  # lossless PNG
            raise InputError(f"Could not write {self.out_dir / name}. Check the folder is writable.")
        self.feats.append(feat)
        self.tilted.append(tilt >= TILT_DEG)
        self.corner_sets.append(corners)
        self.times[name] = round(float(t), 4)
        self.last_save_t = t
        self.good.append(True)
        self._screen()
        self.write_timestamps()
        if self.good[-1]:
            state.update(saved=True, status=f"Saved view {self.n_saved}")
        else:
            state.update(saved=True, status=f"Saved view {self.n_saved}, but it looks off (moved or bent?) and won't count")
        return state

    def write_timestamps(self) -> None:
        if self.times:
            (self.out_dir / cio.TIMESTAMPS_FILE).write_text(json.dumps(self.times, indent=1), encoding="utf-8")

    def draw(self, frame: np.ndarray, state: Dict[str, Any], mirror: bool = False) -> np.ndarray:
        """Preview with overlay. mirror=True flips the display like a selfie camera (saved views are not flipped)."""
        img = frame.copy()
        target = None if self.coverage() >= COV_GOOD else self.target_cell()
        _draw_grid(img, self.counts())
        if state.get("corners") is not None:
            cv2.drawChessboardCorners(img, (self.cols, self.rows),
                                      state["corners"].reshape(-1, 1, 2).astype(np.float32), True)
        if mirror:
            img = cv2.flip(img, 1)
            if target is not None:
                target = (target[0], GRID_COLS - 1 - target[1])
        if state.get("saved"):
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), BGR_GREEN, 14)
        cov, tilt = self.coverage(), self.tilt_share()
        items = [
            (f"Good views   {self.n_good}/{self.goal}", self.n_good >= self.goal),
            (f"Coverage     {cov:.0%}  (goal {COV_GOOD:.0%})", cov >= COV_GOOD),
            (f"Tilted views {tilt:.0%}  (goal {TILT_GOOD:.0%})", tilt >= TILT_GOOD),
        ]
        texts = [("[x]  " if met else "[  ]  ") + t for t, met in items] + [state.get("status", "")]
        if self.n_rejected:
            texts.append(f"{self.n_rejected} saved view(s) look off and don't count")
        panel_w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] for t in texts) + 24
        x = 12
        if target is not None and target[1] < GRID_COLS / 2 and target[0] < 2:
            x = img.shape[1] - panel_w  # keep the checklist away from the "board here" box
        y = 30
        for (text, met), line in zip(items, texts):
            _put_text(img, line, (x, y), BGR_GREEN if met else BGR_WHITE)
            y += 28
        _put_text(img, state.get("status", ""), (x, y + 6), BGR_YELLOW)
        if self.n_rejected:
            _put_text(img, texts[-1], (x, y + 34), (200, 200, 200), 0.5)
        _put_text(img, self.hint(mirror), (12, img.shape[0] - 44), BGR_WHITE)
        _put_text(img, "SPACE save this view   Q finish and calibrate   ESC cancel", (12, img.shape[0] - 14),
                  (200, 200, 200), 0.5)
        if target is not None:  # drawn last so the checklist never hides it
            r, c = target
            H, W = img.shape[:2]
            x0, y0 = int(c * W / GRID_COLS), int(r * H / GRID_ROWS)
            x1, y1 = int((c + 1) * W / GRID_COLS), int((r + 1) * H / GRID_ROWS)
            cv2.rectangle(img, (x0 + 2, y0 + 2), (x1 - 2, y1 - 2), BGR_BLUE, 4)
            _put_text(img, "board here", (x0 + 8, y1 - 10), BGR_WHITE, 0.55, BGR_BLUE)
        return img


def run_capture(cfg: Dict[str, Any], device: Any, show_window: bool = True, calibrate_after: bool = True,
                limit_frames: Optional[int] = None, mirror: bool = True) -> int:
    a, b = cfg["advanced"], cfg["board"]
    if show_window:
        _check_display()
    cap, first, live, src_fps = open_camera(device, a["record_width"], a["record_height"])
    H, W = first.shape[:2]
    out_dir = Path("captures") / f"{cfg['camera_name']}_{cio.run_stamp()}"
    session = CaptureSession(b["cols"], b["rows"], (W, H), out_dir, a["max_edge_width_px"])
    _info(f"Opened camera {device} ({W}x{H}). A calibration is only valid at this resolution and focus setting.")
    _info("  (capture opens webcams and cameras your computer sees as one. Machine-vision cameras such as a "
          "Blackfly or Oryx do not show up here: record them in SpinView, then run calibrate on the folder.)")
    _info(f"Views will be saved to {out_dir}. Hold the board still in each new position; the window shows what to do next.")
    win = "camcal capture"
    t0 = time.monotonic()
    k = 0
    frame = first
    aborted = False
    try:
        while True:
            t = (time.monotonic() - t0) if live else k / src_fps
            force = False
            if show_window and k > 0:
                key = _wait_key(1)
                if key == 27:
                    aborted = True
                    break
                if key in (ord("q"), ord("Q")):
                    break
                force = key == 32
            state = session.process(frame, t, force=force)
            if state["saved"] and not show_window and session.n_saved % 10 == 0:
                _info(f"  {session.n_saved} views saved, coverage {session.coverage():.0%}, tilted {session.tilt_share():.0%}")
            if show_window:
                _show(win, session.draw(frame, state, mirror))
                try:
                    if k > 2 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    pass
            if session.done:
                if show_window:
                    done_img = session.draw(frame, dict(state, status="Done! Calibrating..."), mirror)
                    _show(win, done_img)
                    _wait_key(800)
                break
            k += 1
            if limit_frames and k >= limit_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                if live:
                    _err("The camera stopped sending images.")
                break
    finally:
        cap.release()
        if show_window:
            _close_windows()
    session.write_timestamps()
    if session.n_saved == 0:
        _err("No views were saved." + ("" if aborted else " Hold the whole board in view and keep it still for a moment."))
        return 0 if aborted else 2
    rejected = f"; {session.n_rejected} looked off and are not counted" if session.n_rejected else ""
    _info(f"Captured {session.n_saved} views ({session.n_good} good{rejected}; coverage {session.coverage():.0%}, "
          f"tilted {session.tilt_share():.0%}) in {out_dir}")
    if aborted:
        _info("Cancelled. The saved views are kept; calibrate them later with:")
        _info(f"  python camcal.py calibrate {out_dir}")
        return 0
    if session.n_saved < CAPTURE_MIN:
        _err(f"Only {session.n_saved} views saved; at least {CAPTURE_MIN} are needed. Run capture again.")
        return 2
    if not calibrate_after:
        _info(f"Next: python camcal.py calibrate {out_dir}")
        return 0
    cal_cfg = dict(cfg, advanced=dict(cfg["advanced"], frame_stride=None))
    outcome = run_calibration(cal_cfg, out_dir)
    print(outcome.summary, end="")
    return 0


def run_record(cfg: Dict[str, Any], device: Any, out_path: Optional[str], show_window: bool = True,
               limit_frames: Optional[int] = None) -> int:
    """Plain video recording (MJPG .avi) with a live board/coverage overlay."""
    a, b = cfg["advanced"], cfg["board"]
    if show_window:
        _check_display()
    cap, first, live, src_fps = open_camera(device, a["record_width"], a["record_height"])
    H, W = first.shape[:2]
    win = "camcal record"
    if show_window:
        try:
            _show(win, first)
            _wait_key(1)
        except CamcalError:
            cap.release()
            raise
    frames = [first]
    if live:  # measure the real frame rate; the requested one is often ignored
        t0 = time.monotonic()
        while time.monotonic() - t0 < 1.0 and len(frames) < 120:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
        el = time.monotonic() - t0
        fps = (len(frames) - 1) / el if el > 0 and len(frames) > 1 else 30.0
    else:
        fps = src_fps
    fps = float(min(120.0, max(1.0, round(fps, 2))))
    out = Path(out_path) if out_path else Path("captures") / f"{cfg['camera_name']}_{cio.run_stamp()}.avi"
    if out.suffix.lower() != ".avi":
        out = out.with_suffix(".avi")
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise InputError(f"Could not create {out}. Check the folder is writable.")
    _info(f"Recording {W}x{H} at {fps:g} fps to {out}. Press Q to stop.")
    counts = np.zeros((GRID_ROWS, GRID_COLS), np.int64)
    n = 0
    last_corners = None
    try:
        for f in frames:
            writer.write(f)
            n += 1
        while True:
            if limit_frames and n >= limit_frames:
                break
            ok, f = cap.read()
            if not ok or f is None:
                break
            writer.write(f)
            n += 1
            if n % 3 == 0:
                last_corners = detect_board_fast(_to_gray(f), b["cols"], b["rows"])
                if last_corners is not None:
                    counts += cell_frame_counts([last_corners], W, H)
            if show_window:
                img = f.copy()
                _draw_grid(img, counts // 5)
                if last_corners is not None:
                    cv2.drawChessboardCorners(img, (b["cols"], b["rows"]), last_corners.reshape(-1, 1, 2).astype(np.float32), True)
                _put_text(img, f"REC {n / fps:5.1f} s   Q to stop", (12, 30), (80, 80, 255))
                _show(win, img)
                key = _wait_key(1)
                if key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        cap.release()
        writer.release()
        if show_window:
            _close_windows()
    if not out.is_file() or out.stat().st_size == 0:
        raise InputError(f"The video file {out} is empty; the camera or codec failed.")
    _info(f"Saved {n} frames ({n / fps:.1f} s) to {out}")
    _info(f"Next: python camcal.py calibrate {out}")
    return 0


# --------------------------------------------------------------------------- printable board
PAPER_MM = {"letter": (279.4, 215.9), "a4": (297.0, 210.0)}


def make_board(cols: int, rows: int, square_mm: Optional[float], paper: str, out: Optional[str]) -> Tuple[Path, Path, float]:
    """Write a print-ready checkerboard (PDF + PNG). Returns (pdf, png, square_mm)."""
    plt = _pyplot()

    pw, ph = PAPER_MM[paper]
    if rows > cols:
        pw, ph = ph, pw
    margin, footer = 15.0, 12.0
    nx, ny = cols + 1, rows + 1
    fit = math.floor(min((pw - 2 * margin) / nx, (ph - 2 * margin - footer) / ny))
    if fit < 5:
        raise ConfigError(f"A {cols}x{rows} board does not fit on {paper} paper.")
    if square_mm is None:
        sq = float(fit)
    else:
        sq = float(square_mm)
        if sq > fit:
            raise ConfigError(f"{sq:g} mm squares do not fit on {paper} paper; the largest that fits is {fit} mm.")
    bw, bh = nx * sq, ny * sq
    x0, y0 = (pw - bw) / 2, margin + (ph - 2 * margin - footer - bh) / 2
    fig = plt.figure(figsize=(pw / 25.4, ph / 25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, pw)
    ax.set_ylim(ph, 0)
    ax.axis("off")
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                ax.add_patch(plt.Rectangle((x0 + i * sq, y0 + j * sq), sq, sq, color="black", linewidth=0))
    check = 10 * sq if nx >= 10 else (nx - 1) * sq
    ax.text(pw / 2, ph - margin, f"camcal board: {cols}x{rows} inner corners, {sq:g} mm squares.  Print at 100% "
            f"(Actual size). Check: {check / sq:.0f} squares should measure {check:g} mm.  "
            f"Use --board {cols}x{rows} --square {sq / 1000:g}",
            ha="center", va="center", fontsize=7, color="#444444")
    out_base = Path(out) if out else Path(f"board_{cols}x{rows}_{sq:g}mm_{paper}")
    pdf = out_base.with_suffix(".pdf")
    png = out_base.with_suffix(".png")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    plt.close(fig)
    return pdf, png, sq


# --------------------------------------------------------------------------- inspect
def find_latest_calibration(cfg: Dict[str, Any]) -> Path:
    root = Path(cfg["output_dir"])
    own = root / cfg["camera_name"] / "latest.yaml"
    if own.is_file():
        return own
    cands = sorted(root.glob("*/latest.yaml"), key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        return cands[0]
    raise InputError(f"No calibration found in {root}. Run `python camcal.py capture` or `calibrate` first.")


def _inspect_uncertainty(unc: Dict[str, Any]) -> Dict[str, Any]:
    """name -> sigma from a saved uncertainty section (empty if it is missing or malformed)."""
    try:
        return {str(n): float(s) for n, s in zip(unc["parameters"], unc["sigma"])}
    except (KeyError, TypeError, ValueError):
        return {}


def run_inspect(cfg: Dict[str, Any], path: Optional[str], image: Optional[str], balance: float, fov_scale: float,
                target_size: Optional[float] = None, min_pixels: float = 1.0) -> str:
    p = Path(path) if path else find_latest_calibration(cfg)
    calib = cio.load_calibration(p)
    K, D = calib.K, calib.D
    fov = cio.field_of_view(calib)
    unc = calib.metadata.get("uncertainty") if isinstance(calib.metadata.get("uncertainty"), dict) else {}
    sig = _inspect_uncertainty(unc)
    ang = unc.get("angles") if isinstance(unc.get("angles"), dict) else {}
    pm = lambda n, v, f=".2f": f"{v:{f}}" + (f" ± {sig[n]:{f}}" if n in sig else "")  # noqa: E731
    d_names = (cu.FISHEYE_D_NAMES if calib.is_fisheye else cu.PINHOLE_D_NAMES)[: np.asarray(D).size]
    dist = ", ".join(f"{n} {v:.5g}" + (f" ± {sig[n]:.2g}" if n in sig else "") for n, v in zip(d_names, np.asarray(D).ravel()))
    fov_sig = ang.get("fov_sigma_deg") or {}
    fov_txt = ", ".join(f"{k} {v:.2f}" + (f" ± {fov_sig[k]:.2f}" if isinstance(fov_sig.get(k), (int, float)) else "") + " deg"
                        for k, v in fov.items() if math.isfinite(v))
    lines = [
        f"Calibration   {p}",
        f"Camera        {calib.camera_name}  ({calib.image_width}x{calib.image_height})",
        f"Model         {calib.model}" + (f"  ({calib.metadata['model_selected_by']})" if calib.metadata.get("model_selected_by") else ""),
        f"fx, fy        {pm('fx', K[0, 0])}, {pm('fy', K[1, 1])} px",
        f"cx, cy        {pm('cx', K[0, 2])}, {pm('cy', K[1, 2])} px",
        f"Distortion    {dist}",
        f"Field of view {fov_txt}",
    ]
    if sig:
        lines.append(f"  (± values are 1-sigma, {unc.get('sigma_from', 'see the uncertainty section')})")
    center = np.array([[K[0, 2], K[1, 2]]])
    W, H = calib.image_size
    uu, vv = np.meshgrid(np.linspace(0, W - 1, 33), np.linspace(0, H - 1, max(2, round(33 * H / W))))
    ifov_grid = np.max(cio.pixel_angular_size(np.column_stack([uu.ravel(), vv.ravel()]), calib), axis=1)
    ifov_c = float(np.max(cio.pixel_angular_size(center, calib)))
    lines.append(f"Pixel angle   {math.radians(ifov_c) * 1000:.3f} mrad ({ifov_c:.4f} deg) at the center, "
                 f"{math.radians(np.nanmin(ifov_grid)) * 1000:.3f}-{math.radians(np.nanmax(ifov_grid)) * 1000:.3f} "
                 "mrad across the image")
    pts = {pt.get("name"): pt for pt in ang.get("points", []) if isinstance(pt, dict)}
    mx = ang.get("max_over_image") or {}
    c = pts.get("center")
    try:
        if c:
            lines.append(f"Angle 1-sigma calibration, camera frame:      az {c['cal_sigma_az_deg']:.4f}, el "
                         f"{c['cal_sigma_el_deg']:.4f} deg at the center; up to "
                         f"{max(mx['cal_sigma_az_deg'], mx['cal_sigma_el_deg']):.4f} deg")
            lines.append(f"              calibration, rotation removed: az {c['rel_sigma_az_deg']:.4f}, el "
                         f"{c['rel_sigma_el_deg']:.4f} deg at the center; up to "
                         f"{max(mx['rel_sigma_az_deg'], mx['rel_sigma_el_deg']):.4f} deg")
            lines.append(f"              corner noise: az {c['det_sigma_az_deg']:.4f}, el {c['det_sigma_el_deg']:.4f} deg "
                         f"at the center (from {ang.get('detection_sigma_from', 'corner residuals')})")
    except (KeyError, TypeError, ValueError):
        pass
    if calib.validation_rms is not None:
        lines.append(f"Held-out RMS  {calib.validation_rms:.3f} px")
    if calib.reprojection_error_rms is not None:
        lines.append(f"Fit RMS       {calib.reprojection_error_rms:.3f} px")
    ho = (unc.get("reprojection_px") or {}).get("held_out") if isinstance(unc.get("reprojection_px"), dict) else None
    if isinstance(ho, dict) and "p95" in ho:
        lines.append(f"  held-out per axis: u {ho['rms_du']:.3f} px, v {ho['rms_dv']:.3f} px RMS; "
                     f"95% of corners within {ho['p95']:.2f} px")
    if calib.images_used is not None:
        lines.append(f"Frames used   {calib.images_used}")
    for k in ("board", "created", "opencv_version", "source"):
        if k in calib.metadata:
            lines.append(f"{k.replace('_', ' ').capitalize():<13} {calib.metadata[k]}")
    if isinstance(calib.metadata.get("frame_rate_fps"), (int, float)):
        lines.append(f"Frame rate    {calib.metadata['frame_rate_fps']:g} fps")
    if target_size is not None:
        r_c = cu.detection_range_m(target_size, min_pixels, ifov_c)
        r_g = cu.detection_range_m(target_size, min_pixels, ifov_grid)
        lines.append(
            f"Range bound   a {target_size:g} m target spans {min_pixels:g} px out to about {r_c:,.0f} m at the center "
            f"({np.nanmin(r_g):,.0f}-{np.nanmax(r_g):,.0f} m across the image); "
            "range = size / (pixels x pixel angle)"
        )
    if unc.get("files"):
        lines.append(f"Uncertainty   {unc.get('folder', p.parent)}: " + ", ".join(str(f) for f in unc["files"]))
    if image:
        img = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise InputError(f"Could not read image {image}")
        und = cio.Undistorter(calib, balance=balance, fov_scale=fov_scale).undistort(img)
        gap = np.full((img.shape[0], 12, 3), 255, np.uint8)
        outp = p.parent / f"undistorted_{Path(image).stem}.png"
        cv2.imwrite(str(outp), np.hstack([img, gap, und]))
        lines.append(f"Preview       {outp}  (original left, undistorted right)")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- CLI
# --------------------------------------------------------------------------- check (validate on new photos)
CHECK_VIEWS = 30  # most photos in one check
CHECK_PAGE_ROWS = 7  # photos per page of check.png
CHECK_MAX_ROUNDS = 5
RATIO_GOOD, RATIO_OK = 1.5, 2.0  # verification RMS / training RMS
PATTERN_MIN_CORNERS = 15  # corners a region needs before its errors are judged
PATTERN_OK_PX, PATTERN_POOR_PX = 0.3, 0.6  # consistent (same-direction) error in one region
REGION_NAMES = (("top-left", "top", "top-right"), ("left", "center", "right"),
                ("bottom-left", "bottom", "bottom-right"))
STRAIGHT_GOOD_PX, STRAIGHT_OK_PX = 1.0, 2.0
CHECK_PLOT_WIDTH = 1600  # photos are shrunk to this width in check.png
CHECK_MIN_VIEWS = 1
CHECK_TARGETS = (
    ("center", "Hold the board in the CENTER of the screen, facing the camera"),
    ("top_left", "Move the board to the TOP-LEFT corner of the screen"),
    ("top_right", "Move the board to the TOP-RIGHT corner of the screen"),
    ("bottom_left", "Move the board to the BOTTOM-LEFT corner of the screen"),
    ("bottom_right", "Move the board to the BOTTOM-RIGHT corner of the screen"),
    ("tilted", "Hold the board near the center, TILTED 30-50 degrees"),
    ("close", "Bring the board CLOSE, so it fills most of the screen"),
)
_NICE_MAGNIFY = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)


def line_deviation(points: np.ndarray) -> float:
    """Largest distance (px) of the points from their best-fit straight line (total least squares)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    c = p.mean(axis=0)
    _u, _s, vt = np.linalg.svd(p - c, full_matrices=False)
    return float(np.max(np.abs((p - c) @ vt[1])))


def grid_straightness(corners: np.ndarray, cols: int, rows: int) -> float:
    """Worst deviation from straight over every row and column of board corners (px)."""
    g = np.asarray(corners, dtype=np.float64).reshape(rows, cols, 2)
    return max([line_deviation(g[r]) for r in range(rows)] + [line_deviation(g[:, c]) for c in range(cols)])


def _to_pixels(xy: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Normalized image coordinates -> pixels of an ideal (distortion-free) camera with matrix P."""
    return np.column_stack([P[0, 0] * xy[:, 0] + P[0, 1] * xy[:, 1] + P[0, 2], P[1, 1] * xy[:, 1] + P[1, 2]])


@dataclasses.dataclass
class CheckView:
    frame_id: str
    corners: np.ndarray  # detected (P, 2)
    pred: np.ndarray  # predicted with K, D and the solved pose
    pinhole: np.ndarray  # predicted with K, no distortion, same pose
    rvec: np.ndarray
    tvec: np.ndarray
    straight_before: float  # px, in the photo
    straight_after: float  # px, after undistortion (ideal camera with the same K)
    distance: float  # board center from the camera, in board units
    tilt: float  # degrees
    preview: Optional[np.ndarray] = None  # RGB, shrunk by `scale`
    undist_preview: Optional[np.ndarray] = None
    undist_corners: Optional[np.ndarray] = None  # in undistorted-image pixels (full size)
    scale: float = 1.0
    zoom: Optional[np.ndarray] = None  # RGB close-up around the worst corner, full resolution
    zoom_origin: Tuple[int, int] = (0, 0)  # its top-left pixel in the photo

    @property
    def err(self) -> np.ndarray:
        d = self.corners - self.pred
        return np.hypot(d[:, 0], d[:, 1])

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(self.err ** 2)))

    @property
    def mean(self) -> float:
        return float(np.mean(self.err))

    @property
    def distortion_shift(self) -> float:
        """How far the lens distortion moves these corners (px): prediction with D vs without."""
        d = self.pred - self.pinhole
        return float(np.max(np.hypot(d[:, 0], d[:, 1])))


@dataclasses.dataclass
class CheckOutcome:
    views: List[CheckView]
    rms: float  # verification, pooled over every corner
    mean: float
    ratio: Optional[float]  # verification RMS / training RMS
    grades: Dict[str, str]  # test -> GOOD / OK / POOR
    verdict: str  # VERIFIED / VERIFIED, with notes / NOT VERIFIED
    straight_after: float
    straight_before: float
    out_dir: Path
    summary: str


def error_regions(views: Sequence[CheckView], W: int, H: int) -> List[Dict[str, Any]]:
    """Errors pooled over all photos in a 3x3 grid of the image: corners, RMS, and the average error vector.

    Random errors average out; an average error that stays large means the model is off in that region.
    """
    pts = np.concatenate([v.corners for v in views])
    d = np.concatenate([v.corners - v.pred for v in views])
    ci = np.clip((pts[:, 0] * 3 // W).astype(int), 0, 2)
    ri = np.clip((pts[:, 1] * 3 // H).astype(int), 0, 2)
    out = []
    for r in range(3):
        for c in range(3):
            m = (ri == r) & (ci == c)
            reg: Dict[str, Any] = {"region": REGION_NAMES[r][c], "corners": int(m.sum())}
            if m.any():
                mv = d[m].mean(axis=0)
                reg.update(bias_px=float(np.hypot(mv[0], mv[1])), rms_px=float(np.sqrt(np.mean(np.sum(d[m] ** 2, axis=1)))))
            out.append(reg)
    return out


def _training_stats(calib: CalibrationResult) -> Dict[str, Dict[str, Any]]:
    """Training (final fit) and held-out error from the calibration file, mean included when saved."""
    unc = calib.metadata.get("uncertainty") if isinstance(calib.metadata.get("uncertainty"), dict) else {}
    rep_ = unc.get("reprojection_px") if isinstance(unc.get("reprojection_px"), dict) else {}
    fit = rep_.get("final_fit") if isinstance(rep_.get("final_fit"), dict) else {}
    held = rep_.get("held_out") if isinstance(rep_.get("held_out"), dict) else {}
    return {
        "fit": {"rms": fit.get("rms", calib.reprojection_error_rms), "mean": fit.get("mean"),
                "views": fit.get("views", calib.images_used)},
        "held": {"rms": held.get("rms", calib.validation_rms), "mean": held.get("mean"), "views": held.get("views")},
    }


def _calib_file(p: os.PathLike) -> Path:
    """A calibration YAML, or a run folder holding calibration.yaml (or a camera folder holding latest.yaml)."""
    p = Path(p)
    if p.is_dir():
        for name in ("calibration.yaml", "latest.yaml"):
            if (p / name).is_file():
                return p / name
        raise InputError(f"No calibration.yaml or latest.yaml in {p}.")
    return p


def _magnify_for(views: Sequence[CheckView], width: int) -> int:
    """Arrow magnification so the larger errors show as roughly 4% of the image width."""
    e = np.concatenate([v.err for v in views])
    p95 = float(np.percentile(e, 95)) if e.size else 0.0
    if p95 <= 0:
        return 1
    want = 0.04 * width / p95
    return max([m for m in _NICE_MAGNIFY if m <= want] or [1])


def analyze_check_views(calib: CalibrationResult, dets: Sequence[Detection], cols: int, rows: int,
                        square: Optional[float], frames: Optional[Dict[int, np.ndarray]] = None) -> Tuple[List[CheckView], List[str]]:
    """Solve each board's pose with K and D fixed, then compare predictions with what was detected."""
    model = "equidistant" if calib.is_fisheye else calib.model
    K = np.asarray(calib.K, dtype=np.float64)
    D = np.asarray(calib.D, dtype=np.float64)
    ds = Dataset(list(dets), cols, rows, square, calib.image_size)
    center = np.array([(cols - 1) / 2.0, (rows - 1) / 2.0, 0.0]) * (square or 1.0)
    und = cio.Undistorter(calib, balance=1.0) if frames else None
    views: List[CheckView] = []
    notes: List[str] = []
    for d in dets:
        c = np.asarray(d.corners, dtype=np.float64)
        pose = solve_pose(model, ds, c, K, D)
        if pose is None:
            notes.append(f"{d.frame_id}: the board's position could not be solved; skipped.")
            continue
        r, t = pose
        pred = project_points(model, ds.obj, r, t, K, D)
        pin, _ = cv2.projectPoints(ds.obj, r, t, K, np.zeros(5))
        xy = cio.undistort_normalized(c, calib)
        if not np.all(np.isfinite(xy)) or not np.all(np.isfinite(pred)):
            notes.append(f"{d.frame_id}: some corners could not be undistorted; skipped.")
            continue
        R, _ = cv2.Rodrigues(np.asarray(r, dtype=np.float64).reshape(3, 1))
        cc_ = R @ center + np.asarray(t, dtype=np.float64).reshape(3)
        v = CheckView(
            frame_id=d.frame_id, corners=c, pred=pred, pinhole=np.asarray(pin, np.float64).reshape(-1, 2),
            rvec=np.asarray(r, np.float64).reshape(3), tvec=np.asarray(t, np.float64).reshape(3),
            straight_before=grid_straightness(c, cols, rows), straight_after=grid_straightness(_to_pixels(xy, K), cols, rows),
            distance=float(np.linalg.norm(cc_)), tilt=float(view_angles([r], [t], center)[0]),
        )
        if frames is not None and d.index in frames and und is not None:
            img = frames[d.index]
            W = img.shape[1]
            s = min(1.0, CHECK_PLOT_WIDTH / float(W))
            shrink = (lambda im: cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)) if s < 1 else (lambda im: im)
            v.preview = cv2.cvtColor(shrink(img), cv2.COLOR_BGR2RGB)
            v.undist_preview = cv2.cvtColor(shrink(und.undistort(img)), cv2.COLOR_BGR2RGB)
            v.undist_corners = _to_pixels(xy, und.new_camera_matrix)
            v.scale = s
            # close-up of the worst corner and its neighbours, at full resolution
            k = int(np.argmax(v.err))
            g = c.reshape(rows, cols, 2)
            spacing = float(np.median(np.hypot(*np.diff(g, axis=1).reshape(-1, 2).T)))
            half = int(max(8, round(0.8 * spacing)))  # the worst corner and its nearest neighbours
            x0 = int(np.clip(round(c[k, 0]) - half, 0, max(0, img.shape[1] - 2 * half)))
            y0 = int(np.clip(round(c[k, 1]) - half, 0, max(0, img.shape[0] - 2 * half)))
            v.zoom = cv2.cvtColor(img[y0:y0 + 2 * half, x0:x0 + 2 * half], cv2.COLOR_BGR2RGB)
            v.zoom_origin = (x0, y0)
        views.append(v)
    return views, notes


def save_check_png(path: Path, views: Sequence[CheckView], calib: CalibrationResult, cols: int, rows: int,
                   mag: Optional[int] = None, first: int = 1, total: Optional[int] = None) -> None:
    plt = _pyplot()
    W, H = calib.image_size
    n = len(views)
    mag = mag or _magnify_for(views, W)
    unit = 6.0  # inches per photo panel
    fig_w = 3 * unit + unit * H / W  # three photo panels and a square close-up
    row_h = unit * H / W + 0.75
    fig, axes = plt.subplots(n, 4, figsize=(fig_w, row_h * n), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1, 1, H / W]})
    fig.patch.set_facecolor("white")
    dot = dict(s=10, facecolors="white", edgecolors=C_TEXT, linewidths=0.6, zorder=3)
    for i, v in enumerate(views):
        s = v.scale
        # 1. prediction with K and D vs detection
        ax = axes[i, 0]
        if v.preview is not None:
            ax.imshow(v.preview)
        p, c = v.pred * s, v.corners * s
        dd = (v.corners - v.pred) * mag * s
        ax.quiver(p[:, 0], p[:, 1], dd[:, 0], dd[:, 1], angles="xy", scale_units="xy", scale=1, color=C_ORANGE,
                  width=0.0035, headwidth=4, zorder=4)
        ax.scatter(c[:, 0], c[:, 1], **dot)
        if v.zoom is not None:  # where the close-up comes from
            zx, zy = v.zoom_origin
            ax.add_patch(plt.Rectangle((zx * s, zy * s), v.zoom.shape[1] * s, v.zoom.shape[0] * s, fill=False,
                                       edgecolor=C_TEXT, linewidth=1.2, zorder=5))
        ax.set_title(f"{first + i}. {v.frame_id}: K and D predict the corners to {v.rms:.2f} px RMS, max {float(v.err.max()):.2f} px\n"
                     f"(orange arrows = error, magnified x{mag})", fontsize=9, color=C_TEXT)
        # 2. what the distortion does: the same prediction with D = 0
        ax = axes[i, 1]
        if v.preview is not None:
            ax.imshow(v.preview)
        q = v.pinhole * s
        for a_, b_ in zip(c, q):
            ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color=C_BLUE, linewidth=0.8, zorder=2)
        ax.scatter(q[:, 0], q[:, 1], s=12, marker="x", color=C_BLUE, linewidths=1.0, zorder=4)
        ax.scatter(c[:, 0], c[:, 1], **dot)
        ax.set_title(f"Without distortion (D = 0, same K and pose): off by up to {v.distortion_shift:.1f} px\n"
                     "(blue x = where an ideal lens would put each corner; actual size)", fontsize=9, color=C_TEXT)
        # 3. undistorted: rows and columns should be straight
        ax = axes[i, 2]
        if v.undist_preview is not None and v.undist_corners is not None:
            ax.imshow(v.undist_preview)
            u = v.undist_corners.reshape(rows, cols, 2) * s
            lines = [u[r] for r in range(rows)] + [u[:, k] for k in range(cols)]
            for pts in lines:
                m = pts.mean(axis=0)
                _u, _s, vt = np.linalg.svd(pts - m, full_matrices=False)
                proj = (pts - m) @ vt[0]
                a_, b_ = m + vt[0] * (proj.min() - 0.3 * np.ptp(proj) / max(1, len(pts) - 1)), \
                    m + vt[0] * (proj.max() + 0.3 * np.ptp(proj) / max(1, len(pts) - 1))
                ax.plot([a_[0], b_[0]], [a_[1], b_[1]], color=C_GREEN, linewidth=0.8, zorder=2)
            ax.scatter(u[..., 0].ravel(), u[..., 1].ravel(), **dot)
        ax.set_title(f"Undistorted with K and D: rows and columns within {v.straight_after:.2f} px of straight\n"
                     f"(in the photo: {v.straight_before:.2f} px; green = straight lines through the corners)",
                     fontsize=9, color=C_TEXT)
        for ax in axes[i][:3]:
            ax.set_xlim(0, W * s)
            ax.set_ylim(H * s, 0)
            ax.axis("off")
        # 4. close-up: detected (o) and reprojected (+) points, MATLAB style, one block = one image pixel
        ax = axes[i, 3]
        if v.zoom is not None:
            zx, zy = v.zoom_origin
            zh, zw = v.zoom.shape[:2]
            ax.imshow(v.zoom, extent=(zx - 0.5, zx + zw - 0.5, zy + zh - 0.5, zy - 0.5), interpolation="nearest")
            m = ((v.corners[:, 0] >= zx - 0.5) & (v.corners[:, 0] <= zx + zw - 0.5)
                 & (v.corners[:, 1] >= zy - 0.5) & (v.corners[:, 1] <= zy + zh - 0.5))
            ax.scatter(v.corners[m, 0], v.corners[m, 1], s=80, facecolors="none", edgecolors=C_GREEN,
                       linewidths=1.8, label="detected", zorder=4)
            ax.scatter(v.pred[m, 0], v.pred[m, 1], s=80, marker="+", color=C_RED, linewidths=1.8,
                       label="reprojected", zorder=5)
            ax.set_xlim(zx - 0.5, zx + zw - 0.5)
            ax.set_ylim(zy + zh - 0.5, zy - 0.5)
            ax.legend(loc="lower right", fontsize=7, framealpha=0.9, borderpad=0.4, handletextpad=0.3)
            ax.set_title(f"Close-up of the worst corner (box at left)\n{float(v.err.max()):.2f} px apart; "
                         "each block is one pixel", fontsize=9, color=C_TEXT)
        ax.set_xticks([])
        ax.set_yticks([])
    total = total or n
    part = f" (photos {first}-{first + n - 1} of {total})" if total > n else ""
    fig.suptitle(f"{calib.camera_name}: what K and D do on {total} new photo(s){part}", fontsize=13, color=C_TEXT)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (row_h * n)))
    fig.savefig(path, dpi=80)
    plt.close(fig)


def save_poses_png(path: Path, obj: np.ndarray, cols: int, rvecs: Sequence[Any], tvecs: Sequence[Any],
                   K: np.ndarray, image_size: Tuple[int, int], units: str, title: str,
                   labels: Optional[Sequence[str]] = None) -> None:
    """Camera at the origin and every board where it was (like MATLAB's showExtrinsics).

    Plotted as right (x), forward (z) and up (-y) from the camera.
    """
    plt = _pyplot()
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: F401  (registers the 3-D projection)

    idx = [0, cols - 1, len(obj) - 1, len(obj) - cols]  # inner-corner rectangle
    boards = []
    for r, t in zip(rvecs, tvecs):
        R, _ = cv2.Rodrigues(np.asarray(r, dtype=np.float64).reshape(3, 1))
        X = (R @ obj[idx].T).T + np.asarray(t, dtype=np.float64).reshape(1, 3)
        boards.append(np.column_stack([X[:, 0], X[:, 2], -X[:, 1]]))  # right, forward, up
    if not boards:
        return
    allp = np.concatenate(boards)
    centers = np.array([b.mean(axis=0) for b in boards])
    dist = np.linalg.norm(centers, axis=1)
    depth = 0.25 * float(np.median(dist))
    W, H = image_size
    Kinv = np.linalg.inv(np.asarray(K, dtype=np.float64))
    fr = []
    for u, v in ((0, 0), (W, 0), (W, H), (0, H)):
        ray = Kinv @ np.array([u, v, 1.0])
        ray = ray / ray[2] * depth
        fr.append([ray[0], ray[2], -ray[1]])
    fr = np.array(fr)
    n = len(boards)
    colors = plt.get_cmap("Blues")(np.linspace(0.45, 0.9, n)) if labels is None else [C_ORANGE] * n

    fig = plt.figure(figsize=(18, 6))
    fig.patch.set_facecolor("white")
    ax = fig.add_subplot(1, 3, 1, projection="3d")
    for b, col in zip(boards, colors):
        ax.add_collection3d(Poly3DCollection([b], facecolors=[col], edgecolors=[C_TEXT], linewidths=0.4, alpha=0.35))
    for p in fr:
        ax.plot([0, p[0]], [0, p[1]], [0, p[2]], color=C_TEXT, linewidth=1)
    ax.plot(*np.vstack([fr, fr[:1]]).T, color=C_TEXT, linewidth=1)
    pts = np.vstack([allp, fr, np.zeros((1, 3))])
    mid = (pts.max(axis=0) + pts.min(axis=0)) / 2
    half = float(np.max(pts.max(axis=0) - pts.min(axis=0))) / 2 * 1.05
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-60)
    ax.set_xlabel(f"right ({units})", fontsize=8)
    ax.set_ylabel(f"forward ({units})", fontsize=8)
    ax.set_zlabel(f"up ({units})", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("3-D view (camera at the origin)", fontsize=10, color=C_TEXT)

    for k, (i, j, name, xl, yl) in enumerate(((0, 1, "Seen from above", "right", "forward"),
                                              (1, 2, "Seen from the side", "forward", "up"))):
        ax = fig.add_subplot(1, 3, 2 + k)
        for b, col in zip(boards, colors):
            loop = np.vstack([b, b[:1]])
            ax.fill(loop[:, i], loop[:, j], color=col, alpha=0.25, linewidth=0)
            ax.plot(loop[:, i], loop[:, j], color=C_TEXT, linewidth=0.5)
        cam = np.vstack([[0, 0, 0], fr[[0, 1]] if k == 0 else fr[[1, 2]], [0, 0, 0]])
        ax.plot(cam[:, i], cam[:, j], color=C_TEXT, linewidth=1.2)
        ax.plot([0], [0], marker="o", color=C_TEXT, markersize=4)
        if labels is not None:
            for c_, lab in zip(centers, labels):
                ax.annotate(lab, (c_[i], c_[j]), fontsize=7, color=C_TEXT, ha="center", va="center")
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(f"{xl} ({units})", fontsize=9, color=C_TEXT2)
        ax.set_ylabel(f"{yl} ({units})", fontsize=9, color=C_TEXT2)
        ax.tick_params(labelsize=8, colors=C_TEXT2)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(name, fontsize=10, color=C_TEXT)
    fig.suptitle(f"{title}: {n} board position(s), {dist.min():.2f}-{dist.max():.2f} {units} from the camera",
                 fontsize=12, color=C_TEXT)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _check_board(cfg: Dict[str, Any], calib: CalibrationResult, args_board: bool, args_square: bool) -> Tuple[int, int, Optional[float]]:
    """Board from the command line if given, else the one the calibration used, else the config."""
    saved = calib.metadata.get("board") if isinstance(calib.metadata.get("board"), dict) else {}
    b = cfg["board"]
    cols, rows = b["cols"], b["rows"]
    if not args_board and saved.get("cols") and saved.get("rows"):
        cols, rows = int(saved["cols"]), int(saved["rows"])
    square = b["square_size_m"]
    if not args_square and saved.get("square_size_m"):
        square = float(saved["square_size_m"])
    return cols, rows, square


def run_check(cfg: Dict[str, Any], source_path: os.PathLike, calibration: Optional[os.PathLike] = None,
              board: Optional[Tuple[int, int, Optional[float]]] = None, max_views: int = CHECK_VIEWS,
              progress: bool = True, make_plots: bool = True) -> CheckOutcome:
    """Test a calibration on photos it has never seen: predicted vs detected corners, and straightness."""
    a = cfg["advanced"]
    calib_path = _calib_file(calibration) if calibration else find_latest_calibration(cfg)
    calib = cio.load_calibration(calib_path)
    cols, rows, square = board or _check_board(cfg, calib, False, False)
    src_path = Path(source_path)
    if not src_path.exists():
        raise InputError(f"Not found: {src_path}")
    source = cio.FrameSource(src_path, a["frame_stride"], a["fps"])
    dets, counts, size = detect_all_frames(source, cols, rows, a["detector"], a["workers"], progress)
    if tuple(size) != tuple(calib.image_size):
        raise ImageSizeError(
            f"These images are {size[0]}x{size[1]} but the calibration is for {calib.image_width}x{calib.image_height}. "
            "Check with photos from the same camera at the same resolution."
        )
    if not dets:
        raise InputError(f"No {cols}x{rows} board found in {source.describe()}. Is --board right? "
                         "Count INNER corners (squares minus 1).")
    max_edge = a["max_edge_width_px"]
    sharp = [d for d in dets if max_edge is None or d.edge_width is None or d.edge_width <= max_edge]
    notes: List[str] = []
    if len(sharp) < len(dets):
        notes.append(f"{len(dets) - len(sharp)} blurry photo(s) skipped (board edge wider than {max_edge:g} px).")
    if not sharp:
        raise InputError("Every photo with the board is too blurry. Hold the board still, add light, "
                         "or allow more blur with --max-edge-width 6.")
    if len(sharp) > max_views:  # most varied photos, like the calibration's own selection
        W, H = size
        F = np.stack([pose_features(d.corners, cols, rows, W, H) for d in sharp])
        pick = farthest_point_sample(F, list(range(len(sharp))), max_views, seed=SEED)
        sharp = [sharp[i] for i in sorted(pick)]
    frames = source.read_frames([d.index for d in sharp]) if make_plots else None
    views, more = analyze_check_views(calib, sharp, cols, rows, square, frames)
    notes += more
    if not views:
        raise CalibrationFailed("No photo could be checked: the board's position could not be solved in any of them.")

    W, H = calib.image_size
    err = np.concatenate([v.err for v in views])
    rms = float(np.sqrt(np.mean(err ** 2)))
    mean = float(np.mean(err))
    s_after = max(v.straight_after for v in views)
    s_before = max(v.straight_before for v in views)
    units = "m" if square else "board squares"
    behind = [v.frame_id for v in views if v.tvec[2] <= 0]
    train = _training_stats(calib)
    t_rms = train["fit"]["rms"]
    ratio = rms / t_rms if t_rms else None
    regions = error_regions(views, W, H)
    tested = [r for r in regions if r["corners"] >= PATTERN_MIN_CORNERS]
    consistent = [r for r in tested if r["bias_px"] > PATTERN_OK_PX and r["bias_px"] > 0.5 * r["rms_px"]]
    worst = max(consistent, key=lambda r: r["bias_px"]) if consistent else None
    missing = [r["region"] for r in regions if r["corners"] < PATTERN_MIN_CORNERS]

    # ---------------- the result table: test, result, grade, pass rule
    grades: Dict[str, str] = {}
    table: List[Tuple[str, str, str, str]] = []

    def add(key: str, test: str, result: str, grade: str, rule: str) -> None:
        grades[key] = grade
        table.append((test, result, grade, rule))

    add("error", "Verification error", f"{rms:.2f} px RMS ({mean:.2f} px mean)",
        _grade(rms, RMS_GOOD, RMS_OK, False), f"under {RMS_GOOD:g} px RMS (OK up to {RMS_OK:g})")
    if ratio is not None:
        add("ratio", "Verification / training", f"{ratio:.2f} ({rms:.2f} / {t_rms:.2f} px RMS)",
            _grade(ratio, RATIO_GOOD, RATIO_OK, False), f"{RATIO_GOOD:g} or less (OK up to {RATIO_OK:g})")
    add("straight", "Straightness", f"{s_after:.2f} px after undistortion ({s_before:.2f} px in the photos)",
        _grade(s_after, STRAIGHT_GOOD_PX, STRAIGHT_OK_PX, False),
        f"under {STRAIGHT_GOOD_PX:g} px (OK up to {STRAIGHT_OK_PX:g})")
    if worst is None:
        add("pattern", "Error pattern", "no consistent error in any region", "GOOD",
            f"no region over {PATTERN_OK_PX:g} px")
    else:
        add("pattern", "Error pattern", f"{worst['bias_px']:.2f} px, same direction, in the {worst['region']}",
            "OK" if worst["bias_px"] <= PATTERN_POOR_PX else "POOR", f"no region over {PATTERN_OK_PX:g} px")
    n_cov = 9 - len(missing)
    add("coverage", "Image covered", f"{n_cov} of 9 regions",
        "GOOD" if n_cov == 9 else ("OK" if n_cov >= 7 else "POOR"), "all 9 regions (OK: 7)")
    if behind:
        add("poses", "Board positions", f"BEHIND the camera in {', '.join(behind)}", "POOR",
            "in front, at the distances you held them")
    else:
        dmin, dmax = min(v.distance for v in views), max(v.distance for v in views)
        add("poses", "Board positions", f"all in front, {dmin:.2f}-{dmax:.2f} {units} away", "GOOD",
            "in front, at the distances you held them")

    fixes = {
        "error": "K and D do not predict new photos to within a pixel.",
        "ratio": "New photos are much worse than the training photos: a camera setting may have changed "
                 "(focus, zoom, resolution), or the model does not generalize.",
        "straight": "Rows stay bent after undistortion: D does not match the lens, or the board is not flat.",
        "pattern": (f"Errors point the same way in the {worst['region']}: the lens model is off there. Calibrate "
                    f"again with more views in that part of the image." if worst else ""),
        "coverage": ("These photos do not reach enough of the image to verify it. Add photos with the board in: "
                     if grades.get("coverage") == "POOR" else "For a complete check, add a photo with the board in: ")
                    + ", ".join(missing) + ".",
        "poses": "A board was solved behind the camera: wrong --board or --square, or the wrong calibration file.",
    }
    poor = [k for k, g in grades.items() if g == "POOR"]
    oks = [k for k, g in grades.items() if g == "OK"]
    if poor:
        verdict = "NOT VERIFIED"
    elif oks:
        verdict = "VERIFIED, with notes"
    else:
        verdict = "VERIFIED"

    out_dir = Path(cfg["output_dir"]) / calib.camera_name / "checks" / cio.run_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    files: List[str] = []
    with open(out_dir / "check_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["photo", "error_rms_px", "error_mean_px", "error_max_px", "distortion_shift_max_px",
                    "straight_before_px", "straight_after_px", f"distance_{'m' if square else 'squares'}", "tilt_deg"])
        for v in views:
            w.writerow([v.frame_id, f"{v.rms:.4f}", f"{v.mean:.4f}", f"{float(v.err.max()):.4f}",
                        f"{v.distortion_shift:.3f}", f"{v.straight_before:.4f}", f"{v.straight_after:.4f}",
                        f"{v.distance:.4f}", f"{v.tilt:.2f}"])
    files.append("check_results.csv")
    if make_plots:
        mag = _magnify_for(views, W)
        pages = [views[k:k + CHECK_PAGE_ROWS] for k in range(0, len(views), CHECK_PAGE_ROWS)]
        for k, page in enumerate(pages):
            name = "check.png" if k == 0 else f"check_{k + 1}.png"
            try:
                save_check_png(out_dir / name, page, calib, cols, rows, mag=mag, first=k * CHECK_PAGE_ROWS + 1,
                               total=len(views))
                files.append(name)
            except Exception as e:  # pictures are a nice-to-have; the numbers are already saved
                _err(f"Note: could not draw {name} ({type(e).__name__}: {e}).")
        try:
            save_poses_png(out_dir / "poses.png", Dataset(sharp, cols, rows, square, size).obj, cols,
                           [v.rvec for v in views], [v.tvec for v in views], calib.K, calib.image_size, units,
                           "Check photos", labels=[str(k + 1) for k in range(len(views))])
            files.append("poses.png")
        except Exception as e:
            _err(f"Note: could not draw poses.png ({type(e).__name__}: {e}).")

    name_w = max(18, max(len(v.frame_id) for v in views) + 2)
    lines = [
        f"Check         {calib_path}",
        f"New photos    {len(views)} from {_source_label(src_path)}",
        "",
        f"{'#':>2}  {'Photo':<{name_w}}{'RMS':>6}{'mean':>7}{'max':>7}{'D moves corners':>18}{'Rows bowed -> after':>23}",
    ]
    for k, v in enumerate(views):
        lines.append(f"{k + 1:>2}  {v.frame_id:<{name_w}}{v.rms:>6.2f}{v.mean:>7.2f}{float(v.err.max()):>7.2f}"
                     f"{'up to ' + format(v.distortion_shift, '.1f') + ' px':>18}"
                     f"{format(v.straight_before, '.2f') + ' -> ' + format(v.straight_after, '.2f') + ' px':>23}")
    fmt = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    fmt_n = lambda x: "-" if x is None else f"{x}"  # noqa: E731
    lines += [
        "",
        f"{'Reprojection error (px)':<34}{'RMS':>6}{'mean':>7}{'photos':>8}",
        f"{'  Training (the calibration fit)':<34}{fmt(train['fit']['rms']):>6}{fmt(train['fit']['mean']):>7}"
        f"{fmt_n(train['fit']['views']):>8}",
        f"{'  Held out during calibration':<34}{fmt(train['held']['rms']):>6}{fmt(train['held']['mean']):>7}"
        f"{fmt_n(train['held']['views']):>8}",
        f"{'  Verification (new photos)':<34}{rms:>6.2f}{mean:>7.2f}{len(views):>8}",
        "  (MATLAB reports the mean column as its \"mean reprojection error\".)",
        "",
    ]
    w1 = max(len(t[0]) for t in table) + 2
    w2 = max(len(t[1]) for t in table) + 2
    lines.append(f"{'Test':<{w1}}{'Result':<{w2}}{'Grade':<7}Pass if")
    for test, result, grade, rule in table:
        lines.append(f"{test:<{w1}}{result:<{w2}}{grade:<7}{rule}")
    for n_ in notes:
        lines.append(f"Note: {n_}")
    lines.append("")
    lines.append(f"Verdict: {verdict}")
    for k in poor + oks:
        if fixes.get(k):
            lines.append(f"  - {fixes[k]}")
    if poor == ["coverage"]:
        lines.append("Next: take more photos (python camcal.py check) and run the check again.")
    elif poor:
        lines.append("Next: fix the cause above, then calibrate again (capture or calibrate) and check again.")
    lines.append(f"Saved {out_dir}: {', '.join(files)}")
    summary = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    return CheckOutcome(views, rms, mean, ratio, grades, verdict, s_after, s_before, out_dir, summary)


class CheckSession:
    """Guides the user through a few check photos (center, corners, tilted, close). No window code."""

    def __init__(self, cols: int, rows: int, calib: CalibrationResult, out_dir: Path,
                 max_edge_width: Optional[float], mirror: bool = True, rounds: int = 1):
        self.rounds = max(1, int(rounds))
        self.cols, self.rows = cols, rows
        self.calib = calib
        self.W, self.H = calib.image_size
        self.out_dir = Path(out_dir)
        self.max_edge = max_edge_width
        self.mirror = mirror
        self.taken: List[str] = []  # target names with a saved photo
        self.taken_corners: Dict[str, List[np.ndarray]] = {}
        self.saved: List[str] = []  # file names
        self.skipped: List[str] = []
        self.prev: Optional[np.ndarray] = None
        self.last_save_t = -1e9
        self.still_px = CAPTURE_STILL_PX * max(1.0, self.W / 1280.0)
        self.obj = make_object_points(cols, rows, 1.0)
        self.center = np.array([(cols - 1) / 2.0, (rows - 1) / 2.0, 0.0])

    def _used(self, name: str) -> int:
        return self.taken.count(name) + self.skipped.count(name)

    def remaining(self) -> List[Tuple[str, str]]:
        return [t for t in CHECK_TARGETS if self._used(t[0]) < self.rounds]

    def this_round(self) -> List[Tuple[str, str]]:
        """Photos still needed in the current round (round 2 starts once round 1 is done)."""
        rem = self.remaining()
        if not rem:
            return []
        r = min(self._used(t[0]) for t in rem)
        return [t for t in rem if self._used(t[0]) == r]

    def is_new(self, name: str, corners: np.ndarray) -> bool:
        """A second photo of the same spot must differ from the first (board moved 4% of the width or more)."""
        for prev in self.taken_corners.get(name, []):
            d = min(float(np.mean(np.linalg.norm(corners - prev, axis=1))),
                    float(np.mean(np.linalg.norm(corners[::-1] - prev, axis=1))))
            if d < 0.04 * self.W:
                return False
        return True

    @property
    def total(self) -> int:
        return len(CHECK_TARGETS) * self.rounds

    @property
    def done(self) -> bool:
        return not self.remaining()

    @property
    def target(self) -> Tuple[str, str]:
        """The photo the window asks for next (any other one still needed in this round is accepted)."""
        rnd = self.this_round()
        return rnd[0] if rnd else CHECK_TARGETS[-1]

    def tilt(self, corners: np.ndarray) -> float:
        xy = cio.undistort_normalized(corners, self.calib)
        if not np.all(np.isfinite(xy)):
            return 0.0
        try:
            ok, r, t = cv2.solvePnP(self.obj, xy, np.eye(3), np.zeros(5), flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            return 0.0
        return float(view_angles([r], [t], self.center)[0]) if ok else 0.0

    def _display(self, corners: np.ndarray) -> np.ndarray:
        """Corner positions as seen on the (possibly mirrored) screen."""
        c = np.asarray(corners, dtype=np.float64).copy()
        if self.mirror:
            c[:, 0] = self.W - 1 - c[:, 0]
        return c

    def target_reached(self, name: str, corners: np.ndarray, tilt: float) -> Tuple[bool, str]:
        """Is the board where this target wants it (in screen terms)? Returns (ok, hint)."""
        c = self._display(corners)
        W, H = self.W, self.H
        cen = c.mean(axis=0)
        span = c.max(axis=0) - c.min(axis=0)
        if name == "center":
            ok = abs(cen[0] - W / 2) < 0.15 * W and abs(cen[1] - H / 2) < 0.15 * H
            if ok and tilt >= 20:
                return False, "Face the board straight at the camera"
            return ok, "Move the board to the center"
        if name in ("top_left", "top_right", "bottom_left", "bottom_right"):
            cx = 0.0 if name.endswith("left") else W - 1.0
            cy = 0.0 if name.startswith("top") else H - 1.0
            near = float(np.min(np.hypot(c[:, 0] - cx, c[:, 1] - cy))) < 0.15 * math.hypot(W, H)
            side = (cen[0] < W / 2) == name.endswith("left") and (cen[1] < H / 2) == name.startswith("top")
            return near and side, "Move the board further into the corner (blue box)"
        if name == "tilted":
            middle = abs(cen[0] - W / 2) < 0.25 * W and abs(cen[1] - H / 2) < 0.25 * H
            if not middle:
                return False, "Bring the board nearer the center"
            return tilt >= TILT_DEG + 5, f"Tilt the board more ({tilt:.0f} deg now, need 30)"
        if name == "close":
            return bool(span[0] >= 0.6 * W or span[1] >= 0.6 * H), "Bring the board closer"
        return False, ""

    def skip(self) -> None:
        if not self.done:
            self.skipped.append(self.target[0])

    def process(self, bgr: np.ndarray, t: float, force: bool = False) -> Dict[str, Any]:
        gray = _to_gray(bgr)
        corners = detect_board_fast(gray, self.cols, self.rows)
        state: Dict[str, Any] = {"corners": corners, "saved": False}
        if self.done:
            state["status"] = "All photos taken"
            return state
        if corners is None:
            self.prev = None
            state["status"] = "Show the whole board to the camera"
            return state
        motion = None
        if self.prev is not None:
            motion = float(min(np.mean(np.linalg.norm(corners - self.prev, axis=1)),
                               np.mean(np.linalg.norm(corners[::-1] - self.prev, axis=1))))
        self.prev = corners
        edge = board_edge_width(gray, self.cols, self.rows, corners)
        tilt = self.tilt(corners)
        want = self.target[0]
        ok, hint = self.target_reached(want, corners, tilt)
        if not ok:  # any other photo still needed in this round counts too, in any order
            for name, _txt in self.this_round():
                if name != want and self.target_reached(name, corners, tilt)[0] and self.is_new(name, corners):
                    want, ok = name, True
                    break
        if ok and not self.is_new(want, corners):
            ok, hint = False, "This spot already has a photo: move or turn the board a little"
        sharp = self.max_edge is None or edge is None or edge <= self.max_edge
        still = motion is not None and motion <= self.still_px
        if not force:
            if not ok:
                state["status"] = hint
                return state
            if not sharp:
                state["status"] = f"Too blurry ({edge:.1f} px): hold still or add light"
                return state
            if not still or t - self.last_save_t < CAPTURE_MIN_GAP_S:
                state["status"] = "Good spot. Hold still..."
                return state
        label = want  # file names describe the saved (unmirrored) photo, not the mirrored screen
        if self.mirror and want.endswith(("left", "right")):
            label = want.replace("left", "R").replace("right", "left").replace("R", "right")
        name = f"check_{len(self.saved) + 1:02d}_{label}.png"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(self.out_dir / name), bgr):
            raise InputError(f"Could not write {self.out_dir / name}. Check the folder is writable.")
        self.saved.append(name)
        self.taken.append(want)
        self.taken_corners.setdefault(want, []).append(np.asarray(corners, dtype=np.float64).copy())
        self.last_save_t = t
        state.update(saved=True, status=f"Saved photo {len(self.saved)} ({want.replace('_', ' ')})")
        return state

    def target_box(self) -> Optional[Tuple[int, int, int, int]]:
        """Screen rectangle to show for the current target."""
        if self.done:
            return None
        W, H = self.W, self.H
        name = self.target[0]
        bw, bh = int(0.35 * W), int(0.35 * H)
        if name in ("center", "tilted"):
            return (W - bw) // 2, (H - bh) // 2, (W + bw) // 2, (H + bh) // 2
        if name == "close":
            return int(0.15 * W), int(0.15 * H), int(0.85 * W), int(0.85 * H)
        x0 = 0 if name.endswith("left") else W - bw
        y0 = 0 if name.startswith("top") else H - bh
        return x0, y0, x0 + bw, y0 + bh

    def draw(self, frame: np.ndarray, state: Dict[str, Any]) -> np.ndarray:
        img = frame.copy()
        if state.get("corners") is not None:
            cv2.drawChessboardCorners(img, (self.cols, self.rows), state["corners"].reshape(-1, 1, 2).astype(np.float32), True)
        if self.mirror:
            img = cv2.flip(img, 1)
        if state.get("saved"):
            cv2.rectangle(img, (0, 0), (img.shape[1] - 1, img.shape[0] - 1), BGR_GREEN, 14)
        box = self.target_box()
        if box is not None:
            cv2.rectangle(img, (box[0] + 3, box[1] + 3), (box[2] - 3, box[3] - 3), BGR_BLUE, 4)
        y = 30
        nxt = None if self.done else self.target[0]
        for name, _txt in CHECK_TARGETS:
            got = self.taken.count(name)
            full = self._used(name) >= self.rounds
            mark = ("[x]" if full and got else "[-]" if full else "[>]" if name == nxt else "[ ]")
            count = f" {got}/{self.rounds}" if self.rounds > 1 else ""
            _put_text(img, f"{mark} {name.replace('_', ' ')}{count}", (12, y), BGR_GREEN if mark == "[x]" else BGR_WHITE, 0.55)
            y += 24
        _put_text(img, state.get("status", ""), (12, y + 8), BGR_YELLOW)
        if not self.done:
            _put_text(img, f"Photo {len(self.saved) + 1} of {self.total - len(self.skipped)}: {self.target[1]}",
                      (12, img.shape[0] - 44), BGR_WHITE)
        _put_text(img, "SPACE save now   S skip this one   Q finish and check   ESC cancel", (12, img.shape[0] - 14),
                  (200, 200, 200), 0.5)
        return img


def run_check_capture(cfg: Dict[str, Any], calib: CalibrationResult, cols: int, rows: int, device: Any,
                      show_window: bool = True, mirror: bool = True, size: Optional[Tuple[int, int]] = None,
                      limit_frames: Optional[int] = None, rounds: int = 1) -> Optional[Path]:
    """Guided photos for `check`. Returns the folder, or None if cancelled or nothing was saved."""
    a = cfg["advanced"]
    if show_window:
        _check_display()
    w, h = size or calib.image_size
    cap, first, live, src_fps = open_camera(device, w, h)
    H, W = first.shape[:2]
    if (W, H) != tuple(calib.image_size):
        cap.release()
        raise ImageSizeError(f"The camera gives {W}x{H} but the calibration is for {calib.image_width}x{calib.image_height}. "
                             "Use the same resolution (--width, --height) or check a different calibration.")
    out_dir = Path("captures") / f"{calib.camera_name}_check_{cio.run_stamp()}"
    session = CheckSession(cols, rows, calib, out_dir, a["max_edge_width_px"], mirror, rounds)
    _info(f"Check photos will be saved to {out_dir}. Follow the instructions in the window "
          f"({session.total} photos: center, the four corners, tilted, close"
          + (f"; {session.rounds} rounds" if session.rounds > 1 else "") + ").")
    win = "camcal check"
    t0 = time.monotonic()
    k = 0
    frame = first
    aborted = False
    try:
        while True:
            t = (time.monotonic() - t0) if live else k / src_fps
            force = False
            if show_window and k > 0:
                key = _wait_key(1)
                if key == 27:
                    aborted = True
                    break
                if key in (ord("q"), ord("Q")):
                    break
                if key in (ord("s"), ord("S")):
                    session.skip()
                force = key == 32
            state = session.process(frame, t, force=force)
            if state["saved"] and not show_window:
                _info(f"  saved {session.saved[-1]}")
            if show_window:
                _show(win, session.draw(frame, state))
                try:
                    if k > 2 and cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    pass
            if session.done:
                if show_window:
                    _show(win, session.draw(frame, dict(state, status="Done! Checking...")))
                    _wait_key(800)
                break
            k += 1
            if limit_frames and k >= limit_frames:
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                if live:
                    _err("The camera stopped sending images.")
                break
    finally:
        cap.release()
        if show_window:
            _close_windows()
    if aborted:
        _info("Cancelled." + (f" The saved photos are kept in {out_dir}." if session.saved else ""))
        return None
    if len(session.saved) < CHECK_MIN_VIEWS:
        _err("No check photos were saved. Hold the whole board in the blue box and keep it still for a moment.")
        return None
    _info(f"Took {len(session.saved)} check photo(s) in {out_dir}")
    return out_dir


# --------------------------------------------------------------------------- compare (repeatability)
Z_GOOD, Z_OK = 2.0, 3.0  # parameter difference in combined sigmas
ANGLE_GOOD_PX, ANGLE_OK_PX = 0.5, 1.0  # angle disagreement (rotation removed), in pixels


@dataclasses.dataclass
class CompareOutcome:
    rows: List[Dict[str, Any]]  # per parameter: name, a, b, diff, sigma_a, sigma_b, z
    max_z: Optional[float]
    angle_px: float  # largest disagreement anywhere in the image, rotation removed, in pixels
    angle_deg: float
    frame_deg: float  # the same in the camera frame (rotation kept)
    rotation_deg: float
    grades: Dict[str, str]
    verdict: str
    out_dir: Path
    summary: str


def latest_runs(cfg: Dict[str, Any], n: int = 2) -> List[Path]:
    """The n most recent run folders (with a calibration.yaml) for this camera, newest last."""
    cam = Path(cfg["output_dir"]) / cfg["camera_name"]
    runs = sorted(p for p in cam.glob("2*") if (p / "calibration.yaml").is_file()) if cam.is_dir() else []
    if len(runs) < n:
        raise InputError(
            f"Found {len(runs)} calibration run(s) in {cam}; comparing needs two. Calibrate twice "
            "(two separate sessions), or give two calibration files: python camcal.py compare A.yaml B.yaml"
        )
    return runs[-n:]


def run_compare(cfg: Dict[str, Any], path_a: os.PathLike, path_b: os.PathLike) -> CompareOutcome:
    """Two independent calibrations of the same camera: do they agree within their stated uncertainty?"""
    pa, pb = _calib_file(path_a), _calib_file(path_b)
    A, B = cio.load_calibration(pa), cio.load_calibration(pb)
    if A.image_size != B.image_size:
        raise ImageSizeError(f"A is for {A.image_width}x{A.image_height} images and B for {B.image_width}x{B.image_height}: "
                             "they are not calibrations of the same camera setup.")
    notes: List[str] = []
    grades: Dict[str, str] = {}

    # ---------------- parameters, in combined sigmas
    rows_: List[Dict[str, Any]] = []
    ua = A.metadata.get("uncertainty") if isinstance(A.metadata.get("uncertainty"), dict) else {}
    ub = B.metadata.get("uncertainty") if isinstance(B.metadata.get("uncertainty"), dict) else {}
    same_model = A.is_fisheye == B.is_fisheye and np.asarray(A.D).size == np.asarray(B.D).size
    if same_model:
        d_names = (cu.FISHEYE_D_NAMES if A.is_fisheye else cu.PINHOLE_D_NAMES)[: np.asarray(A.D).size]
        names = list(cu.INTRINSIC_NAMES) + list(d_names)
        lay = cu.ParamLayout(names, A.D, A.is_fisheye)
        va, vb = lay.pack(A.K, A.D), lay.pack(B.K, B.D)
        sa = dict(zip(ua.get("parameters", []), ua.get("sigma", []))) if ua.get("sigma") else {}
        sb = dict(zip(ub.get("parameters", []), ub.get("sigma", []))) if ub.get("sigma") else {}
        for k, n in enumerate(names):
            fixed = n not in sa and n not in sb and va[k] == 0 and vb[k] == 0
            if fixed:
                continue  # a term both fits held at zero (tangential off)
            s_a, s_b = sa.get(n), sb.get(n)
            z = None
            if s_a is not None and s_b is not None and (s_a > 0 or s_b > 0):
                z = abs(vb[k] - va[k]) / math.hypot(s_a, s_b)
            rows_.append({"name": n, "a": float(va[k]), "b": float(vb[k]), "diff": float(vb[k] - va[k]),
                          "sigma_a": s_a, "sigma_b": s_b, "z": z})
        zs = [r["z"] for r in rows_ if r["z"] is not None]
        max_z = max(zs) if zs else None
        if max_z is not None:
            grades["params"] = _grade(max_z, Z_GOOD, Z_OK, False)
        else:
            notes.append("One of the files has no uncertainty section, so the parameters cannot be tested "
                         "against their sigmas. Recalibrate with camcal to get one.")
        for u, lab in ((ua, "A"), (ub, "B")):
            if str(u.get("sigma_from", "")).startswith("analytic"):
                notes.append(f"{lab}'s sigmas are the analytic estimate, which is optimistic; differences may look "
                             "larger in sigmas than they are. Calibrate without --no-bootstrap.")
    else:
        max_z = None
        notes.append(f"A uses {A.model} and B uses {B.model}: their parameters mean different things, so only the "
                     "angles are compared.")

    # ---------------- angles: where does each calibration say every pixel points?
    W, H = A.image_size
    uu, vv = np.meshgrid(np.linspace(0, W - 1, 41), np.linspace(0, H - 1, max(2, round(41 * H / W))))
    pts = np.column_stack([uu.ravel(), vv.ravel()])
    za, zb = cio.pixels_to_azel(pts, A), cio.pixels_to_azel(pts, B)
    ok = np.all(np.isfinite(za), axis=1) & np.all(np.isfinite(zb), axis=1)
    diff = (zb - za)[ok]
    frame = np.hypot(diff[:, 0], diff[:, 1])
    M = cu.rotation_effect(za[ok])
    omega = np.linalg.lstsq(M.reshape(-1, 3), diff.reshape(-1), rcond=None)[0]
    res = diff - np.einsum("nir,r->ni", M, omega)
    res_n = np.hypot(res[:, 0], res[:, 1])
    ifov = np.max(cio.pixel_angular_size(pts[ok], A), axis=1)
    res_px = res_n / ifov
    k_max = int(np.argmax(res_px))
    u_m, v_m = pts[ok][k_max]
    where = REGION_NAMES[min(2, int(v_m * 3 // H))][min(2, int(u_m * 3 // W))]
    angle_px, angle_deg = float(res_px[k_max]), float(res_n[k_max])
    frame_deg = float(frame.max())
    rotation_deg = float(np.degrees(np.linalg.norm(omega)))
    grades["angles"] = _grade(angle_px, ANGLE_GOOD_PX, ANGLE_OK_PX, False)

    poor = [k for k, g in grades.items() if g == "POOR"]
    verdict = "NOT REPEATABLE" if poor else ("REPEATABLE, with notes" if "OK" in grades.values() else "REPEATABLE")

    out_dir = Path(cfg["output_dir"]) / A.camera_name / "compares" / cio.run_stamp()
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "compare.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["parameter", "a", "b", "b_minus_a", "sigma_a", "sigma_b", "difference_in_sigmas"])
        for r in rows_:
            w.writerow([r["name"], repr(r["a"]), repr(r["b"]), repr(r["diff"]),
                        "" if r["sigma_a"] is None else r["sigma_a"], "" if r["sigma_b"] is None else r["sigma_b"],
                        "" if r["z"] is None else f"{r['z']:.3f}"])

    lines = [
        f"Compare       A: {pa}  ({A.model}, {A.metadata.get('created', '')})",
        f"              B: {pb}  ({B.model}, {B.metadata.get('created', '')})",
        "",
    ]
    if rows_:
        lines.append(f"{'Parameter':<11}{'A':>16}{'B':>16}{'B - A':>13}{'in sigmas':>11}")
        for r in rows_:
            big = abs(r["a"]) >= 10
            f_ = (lambda x: f"{x:.2f}") if big else (lambda x: f"{x:.5f}")
            pm = lambda v, s_: f_(v) + ("" if s_ is None else f" ±{s_:.2g}")  # noqa: E731
            zt = "-" if r["z"] is None else f"{r['z']:.1f}" + (" !" if r["z"] > Z_OK else "")
            lines.append(f"{r['name']:<11}{pm(r['a'], r['sigma_a']):>16}{pm(r['b'], r['sigma_b']):>16}"
                         f"{f_(r['diff']):>13}{zt:>11}")
        lines.append("")
    table = []
    if "params" in grades:
        n_over = sum(1 for r in rows_ if r["z"] is not None and r["z"] > Z_GOOD)
        worst = max((r for r in rows_ if r["z"] is not None), key=lambda r: r["z"])
        over = "none" if n_over == 0 else str(n_over)
        table.append(("Parameters", f"largest difference {max_z:.1f} sigma ({worst['name']}); {over} over {Z_GOOD:g} sigma",
                      grades["params"], f"all within {Z_GOOD:g} sigma (OK: {Z_OK:g})"))
    table.append(("Angles", f"{angle_px:.2f} px ({angle_deg:.4f} deg) at most, in the {where}",
                  grades["angles"], f"under {ANGLE_GOOD_PX:g} px (OK up to {ANGLE_OK_PX:g}), rotation removed"))
    w1 = max(len(t[0]) for t in table) + 2
    w2 = max(len(t[1]) for t in table) + 2
    lines.append(f"{'Test':<{w1}}{'Result':<{w2}}{'Grade':<7}Pass if")
    for t in table:
        lines.append(f"{t[0]:<{w1}}{t[1]:<{w2}}{t[2]:<7}{t[3]}")
    lines.append(f"In the camera frame the two differ by up to {frame_deg:.4f} deg; {rotation_deg:.4f} deg of that is "
                 "one common rotation (mostly the principal point), which a boresight calibration absorbs.")
    for n_ in notes:
        lines.append(f"Note: {n_}")
    lines.append("")
    lines.append(f"Verdict: {verdict}")
    if "params" in poor:
        lines.append("  - Some parameters differ by more than their uncertainty allows: something changed between the "
                     "two sessions (focus, zoom, temperature), or the uncertainty is underestimated.")
    if "angles" in poor:
        lines.append(f"  - The two calibrations point pixels in the {where} in noticeably different directions. This "
                     "usually means one or both had few board views there, so the lens model is guessing. Look at the "
                     "coverage map in each run's report.png, capture more views there, and calibrate again.")
    lines.append(f"Saved {out_dir}: compare.csv, summary.txt")
    summary = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    return CompareOutcome(rows_, max_z, angle_px, angle_deg, frame_deg, rotation_deg, grades, verdict, out_dir, summary)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # bad arguments exit 1 (not argparse's 2)
        self.print_usage(sys.stderr)
        self.exit(1, f"Error: {message}\n")


def _parse_board(s: str) -> Tuple[int, int]:
    m = re.fullmatch(r"\s*(\d+)\s*[xX×*,]\s*(\d+)\s*", str(s))
    if not m:
        raise ConfigError(f"--board must look like 10x7 (inner corners across x down), got {s!r}.")
    return int(m.group(1)), int(m.group(2))


def overrides_from_args(args: argparse.Namespace) -> Dict[str, Any]:
    o: Dict[str, Any] = {}
    if getattr(args, "board", None):
        o["board.cols"], o["board.rows"] = _parse_board(args.board)
    mapping = {
        "square": "board.square_size_m",
        "camera_name": "camera_name",
        "output_dir": "output_dir",
        "model": "model",
        "max_frames": "advanced.max_frames",
        "detector": "advanced.detector",
        "max_edge_width": "advanced.max_edge_width_px",
        "stride": "advanced.frame_stride",
        "workers": "advanced.workers",
        "fps": "advanced.fps",
    }
    for attr, key in mapping.items():
        v = getattr(args, attr, None)
        if v is not None:
            o[key] = v
    if getattr(args, "no_bootstrap", False):
        o["advanced.bootstrap_resamples"] = 0
    return o


def _add_settings(p: argparse.ArgumentParser, solver: bool = True) -> None:
    g = p.add_argument_group("settings (override config.yaml)")
    g.add_argument("--config", help="config file (default: ./config.yaml, then the one next to camcal.py)")
    g.add_argument("--board", metavar="COLSxROWS", help="INNER corners across x down, e.g. 10x7 (squares minus 1)")
    g.add_argument("--square", metavar="METERS", help="square size in meters, e.g. 0.024 (optional; K and D do not need it)")
    g.add_argument("--camera-name", dest="camera_name", help="name for the output folder")
    g.add_argument("--output-dir", dest="output_dir", help="where results go (default ./calib_out)")
    if solver:
        g.add_argument("--model", help="auto (default), plumb_bob, rational_polynomial or equidistant (fisheye)")
        g.add_argument("--max-frames", dest="max_frames", help="most frames used in a fit (default 60)")
        g.add_argument("--max-edge-width", dest="max_edge_width", metavar="PX",
                       help="reject boards blurrier than this (default 4.0; 'none' turns the check off)")
        g.add_argument("--detector", help="classic (default) or sb")
        g.add_argument("--stride", help="video: analyse every Nth frame (default: about 8 per second)")
        g.add_argument("--workers", help="parallel detection threads (default: CPU count, max 8)")


def build_parser() -> argparse.ArgumentParser:
    fmt = argparse.RawDescriptionHelpFormatter
    p = _Parser(
        prog="camcal",
        description="Camera calibration in one command. Start with `capture`, or `calibrate` a video you already have.",
        formatter_class=fmt,
        epilog=(
            "everyday commands:\n"
            "  capture     guided capture with live feedback, then calibrates (easiest)\n"
            "  calibrate   calibrate from a video file or a folder of images\n"
            "  inspect     show a calibration (the latest one by default)\n"
            "  check       test a calibration on new photos (guides you if you give none)\n"
            "  compare     do two calibrations of the same camera agree? (repeatability)\n"
            "  record      record a plain video with a live overlay\n"
            "  board       make a printable checkerboard (PDF + PNG)\n"
            "advanced:\n"
            "  sweep       how many frames are enough? (plot; writes no calibration)\n\n"
            "example:\n"
            "  python camcal.py capture --board 10x7\n"
        ),
    )
    p.add_argument("--version", action="version", version=f"camcal {CAMCAL_VERSION} (OpenCV {cv2.__version__})")
    sub = p.add_subparsers(dest="command", metavar="command", parser_class=_Parser)

    s = sub.add_parser("capture", help="guided capture, then calibrate (easiest)", formatter_class=fmt,
                       description="Opens the camera, tells you where to hold the board, saves sharp new views "
                                   "automatically, then calibrates.",
                       epilog="example:\n  python camcal.py capture --board 10x7")
    s.add_argument("--device", help="camera number (default 0) or a video file to replay")
    s.add_argument("--width", type=int, help="requested width (default 1280)")
    s.add_argument("--height", type=int, help="requested height (default 720)")
    s.add_argument("--no-calibrate", action="store_true", help="only save the views")
    s.add_argument("--no-mirror", action="store_true",
                   help="do not mirror the preview (use when the camera faces away from you)")
    s.add_argument("--no-window", action="store_true", help="no preview window (for testing with a video file)")
    s.add_argument("--no-bootstrap", dest="no_bootstrap", action="store_true",
                   help="skip the bootstrap refits (uncertainty from the analytic estimate only; faster)")
    s.add_argument("--limit-frames", type=int, help=argparse.SUPPRESS)
    _add_settings(s)

    s = sub.add_parser("calibrate", help="calibrate from a video or image folder", formatter_class=fmt,
                       description="Finds the board in every frame, picks the most varied views, fits the lens model, "
                                   "checks it on held-out frames and prints a plain-English verdict.",
                       epilog="example:\n  python camcal.py calibrate video/run.avi --board 10x7")
    s.add_argument("source", help="video file or folder of images")
    s.add_argument("--no-cache", action="store_true", help="re-scan the video even if detections were saved before")
    s.add_argument("--no-report", action="store_true", help="skip report.png and uncertainty.png")
    s.add_argument("--no-bootstrap", dest="no_bootstrap", action="store_true",
                   help="skip the bootstrap refits (uncertainty from the analytic estimate only; faster)")
    s.add_argument("--fps", help="frame rate of an image folder saved from a video stream (e.g. 5)")
    _add_settings(s)

    s = sub.add_parser("inspect", help="show a calibration", formatter_class=fmt,
                       description="Prints K, D, field of view and accuracy. With --image, writes an undistorted preview "
                                   "next to the calibration file.",
                       epilog="example:\n  python camcal.py inspect --image some_photo.png")
    s.add_argument("calibration", nargs="?", help="calibration YAML (default: the latest)")
    s.add_argument("--image", help="also undistort this image")
    s.add_argument("--balance", type=float, default=0.0, help="0 = crop to valid pixels (default), 1 = keep everything")
    s.add_argument("--fov-scale", dest="fov_scale", type=float, default=1.0, help="fisheye only: >1 zooms out")
    s.add_argument("--target-size", dest="target_size", type=float, metavar="METERS",
                   help="print the range at which a target this size spans --min-pixels pixels")
    s.add_argument("--min-pixels", dest="min_pixels", type=float, default=1.0, metavar="N",
                   help="pixels the target must span for --target-size (default 1)")
    _add_settings(s, solver=False)

    s = sub.add_parser("check", help="test a calibration on new photos (guided if you give none)", formatter_class=fmt,
                       description="Shows what K and D do on photos the calibration never saw: predicted vs detected "
                                   "corners, the same prediction without distortion, and whether rows of corners are "
                                   "straight after undistortion. Without a folder or video, opens the camera and guides "
                                   "you through 7 photos (center, four corners, tilted, close).",
                       epilog="examples:\n  python camcal.py check                      # guided, latest calibration\n"
                              "  python camcal.py check --rounds 2             # 14 photos, for a report\n"
                              "  python camcal.py check new_photos/ --calibration calib_out/blackfly/latest.yaml")
    s.add_argument("source", nargs="?", help="folder of new photos or a video (default: open the camera and guide you)")
    s.add_argument("--calibration", help="calibration YAML to check (default: the latest)")
    s.add_argument("--rounds", type=int, default=1,
                   help="guided mode: rounds of the 7 photos (2 = 14 photos; recommended for a report)")
    s.add_argument("--views", type=int, default=CHECK_VIEWS, help=f"most photos to check (default {CHECK_VIEWS})")
    s.add_argument("--device", help="camera number (default 0) or a video file to replay")
    s.add_argument("--width", type=int, help="requested width (default: the calibration's)")
    s.add_argument("--height", type=int, help="requested height (default: the calibration's)")
    s.add_argument("--no-mirror", action="store_true", help="do not mirror the preview")
    s.add_argument("--no-window", action="store_true", help="no preview window (for testing with a video file)")
    s.add_argument("--fps", help="frame rate of an image folder saved from a video stream (e.g. 5)")
    s.add_argument("--max-edge-width", dest="max_edge_width", metavar="PX",
                   help="skip photos blurrier than this (default 4.0; 'none' turns the check off)")
    s.add_argument("--limit-frames", type=int, help=argparse.SUPPRESS)
    _add_settings(s, solver=False)

    s = sub.add_parser("compare", help="do two calibrations of the same camera agree? (repeatability)",
                       formatter_class=fmt,
                       description="Compares two independent calibrations of the same camera: each parameter's "
                                   "difference in combined sigmas, and how differently they point each pixel "
                                   "(with one common rotation removed, since a boresight calibration absorbs it).",
                       epilog="examples:\n  python camcal.py compare --camera-name blackfly   # the two latest runs\n"
                              "  python camcal.py compare calib_out/blackfly/20261203_101500 calib_out/blackfly/20261203_140200")
    s.add_argument("calibrations", nargs="*", metavar="CALIBRATION",
                   help="two calibration files or run folders (default: the two latest runs for --camera-name)")
    _add_settings(s, solver=False)

    s = sub.add_parser("record", help="record a plain video", formatter_class=fmt,
                       description="Records an MJPG .avi with a live board and coverage overlay. "
                                   "Most people should use `capture` instead.",
                       epilog="example:\n  python camcal.py record --board 10x7")
    s.add_argument("--device", help="camera number (default 0)")
    s.add_argument("--width", type=int, help="requested width (default 1280)")
    s.add_argument("--height", type=int, help="requested height (default 720)")
    s.add_argument("--out", help="output .avi (default captures/<camera_name>_<time>.avi)")
    s.add_argument("--no-window", action="store_true", help="no preview window")
    s.add_argument("--limit-frames", type=int, help=argparse.SUPPRESS)
    _add_settings(s, solver=False)

    s = sub.add_parser("board", help="make a printable checkerboard", formatter_class=fmt,
                       description="Writes a PDF and PNG checkerboard that fits the paper. Print at 100% (Actual size).",
                       epilog="example:\n  python camcal.py board --board 10x7 --paper letter")
    s.add_argument("--square-mm", dest="square_mm", type=float, help="square size in mm (default: largest that fits)")
    s.add_argument("--paper", choices=sorted(PAPER_MM), default="letter")
    s.add_argument("--out", help="output name without extension")
    _add_settings(s, solver=False)

    s = sub.add_parser("sweep", help="advanced: how many frames are enough?", formatter_class=fmt,
                       description="Fits with 5, 10, 15... frames and plots training vs held-out error. "
                                   "Diagnostic only: writes no calibration file.",
                       epilog="example:\n  python camcal.py sweep video/run.avi --board 10x7")
    s.add_argument("source", help="video file or folder of images")
    s.add_argument("--no-cache", action="store_true", help="re-scan instead of using saved detections")
    s.add_argument("--fps", help="frame rate of an image folder saved from a video stream (e.g. 5)")
    _add_settings(s)
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    try:
        cfg, _cfg_path = cio.load_config(args.config, overrides_from_args(args))
        a = cfg["advanced"]
        if args.command in ("capture", "record"):
            if args.width:
                a["record_width"] = args.width
            if args.height:
                a["record_height"] = args.height
            device = args.device if args.device is not None else a["record_device"]
            if args.command == "capture":
                return run_capture(cfg, device, show_window=not args.no_window,
                                   calibrate_after=not args.no_calibrate, limit_frames=args.limit_frames,
                                   mirror=not args.no_mirror)
            return run_record(cfg, device, args.out, show_window=not args.no_window, limit_frames=args.limit_frames)
        if args.command == "calibrate":
            outcome = run_calibration(cfg, args.source, use_cache=not args.no_cache, make_report=not args.no_report)
            print(outcome.summary, end="")
            return 0
        if args.command == "sweep":
            _d, _rec, text = run_sweep(cfg, args.source, use_cache=not args.no_cache)
            print(text, end="")
            return 0
        if args.command == "check":
            if args.views < 1:
                raise ConfigError("--views must be at least 1.")
            if not 1 <= args.rounds <= CHECK_MAX_ROUNDS:
                raise ConfigError(f"--rounds must be 1 to {CHECK_MAX_ROUNDS}.")
            calib_path = _calib_file(args.calibration) if args.calibration else find_latest_calibration(cfg)
            calib = cio.load_calibration(calib_path)
            cols, rows, square = _check_board(cfg, calib, bool(getattr(args, "board", None)),
                                              getattr(args, "square", None) is not None)
            source = args.source
            if source is None:
                size = None
                if args.width or args.height:
                    size = (args.width or calib.image_width, args.height or calib.image_height)
                device = args.device if args.device is not None else a["record_device"]
                source = run_check_capture(cfg, calib, cols, rows, device, show_window=not args.no_window,
                                           mirror=not args.no_mirror, size=size, limit_frames=args.limit_frames,
                                           rounds=args.rounds)
                if source is None:
                    return 2
            outcome = run_check(cfg, source, calib_path, (cols, rows, square), args.views)
            print(outcome.summary, end="")
            return 0
        if args.command == "compare":
            if not args.calibrations:
                pa, pb = latest_runs(cfg)
            elif len(args.calibrations) == 2:
                pa, pb = args.calibrations
            else:
                raise ConfigError("Give two calibrations to compare, or none to compare the two latest runs.")
            print(run_compare(cfg, pa, pb).summary, end="")
            return 0
        if args.command == "inspect":
            if args.target_size is not None and not (args.target_size > 0 and args.min_pixels > 0):
                raise ConfigError("--target-size and --min-pixels must be greater than 0.")
            print(run_inspect(cfg, args.calibration, args.image, args.balance, args.fov_scale,
                              args.target_size, args.min_pixels), end="")
            return 0
        if args.command == "board":
            b = cfg["board"]
            sq_mm = args.square_mm
            if sq_mm is None and b["square_size_m"]:
                sq_mm = round(b["square_size_m"] * 1000.0, 3)
            pdf, png, sq = make_board(b["cols"], b["rows"], sq_mm, args.paper, args.out)
            print(f"Wrote {pdf} and {png}: {b['cols']}x{b['rows']} inner corners, {sq:g} mm squares.")
            print("Print the PDF at 100% (Actual size), then measure 10 squares with a ruler to confirm the size.")
            print("Tape it to something rigid and flat (a clipboard or foam board).")
            return 0
    except CamcalError as e:
        _err(f"Error: {e}")
        return e.exit_code
    except KeyboardInterrupt:
        _err("Stopped.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
