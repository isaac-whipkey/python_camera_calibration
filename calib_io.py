"""calib_io.py - configuration, calibration files, frame reading and undistortion.

This module is the reusable half of camcal. It has no command-line code and no
solver logic, so downstream projects can simply do:

    from calib_io import load_calibration, Undistorter, pixels_to_rays

    calib = load_calibration("calib_out/my_camera/latest.yaml")
    undistort = Undistorter(calib)            # builds the remap tables once
    clean = undistort(frame)                  # fast per-frame call
    rays = pixels_to_rays([[640, 360]], calib)  # unit bearing vectors

Works with OpenCV 4.8+ and 5.x.
"""
from __future__ import annotations

import copy
import dataclasses
import datetime as _dt
import difflib
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

CAMCAL_VERSION = "1.0.0"


# --------------------------------------------------------------------------- errors
class CamcalError(Exception):
    """Base error. `exit_code` is what the CLI returns."""

    exit_code = 1


class ConfigError(CamcalError):
    """Bad config file or command-line value (exit code 1)."""

    exit_code = 1


class InputError(CamcalError):
    """Missing/unreadable input file, folder or camera (exit code 1)."""

    exit_code = 1


class ImageSizeError(InputError, ValueError):
    """An image does not match the calibration's resolution (exit code 1)."""


class CalibrationFailed(CamcalError):
    """The data could not produce a calibration (exit code 2)."""

    exit_code = 2


# --------------------------------------------------------------------------- OpenCV 4/5
def get_calib_flag(name: str) -> int:
    """Return a fisheye calibration flag by name on OpenCV 4.x and 5.x.

    OpenCV 4 keeps these as cv2.fisheye.CALIB_*; OpenCV 5 moved them to cv2.CALIB_*
    with different integer values, so never hardcode the numbers.
    """
    val = getattr(cv2.fisheye, name, None)
    if val is None:
        val = getattr(cv2, name, None)
    if val is None:
        raise AttributeError(f"OpenCV {cv2.__version__} has no flag '{name}'")
    return int(val)


def opencv_version() -> str:
    return str(cv2.__version__)


# --------------------------------------------------------------------------- config
MODELS = ("auto", "plumb_bob", "rational_polynomial", "equidistant")
SOLVER_MODELS = ("plumb_bob", "rational_polynomial", "equidistant")
DETECTORS = ("classic", "sb")
MATRIX_FORMATS = ("flat", "nested")

DEFAULT_CONFIG: Dict[str, Any] = {
    "camera_name": "my_camera",
    "model": "auto",
    "output_dir": "./calib_out",
    "board": {"cols": 10, "rows": 7, "square_size_m": None},
    "advanced": {
        "detector": "classic",
        "frame_stride": None,
        "fps": None,
        "max_edge_width_px": 4.0,
        "max_frames": 60,
        "bootstrap_resamples": 100,
        "workers": None,
        "yaml_matrix_format": "flat",
        "strict_ros": False,
        "record_device": 0,
        "record_width": 1280,
        "record_height": 720,
    },
}

_NONE_WORDS = {"none", "null", "off", ""}


def _is_none_word(v: Any) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() in _NONE_WORDS)


def _check_int(key: str, v: Any, lo: int, hi: int, allow_none: bool = False) -> Optional[int]:
    if allow_none and (_is_none_word(v) or (isinstance(v, str) and v.strip().lower() == "auto")):
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise ConfigError(f"{key} must be a whole number between {lo} and {hi} (got {v!r}).")
    try:
        f = float(v)
    except ValueError:
        raise ConfigError(f"{key} must be a whole number between {lo} and {hi} (got {v!r}).") from None
    if not f.is_integer() or not (lo <= f <= hi):
        extra = " or null" if allow_none else ""
        raise ConfigError(f"{key} must be a whole number between {lo} and {hi}{extra} (got {v!r}).")
    return int(f)


def _check_float(key: str, v: Any, lo: float, hi: float, allow_none: bool = False) -> Optional[float]:
    if allow_none and _is_none_word(v):
        return None
    if isinstance(v, bool):
        raise ConfigError(f"{key} must be a number (got {v!r}).")
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ConfigError(f"{key} must be a number (got {v!r}).") from None
    if not math.isfinite(f) or not (lo < f <= hi):
        raise ConfigError(f"{key} must be greater than {lo} and at most {hi} (got {v!r}).")
    return f


def _check_choice(key: str, v: Any, choices: Sequence[str], aliases: Optional[Dict[str, str]] = None) -> str:
    s = str(v).strip().lower()
    if aliases and s in aliases:
        s = aliases[s]
    if s not in choices:
        raise ConfigError(f"{key} must be one of: {', '.join(choices)} (got {v!r}).")
    return s


def _check_bool(key: str, v: Any) -> bool:
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "yes", "1", "on"):
        return True
    if s in ("false", "no", "0", "off"):
        return False
    raise ConfigError(f"{key} must be true or false (got {v!r}).")


MODEL_ALIASES = {
    "pinhole": "plumb_bob",
    "rational": "rational_polynomial",
    "fisheye": "equidistant",
    "kannala_brandt": "equidistant",
    "kb": "equidistant",
}


def _all_dotted_keys() -> List[str]:
    keys = []
    for k, v in DEFAULT_CONFIG.items():
        if isinstance(v, dict):
            keys += [f"{k}.{kk}" for kk in v]
        else:
            keys.append(k)
    return keys


def _unknown_key_error(where: str, key: str, allowed: Sequence[str]) -> ConfigError:
    pool = list(allowed) + _all_dotted_keys() + [k.split(".")[-1] for k in _all_dotted_keys()]
    guess = difflib.get_close_matches(str(key), pool, n=1, cutoff=0.6)
    hint = f" Did you mean '{guess[0]}'?" if guess else ""
    full = f"{where}.{key}" if where else str(key)
    return ConfigError(f"Unknown setting '{full}'.{hint} Allowed here: {', '.join(allowed)}.")


def validate_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Check every key and value; return a cleaned copy. Raises ConfigError."""
    if not isinstance(cfg, dict):
        raise ConfigError("The config file must contain key: value settings.")
    out = copy.deepcopy(cfg)
    for k in out:
        if k not in DEFAULT_CONFIG:
            raise _unknown_key_error("", k, list(DEFAULT_CONFIG))
    for section in ("board", "advanced"):
        sec = out.get(section)
        if sec is None:
            out[section] = copy.deepcopy(DEFAULT_CONFIG[section])
            continue
        if not isinstance(sec, dict):
            raise ConfigError(f"'{section}' must be a group of settings (indented key: value lines).")
        for k in sec:
            if k not in DEFAULT_CONFIG[section]:
                raise _unknown_key_error(section, k, list(DEFAULT_CONFIG[section]))

    name = str(out.get("camera_name") or "").strip()
    if not name or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.\-]*", name):
        raise ConfigError(
            f"camera_name must use only letters, numbers, '_', '-' or '.' (got {out.get('camera_name')!r})."
        )
    out["camera_name"] = name
    out["model"] = _check_choice("model", out.get("model", "auto"), MODELS, MODEL_ALIASES)
    out["output_dir"] = str(Path(str(out.get("output_dir") or "./calib_out")).expanduser())

    b = out["board"]
    b["cols"] = _check_int("board.cols", b.get("cols"), 3, 60)
    b["rows"] = _check_int("board.rows", b.get("rows"), 3, 60)
    sq = b.get("square_size_m")
    if _is_none_word(sq):
        b["square_size_m"] = None
    else:
        sqf = _check_float("board.square_size_m", sq, 0.0, 1e9)
        if sqf > 1.0:
            raise ConfigError(
                f"board.square_size_m is in meters; {sqf:g} m is too large. "
                f"Did you mean {sqf / 1000:g} (that is {sqf:g} mm)?"
            )
        b["square_size_m"] = sqf

    a = out["advanced"]
    a["detector"] = _check_choice("advanced.detector", a.get("detector", "classic"), DETECTORS)
    a["frame_stride"] = _check_int("advanced.frame_stride", a.get("frame_stride"), 1, 1000, allow_none=True)
    a["fps"] = _check_float("advanced.fps", a.get("fps"), 0.0, 10000.0, allow_none=True)
    boot = _check_int("advanced.bootstrap_resamples", a.get("bootstrap_resamples", 100), 0, 5000)
    if 0 < boot < 20:
        raise ConfigError(f"advanced.bootstrap_resamples must be 0 (off) or at least 20 (got {boot}).")
    a["bootstrap_resamples"] = boot
    mew = a.get("max_edge_width_px")
    if isinstance(mew, str) and mew.strip().lower() in ("auto", "default"):
        mew = DEFAULT_CONFIG["advanced"]["max_edge_width_px"]
    a["max_edge_width_px"] = _check_float("advanced.max_edge_width_px", mew, 0.0, 100.0, allow_none=True)
    a["max_frames"] = _check_int("advanced.max_frames", a.get("max_frames", 60), 10, 2000)
    a["workers"] = _check_int("advanced.workers", a.get("workers"), 1, 128, allow_none=True)
    a["yaml_matrix_format"] = _check_choice(
        "advanced.yaml_matrix_format", a.get("yaml_matrix_format", "flat"), MATRIX_FORMATS
    )
    a["strict_ros"] = _check_bool("advanced.strict_ros", a.get("strict_ros", False))
    dev = a.get("record_device", 0)
    if isinstance(dev, str) and not dev.strip().isdigit():
        a["record_device"] = dev.strip()  # a video file path also works (handy for testing)
    else:
        a["record_device"] = _check_int("advanced.record_device", dev, 0, 99)
    a["record_width"] = _check_int("advanced.record_width", a.get("record_width", 1280), 160, 8192)
    a["record_height"] = _check_int("advanced.record_height", a.get("record_height", 720), 120, 8192)
    return out


def _deep_merge(base: Dict[str, Any], top: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in top.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def find_config_file(explicit: Optional[str] = None) -> Optional[Path]:
    """Explicit path, else ./config.yaml, else config.yaml next to this file."""
    if explicit:
        p = Path(explicit).expanduser()
        if not p.is_file():
            raise ConfigError(f"Config file not found: {p}")
        return p
    for cand in (Path.cwd() / "config.yaml", Path(__file__).resolve().parent / "config.yaml"):
        if cand.is_file():
            return cand
    return None


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Optional[Path]]:
    """Defaults <- config file <- overrides (dotted keys), validated before anything runs.

    Returns (config, path_of_config_file_or_None). Never modifies the file.
    """
    cfg_path = find_config_file(path)
    from_file: Dict[str, Any] = {}
    if cfg_path is not None:
        try:
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        except yaml.YAMLError as e:
            raise ConfigError(f"Could not read {cfg_path}: {e}") from None
        if loaded is None:
            loaded = {}
        if not isinstance(loaded, dict):
            raise ConfigError(f"{cfg_path} must contain key: value settings.")
        for k in loaded:
            if k not in DEFAULT_CONFIG:
                err = _unknown_key_error("", k, list(DEFAULT_CONFIG))
                raise ConfigError(f"{cfg_path}: {err}")
        from_file = loaded
    merged = _deep_merge(DEFAULT_CONFIG, from_file)
    if cfg_path is not None:
        try:
            validate_config(merged)
        except ConfigError as e:
            raise ConfigError(f"{cfg_path}: {e}") from None
    for dotted, value in (overrides or {}).items():
        node = merged
        parts = dotted.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value
    try:
        return validate_config(merged), cfg_path
    except ConfigError as e:
        if not overrides:
            raise
        raise ConfigError(f"Command-line option: {e}") from None


# --------------------------------------------------------------------------- calibration files
CANONICAL_MODEL = {
    "plumb_bob": "plumb_bob",
    "pinhole": "plumb_bob",
    "radtan": "plumb_bob",
    "rational_polynomial": "rational_polynomial",
    "rational": "rational_polynomial",
    "equidistant": "equidistant",
    "fisheye": "equidistant",
    "kannala_brandt": "equidistant",
}

ROS_KEYS = (
    "camera_name",
    "image_width",
    "image_height",
    "distortion_model",
    "camera_matrix",
    "distortion_coefficients",
    "rectification_matrix",
    "projection_matrix",
)


def normalize_distortion(D: Any, model: str) -> np.ndarray:
    """Fisheye -> (4,1); pinhole family -> (1,N). One shape in memory, whatever the file says."""
    d = np.asarray(D, dtype=np.float64).reshape(-1)
    if model == "equidistant":
        if d.size != 4:
            raise InputError(f"An equidistant (fisheye) model needs 4 distortion coefficients, found {d.size}.")
        return d.reshape(4, 1)
    if d.size not in (4, 5, 8, 12, 14):
        raise InputError(f"Unexpected number of distortion coefficients for {model}: {d.size}.")
    return d.reshape(1, -1)


@dataclasses.dataclass(frozen=True)
class CalibrationResult:
    """A camera calibration. K is (3,3); D is (4,1) for equidistant, (1,N) otherwise."""

    camera_name: str
    image_width: int
    image_height: int
    model: str
    K: np.ndarray
    D: np.ndarray
    reprojection_error_rms: Optional[float] = None
    validation_rms: Optional[float] = None
    images_used: Optional[int] = None
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)
    R: Optional[np.ndarray] = None
    P: Optional[np.ndarray] = None

    @property
    def is_fisheye(self) -> bool:
        return self.model == "equidistant"

    @property
    def image_size(self) -> Tuple[int, int]:
        return (int(self.image_width), int(self.image_height))

    def rectification(self) -> np.ndarray:
        return np.eye(3) if self.R is None else np.asarray(self.R, dtype=np.float64)

    def projection(self) -> np.ndarray:
        if self.P is not None:
            return np.asarray(self.P, dtype=np.float64)
        return np.hstack([np.asarray(self.K, dtype=np.float64), np.zeros((3, 1))])


def _matrix_node(M: np.ndarray, layout: str) -> Dict[str, Any]:
    M = np.atleast_2d(np.asarray(M, dtype=np.float64))
    data = [float(x) for x in M.reshape(-1)] if layout == "flat" else [[float(x) for x in row] for row in M]
    return {"rows": int(M.shape[0]), "cols": int(M.shape[1]), "data": data}


def _parse_matrix(node: Any, name: str) -> np.ndarray:
    if not isinstance(node, dict) or "data" not in node:
        raise InputError(f"'{name}' must have rows, cols and data.")
    try:
        arr = np.asarray(node["data"], dtype=np.float64)
    except (TypeError, ValueError):
        raise InputError(f"'{name}.data' must be a list of numbers.") from None
    rows, cols = node.get("rows"), node.get("cols")
    if rows is None or cols is None:
        return np.atleast_2d(arr)
    flat = arr.reshape(-1)
    if flat.size != int(rows) * int(cols):
        raise InputError(f"'{name}' says {rows}x{cols} but has {flat.size} numbers.")
    return flat.reshape(int(rows), int(cols))


def calibration_to_dict(result: CalibrationResult, matrix_layout: str = "flat", strict_ros: bool = False) -> Dict[str, Any]:
    if matrix_layout not in MATRIX_FORMATS:
        raise ValueError(f"matrix_layout must be one of {MATRIX_FORMATS}")
    D = np.asarray(result.D, dtype=np.float64).reshape(1, -1)  # ROS convention: rows 1, cols N
    doc: Dict[str, Any] = {
        "camera_name": result.camera_name,
        "image_width": int(result.image_width),
        "image_height": int(result.image_height),
        "distortion_model": result.model,
        "camera_matrix": _matrix_node(result.K, matrix_layout),
        "distortion_coefficients": _matrix_node(D, matrix_layout),
        "rectification_matrix": _matrix_node(result.rectification(), matrix_layout),
        "projection_matrix": _matrix_node(result.projection(), matrix_layout),
    }
    if strict_ros:
        return doc

    def _f(x: Optional[float]) -> Optional[float]:
        return None if x is None else float(x)

    doc["reprojection_error_rms"] = _f(result.reprojection_error_rms)
    doc["validation_rms"] = _f(result.validation_rms)
    doc["images_used"] = None if result.images_used is None else int(result.images_used)
    for k, v in result.metadata.items():
        if k not in doc:
            doc[k] = v
    return doc


def save_calibration(
    result: CalibrationResult,
    path: os.PathLike,
    matrix_layout: str = "flat",
    strict_ros: bool = False,
) -> Path:
    """Write a ROS camera_info compatible YAML (plus camcal metadata unless strict_ros)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = calibration_to_dict(result, matrix_layout, strict_ros)
    header = (
        f"# Camera calibration written by camcal {CAMCAL_VERSION} (OpenCV {opencv_version()}).\n"
        "# Load it with: from calib_io import load_calibration\n"
    )
    text = header + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=100)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_calibration(path: os.PathLike) -> CalibrationResult:
    """Read camcal, ROS and legacy calibration YAML files.

    Accepts flat or nested matrix data, 4x1 or 1xN distortion, and treats
    reprojection_error_rms / reprojectionError / validation_rms / images_used as optional.
    """
    path = Path(path)
    if not path.is_file():
        raise InputError(f"Calibration file not found: {path}")
    try:
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise InputError(f"Could not read {path}: {e}") from None
    if not isinstance(doc, dict):
        raise InputError(f"{path} is not a calibration file.")
    for req in ("image_width", "image_height", "camera_matrix", "distortion_coefficients"):
        if req not in doc:
            raise InputError(f"{path} is missing '{req}'.")
    K = _parse_matrix(doc["camera_matrix"], "camera_matrix")
    if K.shape != (3, 3):
        raise InputError(f"camera_matrix must be 3x3, found {K.shape[0]}x{K.shape[1]}.")
    D_raw = _parse_matrix(doc["distortion_coefficients"], "distortion_coefficients")
    model_name = doc.get("distortion_model")
    if model_name is None:
        model = "equidistant" if D_raw.size == 4 else "plumb_bob"
    else:
        model = CANONICAL_MODEL.get(str(model_name).strip().lower())
        if model is None:
            raise InputError(f"Unsupported distortion_model '{model_name}' in {path}.")
    D = normalize_distortion(D_raw, model)
    R = _parse_matrix(doc["rectification_matrix"], "rectification_matrix") if "rectification_matrix" in doc else None
    P = _parse_matrix(doc["projection_matrix"], "projection_matrix") if "projection_matrix" in doc else None

    def _opt_float(*keys: str) -> Optional[float]:
        for k in keys:
            v = doc.get(k)
            if v is not None:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
        return None

    rms = _opt_float("reprojection_error_rms", "reprojectionError")
    val = _opt_float("validation_rms")
    used = doc.get("images_used")
    used = int(used) if isinstance(used, (int, float)) and not isinstance(used, bool) else None
    known = set(ROS_KEYS) | {"reprojection_error_rms", "reprojectionError", "validation_rms", "images_used"}
    meta = {k: v for k, v in doc.items() if k not in known}
    return CalibrationResult(
        camera_name=str(doc.get("camera_name") or path.stem),
        image_width=int(doc["image_width"]),
        image_height=int(doc["image_height"]),
        model=model,
        K=K,
        D=D,
        reprojection_error_rms=rms,
        validation_rms=val,
        images_used=used,
        metadata=meta,
        R=R,
        P=P,
    )


# --------------------------------------------------------------------------- frame sources
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
ASSUMED_FOLDER_FPS = 24.0
MIN_VIDEO_FOLDER_FRAMES = 150  # fewer numbered images are treated as separate photos, not video frames
TIMESTAMPS_FILE = "timestamps.json"
TARGET_ANALYSIS_FPS = 8.0  # auto stride analyses about this many frames per second of video


@dataclasses.dataclass
class Frame:
    index: int  # position in the source: video frame number, or image position in sorted order
    frame_id: str  # "frame_000123" for videos, file name for folders
    timestamp: Optional[float]  # seconds; None when the source has no time order
    image: np.ndarray


def _natural_key(name: str) -> List[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


class FrameSource:
    """Streams frames from a video file or an image folder, one at a time (constant memory).

    Only the main thread reads from it; detection workers get finished frames.
    """

    def __init__(self, source: os.PathLike, stride: Optional[int] = None, fps: Optional[float] = None):
        """fps: frame rate to assume (for image folders saved from a video stream, or a wrong video header)."""
        self.path = Path(source).expanduser()
        self.unreadable = 0
        self.timing_note: Optional[str] = None
        self._fps_given = float(fps) if fps else None
        if self.path.is_dir():
            self.kind = "folder"
            self._init_folder()
        elif self.path.is_file():
            self.kind = "video"
            self._init_video()
        else:
            raise InputError(f"Input not found: {self.path}  (give a video file or a folder of images)")
        if stride is None:
            stride = self._auto_stride()
        self.stride = max(1, int(stride))

    # ---------------- setup
    def _init_video(self) -> None:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise InputError(f"Could not open video: {self.path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)  # approximate for some containers
        cap.release()
        reported = fps if math.isfinite(fps) and 0 < fps <= 1000 else None
        if self._fps_given is not None:
            fps = self._fps_given
            if reported is not None and abs(reported / fps - 1) > 0.01:
                self.timing_note = f"Used {fps:g} fps (--fps) instead of the {reported:g} fps the video reports."
        elif reported is None:
            self.timing_note = "The video did not report a frame rate; assumed 30 fps (use --fps to set it)."
            fps = 30.0
        self.fps = fps
        self.total = total if total > 0 else None
        self.ordered = True
        self._files: List[Path] = []
        self._times: Optional[List[float]] = None

    def _init_folder(self) -> None:
        files = [p for p in self.path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
        files.sort(key=lambda p: _natural_key(p.name))
        if not files:
            raise InputError(f"No images found in {self.path} (looked for {', '.join(sorted(IMAGE_EXTS))}).")
        self._files = files
        self.total = len(files)
        self.fps = self._fps_given
        self._times = None
        self.ordered = False
        self._numbered = False
        ts_path = self.path / TIMESTAMPS_FILE
        if ts_path.is_file():
            try:
                ts = json.loads(ts_path.read_text(encoding="utf-8"))
                times = [float(ts[p.name]) for p in files]
                self._times = times
                self.ordered = True
                if self._fps_given is not None:
                    self.timing_note = f"Frame times came from {TIMESTAMPS_FILE}; --fps was not needed."
            except (ValueError, KeyError, TypeError):
                self._times = None
        if self._times is None:
            nums = []
            for p in files:
                m = re.findall(r"\d+", p.stem)
                nums.append(int(m[-1]) if m else None)
            numbered = all(n is not None for n in nums) and len(set(nums)) == len(nums)
            if self._fps_given is not None:
                # The user says these are video frames: time = frame number / fps (or position / fps).
                frame_no = nums if numbered else list(range(len(files)))
                self._times = [n / self._fps_given for n in frame_no]
                self.ordered = True
                self._numbered = True
                self.timing_note = (
                    f"Images were treated as consecutive video frames at {self._fps_given:g} fps (--fps)"
                    + ("." if numbered else ", in file-name order.")
                )
                return
            consecutive = False
            if numbered and len(nums) >= MIN_VIDEO_FOLDER_FRAMES:
                steps = np.diff(sorted(nums))
                consecutive = float(np.median(steps)) <= 30 and float(np.max(steps)) <= 300
            if consecutive:
                self._times = [n / ASSUMED_FOLDER_FPS for n in nums]
                self.ordered = True
                self._numbered = True
                self.timing_note = (
                    f"Numbered images were treated as consecutive video frames at {ASSUMED_FOLDER_FPS:g} fps, "
                    "so neighbouring frames are never split between fitting and checking. "
                    "If they were recorded at another rate, pass it with --fps."
                )

    def _auto_stride(self) -> int:
        if self.kind == "video":
            return max(1, int(round(self.fps / TARGET_ANALYSIS_FPS)))
        if self._numbered and self.total and self.total > 300:
            return max(1, int(round((self.fps or ASSUMED_FOLDER_FPS) / TARGET_ANALYSIS_FPS)))
        return 1

    # ---------------- info
    @property
    def estimated_reads(self) -> Optional[int]:
        if not self.total:
            return None
        return int(math.ceil(self.total / self.stride))

    def describe(self) -> str:
        return str(self.path)

    def fingerprint(self) -> str:
        h = hashlib.sha1()
        if self.kind == "video":
            st = self.path.stat()
            h.update(f"video|{self.path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode())
        else:
            h.update(f"folder|{self.path.resolve()}".encode())
            for p in self._files:
                st = p.stat()
                h.update(f"|{p.name}|{st.st_size}|{st.st_mtime_ns}".encode())
            ts = self.path / TIMESTAMPS_FILE
            if ts.is_file():
                h.update(ts.read_bytes())
        return h.hexdigest()

    # ---------------- reading
    def __iter__(self) -> Iterator[Frame]:
        self.unreadable = 0
        if self.kind == "video":
            yield from self._iter_video()
        else:
            yield from self._iter_folder()

    def _iter_video(self) -> Iterator[Frame]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise InputError(f"Could not open video: {self.path}")
        idx = 0
        try:
            while True:
                if idx % self.stride:
                    # grab() skips the colour conversion and copy (the codec still decodes).
                    if not cap.grab():
                        break
                    idx += 1
                    continue
                ok, img = cap.read()
                if not ok or img is None:
                    break
                yield Frame(idx, f"frame_{idx:06d}", idx / self.fps, img)
                idx += 1
        finally:
            cap.release()

    def _iter_folder(self) -> Iterator[Frame]:
        for k, p in enumerate(self._files):
            if k % self.stride:
                continue
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is None:
                self.unreadable += 1
                continue
            t = self._times[k] if (self.ordered and self._times is not None) else None
            yield Frame(k, p.name, t, img)

    def read_frame(self, index: int) -> Optional[np.ndarray]:
        """Read one frame again (used for the undistortion preview)."""
        if self.kind == "folder":
            if 0 <= index < len(self._files):
                return cv2.imread(str(self._files[index]), cv2.IMREAD_COLOR)
            return None
        frames = self.read_frames([index])
        return frames.get(index)

    def read_frames(self, indices: Sequence[int]) -> Dict[int, np.ndarray]:
        """Read several frames by index. Videos seek (fast); if seeking fails, one sequential pass."""
        wanted = sorted({int(i) for i in indices if int(i) >= 0})
        out: Dict[int, np.ndarray] = {}
        if self.kind == "folder":
            for i in wanted:
                if i < len(self._files):
                    img = cv2.imread(str(self._files[i]), cv2.IMREAD_COLOR)
                    if img is not None:
                        out[i] = img
            return out
        cap = cv2.VideoCapture(str(self.path))
        try:
            for i in wanted:
                if cap.set(cv2.CAP_PROP_POS_FRAMES, i):
                    ok, img = cap.read()
                    if ok and img is not None:
                        out[i] = img
            missing = [i for i in wanted if i not in out]
            if missing:  # seeking unsupported: decode once from the start
                cap.release()
                cap = cv2.VideoCapture(str(self.path))
                todo = set(missing)
                idx = 0
                while todo and idx <= max(todo):
                    if idx in todo:
                        ok, img = cap.read()
                        if not ok:
                            break
                        out[idx] = img
                        todo.discard(idx)
                    elif not cap.grab():
                        break
                    idx += 1
        finally:
            cap.release()
        return out


# --------------------------------------------------------------------------- detection cache
CACHE_FILE = "detections.npz"
CACHE_VERSION = 1


def save_detections(path: os.PathLike, arrays: Dict[str, np.ndarray], meta: Dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, cache_version=CACHE_VERSION)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)
    return path


def load_detections(path: os.PathLike) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        arrays = {k: z[k] for k in z.files if k != "meta"}
    return arrays, meta


def read_cache_meta(path: os.PathLike) -> Optional[Dict[str, Any]]:
    try:
        with np.load(Path(path), allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
    except Exception:  # unreadable or foreign file: just not a cache hit
        return None


def find_cached_detections(output_dir: os.PathLike, cache_key: str) -> Optional[Path]:
    """Newest detections.npz under output_dir whose key matches exactly."""
    root = Path(output_dir)
    if not root.is_dir():
        return None
    hits = sorted(root.glob(f"**/{CACHE_FILE}"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in hits:
        meta = read_cache_meta(p)
        if meta and meta.get("cache_key") == cache_key and meta.get("cache_version") == CACHE_VERSION:
            return p
    return None


# --------------------------------------------------------------------------- geometry helpers
_POINT_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-12)


def undistort_normalized(points: Any, calib: CalibrationResult) -> np.ndarray:
    """Pixel coordinates (N,2) -> undistorted normalized image coordinates (N,2)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
    K = np.asarray(calib.K, dtype=np.float64)
    D = np.asarray(calib.D, dtype=np.float64)
    if calib.is_fisheye:
        try:
            out = cv2.fisheye.undistortPoints(pts, K, D, criteria=_POINT_CRITERIA)
        except (TypeError, cv2.error):
            out = cv2.fisheye.undistortPoints(pts, K, D)
    elif hasattr(cv2, "undistortPointsIter"):  # OpenCV 4.x
        out = cv2.undistortPointsIter(pts, K, D, np.eye(3), np.eye(3), _POINT_CRITERIA)
    else:
        try:  # OpenCV 5.x
            out = cv2.undistortPoints(pts, K, D, criteria=_POINT_CRITERIA)
        except (TypeError, cv2.error):
            out = cv2.undistortPoints(pts, K, D)
    return np.asarray(out, dtype=np.float64).reshape(-1, 2)


def pixels_to_rays(points: Any, calib: CalibrationResult) -> np.ndarray:
    """Pixel coordinates (N,2) -> unit bearing vectors (N,3) in the camera frame (z forward)."""
    xy = undistort_normalized(points, calib)
    rays = np.column_stack([xy, np.ones(len(xy))])
    return rays / np.linalg.norm(rays, axis=1, keepdims=True)


AZEL_CONVENTION = (
    "Camera frame: x right, y down, z forward along the optical axis. "
    "az = atan2(x, z), positive to the right; el = atan2(-y, sqrt(x^2 + z^2)), positive up. "
    "az = el = 0 at the principal point (cx, cy). Angles in degrees."
)


def rays_to_azel(rays: Any) -> np.ndarray:
    """Camera-frame direction vectors (N,3) -> (N,2) azimuth, elevation in degrees (see AZEL_CONVENTION)."""
    r = np.asarray(rays, dtype=np.float64).reshape(-1, 3)
    az = np.arctan2(r[:, 0], r[:, 2])
    el = np.arctan2(-r[:, 1], np.hypot(r[:, 0], r[:, 2]))
    return np.degrees(np.column_stack([az, el]))


def azel_to_rays(azel_deg: Any) -> np.ndarray:
    """(N,2) azimuth, elevation in degrees -> unit direction vectors (N,3) in the camera frame."""
    a = np.radians(np.asarray(azel_deg, dtype=np.float64).reshape(-1, 2))
    az, el = a[:, 0], a[:, 1]
    return np.column_stack([np.cos(el) * np.sin(az), -np.sin(el), np.cos(el) * np.cos(az)])


def pixels_to_azel(points: Any, calib: CalibrationResult) -> np.ndarray:
    """Pixel coordinates (N,2) -> (N,2) azimuth, elevation in degrees (see AZEL_CONVENTION)."""
    return rays_to_azel(pixels_to_rays(points, calib))


def azel_to_pixels(azel_deg: Any, calib: CalibrationResult) -> np.ndarray:
    """(N,2) azimuth, elevation in degrees -> pixel coordinates (N,2). NaN for directions behind the camera."""
    rays = azel_to_rays(azel_deg)
    out = np.full((len(rays), 2), np.nan)
    ok = rays[:, 2] > 1e-9
    if not np.any(ok):
        return out
    K = np.asarray(calib.K, dtype=np.float64)
    D = np.asarray(calib.D, dtype=np.float64)
    zero = np.zeros((3, 1))
    if calib.is_fisheye:
        p, _ = cv2.fisheye.projectPoints(rays[ok].reshape(1, -1, 3), zero, zero, K, D)
    else:
        p, _ = cv2.projectPoints(rays[ok], zero, zero, K, D)
    out[ok] = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    return out


def pixel_angular_size(points: Any, calib: CalibrationResult) -> np.ndarray:
    """Angle one pixel spans at each point (N,2): horizontal, vertical, in degrees (the IFOV)."""
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    out = np.empty((len(p), 2))
    for k, step in enumerate(([0.5, 0.0], [0.0, 0.5])):
        a = pixels_to_rays(p - step, calib)
        b = pixels_to_rays(p + step, calib)
        out[:, k] = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=1), np.sum(a * b, axis=1)))
    return out


def field_of_view(calib: CalibrationResult) -> Dict[str, float]:
    """Horizontal, vertical and diagonal field of view in degrees (edge to edge through the center)."""
    W, H = calib.image_size
    cx, cy = float(calib.K[0, 2]), float(calib.K[1, 2])
    pairs = {
        "horizontal": ([0.0, cy], [W - 1.0, cy]),
        "vertical": ([cx, 0.0], [cx, H - 1.0]),
        "diagonal": ([0.0, 0.0], [W - 1.0, H - 1.0]),
    }
    out = {}
    for name, (a, b) in pairs.items():
        r = pixels_to_rays([a, b], calib)
        if np.all(np.isfinite(r)):
            out[name] = float(np.degrees(np.arccos(np.clip(float(r[0] @ r[1]), -1.0, 1.0))))
        else:
            out[name] = float("nan")
    return out


class Undistorter:
    """Builds the undistortion maps once and reuses them (fast for video).

    balance: 0 crops to valid pixels only, 1 keeps every source pixel (black borders).
    fov_scale (fisheye only): >1 zooms out, <1 zooms in.
    """

    def __init__(
        self,
        calib: CalibrationResult,
        balance: float = 0.0,
        fov_scale: float = 1.0,
        output_size: Optional[Tuple[int, int]] = None,
    ):
        self.calib = calib
        size = calib.image_size
        out = tuple(int(v) for v in (output_size or size))
        K = np.asarray(calib.K, dtype=np.float64)
        D = np.asarray(calib.D, dtype=np.float64)
        if calib.is_fisheye:
            newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
                K, D, size, np.eye(3), balance=float(balance), new_size=out, fov_scale=float(fov_scale)
            )
            self.map1, self.map2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), newK, out, cv2.CV_16SC2)
        else:
            newK, _roi = cv2.getOptimalNewCameraMatrix(K, D, size, float(balance), out)
            self.map1, self.map2 = cv2.initUndistortRectifyMap(K, D, None, newK, out, cv2.CV_16SC2)
        self.new_camera_matrix = np.asarray(newK, dtype=np.float64)
        self.output_size = out

    def undistort(self, image: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        if (w, h) != self.calib.image_size:
            raise ImageSizeError(
                f"Image is {w}x{h} but the calibration is for "
                f"{self.calib.image_width}x{self.calib.image_height}."
            )
        return cv2.remap(image, self.map1, self.map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    __call__ = undistort


def undistort_image(image: np.ndarray, calib: CalibrationResult, balance: float = 0.0) -> np.ndarray:
    """One-off convenience wrapper. For video, create an Undistorter once instead."""
    return Undistorter(calib, balance=balance).undistort(image)


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def run_stamp() -> str:
    return _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
