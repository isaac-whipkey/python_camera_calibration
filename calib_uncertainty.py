"""calib_uncertainty.py - how well a calibration is known, and what that means for angles.

camcal calls this after every calibration. It produces:

* the full covariance of the intrinsics (fx, fy, cx, cy and the free distortion terms), two ways:
    analytic   from the fit's Jacobian, with every board pose marginalized out. Fast, but it
               assumes each corner's error is independent noise and that nothing changes between
               views, so it tends to be optimistic.
    bootstrap  refits on resampled data (2-second chunks of video, or single views). It also
               captures what changes between views (focus drift, a board that is not flat), so
               camcal reports it as the main number when it ran.
* reprojection statistics, per corner, for the final fit and for the held-out views;
* angle accuracy in the camera frame: the angle one pixel spans (IFOV), the field of view with
  its 1-sigma, and 1-sigma azimuth/elevation maps from (a) calibration uncertainty and (b)
  corner-detection noise.

Angles follow calib_io.AZEL_CONVENTION: x right, y down, z forward; az = atan2(x, z) (+ right),
el = atan2(-y, hypot(x, z)) (+ up); (0, 0) at the principal point.
"""
from __future__ import annotations

import concurrent.futures
import csv
import dataclasses
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import calib_io as cio
from calib_io import CalibrationResult

NOTAN = "plumb_bob_notan"  # camcal's internal name for plumb_bob with p1 = p2 = 0
INTRINSIC_NAMES = ("fx", "fy", "cx", "cy")
PINHOLE_D_NAMES = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4", "tau_x", "tau_y")
FISHEYE_D_NAMES = ("k1", "k2", "k3", "k4")

BOOTSTRAP_MIN_GROUPS = 8  # fewer independent groups than this: the bootstrap is not trustworthy
BOOTSTRAP_OUTLIER_MADS = 10.0  # refits this far from the median (in robust sigmas) diverged; not counted
BOOTSTRAP_RATIO_NOTE = 2.0  # bootstrap sigma this many times the analytic one gets a note
GRID_POINTS_ACROSS = 41
RADIUS_BINS = 5
REFIT_CRITERIA = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-10)

FILES = {
    "intrinsics": "intrinsics_uncertainty.csv",
    "angles": "angle_uncertainty.csv",
    "residuals": "residuals.csv",
    "mat": "calibration.mat",
    "plot": "uncertainty.png",
}


# --------------------------------------------------------------------------- parameter vector
class ParamLayout:
    """Maps the free intrinsic parameters to and from K and D, by name."""

    def __init__(self, names: Sequence[str], D_template: Any, fisheye: bool):
        self.names = list(names)
        self.fisheye = bool(fisheye)
        self.D_template = np.asarray(D_template, dtype=np.float64).copy()
        d_names = FISHEYE_D_NAMES if fisheye else PINHOLE_D_NAMES[: self.D_template.size]
        self._d_index = {n: i for i, n in enumerate(d_names)}
        unknown = [n for n in self.names if n not in INTRINSIC_NAMES and n not in self._d_index]
        if unknown:
            raise ValueError(f"unknown parameter name(s): {', '.join(unknown)}")

    @classmethod
    def for_model(cls, model: str, D: Any) -> "ParamLayout":
        """Free parameters of a camcal fit (skew is always fixed at zero)."""
        fisheye = model == "equidistant"
        n = np.asarray(D).size
        d_names = FISHEYE_D_NAMES if fisheye else PINHOLE_D_NAMES[:n]
        free = [d for d in d_names if not (model == NOTAN and d in ("p1", "p2"))]
        return cls(list(INTRINSIC_NAMES) + free, D, fisheye)

    def pack(self, K: Any, D: Any) -> np.ndarray:
        K = np.asarray(K, dtype=np.float64)
        d = np.asarray(D, dtype=np.float64).ravel()
        k_val = {"fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2]}
        return np.array([k_val[n] if n in k_val else d[self._d_index[n]] for n in self.names], dtype=np.float64)

    def unpack(self, theta: Any) -> Tuple[np.ndarray, np.ndarray]:
        K = np.eye(3)
        d = self.D_template.ravel().copy()
        pos = {"fx": (0, 0), "fy": (1, 1), "cx": (0, 2), "cy": (1, 2)}
        for n, v in zip(self.names, np.asarray(theta, dtype=np.float64)):
            if n in pos:
                K[pos[n]] = v
            else:
                d[self._d_index[n]] = v
        return K, d.reshape(self.D_template.shape)


def project(model: str, obj: np.ndarray, rvec: Any, tvec: Any, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3, 1)
    if model == "equidistant":
        p, _ = cv2.fisheye.projectPoints(obj.reshape(1, -1, 3).astype(np.float64), rvec, tvec, K, D)
    else:
        p, _ = cv2.projectPoints(obj.astype(np.float64), rvec, tvec, K, D)
    return np.asarray(p, dtype=np.float64).reshape(-1, 2)


def _symmetric(M: np.ndarray) -> np.ndarray:
    return 0.5 * (M + M.T)


def _valid_covariance(C: Optional[np.ndarray]) -> bool:
    return C is not None and bool(np.all(np.isfinite(C))) and bool(np.all(np.diag(C) > 0))


# --------------------------------------------------------------------------- analytic covariance
def analytic_covariance(model: str, obj: np.ndarray, corners: Sequence[np.ndarray], K: np.ndarray, D: np.ndarray,
                        rvecs: Sequence[Any], tvecs: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """Covariance of the intrinsics from the Jacobian of all reprojection residuals.

    Every view's 6 pose parameters are marginalized with a Schur complement, so the result is the
    intrinsics' covariance with the poses free. Noise level from the residuals: s^2 = SSR / dof.
    """
    lay = ParamLayout.for_model(model, D)
    th = lay.pack(K, D)
    p = th.size
    h = 1e-6 * np.maximum(1.0, np.abs(th))
    perturbed = []
    for k in range(p):
        tp, tm = th.copy(), th.copy()
        tp[k] += h[k]
        tm[k] -= h[k]
        perturbed.append((lay.unpack(tp), lay.unpack(tm)))
    A = np.zeros((p, p))
    S = np.zeros((p, p))
    ssr, n_obs, views = 0.0, 0, 0
    for c, r, t in zip(corners, rvecs, tvecs):
        c = np.asarray(c, dtype=np.float64).reshape(-1, 2)
        x = np.concatenate([np.ravel(r), np.ravel(t)]).astype(np.float64)
        e = (project(model, obj, x[:3], x[3:], K, D) - c).ravel()
        Ji = np.empty((e.size, p))
        for k, ((Kp, Dp), (Km, Dm)) in enumerate(perturbed):
            Ji[:, k] = (project(model, obj, x[:3], x[3:], Kp, Dp) - project(model, obj, x[:3], x[3:], Km, Dm)).ravel() / (2 * h[k])
        Jp = np.empty((e.size, 6))
        for k in range(6):
            hk = 1e-6 * max(1.0, abs(x[k]))
            xp, xm = x.copy(), x.copy()
            xp[k] += hk
            xm[k] -= hk
            Jp[:, k] = (project(model, obj, xp[:3], xp[3:], K, D) - project(model, obj, xm[:3], xm[3:], K, D)).ravel() / (2 * hk)
        B = Ji.T @ Jp
        C = Jp.T @ Jp
        try:
            S += B @ np.linalg.solve(C, B.T)
        except np.linalg.LinAlgError:
            return None
        A += Ji.T @ Ji
        ssr += float(e @ e)
        n_obs += e.size
        views += 1
    dof = n_obs - p - 6 * views
    if dof <= 0 or views == 0:
        return None
    s2 = ssr / dof
    try:
        cov = _symmetric(s2 * np.linalg.inv(_symmetric(A - S)))
    except np.linalg.LinAlgError:
        return None
    if not _valid_covariance(cov):
        return None
    return {"cov": cov, "pixel_sigma": math.sqrt(s2), "dof": int(dof), "observations": int(n_obs), "views": views}


# --------------------------------------------------------------------------- bootstrap covariance
def refit(model: str, obj: np.ndarray, corner_list: Sequence[np.ndarray], image_size: Tuple[int, int],
          K0: np.ndarray, D0: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """One calibration of the same model, started from (K0, D0)."""
    n = len(corner_list)
    if model == "equidistant":
        flags = (cio.get_calib_flag("CALIB_RECOMPUTE_EXTRINSIC") | cio.get_calib_flag("CALIB_FIX_SKEW")
                 | cio.get_calib_flag("CALIB_USE_INTRINSIC_GUESS"))
        op = [obj.reshape(1, -1, 3).astype(np.float64)] * n
        ip = [np.asarray(c, dtype=np.float64).reshape(1, -1, 2) for c in corner_list]
        _rms, K, D, _r, _t = cv2.fisheye.calibrate(op, ip, tuple(image_size), K0.copy(), D0.reshape(4, 1).copy(),
                                                   flags=flags, criteria=REFIT_CRITERIA)
        return np.asarray(K, np.float64), np.asarray(D, np.float64).reshape(4, 1)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    if model == "rational_polynomial":
        flags |= cv2.CALIB_RATIONAL_MODEL
    if model == NOTAN:
        flags |= cv2.CALIB_ZERO_TANGENT_DIST
    op = [obj.astype(np.float32)] * n
    ip = [np.asarray(c, dtype=np.float32).reshape(-1, 1, 2) for c in corner_list]
    _rms, K, D, _r, _t = cv2.calibrateCamera(op, ip, tuple(image_size), K0.copy(), D0.reshape(1, -1).copy(),
                                             flags=flags, criteria=REFIT_CRITERIA)
    return np.asarray(K, np.float64), np.asarray(D, np.float64).reshape(1, -1)


def time_groups(timestamps: Sequence[Optional[float]], chunk_s: float) -> Tuple[List[List[int]], str]:
    """Group views into resampling units: chunk_s-second chunks when every view has a time, else single views."""
    n = len(timestamps)
    if n and all(t is not None and math.isfinite(float(t)) for t in timestamps):
        t = np.asarray(timestamps, dtype=np.float64)
        chunk = np.floor((t - t.min()) / chunk_s).astype(np.int64)
        groups: Dict[int, List[int]] = {}
        for i, c in enumerate(chunk):
            groups.setdefault(int(c), []).append(i)
        return [groups[k] for k in sorted(groups)], f"{chunk_s:g} s chunks"
    return [[i] for i in range(n)], "single views"


def bootstrap_covariance(model: str, obj: np.ndarray, corners: Sequence[np.ndarray], image_size: Tuple[int, int],
                         K: np.ndarray, D: np.ndarray, groups: Sequence[Sequence[int]], resamples: int,
                         seed: int = 0, workers: int = 1,
                         on_done: Optional[Callable[[], None]] = None) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Refit on `resamples` resampled data sets (whole groups drawn with replacement).

    Returns (result, note). result is None when the bootstrap could not be trusted; note says why.
    """
    G = len(groups)
    if G < BOOTSTRAP_MIN_GROUPS:
        return None, (f"only {G} independent group(s) of views, so the bootstrap was skipped "
                      f"(needs {BOOTSTRAP_MIN_GROUPS}); the analytic estimate is used")
    lay = ParamLayout.for_model(model, D)
    rng = np.random.default_rng(seed)
    draws = [[i for g in rng.integers(0, G, size=G) for i in groups[int(g)]] for _ in range(resamples)]

    def one(idx: List[int]) -> Optional[np.ndarray]:
        try:
            Kb, Db = refit(model, obj, [corners[i] for i in idx], image_size, K, D)
        except cv2.error:
            return None
        th = lay.pack(Kb, Db)
        return th if np.all(np.isfinite(th)) else None

    workers = max(1, int(workers))
    results: List[Optional[np.ndarray]] = [None] * len(draws)
    prev = cv2.getNumThreads()
    if workers > 1:
        cv2.setNumThreads(1)  # one OpenCV thread per worker; OpenCV releases the GIL while it solves
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(one, d): k for k, d in enumerate(draws)}
            for f in concurrent.futures.as_completed(futs):
                results[futs[f]] = f.result()
                if on_done is not None:
                    on_done()
    finally:
        cv2.setNumThreads(prev)
    ok = np.array([r for r in results if r is not None])
    failed = len(draws) - len(ok)
    if len(ok) < max(10, len(draws) // 2):
        return None, f"{failed} of {len(draws)} bootstrap refits failed, so the analytic estimate is used"
    med = np.median(ok, axis=0)
    scale = np.maximum(1.4826 * np.median(np.abs(ok - med), axis=0), 1e-12 * np.maximum(1.0, np.abs(med)))
    keep = np.all(np.abs(ok - med) <= BOOTSTRAP_OUTLIER_MADS * scale, axis=1)
    samples = ok[keep]
    cov = _symmetric(np.cov(samples, rowvar=False, ddof=1))
    if not _valid_covariance(cov):
        return None, "the bootstrap spread could not be computed, so the analytic estimate is used"
    return {
        "cov": cov, "samples": samples, "refits": len(draws), "used": int(len(samples)),
        "failed": int(failed), "divergent": int((~keep).sum()), "groups": G,
    }, None


# --------------------------------------------------------------------------- angles
def _calib_with(calib: CalibrationResult, lay: ParamLayout, theta: np.ndarray) -> CalibrationResult:
    K, D = lay.unpack(theta)
    return dataclasses.replace(calib, K=K, D=cio.normalize_distortion(D, calib.model))


def named_points(calib: CalibrationResult) -> List[Tuple[str, float, float]]:
    W, H = calib.image_size
    cx, cy = float(calib.K[0, 2]), float(calib.K[1, 2])
    r, b = W - 1.0, H - 1.0
    return [
        ("center", cx, cy), ("left", 0.0, cy), ("right", r, cy), ("top", cx, 0.0), ("bottom", cx, b),
        ("top_left", 0.0, 0.0), ("top_right", r, 0.0), ("bottom_left", 0.0, b), ("bottom_right", r, b),
    ]


def angle_uncertainty(calib: CalibrationResult, lay: ParamLayout, cov: np.ndarray,
                      pixel_sigma_uv: Tuple[float, float], points_across: int = GRID_POINTS_ACROSS) -> Dict[str, Any]:
    """Azimuth/elevation, pixel angle and 1-sigma angle maps on a grid over the image (linearized).

    cal_*: from the intrinsics' covariance; det_*: from pixel noise of sigma (u, v) at one point.
    """
    W, H = calib.image_size
    nx = int(points_across)
    ny = max(2, int(round(nx * H / W)))
    U, V = np.meshgrid(np.linspace(0.0, W - 1.0, nx), np.linspace(0.0, H - 1.0, ny))
    named = named_points(calib)
    pts = np.vstack([np.column_stack([U.ravel(), V.ravel()]), np.array([[u, v] for _n, u, v in named])])

    th = lay.pack(calib.K, calib.D)
    sig = np.sqrt(np.diag(cov))
    h = np.where(sig > 0, 0.1 * sig, 1e-6 * np.maximum(1.0, np.abs(th)))
    base = cio.pixels_to_azel(pts, calib)
    G = np.empty((len(pts), 2, th.size))
    fov_J = np.empty((3, th.size))
    fov_keys = ("horizontal", "vertical", "diagonal")
    for k in range(th.size):
        tp, tm = th.copy(), th.copy()
        tp[k] += h[k]
        tm[k] -= h[k]
        cp, cm = _calib_with(calib, lay, tp), _calib_with(calib, lay, tm)
        G[:, :, k] = (cio.pixels_to_azel(pts, cp) - cio.pixels_to_azel(pts, cm)) / (2 * h[k])
        fp, fm = cio.field_of_view(cp), cio.field_of_view(cm)
        fov_J[:, k] = [(fp[n] - fm[n]) / (2 * h[k]) for n in fov_keys]
    C_cal = np.einsum("nik,kl,njl->nij", G, cov, G)

    # The same, with the best-fit common rotation removed from every parameter's effect. A change of
    # the intrinsics that tilts or rolls every ray together (cx with p1, for example) looks exactly like
    # a different camera mounting, so a boresight calibration done with these intrinsics absorbs it.
    M = rotation_effect(base)  # (n, 2, 3): d(az, el) / d(small rotation about x, y, z)
    n = nx * ny
    A = M[:n].reshape(-1, 3)
    omega = np.linalg.lstsq(A, G[:n].reshape(-1, th.size), rcond=None)[0]  # (3, p): rotation per unit parameter
    G_rel = G - np.einsum("nir,rk->nik", M, omega)
    C_rel = np.einsum("nik,kl,njl->nij", G_rel, cov, G_rel)
    rot_cov = omega @ cov @ omega.T  # covariance of the absorbed rotation (rad^2)

    J_pix = np.empty((len(pts), 2, 2))
    for k, step in enumerate(([0.5, 0.0], [0.0, 0.5])):
        J_pix[:, :, k] = cio.pixels_to_azel(pts + step, calib) - cio.pixels_to_azel(pts - step, calib)
    su, sv = float(pixel_sigma_uv[0]), float(pixel_sigma_uv[1])
    C_det = np.einsum("nik,kl,njl->nij", J_pix, np.diag([su * su, sv * sv]), J_pix)
    ifov = cio.pixel_angular_size(pts, calib)

    def split(C: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        sa = np.sqrt(np.maximum(C[:, 0, 0], 0.0))
        se = np.sqrt(np.maximum(C[:, 1, 1], 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            rho = C[:, 0, 1] / (sa * se)
        return sa, se, rho

    cal_az, cal_el, cal_rho = split(C_cal)
    rel_az, rel_el, rel_rho = split(C_rel)
    det_az, det_el, det_rho = split(C_det)
    grid = {
        "u_px": U, "v_px": V,
        "az_deg": base[:n, 0].reshape(ny, nx), "el_deg": base[:n, 1].reshape(ny, nx),
        "ifov_h_deg": ifov[:n, 0].reshape(ny, nx), "ifov_v_deg": ifov[:n, 1].reshape(ny, nx),
        "cal_sigma_az_deg": cal_az[:n].reshape(ny, nx), "cal_sigma_el_deg": cal_el[:n].reshape(ny, nx),
        "cal_corr": cal_rho[:n].reshape(ny, nx),
        "rel_sigma_az_deg": rel_az[:n].reshape(ny, nx), "rel_sigma_el_deg": rel_el[:n].reshape(ny, nx),
        "rel_corr": rel_rho[:n].reshape(ny, nx),
        "det_sigma_az_deg": det_az[:n].reshape(ny, nx), "det_sigma_el_deg": det_el[:n].reshape(ny, nx),
        "det_corr": det_rho[:n].reshape(ny, nx),
    }
    points = []
    for j, (name, u, v) in enumerate(named):
        i = n + j
        points.append({
            "name": name, "u_px": u, "v_px": v, "az_deg": base[i, 0], "el_deg": base[i, 1],
            "ifov_h_deg": ifov[i, 0], "ifov_v_deg": ifov[i, 1],
            "cal_sigma_az_deg": cal_az[i], "cal_sigma_el_deg": cal_el[i],
            "rel_sigma_az_deg": rel_az[i], "rel_sigma_el_deg": rel_el[i],
            "det_sigma_az_deg": det_az[i], "det_sigma_el_deg": det_el[i],
        })
    fov = cio.field_of_view(calib)
    fov_sigma = np.sqrt(np.maximum(np.diag(fov_J @ cov @ fov_J.T), 0.0))
    return {
        "grid": grid, "points": points,
        "fov_deg": {k: fov[k] for k in fov_keys},
        "fov_sigma_deg": {k: float(s) for k, s in zip(fov_keys, fov_sigma)},
        "pixel_sigma_uv": (su, sv),
        # 1-sigma of the absorbed rotation about the camera x (pitch-like), y (yaw-like), z (roll) axes
        "rotation_sigma_deg": np.degrees(np.sqrt(np.maximum(np.diag(rot_cov), 0.0))),
    }


def rotation_effect(azel_deg: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """d(az, el)/d(omega) in deg per rad, for a small rotation omega of every ray about the camera x, y, z axes."""
    rays = cio.azel_to_rays(azel_deg)
    out = np.empty((len(rays), 2, 3))
    for k in range(3):
        w = np.zeros(3)
        w[k] = eps
        Rp = cv2.Rodrigues(w)[0]
        Rm = cv2.Rodrigues(-w)[0]
        out[:, :, k] = (cio.rays_to_azel(rays @ Rp.T) - cio.rays_to_azel(rays @ Rm.T)) / (2 * eps)
    return out


def sample_calibrations(calib: CalibrationResult, n: int, seed: Optional[int] = None,
                        which: str = "covariance") -> List[CalibrationResult]:
    """Draw n plausible calibrations from a saved file's covariance (for Monte Carlo error analysis).

    Use one draw per Monte Carlo trial and apply it to every pixel in that trial: the intrinsics'
    errors are shared by the whole image, not independent per point.
    which: "covariance" (the recommended one) or "covariance_analytic".
    """
    unc = calib.metadata.get("uncertainty")
    if not isinstance(unc, dict) or which not in unc:
        raise cio.InputError("This calibration has no uncertainty section; recalibrate with camcal to get one.")
    lay = ParamLayout(unc["parameters"], calib.D, calib.is_fisheye)
    mean = lay.pack(calib.K, calib.D)
    cov = np.asarray(unc[which], dtype=np.float64)
    rng = np.random.default_rng(seed)
    return [_calib_with(calib, lay, th) for th in rng.multivariate_normal(mean, cov, size=int(n))]


def detection_range_m(target_size_m: float, min_pixels: float, ifov_deg: Any) -> Any:
    """Range at which a target of this size spans min_pixels pixels: size / (pixels x pixel angle)."""
    return float(target_size_m) / (float(min_pixels) * np.radians(np.asarray(ifov_deg, dtype=np.float64)))


# --------------------------------------------------------------------------- residuals
RESIDUAL_COLUMNS = ("set", "frame", "view", "corner", "u_px", "v_px", "du_px", "dv_px", "error_px", "radius_px", "left_out")


@dataclasses.dataclass
class ResidualSet:
    """Per-corner residuals (detected minus model) for one set of views."""

    name: str  # "final_fit" or "held_out"
    frames: List[str]
    corners: List[np.ndarray]  # detected (P,2) per view
    resid: List[np.ndarray]  # detected - projected (P,2) per view
    left_out: List[bool]  # held-out views the grade did not count


def residual_stats(rs: ResidualSet, principal_point: Tuple[float, float], r_max: float) -> Dict[str, Any]:
    """RMS, mean and spread per axis, percentiles, and RMS by distance from the principal point.

    Views the held-out grade left out as outliers are excluded here too.
    """
    keep = [k for k, lo in enumerate(rs.left_out) if not lo]
    if not keep:
        return {}
    d = np.concatenate([rs.resid[k] for k in keep])
    pts = np.concatenate([rs.corners[k] for k in keep])
    e = np.hypot(d[:, 0], d[:, 1])
    rad = np.hypot(pts[:, 0] - principal_point[0], pts[:, 1] - principal_point[1])
    edges = np.linspace(0.0, r_max, RADIUS_BINS + 1)
    by_radius = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (rad >= a) & ((rad < b) if b < edges[-1] else (rad <= b + 1e-9))
        by_radius.append({"from_px": float(a), "to_px": float(b), "corners": int(m.sum()),
                          "rms_px": float(np.sqrt(np.mean(e[m] ** 2))) if m.any() else None})
    return {
        "views": len(keep), "corners": int(len(e)),
        "rms": float(np.sqrt(np.mean(e ** 2))),
        "mean": float(np.mean(e)),  # MATLAB's "mean reprojection error"
        "rms_du": float(np.sqrt(np.mean(d[:, 0] ** 2))), "rms_dv": float(np.sqrt(np.mean(d[:, 1] ** 2))),
        "mean_du": float(np.mean(d[:, 0])), "mean_dv": float(np.mean(d[:, 1])),
        "std_du": float(np.std(d[:, 0], ddof=1)) if len(d) > 1 else 0.0,
        "std_dv": float(np.std(d[:, 1], ddof=1)) if len(d) > 1 else 0.0,
        "median": float(np.median(e)), "p95": float(np.percentile(e, 95)), "max": float(np.max(e)),
        "by_radius": by_radius,
    }


# --------------------------------------------------------------------------- the report
def _g(x: Any, sig: int = 6) -> Any:
    """Plain Python float with `sig` significant digits (keeps YAML readable); None stays None."""
    if x is None:
        return None
    x = float(x)
    if not math.isfinite(x):
        return None
    return float(f"{x:.{sig}g}") + 0.0  # + 0.0 turns -0.0 into 0.0


def _gl(a: Any, sig: int = 6) -> Any:
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 0:
        return _g(a, sig)
    return [_gl(x, sig) for x in a]


@dataclasses.dataclass
class UncertaintyReport:
    calib: CalibrationResult
    model: str  # camcal's fit model (may be plumb_bob_notan)
    layout: ParamLayout
    values: np.ndarray
    analytic: Optional[Dict[str, Any]]
    bootstrap: Optional[Dict[str, Any]]
    bootstrap_unit: str
    notes: List[str]
    residual_sets: List[ResidualSet]
    stats: Dict[str, Dict[str, Any]]
    detection_sigma_uv: Tuple[float, float]
    detection_from: str
    angles: Optional[Dict[str, Any]]

    @property
    def names(self) -> List[str]:
        return self.layout.names

    @property
    def source(self) -> str:
        return "bootstrap" if self.bootstrap is not None else "analytic"

    @property
    def cov(self) -> Optional[np.ndarray]:
        if self.bootstrap is not None:
            return self.bootstrap["cov"]
        return None if self.analytic is None else self.analytic["cov"]

    @property
    def sigma(self) -> Optional[np.ndarray]:
        c = self.cov
        return None if c is None else np.sqrt(np.diag(c))

    def sigma_of(self, name: str) -> Optional[float]:
        s = self.sigma
        return None if s is None or name not in self.names else float(s[self.names.index(name)])

    def source_text(self) -> str:
        if self.bootstrap is not None:
            b = self.bootstrap
            return f"bootstrap: {b['used']} refits over {self.bootstrap_unit}"
        return "analytic (from the fit's Jacobian)"

    # ---------------- YAML section
    def yaml_section(self, files: Sequence[str]) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "about": "1-sigma values; see the README section 'Uncertainty for error analysis'.",
            "parameters": list(self.names),
            "values": _gl(self.values, 10),
        }
        # sigma/covariance: the recommended estimate (bootstrap when it ran). The analytic one is listed
        # separately only when it is not already the recommended one.
        if self.cov is not None:
            out["sigma"] = _gl(self.sigma)
            out["sigma_from"] = self.source_text()
        both = self.bootstrap is not None and self.analytic is not None
        if both:
            out["sigma_analytic"] = _gl(np.sqrt(np.diag(self.analytic["cov"])))
        if self.cov is not None:
            out["covariance"] = _gl(self.cov, 8)
        if both:
            out["covariance_analytic"] = _gl(self.analytic["cov"], 8)
        if self.analytic is not None:
            a = self.analytic
            out["analytic"] = {"pixel_sigma_px": _g(a["pixel_sigma"]), "degrees_of_freedom": a["dof"],
                               "corner_coordinates": a["observations"], "views": a["views"]}
        if self.bootstrap is not None:
            b = self.bootstrap
            out["bootstrap"] = {"refits": b["refits"], "used": b["used"], "failed": b["failed"],
                                "divergent": b["divergent"], "resampled": self.bootstrap_unit, "groups": b["groups"]}
        rep: Dict[str, Any] = {}
        for name, st in self.stats.items():
            if st:
                rep[name] = {k: (_g(v) if not isinstance(v, (list, int)) else v) for k, v in st.items() if k != "by_radius"}
                rep[name]["by_radius"] = [{k: _g(v) if isinstance(v, float) else v for k, v in b.items()} for b in st["by_radius"]]
        if rep:
            out["reprojection_px"] = rep
        if self.angles is not None:
            ang = self.angles
            g = ang["grid"]
            out["angles"] = {
                "convention": cio.AZEL_CONVENTION,
                "fov_deg": {k: _g(v) for k, v in ang["fov_deg"].items()},
                "fov_sigma_deg": {k: _g(v) for k, v in ang["fov_sigma_deg"].items()},
                "detection_sigma_px": _gl(self.detection_sigma_uv),
                "detection_sigma_from": self.detection_from,
                "points": [{k: (v if k == "name" else _g(v)) for k, v in p.items()} for p in ang["points"]],
                "max_over_image": {k: _g(np.nanmax(g[k])) for k in
                                   ("cal_sigma_az_deg", "cal_sigma_el_deg", "rel_sigma_az_deg", "rel_sigma_el_deg",
                                    "det_sigma_az_deg", "det_sigma_el_deg")},
                "rotation_removed_sigma_deg": dict(zip(("about_x", "about_y", "about_z"),
                                                       _gl(ang["rotation_sigma_deg"]))),
                "columns": {
                    "cal_sigma": "from intrinsic uncertainty, in the camera frame (az/el measured from the optical axis)",
                    "rel_sigma": "the same with the best-fit common rotation removed: what remains when the boresight "
                                 "is calibrated with these intrinsics",
                    "det_sigma": "from corner-detection noise at one point (detection_sigma_px through the lens model)",
                    "ifov": "angle one pixel spans",
                },
                "ifov_range_deg": {"horizontal": [_g(np.nanmin(g["ifov_h_deg"])), _g(np.nanmax(g["ifov_h_deg"]))],
                                   "vertical": [_g(np.nanmin(g["ifov_v_deg"])), _g(np.nanmax(g["ifov_v_deg"]))]},
            }
        out["files"] = list(files)
        return out

    # ---------------- CSV files
    def write_intrinsics_csv(self, path: Path) -> None:
        sa = np.sqrt(np.diag(self.analytic["cov"])) if self.analytic is not None else None
        sb = np.sqrt(np.diag(self.bootstrap["cov"])) if self.bootstrap is not None else None
        cov = self.cov
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["parameter", "value", "sigma", "sigma_analytic", "sigma_bootstrap"]
                       + [f"cov_{n}" for n in self.names])
            for k, n in enumerate(self.names):
                row = [n, repr(float(self.values[k])),
                       "" if cov is None else f"{math.sqrt(cov[k, k]):.8g}",
                       "" if sa is None else f"{sa[k]:.8g}",
                       "" if sb is None else f"{sb[k]:.8g}"]
                row += ["" if cov is None else f"{cov[k, j]:.10g}" for j in range(len(self.names))]
                w.writerow(row)

    def write_angles_csv(self, path: Path) -> None:
        g = self.angles["grid"]
        cols = ["u_px", "v_px", "az_deg", "el_deg", "ifov_h_deg", "ifov_v_deg", "cal_sigma_az_deg",
                "cal_sigma_el_deg", "cal_corr", "rel_sigma_az_deg", "rel_sigma_el_deg", "rel_corr",
                "det_sigma_az_deg", "det_sigma_el_deg", "det_corr"]
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for row in zip(*(g[c].ravel() for c in cols)):
                w.writerow([f"{x:.8g}" if math.isfinite(x) else "" for x in row])

    def residual_rows(self) -> List[list]:
        cx, cy = float(self.calib.K[0, 2]), float(self.calib.K[1, 2])
        rows = []
        for rs in self.residual_sets:
            for v, (frame, c, d, lo) in enumerate(zip(rs.frames, rs.corners, rs.resid, rs.left_out)):
                for j in range(len(c)):
                    rows.append([rs.name, frame, v, j, c[j, 0], c[j, 1], d[j, 0], d[j, 1],
                                 math.hypot(d[j, 0], d[j, 1]), math.hypot(c[j, 0] - cx, c[j, 1] - cy), int(lo)])
        return rows

    def write_residuals_csv(self, path: Path) -> None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(RESIDUAL_COLUMNS)
            for r in self.residual_rows():
                w.writerow([r[0], r[1], r[2], r[3]] + [f"{x:.6f}" for x in r[4:10]] + [r[10]])

    # ---------------- MATLAB
    def write_mat(self, path: Path, extra: Dict[str, Any]) -> Optional[str]:
        """calibration.mat for MATLAB. Returns a note instead when scipy is not installed."""
        try:
            from scipy.io import savemat
        except ImportError:
            return "Install scipy (pip install scipy) to also get calibration.mat for MATLAB."
        c = self.calib
        obj = lambda seq: np.array(list(seq), dtype=object)  # noqa: E731  -> MATLAB cell array
        nan = lambda x: np.nan if x is None else x  # noqa: E731
        d: Dict[str, Any] = {
            "camera_name": c.camera_name, "model": c.model, "image_size": np.array([c.image_width, c.image_height], float),
            "K": np.asarray(c.K, float), "D": np.asarray(c.D, float).reshape(1, -1),
            "param_names": obj(self.names), "param_values": self.values.reshape(1, -1),
            "sigma_source": self.source_text(),
            "convention": cio.AZEL_CONVENTION,
        }
        if self.cov is not None:
            d["param_sigma"] = self.sigma.reshape(1, -1)
            d["param_cov"] = self.cov
        if self.analytic is not None:
            d["param_sigma_analytic"] = np.sqrt(np.diag(self.analytic["cov"])).reshape(1, -1)
            d["param_cov_analytic"] = self.analytic["cov"]
            d["pixel_sigma_analytic_px"] = self.analytic["pixel_sigma"]
        if self.bootstrap is not None:
            d["param_sigma_bootstrap"] = np.sqrt(np.diag(self.bootstrap["cov"])).reshape(1, -1)
            d["param_cov_bootstrap"] = self.bootstrap["cov"]
            d["bootstrap_samples"] = self.bootstrap["samples"]
        rows = self.residual_rows()
        d["residual_columns"] = obj(c_ for c_ in RESIDUAL_COLUMNS if c_ not in ("set", "frame"))
        d["residuals"] = np.array([r[2:] for r in rows], float) if rows else np.zeros((0, 9))
        d["residual_set"] = obj(r[0] for r in rows)
        d["residual_frame"] = obj(r[1] for r in rows)
        for name, st in self.stats.items():
            if st:
                d[f"reprojection_rms_{name}_px"] = st["rms"]
        d["detection_sigma_px"] = np.array(self.detection_sigma_uv, float).reshape(1, -1)
        if self.angles is not None:
            ang = self.angles
            for k, v in ang["grid"].items():
                d[f"grid_{k}"] = v
            d["fov_deg"] = np.array([ang["fov_deg"][k] for k in ("horizontal", "vertical", "diagonal")], float).reshape(1, -1)
            d["fov_sigma_deg"] = np.array([ang["fov_sigma_deg"][k] for k in ("horizontal", "vertical", "diagonal")], float).reshape(1, -1)
            d["rotation_removed_sigma_deg"] = np.asarray(ang["rotation_sigma_deg"], float).reshape(1, -1)
            d["point_names"] = obj(p["name"] for p in ang["points"])
            pcols = [k for k in ang["points"][0] if k != "name"]
            d["point_columns"] = obj(pcols)
            d["points"] = np.array([[nan(p[k]) for k in pcols] for p in ang["points"]], float)
        for k, v in extra.items():
            d[k] = v
        savemat(str(path), d, do_compression=True, oned_as="row")
        return None

    # ---------------- plot
    def plot(self, path: Path, plt: Any, cmap: str = "Blues", text: str = "#191919", text2: str = "#666666",
             accent: str = "#257de0") -> None:
        if self.angles is None:
            return
        g = self.angles["grid"]
        W, H = self.calib.image_size
        fig, axes = plt.subplots(2, 3, figsize=(18, 9.6))
        fig.patch.set_facecolor("white")

        def heat(ax: Any, key: str, title: str, vmax: float, scale: float = 1.0, fmt: str = "%.3g") -> None:
            z = g[key] * scale
            # vmax above the data keeps the darkest shade out of the map, so contour labels stay readable
            im = ax.imshow(z, cmap=cmap, extent=(0, W, H, 0), vmin=0.0, vmax=1.35 * vmax, interpolation="bilinear")
            if np.nanmax(z) > np.nanmin(z) * 1.001:
                cs = ax.contour(g["u_px"], g["v_px"], z, levels=5, colors=text, linewidths=0.6)
                ax.clabel(cs, fontsize=7, fmt=fmt)
            ax.set_title(title, fontsize=10, color=text)
            ax.set_xlabel("u (px)", fontsize=9, color=text2)
            ax.set_ylabel("v (px)", fontsize=9, color=text2)
            ax.tick_params(labelsize=8, colors=text2)
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.ax.tick_params(labelsize=8, colors=text2)

        top = float(np.nanmax([np.nanmax(g["cal_sigma_az_deg"]), np.nanmax(g["cal_sigma_el_deg"])]))
        rel = float(np.nanmax([np.nanmax(g["rel_sigma_az_deg"]), np.nanmax(g["rel_sigma_el_deg"])]))
        heat(axes[0, 0], "cal_sigma_az_deg", "Azimuth 1\u03c3 from calibration, camera frame (deg)", top)
        heat(axes[0, 1], "cal_sigma_el_deg", "Elevation 1\u03c3 from calibration, camera frame (deg)", top)
        heat(axes[1, 0], "rel_sigma_az_deg", "Azimuth 1\u03c3, common rotation removed (deg)", rel)
        heat(axes[1, 1], "rel_sigma_el_deg", "Elevation 1\u03c3, common rotation removed (deg)", rel)
        ifov = np.maximum(g["ifov_h_deg"], g["ifov_v_deg"]) * (math.pi / 180.0) * 1000.0
        g["_ifov_mrad"] = ifov
        heat(axes[1, 2], "_ifov_mrad", "Angle one pixel spans, larger of h/v (mrad)", float(np.nanmax(ifov)))
        del g["_ifov_mrad"]

        ax = axes[0, 2]
        rs = next((r for r in self.residual_sets if r.name == "held_out"), None) or self.residual_sets[0]
        keep = [k for k, lo in enumerate(rs.left_out) if not lo]
        if keep:
            cx, cy = float(self.calib.K[0, 2]), float(self.calib.K[1, 2])
            pts = np.concatenate([rs.corners[k] for k in keep])
            d = np.concatenate([rs.resid[k] for k in keep])
            rad = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
            e = np.hypot(d[:, 0], d[:, 1])
            ax.scatter(rad, e, s=3, color=accent, alpha=0.15, linewidths=0)
            st = self.stats.get(rs.name) or {}
            bins = [b for b in st.get("by_radius", []) if b["rms_px"] is not None]
            if bins:
                xs = [(b["from_px"] + b["to_px"]) / 2 for b in bins]
                ax.plot(xs, [b["rms_px"] for b in bins], color=text, linewidth=2, marker="o", markersize=5,
                        label="RMS in each ring")
                ax.legend(fontsize=8, frameon=False, loc="upper left")
            ax.set_ylim(0, max(float(np.percentile(e, 99.5)) * 1.1, 0.1))
        label = "held-out views" if rs.name == "held_out" else "views in the final fit"
        ax.set_title(f"Corner error vs distance from principal point ({label})", fontsize=10, color=text)
        ax.set_xlabel("distance from principal point (px)", fontsize=9, color=text2)
        ax.set_ylabel("corner error (px)", fontsize=9, color=text2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8, colors=text2)
        fov = self.angles["fov_deg"]
        fig.suptitle(f"{self.calib.camera_name}: angle uncertainty ({self.source_text()}); "
                     f"FOV {fov['horizontal']:.1f} x {fov['vertical']:.1f} deg", fontsize=12, color=text)
        fig.tight_layout()
        fig.savefig(path, dpi=100)
        plt.close(fig)

    # ---------------- text
    def point(self, name: str) -> Optional[Dict[str, Any]]:
        if self.angles is None:
            return None
        return next((p for p in self.angles["points"] if p["name"] == name), None)

    def summary_lines(self) -> List[str]:
        lines = []
        if self.cov is not None:
            parts = [f"{n} \u00b1{self.sigma_of(n):.2f}" for n in INTRINSIC_NAMES if self.sigma_of(n) is not None]
            lines.append(f"Uncertainty   {', '.join(parts)} px (1-sigma, {self.source_text()})")
        c = self.point("center")
        if c is not None:
            g = self.angles["grid"]
            mx = lambda a, b: max(float(np.nanmax(g[a])), float(np.nanmax(g[b])))  # noqa: E731
            lines.append(f"Angle 1-sigma calibration, camera frame:      az {c['cal_sigma_az_deg']:.4f}\u00b0, "
                         f"el {c['cal_sigma_el_deg']:.4f}\u00b0 at the center, up to "
                         f"{mx('cal_sigma_az_deg', 'cal_sigma_el_deg'):.4f}\u00b0")
            lines.append(f"              calibration, rotation removed: az {c['rel_sigma_az_deg']:.4f}\u00b0, "
                         f"el {c['rel_sigma_el_deg']:.4f}\u00b0 at the center, up to "
                         f"{mx('rel_sigma_az_deg', 'rel_sigma_el_deg'):.4f}\u00b0")
            det = max(c["det_sigma_az_deg"], c["det_sigma_el_deg"])
            ifov = max(c["ifov_h_deg"], c["ifov_v_deg"])
            lines.append(f"              corner noise: {det:.4f}\u00b0 per point; one pixel = "
                         f"{math.radians(ifov) * 1000:.3f} mrad ({ifov:.4f}\u00b0) at the center")
        return lines


def compute_ratio_note(rep: UncertaintyReport) -> Optional[str]:
    """A note when the bootstrap spread is much larger than the analytic one."""
    if rep.analytic is None or rep.bootstrap is None:
        return None
    sa = np.sqrt(np.diag(rep.analytic["cov"]))
    sb = np.sqrt(np.diag(rep.bootstrap["cov"]))
    ratio = {n: sb[k] / sa[k] for k, n in enumerate(rep.names) if n in INTRINSIC_NAMES and sa[k] > 0}
    if not ratio:
        return None
    worst = max(ratio, key=ratio.get)
    if ratio[worst] < BOOTSTRAP_RATIO_NOTE:
        return None
    return (f"The bootstrap spread of {worst} is {ratio[worst]:.1f}x the analytic estimate. That is common with real "
            "data: errors within one view are correlated (a board that is not perfectly flat, motion blur, rolling "
            "shutter, small focus changes), which the analytic estimate ignores. The reported sigmas include it.")
