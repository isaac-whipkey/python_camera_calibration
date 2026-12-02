"""camcal acceptance tests.

    python -m pytest -q                 # everything (about 2-3 minutes)
    python -m pytest -q -m "not slow"   # skip the real-video tests (~30 s)

The real-video tests use video/1793996228.36232.avi (or $CAMCAL_TEST_VIDEO) and are
skipped when it is missing.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import calib_io as cio  # noqa: E402
import camcal as cc  # noqa: E402

VIDEO = Path(os.environ.get("CAMCAL_TEST_VIDEO", str(REPO / "video" / "1793996228.36232.avi")))
LEGACY_KB = REPO / "calibrate_kb.yaml"
LEGACY_MB = REPO / "macbook_calibration.yaml"

W, H = 1280, 720
COLS, ROWS, SQ = 10, 7, 0.03
K_TRUE = np.array([[800.0, 0, 640.0], [0, 800.0, 360.0], [0, 0, 1]])
PB_D = np.array([[-0.12, 0.08, 0.0008, -0.0005, -0.02]])
EQ_D = np.array([[0.05], [-0.02], [0.01], [-0.004]])


# --------------------------------------------------------------------------- helpers
def synth_views(model, K, D, n=30, seed=0, tilt=(15.0, 50.0), noise=0.1):
    """Project a 10x7 board in n random tilted poses through the exact forward model."""
    rng = np.random.default_rng(seed)
    obj = cc.make_object_points(COLS, ROWS, SQ)
    center = np.array([(COLS - 1) / 2 * SQ, (ROWS - 1) / 2 * SQ, 0.0])
    views, poses = [], []
    Kinv = np.linalg.inv(K)
    while len(views) < n:
        ang = math.radians(rng.uniform(*tilt))
        phi = rng.uniform(0, 2 * math.pi)
        R = cv2.Rodrigues(np.array([math.cos(phi), math.sin(phi), 0.0]) * ang)[0]
        R = R @ cv2.Rodrigues(np.array([0.0, 0.0, math.radians(rng.uniform(-30, 30))]))[0]
        u, v = rng.uniform(0.15 * W, 0.85 * W), rng.uniform(0.15 * H, 0.85 * H)
        ray = Kinv @ np.array([u, v, 1.0])
        t = ray / ray[2] * rng.uniform(0.45, 0.9) - R @ center
        cam = (R @ obj.T).T + t
        if np.any(cam[:, 2] < 0.1):
            continue
        rvec = cv2.Rodrigues(R)[0]
        pts = cc.project_points(model, obj, rvec, t, K, D)
        if pts.min() < 5 or pts[:, 0].max() > W - 5 or pts[:, 1].max() > H - 5:
            continue
        views.append(pts + rng.normal(0, noise, pts.shape))
        poses.append((rvec.ravel(), t.ravel()))
    return obj, views, poses


def dataset(views, cols=COLS, rows=ROWS, square=SQ, size=(W, H)):
    dets = [cc.Detection(k, f"v{k:03d}", float(k), np.asarray(c, float), 1.0) for k, c in enumerate(views)]
    return cc.Dataset(dets, cols, rows, square, size)


def board_image(cols, rows, S=40):
    nx, ny = cols + 1, rows + 1
    img = np.full(((ny + 2) * S, (nx + 2) * S), 255, np.uint8)
    for j in range(ny):
        for i in range(nx):
            if (i + j) % 2 == 0:
                img[(j + 1) * S:(j + 2) * S, (i + 1) * S:(i + 2) * S] = 0
    return img


def render_views(folder, n, cols, rows, size=(640, 480), seed=0, start=0, pos=(0.35, 0.65), dist=(0.45, 0.65)):
    """Write n synthetic photos of a cols x rows board (inner corners) into folder.

    pos: range of the board center as a fraction of the image; dist: range of distances (m).
    """
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    w, h = size
    K = np.array([[500.0, 0, w / 2], [0, 500.0, h / 2], [0, 0, 1]])
    S, sq = 40, 0.02
    board = board_image(cols, rows, S)
    A = np.array([[sq / S, 0, -2 * sq], [0, sq / S, -2 * sq], [0, 0, 1]])
    bh, bw = board.shape
    outline = np.array([[0, 0], [bw, 0], [bw, bh], [0, bh]], float)
    k = 0
    while k < n:
        ang = math.radians(rng.uniform(10, 40))
        phi = rng.uniform(0, 2 * math.pi)
        R = cv2.Rodrigues(np.array([math.cos(phi), math.sin(phi), 0.0]) * ang)[0]
        R = R @ cv2.Rodrigues(np.array([0.0, 0.0, math.radians(rng.uniform(-20, 20))]))[0]
        center = np.array([(cols + 3) * sq / 2 - 2 * sq, (rows + 3) * sq / 2 - 2 * sq, 0.0])
        u, v = rng.uniform(pos[0] * w, pos[1] * w), rng.uniform(pos[0] * h, pos[1] * h)
        ray = np.linalg.inv(K) @ np.array([u, v, 1.0])
        t = ray / ray[2] * rng.uniform(*dist) - R @ center
        Hm = K @ np.column_stack([R[:, 0], R[:, 1], t]) @ A
        corners = cv2.perspectiveTransform(outline.reshape(-1, 1, 2), Hm).reshape(-1, 2)
        if corners.min() < 2 or corners[:, 0].max() > w - 2 or corners[:, 1].max() > h - 2:
            continue
        img = cv2.warpPerspective(board, Hm, (w, h), flags=cv2.INTER_LINEAR, borderValue=170)
        img = cv2.GaussianBlur(img, (3, 3), 0.6)
        img = np.clip(img.astype(float) + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)
        cv2.imwrite(str(folder / f"view_{start + k:03d}.png"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        k += 1


def folder_hashes(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def max_mapping_error(model, K, D, fit, frac=0.1, n=20):
    """Largest difference (px) between the true and recovered distortion fields on a 20x20 grid.

    Each model maps a pixel to where it would be without distortion (using its own K). This
    compares what the distortion does, not its coefficients, and is not thrown off by the
    tiny principal-point differences that board poses absorb.
    """
    xs = np.linspace(frac * W, (1 - frac) * W, n)
    ys = np.linspace(frac * H, (1 - frac) * H, n)
    grid = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)

    def shift(Km, Dm):
        c = cio.CalibrationResult("t", W, H, model, Km, cio.normalize_distortion(Dm, model))
        xy = cio.undistort_normalized(grid, c)
        und = xy @ Km[:2, :2].T + Km[:2, 2]
        return und - grid

    return float(np.max(np.linalg.norm(shift(K, D) - shift(fit.K, fit.D), axis=1)))


# --------------------------------------------------------------------------- 1. synthetic ground truth
@pytest.mark.parametrize("model,D", [("plumb_bob", PB_D), ("equidistant", EQ_D)])
def test_1_synthetic_ground_truth(model, D):
    _obj, views, _ = synth_views(model, K_TRUE, D, n=30, seed=1)
    fit = cc.fit_model(model, dataset(views), list(range(len(views))))
    assert abs(fit.K[0, 0] / K_TRUE[0, 0] - 1) < 0.005
    assert abs(fit.K[1, 1] / K_TRUE[1, 1] - 1) < 0.005
    assert abs(fit.K[0, 2] - K_TRUE[0, 2]) < 2.0
    assert abs(fit.K[1, 2] - K_TRUE[1, 2]) < 2.0
    assert max_mapping_error(model, K_TRUE, D, fit) < 0.3
    assert abs(fit.rms - fit.opencv_rms) < 1e-4  # D2: our RMS is OpenCV's RMS
    assert abs(fit.rms - math.sqrt(2) * 0.1) < 0.03  # sqrt(2) * sigma for 2-D noise


# --------------------------------------------------------------------------- 2. D1 regression
def test_2_fisheye_error_uses_fisheye_projection():
    obj, views, poses = synth_views("equidistant", K_TRUE, EQ_D, n=12, seed=2, noise=0.0)
    ds = dataset(views)
    rv = [p[0] for p in poses]
    tv = [p[1] for p in poses]
    sq = cc.squared_errors("equidistant", ds, list(range(12)), K_TRUE, EQ_D, rv, tv)
    assert math.sqrt(float(np.mean(np.concatenate(sq)))) < 1e-6
    legacy = []  # the old calbrateSteps.py: pinhole projectPoints with fisheye D
    for c, r, t in zip(views, rv, tv):
        p, _ = cv2.projectPoints(obj, r, t, K_TRUE, EQ_D)
        legacy.append(np.sum((p.reshape(-1, 2) - c) ** 2, axis=1))
    assert math.sqrt(float(np.mean(np.concatenate(legacy)))) > 1.0


# --------------------------------------------------------------------------- 3. outlier pruning
def test_3_outlier_pruning_drops_only_corrupted_frames():
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=32, seed=3)
    rng = np.random.default_rng(33)
    bad = [5, 17]
    for b in bad:
        views[b] = views[b] + rng.normal(0, 15 / math.sqrt(2), views[b].shape)  # ~15 px per corner
    sf = cc.fit_with_pruning("plumb_bob", dataset(views), list(range(len(views))), 60)
    assert sorted(sf.pruned) == bad
    assert abs(sf.fit.K[0, 0] / K_TRUE[0, 0] - 1) < 0.005
    assert abs(sf.fit.K[0, 2] - K_TRUE[0, 2]) < 2.0


# --------------------------------------------------------------------------- 4. CHECK_COND recovery
def _fake_fisheye(fail_message, fail_times=1):
    real = cv2.fisheye.calibrate
    state = {"n": 0}

    def fake(op, ip, size, K0, D0, flags=0, criteria=None):
        if flags & cio.get_calib_flag("CALIB_CHECK_COND") and state["n"] < fail_times:
            state["n"] += 1
            raise cv2.error(fail_message)
        return real(op, ip, size, K0, D0, flags=flags, criteria=criteria)

    return fake


def test_4_check_cond_drops_the_named_view(monkeypatch):
    _obj, views, _ = synth_views("equidistant", K_TRUE, EQ_D, n=20, seed=4)
    msg = "OpenCV: CALIB_CHECK_COND - Ill-conditioned matrix for input array 3 in function 'CalibrateExtrinsics'"
    monkeypatch.setattr(cc, "_cv_fisheye_calibrate", _fake_fisheye(msg))
    fit = cc.fit_model("equidistant", dataset(views), list(range(20)))
    assert fit.ill_conditioned == [3]
    assert 3 not in fit.used and len(fit.used) == 19
    assert any("ill-conditioned" in n for n in fit.notes)
    assert abs(fit.K[0, 0] / K_TRUE[0, 0] - 1) < 0.01


def test_4b_check_cond_without_index_falls_back(monkeypatch):
    _obj, views, _ = synth_views("equidistant", K_TRUE, EQ_D, n=20, seed=5)
    monkeypatch.setattr(cc, "_cv_fisheye_calibrate", _fake_fisheye("some other failure", fail_times=1))
    fit = cc.fit_model("equidistant", dataset(views), list(range(20)))
    assert len(fit.used) >= 18
    assert abs(fit.K[0, 0] / K_TRUE[0, 0] - 1) < 0.01


# --------------------------------------------------------------------------- 5. split leakage
def test_5_time_split_keeps_a_guard_band():
    t = np.arange(0, 120, 1 / 8.0)
    pool = list(range(len(t)))
    sp = cc.split_train_val(pool, list(t), ordered=True)
    assert sp.method == "time" and sp.val and sp.train
    gap = np.min(np.abs(t[sp.train][:, None] - t[sp.val][None, :]))
    assert gap > cc.VAL_GUARD_S
    assert 0.15 <= len(sp.val) / len(t) <= 0.25
    assert not (set(sp.train) & set(sp.val)) and not (set(sp.guard) & set(sp.train))


def test_5b_unordered_and_small_inputs():
    sp = cc.split_train_val(list(range(100)), [None] * 100, ordered=False)
    assert sp.method == "random" and len(sp.val) == 20 and not set(sp.val) & set(sp.train)
    small = cc.split_train_val(list(range(12)), list(range(12)), ordered=True)
    assert small.method == "none" and small.val == [] and len(small.train) == 12


# --------------------------------------------------------------------------- 6. legacy YAML
@pytest.mark.skipif(not (LEGACY_KB.is_file() and LEGACY_MB.is_file()), reason="legacy YAML files not present")
def test_6_legacy_yaml_load_and_round_trip(tmp_path):
    kb = cio.load_calibration(LEGACY_KB)
    assert kb.model == "equidistant" and kb.K.shape == (3, 3) and kb.D.shape == (4, 1)
    assert kb.K[0, 0] == 799.8161994068041 and kb.D[0, 0] == -0.29709219232338074
    assert kb.reprojection_error_rms is None and kb.images_used is None
    mb = cio.load_calibration(LEGACY_MB)
    assert mb.model == "plumb_bob" and mb.K.shape == (3, 3) and mb.D.shape == (1, 5)
    assert mb.K[1, 2] == 360.3925896405361 and mb.D[0, 4] == 0.002006904040316633
    assert mb.reprojection_error_rms == 0.9079792855694135 and mb.images_used == 1223
    for calib in (kb, mb):
        for layout in ("flat", "nested"):
            p = tmp_path / f"{calib.camera_name}_{layout}.yaml"
            cio.save_calibration(calib, p, layout)
            doc = yaml.safe_load(p.read_text())
            assert doc["distortion_coefficients"]["rows"] == 1  # ROS convention
            back = cio.load_calibration(p)
            assert back.model == calib.model
            assert np.array_equal(back.K, calib.K)
            assert np.array_equal(back.D, calib.D) and back.D.shape == calib.D.shape
            assert back.reprojection_error_rms == calib.reprojection_error_rms


def test_6b_strict_ros_and_new_file_shapes(tmp_path):
    c = cio.CalibrationResult("cam", W, H, "equidistant", K_TRUE, EQ_D.reshape(1, 4), 0.3, 0.4, 20, {"source": "x"})
    assert c.D.shape == (1, 4)  # as given; the loader normalizes
    p = cio.save_calibration(c, tmp_path / "c.yaml", strict_ros=True)
    doc = yaml.safe_load(p.read_text())
    assert list(doc) == list(cio.ROS_KEYS)
    back = cio.load_calibration(p)
    assert back.D.shape == (4, 1) and back.validation_rms is None


# --------------------------------------------------------------------------- 7. non-destructive
def test_7_calibrate_never_touches_the_input_folder(tmp_path, capsys):
    src = tmp_path / "imgs"
    render_views(src, 20, COLS, ROWS, seed=7)
    cv2.imwrite(str(src / "view_900.png"), np.full((480, 640, 3), 200, np.uint8))  # blank
    cv2.imwrite(str(src / "view_901.png"), np.zeros((480, 640, 3), np.uint8))  # blank
    (src / "view_902.png").write_bytes(b"not really a png")  # corrupt
    (src / "notes.txt").write_text("hello")
    before = folder_hashes(src)
    code = cc.main(["calibrate", str(src), "--board", f"{COLS}x{ROWS}", "--output-dir", str(tmp_path / "out"),
                    "--camera-name", "synthetic", "--no-report"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert folder_hashes(src) == before
    assert "Unreadable files" in out and (tmp_path / "out" / "synthetic" / "latest.yaml").is_file()


def test_7b_wrong_board_size_is_suggested(tmp_path, capsys):
    src = tmp_path / "imgs"
    render_views(src, 6, 8, 6, seed=8)
    code = cc.main(["calibrate", str(src), "--board", "10x7", "--output-dir", str(tmp_path / "out"), "--no-report"])
    err = capsys.readouterr().err
    assert code == 2
    assert "--board 8x6" in err


def test_7c_final_refit_failure_keeps_the_validated_fit(tmp_path, monkeypatch, capsys):
    src = tmp_path / "imgs"
    render_views(src, 40, COLS, ROWS, seed=11)
    for k, p in enumerate(sorted(src.glob("view_*.png"))):  # one view per second of "video"
        p.rename(src / f"frame_{k * 24:05d}.png")
    real = cc.fit_with_pruning
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] == 2:  # 1 = validated training fit, 2 = final refit
            raise cv2.error("simulated failure")
        return real(*a, **kw)

    monkeypatch.setattr(cc, "fit_with_pruning", flaky)
    code = cc.main(["calibrate", str(src), "--board", f"{COLS}x{ROWS}", "--model", "plumb_bob",
                    "--output-dir", str(tmp_path / "out"), "--no-report"])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "Held-out RMS" in out and "final refit failed" in out


# --------------------------------------------------------------------------- 8 & 9. real video
@pytest.fixture(scope="module")
def video_run(tmp_path_factory):
    if not VIDEO.is_file():
        pytest.skip(f"real video not found: {VIDEO}")
    out = tmp_path_factory.mktemp("video_out")
    cfg, _ = cio.load_config(None, {"output_dir": str(out), "camera_name": "macbook_builtin",
                                    "board.cols": 10, "board.rows": 7})
    repo_before = {p for p in REPO.rglob("*") if "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}
    t0 = time.monotonic()
    outcome = cc.run_calibration(cfg, VIDEO, progress=False)
    elapsed = time.monotonic() - t0
    repo_after = {p for p in REPO.rglob("*") if "__pycache__" not in p.parts and ".pytest_cache" not in p.parts}
    return cfg, outcome, elapsed, repo_after - repo_before


@pytest.mark.slow
def test_8_real_video(video_run):
    cfg, o, elapsed, new_repo_files = video_run
    r = o.result
    assert r.model == "plumb_bob"
    assert 0.55 <= r.validation_rms <= 0.85, r.validation_rms
    assert abs(r.K[0, 0] / 712 - 1) < 0.01 and abs(r.K[1, 1] / 712 - 1) < 0.01
    assert abs(r.K[0, 2] - 655) < 10 and abs(r.K[1, 2] - 360) < 5
    assert "top" in o.summary  # the top of the image is the weakest area in this video
    assert "focal length changed" in o.summary and "principal point" in o.summary  # worst of fx/fy, cx/cy
    assert not new_repo_files, f"files written outside the output folder: {new_repo_files}"
    assert elapsed < 90, f"took {elapsed:.0f} s"
    unc = r.metadata["uncertainty"]
    sig = dict(zip(unc["parameters"], unc["sigma"]))
    assert unc["sigma_from"].startswith("bootstrap") and 0.5 < sig["fx"] < 10 and sig["cx"] < 20
    assert abs(unc["reprojection_px"]["held_out"]["rms"] - r.validation_rms) < 1e-4
    c = next(p for p in unc["angles"]["points"] if p["name"] == "center")
    assert c["rel_sigma_az_deg"] < c["cal_sigma_az_deg"] and 0.07 < c["ifov_h_deg"] < 0.09
    print(f"\nreal video: held-out {r.validation_rms:.3f} px, fx {r.K[0, 0]:.1f} +/- {sig['fx']:.2f}, {elapsed:.0f} s")


@pytest.mark.slow
def test_9_sweep_writes_no_calibration(video_run):
    cfg, o, _e, _n = video_run
    out = Path(cfg["output_dir"])
    yamls_before = set(out.rglob("calibration.yaml"))
    run_dir, rec, text = cc.run_sweep(cfg, VIDEO, progress=False)
    assert (run_dir / "sweep.png").is_file() and (run_dir / "sweep.csv").is_file()
    assert set(out.rglob("calibration.yaml")) == yamls_before
    assert 10 <= rec <= 2 * cfg["advanced"]["max_frames"]
    assert "Recommended max_frames" in text


@pytest.mark.slow
def test_9b_guided_capture_replay(tmp_path, monkeypatch):
    if not VIDEO.is_file():
        pytest.skip("real video not found")
    monkeypatch.chdir(tmp_path)
    code = cc.main(["capture", "--device", str(VIDEO), "--no-window", "--no-calibrate", "--limit-frames", "1200",
                    "--board", "10x7", "--camera-name", "replay"])
    assert code in (0, 2)
    folders = list((tmp_path / "captures").iterdir())
    assert len(folders) == 1
    views = sorted(folders[0].glob("view_*.png"))
    ts = yaml.safe_load((folders[0] / "timestamps.json").read_text())
    assert len(views) >= 5 and set(ts) == {p.name for p in views}


# --------------------------------------------------------------------------- 10. CLI and config
@pytest.mark.parametrize("cmd", [[], ["capture"], ["calibrate"], ["inspect"], ["check"], ["compare"], ["record"], ["board"], ["sweep"]])
def test_10_help_exits_zero(cmd, capsys):
    with pytest.raises(SystemExit) as e:
        cc.main(cmd + ["--help"])
    assert e.value.code == 0
    assert "example" in capsys.readouterr().out


def test_10b_bad_config_key_fails_before_opening_video(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("camera_name: x\nboardd:\n  cols: 10\n")

    def boom(*a, **k):
        raise AssertionError("video was opened")

    monkeypatch.setattr(cv2, "VideoCapture", boom)
    code = cc.main(["calibrate", str(tmp_path), "--config", str(cfg)])
    err = capsys.readouterr().err
    assert code == 1 and "boardd" in err and "Did you mean 'board'" in err


def test_10c_config_values_are_checked():
    with pytest.raises(cio.ConfigError, match="meters"):
        cio.load_config(None, {"board.square_size_m": 24})
    with pytest.raises(cio.ConfigError, match="Did you mean 'max_frames'"):
        cio.validate_config({**cio.DEFAULT_CONFIG, "advanced": {"max_frame": 10}})
    cfg, _ = cio.load_config(None, {"advanced.max_edge_width_px": "none", "model": "fisheye", "board.cols": "9"})
    assert cfg["advanced"]["max_edge_width_px"] is None and cfg["model"] == "equidistant" and cfg["board"]["cols"] == 9


def test_10d_bad_cli_value_and_missing_input(tmp_path, capsys):
    assert cc.main(["calibrate", str(tmp_path / "nope.avi"), "--board", "10by7"]) == 1
    assert cc.main(["calibrate", str(tmp_path / "nope.avi")]) == 1
    assert "not found" in capsys.readouterr().err


def test_10e_missing_camera_gives_clear_error(capsys):
    code = cc.main(["capture", "--device", "97", "--no-window"])
    assert code == 1 and "camera" in capsys.readouterr().err.lower()


# --------------------------------------------------------------------------- regression tests from the review
def test_r1_which_numbered_folders_count_as_video_frames(tmp_path):
    def folder(name, names):
        d = tmp_path / name
        d.mkdir()
        for n in names:
            (d / n).write_bytes(b"")  # FrameSource only lists names until it reads
        return cio.FrameSource(d)

    rng = np.random.default_rng(0)
    assert not folder("random", [f"shot_{rng.integers(10**8, 10**9)}.png" for _ in range(200)]).ordered
    assert not folder("photos", [f"IMG_{k:04d}.png" for k in range(1, 51)]).ordered  # 50 phone photos
    big = folder("video", [f"frame_{k:05d}.png" for k in range(0, 600, 3)])  # extracted video, every 3rd frame
    assert big.ordered and "consecutive video frames" in big.timing_note


def test_r1b_short_recordings_still_get_a_held_out_check():
    for n in (25, 40, 56):  # used to return no held-out frames at all
        sp = cc.split_train_val(list(range(n)), [k / 24.0 for k in range(n)], ordered=True)
        assert sp.method == "random" and len(sp.val) >= 5 and "optimistic" in sp.note
        assert not set(sp.val) & set(sp.train)


def test_r2_config_errors_name_their_source(tmp_path, capsys):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("model: auto\n")
    assert cc.main(["calibrate", str(tmp_path), "--config", str(cfg), "--model", "fishy"]) == 1
    assert "Command-line option" in capsys.readouterr().err
    cfg.write_text("model: fishy\n")
    assert cc.main(["calibrate", str(tmp_path), "--config", str(cfg)]) == 1
    assert str(cfg) in capsys.readouterr().err


def test_r3_auto_words_and_home_dir():
    cfg, _ = cio.load_config(None, {"advanced.max_edge_width_px": "auto", "advanced.frame_stride": "auto",
                                    "output_dir": "~/somewhere"})
    assert cfg["advanced"]["max_edge_width_px"] == 4.0 and cfg["advanced"]["frame_stride"] is None
    assert cfg["output_dir"] == str(Path("~/somewhere").expanduser())


def test_r4_failed_refit_during_pruning_keeps_last_good_fit(monkeypatch):
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=30, seed=13)
    views[4] = views[4] + 20.0  # one obvious outlier, so pruning tries a refit
    real = cc.fit_model
    calls = {"n": 0}

    def flaky(*a, **kw):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise cv2.error("simulated")
        return real(*a, **kw)

    monkeypatch.setattr(cc, "fit_model", flaky)
    sf = cc.fit_with_pruning("plumb_bob", dataset(views), list(range(30)), 60)
    assert len(sf.selected) == 30 and sf.pruned == []


def _synthetic_video(path, n_views=24, hold=12, size=(640, 480)):
    """A video that shows each synthetic board pose still for `hold` frames."""
    tmp = path.parent / "views_for_video"
    render_views(tmp, n_views, COLS, ROWS, size=size, seed=21)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 24.0, size)
    for p in sorted(tmp.glob("*.png")):
        img = cv2.imread(str(p))
        for _ in range(hold):
            vw.write(img)
    vw.release()
    return path


def test_r5_capture_saves_still_views_and_calibrates_all_of_them(tmp_path, monkeypatch):
    video = _synthetic_video(tmp_path / "poses.avi")
    monkeypatch.chdir(tmp_path)
    seen = {}

    def fake_calibration(cfg, src, *a, **kw):
        seen["stride"] = cfg["advanced"]["frame_stride"]
        seen["src"] = Path(src)

        class O:
            summary = "fake summary\n"

        return O()

    monkeypatch.setattr(cc, "run_calibration", fake_calibration)
    code = cc.main(["capture", "--device", str(video), "--no-window", "--board", f"{COLS}x{ROWS}",
                    "--stride", "3", "--camera-name", "synth"])
    assert code == 0
    views = sorted(seen["src"].glob("view_*.png"))
    assert len(views) >= 20  # one per distinct pose (24 poses, each held still)
    assert seen["stride"] is None  # a configured video stride must not thin out captured views


def test_r6_capture_hints_when_no_board_is_ever_seen(tmp_path):
    s = cc.CaptureSession(COLS, ROWS, (640, 480), tmp_path / "c", 4.0)
    blank = np.full((480, 640, 3), 128, np.uint8)
    assert "Show the whole board" in s.process(blank, 0.0)["status"]
    assert "Is --board right?" in s.process(blank, 9.0)["status"]


def test_r7_no_display_gives_a_clear_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    assert cc.main(["capture", "--device", "0"]) == 1
    assert "No display found" in capsys.readouterr().err


def test_r8_board_uses_configured_square(tmp_path, capsys):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("board:\n  cols: 9\n  rows: 6\n  square_size_m: 0.02\n")
    assert cc.main(["board", "--config", str(cfg), "--out", str(tmp_path / "b")]) == 0
    assert "20 mm squares" in capsys.readouterr().out


# --------------------------------------------------------------------------- regression tests from the external review
def test_x2_implausible_final_refit_is_not_saved(tmp_path, monkeypatch, capsys):
    src = tmp_path / "imgs"
    render_views(src, 40, COLS, ROWS, seed=11)
    for k, p in enumerate(sorted(src.glob("view_*.png"))):
        p.rename(src / f"frame_{k * 24:05d}.png")
    cfg, _ = cio.load_config(None, {"board.cols": COLS, "board.rows": ROWS, "model": "plumb_bob",
                                    "output_dir": str(tmp_path / "out"), "camera_name": "x2"})
    real = cc.fit_with_pruning
    calls = {"n": 0}

    def wild(*a, **kw):
        sf = real(*a, **kw)
        calls["n"] += 1
        if calls["n"] == 2:  # the final refit comes back with a broken principal point
            sf.fit.K = sf.fit.K.copy()
            sf.fit.K[0, 2] += 200
        return sf

    monkeypatch.setattr(cc, "fit_with_pruning", wild)
    o = cc.run_calibration(cfg, src, make_report=False, progress=False)
    saved = cio.load_calibration(o.latest_path)
    assert abs(saved.K[0, 2] - 320) < 10  # the validated fit was saved, not the broken one
    assert "not believable" in o.summary


def test_x4_frames_added_on_the_last_backfill_are_checked(monkeypatch):
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=33, seed=14)
    rng = np.random.default_rng(1)
    bad = {30, 31, 32}
    for b in bad:
        views[b] = views[b] + rng.normal(0, 12, views[b].shape)
    real_fps = cc.farthest_point_sample

    def scripted(F, pool, n, seed=None, selected=()):
        if not selected:
            return list(range(29)) + [30]  # first pick includes one bad view
        return [max(pool)][:n]  # backfill always picks a bad view if one is left

    monkeypatch.setattr(cc, "farthest_point_sample", scripted)
    sf = cc.fit_with_pruning("plumb_bob", dataset(views), list(range(33)), 30)
    monkeypatch.setattr(cc, "farthest_point_sample", real_fps)
    assert not bad & set(sf.selected), sf.selected


def test_xm_inspect_wrong_image_size_is_a_clean_error(tmp_path, capsys):
    calib = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, PB_D)
    p = cio.save_calibration(calib, tmp_path / "c.yaml")
    img = tmp_path / "small.png"
    cv2.imwrite(str(img), np.zeros((100, 100, 3), np.uint8))
    assert cc.main(["inspect", str(p), "--image", str(img)]) == 1
    assert "Image is 100x100" in capsys.readouterr().err


def test_xm_camera_name_cannot_escape_output_dir():
    for bad in (".", "..", ".hidden", "a/b"):
        with pytest.raises(cio.ConfigError):
            cio.load_config(None, {"camera_name": bad})


def test_xm_board_held_vertical_is_not_motion(tmp_path, monkeypatch):
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=1, seed=15)
    c = views[0]
    seq = iter([c, c[::-1].copy()])  # same board, corner order flipped (as at ~90 degrees of roll)
    monkeypatch.setattr(cc, "detect_board_fast", lambda *a, **k: next(seq))
    monkeypatch.setattr(cc, "board_edge_width", lambda *a, **k: 1.0)
    s = cc.CaptureSession(COLS, ROWS, (W, H), tmp_path / "c", 4.0)
    frame = np.zeros((H, W, 3), np.uint8)
    assert not s.process(frame, 0.0)["saved"]  # first sight: waits one frame
    assert s.process(frame, 1.0)["saved"]  # flipped order is not mistaken for movement


def test_xm_fisheye_held_out_pose_is_refined_on_pixels(monkeypatch):
    K = np.array([[420.0, 0, 640], [0, 420.0, 360], [0, 0, 1]])
    D = np.array([[0.04], [-0.02], [0.008], [-0.002]])
    _o, views, _ = synth_views("equidistant", K, D, n=40, seed=3, noise=0.3)
    ds = dataset(views)
    fit = cc.fit_model("equidistant", ds, list(range(25)))
    v_pix, n = cc.validation_rms("equidistant", ds, list(range(25, 40)), fit.K, fit.D)
    monkeypatch.setattr(cc, "_refine_pose_pixels", lambda m, o, c, K_, D_, r, t: (r, t))
    v_norm, _ = cc.validation_rms("equidistant", ds, list(range(25, 40)), fit.K, fit.D)
    assert n == 15 and v_pix <= v_norm + 1e-9


# --------------------------------------------------------------------------- tangential model, robust held-out error, capture screening
def _auto_choice(D, seed):
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, D, n=40, seed=seed)
    ds = dataset(views)
    split = cc.split_train_val(list(range(40)), [None] * 40, ordered=False)
    return cc.choose_model("auto", ds, split, 60, log=lambda m: None)


def test_t1_auto_switches_tangential_off_when_the_lens_has_none():
    winner, reason, _ = _auto_choice(np.array([[-0.12, 0.08, 0.0, 0.0, -0.02]]), seed=16)
    assert winner.model == cc.PLUMB_BOB_NO_TANGENTIAL and "tangential terms did not help" in reason
    assert cc.saved_model(winner.model) == "plumb_bob"
    assert np.allclose(winner.sf.fit.D[0, 2:4], 0.0)


def test_t2_auto_keeps_tangential_when_the_lens_has_it():
    winner, reason, _ = _auto_choice(np.array([[-0.12, 0.08, 0.004, -0.003, -0.02]]), seed=17)
    assert winner.model == "plumb_bob" and "tangential terms lowered" in reason


def test_t3_saved_file_for_tangential_off_is_plain_plumb_bob(tmp_path):
    src = tmp_path / "imgs"
    render_views(src, 40, COLS, ROWS, seed=18)  # rendered without lens distortion
    cfg, _ = cio.load_config(None, {"board.cols": COLS, "board.rows": ROWS, "output_dir": str(tmp_path / "out"),
                                    "camera_name": "t3"})
    o = cc.run_calibration(cfg, src, make_report=False, progress=False)
    saved = cio.load_calibration(o.latest_path)
    assert saved.model == "plumb_bob" and saved.D.shape == (1, 5)
    assert saved.metadata["tangential_distortion_fixed"] is True and np.allclose(saved.D[0, 2:4], 0.0)


def test_v1_one_bad_held_out_view_does_not_drive_the_grade():
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=30, seed=19)
    views[25] = views[25] + np.random.default_rng(2).normal(0, 3, views[25].shape)  # one bad held-out view
    ds = dataset(views)
    fit = cc.fit_model("plumb_bob", ds, list(range(20)))
    v = cc.robust_validation("plumb_bob", ds, list(range(20, 30)), fit.K, fit.D)
    assert [f for f, _ in v.left_out] == ["v025"] and v.n_used == 9
    assert v.rms < 0.3 < v.rms_all and abs(v.typical - math.sqrt(2) * 0.1) < 0.05


def test_c1_capture_does_not_count_views_that_look_off(tmp_path, monkeypatch):
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=20, seed=20)
    views[14] = views[14] + np.random.default_rng(3).normal(0, 4, views[14].shape)
    seq = iter([c for v in views for c in (v, v)])  # each view seen twice: first look, then still
    monkeypatch.setattr(cc, "detect_board_fast", lambda *a, **k: next(seq))
    monkeypatch.setattr(cc, "board_edge_width", lambda *a, **k: 1.0)
    monkeypatch.setattr(cc, "CAPTURE_NOVELTY", 0.0)
    s = cc.CaptureSession(COLS, ROWS, (W, H), tmp_path / "c", 4.0)
    frame = np.zeros((H, W, 3), np.uint8)
    for k in range(20):
        s.process(frame, 2.0 * k)
        s.process(frame, 2.0 * k + 1.0)
    assert s.n_saved == 20 and s.n_good == 19 and s.good[14] is False
    good_counts = cc.cell_frame_counts([views[i] for i in range(20) if i != 14], W, H)
    assert np.array_equal(s.counts(), good_counts)


# --------------------------------------------------------------------------- extras
def test_board_pdf_is_detectable(tmp_path):
    pdf, png, sq = cc.make_board(COLS, ROWS, None, "letter", str(tmp_path / "board"))
    assert pdf.is_file() and png.is_file() and sq >= 15
    gray = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
    ok, _ = cv2.findChessboardCorners(gray, (COLS, ROWS))
    assert ok


def test_corner_order_does_not_change_features():
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=3, seed=9)
    for c in views:
        a = cc.pose_features(cc.canonicalize_corners(c, COLS), COLS, ROWS, W, H)
        b = cc.pose_features(cc.canonicalize_corners(c[::-1].copy(), COLS), COLS, ROWS, W, H)
        assert np.allclose(a, b)


def test_undistorter_and_rays_round_trip():
    calib = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, PB_D)
    rays = cio.pixels_to_rays([[640, 360], [100, 80]], calib)
    assert np.allclose(np.linalg.norm(rays, axis=1), 1.0) and np.allclose(rays[0], [0, 0, 1], atol=1e-9)
    back = cc.project_points("plumb_bob", rays / rays[:, 2:3], np.zeros(3), np.zeros(3), calib.K, calib.D)
    assert np.allclose(back, [[640, 360], [100, 80]], atol=1e-6)
    img = np.zeros((H, W, 3), np.uint8)
    assert cio.Undistorter(calib)(img).shape == img.shape
    fov = cio.field_of_view(calib)
    assert 70 < fov["horizontal"] < 85


def test_inspect_legacy_file(capsys):
    if not LEGACY_MB.is_file():
        pytest.skip("legacy file missing")
    assert cc.main(["inspect", str(LEGACY_MB)]) == 0
    out = capsys.readouterr().out
    assert "Field of view" in out and "plumb_bob" in out


# --------------------------------------------------------------------------- uncertainty (calib_uncertainty.py)
import calib_uncertainty as cu  # noqa: E402


def _fit_all(model, views):
    ds = dataset(views)
    return ds, cc.fit_model(model, ds, list(range(len(views))))


def test_u1_analytic_covariance_matches_opencv():
    """Same math as OpenCV's own stdDeviationsIntrinsics, so the numbers must agree."""
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=30, seed=21, noise=0.2)
    ds, fit = _fit_all("plumb_bob", views)
    a = cu.analytic_covariance("plumb_bob", ds.obj, views, fit.K, fit.D, fit.rvecs, fit.tvecs)
    op = [ds.obj.astype(np.float32)] * len(views)
    ip = [v.reshape(-1, 1, 2).astype(np.float32) for v in views]
    ext = cv2.calibrateCameraExtended(op, ip, (W, H), None, None, criteria=cc.CALIB_CRITERIA)
    std_cv = ext[5].ravel()[:9]
    assert np.allclose(np.sqrt(np.diag(a["cov"])), std_cv, rtol=2e-3), (np.sqrt(np.diag(a["cov"])), std_cv)
    assert abs(a["pixel_sigma"] / 0.2 - 1) < 0.1  # recovers the simulated noise level


@pytest.mark.parametrize("model,D,trials", [("plumb_bob", PB_D, 40), ("equidistant", EQ_D, 25)])
def test_u2_predicted_spread_matches_repeated_fits(model, D, trials):
    """Same poses, fresh noise each trial: the spread of the fits must match the analytic prediction."""
    obj, clean, _ = synth_views(model, K_TRUE, D, n=25, seed=22, noise=0.0)
    rng = np.random.default_rng(23)
    est, pred = [], []
    for _ in range(trials):
        views = [c + rng.normal(0, 0.3, c.shape) for c in clean]
        ds, fit = _fit_all(model, views)
        lay = cu.ParamLayout.for_model(model, fit.D)
        est.append(lay.pack(fit.K, fit.D))
        pred.append(np.sqrt(np.diag(cu.analytic_covariance(model, ds.obj, views, fit.K, fit.D, fit.rvecs, fit.tvecs)["cov"])))
    ratio = np.std(est, axis=0, ddof=1) / np.mean(pred, axis=0)
    names = cu.ParamLayout.for_model(model, D).names
    for n, r in zip(names, ratio):
        if n in ("fx", "fy", "cx", "cy", "k1"):
            assert 0.65 < r < 1.5, f"{model} {n}: actual/predicted spread {r:.2f}"


def test_u3_bootstrap_agrees_with_analytic_on_independent_noise():
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=40, seed=24, noise=0.2)
    ds, fit = _fit_all(cc.PLUMB_BOB_NO_TANGENTIAL, views)
    a = cu.analytic_covariance(cc.PLUMB_BOB_NO_TANGENTIAL, ds.obj, views, fit.K, fit.D, fit.rvecs, fit.tvecs)
    groups, unit = cu.time_groups([None] * len(views), 2.0)
    assert unit == "single views" and len(groups) == 40
    b, note = cu.bootstrap_covariance(cc.PLUMB_BOB_NO_TANGENTIAL, ds.obj, views, (W, H), fit.K, fit.D, groups, 100,
                                      seed=1, workers=2)
    assert note is None and b["used"] >= 95
    ratio = np.sqrt(np.diag(b["cov"])) / np.sqrt(np.diag(a["cov"]))
    assert np.all((ratio > 0.6) & (ratio < 1.7)), ratio
    # p1, p2 were fixed at zero, so they are not parameters
    assert cu.ParamLayout.for_model(cc.PLUMB_BOB_NO_TANGENTIAL, fit.D).names == ["fx", "fy", "cx", "cy", "k1", "k2", "k3"]


def test_u3b_bootstrap_groups_follow_time_chunks():
    groups, unit = cu.time_groups([0.0, 0.5, 1.9, 2.1, 5.0, 5.5], 2.0)
    assert unit == "2 s chunks" and groups == [[0, 1, 2], [3], [4, 5]]
    _b, note = cu.bootstrap_covariance("plumb_bob", None, [], (W, H), K_TRUE, PB_D, groups, 50)
    assert "skipped" in note  # too few independent groups to trust


def test_u4_angle_maps_linearization_and_rotation_removal():
    calib = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, PB_D)
    lay = cu.ParamLayout.for_model("plumb_bob", PB_D)
    sig = np.array([2.0, 2.0, 3.0, 3.0, 0.005, 0.01, 0.0005, 0.0005, 0.01])
    cov = np.diag(sig ** 2)
    cov[0, 1] = cov[1, 0] = 0.9 * 4.0
    ang = cu.angle_uncertainty(calib, lay, cov, (0.3, 0.3))
    pts = {p["name"]: p for p in ang["points"]}
    # linearized sigmas agree with brute-force sampling
    rng = np.random.default_rng(5)
    xy = np.array([[p["u_px"], p["v_px"]] for p in ang["points"]])
    mc = np.std([cio.pixels_to_azel(xy, cu._calib_with(calib, lay, th))
                 for th in rng.multivariate_normal(lay.pack(K_TRUE, PB_D), cov, 600)], axis=0)
    lin = np.array([[p["cal_sigma_az_deg"], p["cal_sigma_el_deg"]] for p in ang["points"]])
    assert np.all(np.abs(mc / lin - 1) < 0.15), mc / lin
    # at the center, cx/cy act like a rotation of the camera: removing the common rotation removes most of it
    c = pts["center"]
    assert abs(c["cal_sigma_az_deg"] - math.degrees(3.0 / 800.0)) < 0.01  # cx sigma / fx
    assert c["rel_sigma_az_deg"] < 0.25 * c["cal_sigma_az_deg"]
    assert ang["rotation_sigma_deg"][1] > 0.1  # the yaw-like rotation it absorbed
    # pixel angle at the center is 1 / fx; corner-noise angle is pixel sigma times that
    assert abs(c["ifov_h_deg"] - math.degrees(1 / 800.0)) < 1e-4
    assert abs(c["det_sigma_az_deg"] - 0.3 * math.degrees(1 / 800.0)) < 1e-4
    fov = ang["fov_deg"]
    assert abs(fov["horizontal"] - cio.field_of_view(calib)["horizontal"]) < 1e-9 and ang["fov_sigma_deg"]["horizontal"] > 0


@pytest.mark.parametrize("model,D", [("plumb_bob", PB_D), ("equidistant", EQ_D)])
def test_u5_azel_convention_and_round_trip(model, D):
    calib = cio.CalibrationResult("t", W, H, model, K_TRUE, cio.normalize_distortion(D, model))
    px = np.array([[640.0, 360.0], [900.0, 360.0], [640.0, 100.0], [50.0, 700.0]])
    azel = cio.pixels_to_azel(px, calib)
    assert np.allclose(azel[0], 0.0, atol=1e-9)
    # (PB_D has small tangential terms, which tilt a row slightly: hence 0.05 deg, not 0)
    assert azel[1, 0] > 15 and abs(azel[1, 1]) < 0.05  # right of center: positive azimuth
    assert azel[2, 1] > 15 and abs(azel[2, 0]) < 0.05  # above center: positive elevation
    assert azel[3, 0] < 0 and azel[3, 1] < 0
    assert np.allclose(cio.azel_to_pixels(azel, calib), px, atol=1e-6)
    assert np.isnan(cio.azel_to_pixels([[180.0, 0.0]], calib)).all()  # behind the camera


def _rendered_run(tmp_path, n=40, **overrides):
    src = tmp_path / "imgs"
    render_views(src, n, COLS, ROWS, seed=25)
    o = {"board.cols": COLS, "board.rows": ROWS, "output_dir": str(tmp_path / "out"), "camera_name": "u6",
         "advanced.bootstrap_resamples": 30}
    o.update(overrides)
    cfg, _ = cio.load_config(None, o)
    return cfg, cc.run_calibration(cfg, src, progress=False)


def test_u6_calibration_writes_every_uncertainty_output(tmp_path, capsys):
    cfg, o = _rendered_run(tmp_path)
    saved = cio.load_calibration(o.latest_path)
    unc = saved.metadata["uncertainty"]
    names = unc["parameters"]
    assert names[:4] == ["fx", "fy", "cx", "cy"] and len(unc["sigma"]) == len(names)
    cov = np.array(unc["covariance"])
    assert cov.shape == (len(names), len(names)) and np.all(np.linalg.eigvalsh(cov) > 0)
    assert unc["sigma_from"].startswith("bootstrap") and "covariance_analytic" in unc
    assert set(unc["reprojection_px"]) == {"final_fit", "held_out"}
    # the residual statistics are the same numbers as the graded RMS values
    assert abs(unc["reprojection_px"]["held_out"]["rms"] - saved.validation_rms) < 1e-4
    assert abs(unc["reprojection_px"]["final_fit"]["rms"] - saved.reprojection_error_rms) < 1e-4
    assert {p["name"] for p in unc["angles"]["points"]} >= {"center", "top_left", "bottom_right"}
    assert "x right, y down, z forward" in unc["angles"]["convention"]
    for f in cu.FILES.values():
        assert (o.run_dir / f).is_file(), f
    assert o.latest_path.with_name("latest.mat").is_file()
    assert "Uncertainty   fx" in o.summary and "rotation removed" in o.summary
    header = (o.run_dir / cu.FILES["intrinsics"]).read_text().splitlines()[0]
    assert header.startswith("parameter,value,sigma,sigma_analytic,sigma_bootstrap,cov_fx")
    rows = (o.run_dir / cu.FILES["residuals"]).read_text().splitlines()
    assert rows[0] == ",".join(cu.RESIDUAL_COLUMNS) and len(rows) > 1000
    pytest.importorskip("scipy")
    from scipy.io import loadmat

    m = loadmat(str(o.run_dir / cu.FILES["mat"]))
    assert m["param_cov"].shape == cov.shape and np.allclose(m["K"], saved.K)
    assert m["grid_az_deg"].shape == m["grid_u_px"].shape and m["bootstrap_samples"].shape[1] == len(names)
    # inspect shows the sigmas and a range bound
    assert cc.main(["inspect", str(o.latest_path), "--target-size", "0.3", "--min-pixels", "3"]) == 0
    out = capsys.readouterr().out
    assert "±" in out and "Range bound" in out and "Pixel angle" in out and "rotation removed" in out
    # sampling from the saved covariance reproduces it
    draws = cu.sample_calibrations(saved, 4000, seed=3)
    lay = cu.ParamLayout(names, saved.D, saved.is_fisheye)
    emp = np.cov(np.array([lay.pack(c.K, c.D) for c in draws]), rowvar=False)
    assert np.allclose(np.sqrt(np.diag(emp)), unc["sigma"], rtol=0.06)


def test_u6b_no_bootstrap_strict_ros_and_bad_settings(tmp_path):
    cfg, o = _rendered_run(tmp_path, **{"advanced.bootstrap_resamples": 0, "advanced.strict_ros": True})
    doc = yaml.safe_load(o.yaml_path.read_text())
    assert "uncertainty" not in doc  # ROS-only file
    assert (o.run_dir / cu.FILES["intrinsics"]).is_file()  # the other files are still written
    assert "analytic" in o.summary
    with pytest.raises(cio.ConfigError):
        cio.load_config(None, {"advanced.bootstrap_resamples": 5})
    args = cc.build_parser().parse_args(["calibrate", "x", "--no-bootstrap", "--fps", "5"])
    assert cc.overrides_from_args(args) == {"advanced.bootstrap_resamples": 0, "advanced.fps": "5"}


def test_u7_fps_sets_frame_times_for_image_folders(tmp_path):
    d = tmp_path / "spinview"
    d.mkdir()
    for k in range(40):  # fewer than 150, so without --fps these would count as separate photos
        (d / f"oryx-{1000 + k}.png").write_bytes(b"")
    assert not cio.FrameSource(d).ordered
    s = cio.FrameSource(d, fps=5)
    assert s.ordered and s.fps == 5 and s.stride == 1 and "5 fps" in s.timing_note
    assert s._times[:3] == [200.0, 200.2, 200.4]
    big = tmp_path / "blackfly"
    big.mkdir()
    for k in range(600):
        (big / f"bf_{k:05d}.png").write_bytes(b"")
    assert cio.FrameSource(big, fps=30).stride == 4 and cio.FrameSource(big).stride == 3
    (d / "timestamps.json").write_text(json.dumps({f"oryx-{1000 + k}.png": k * 0.25 for k in range(40)}))
    s = cio.FrameSource(d, fps=5)
    assert s._times[1] == 0.25 and "timestamps.json" in s.timing_note


# --------------------------------------------------------------------------- check (validate on new photos)
def _dets(views):
    return [cc.Detection(i, f"v{i}", None, c, None) for i, c in enumerate(views)]


def test_k1_straightness_and_true_calibration_pass():
    assert cc.line_deviation(np.column_stack([np.arange(10.0), 2 * np.arange(10.0) + 1])) < 1e-9
    arc = np.column_stack([np.arange(-5.0, 6.0), 0.1 * np.arange(-5.0, 6.0) ** 2])
    assert 1.0 < cc.line_deviation(arc) < 2.0
    for model, D in (("plumb_bob", PB_D), ("equidistant", EQ_D)):
        _obj, views, _ = synth_views(model, K_TRUE, D, n=10, seed=31, noise=0.05)
        calib = cio.CalibrationResult("t", W, H, model, K_TRUE, cio.normalize_distortion(D, model))
        vs, notes = cc.analyze_check_views(calib, _dets(views), COLS, ROWS, None)
        assert not notes and len(vs) == 10
        assert max(v.rms for v in vs) < 0.12  # only the simulated noise is left
        assert max(v.straight_after for v in vs) < 0.3  # undistorted rows are straight
        assert max(v.distortion_shift for v in vs) > 8.0  # and the lens really does bend them
        assert max(v.straight_before for v in vs) > max(v.straight_after for v in vs)


def test_k2_check_catches_a_wrong_calibration():
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=10, seed=32, noise=0.05)
    pooled = lambda vs: float(np.sqrt(np.mean(np.concatenate([v.err for v in vs]) ** 2)))  # noqa: E731
    good = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, PB_D)
    no_d = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, np.zeros((1, 5)))
    vs_good, _ = cc.analyze_check_views(good, _dets(views), COLS, ROWS, None)
    vs_bad, _ = cc.analyze_check_views(no_d, _dets(views), COLS, ROWS, None)
    # ignoring the distortion: the board pose soaks up part of the error, but it is still >10x worse,
    # and the rows stay bowed after "undistorting" (the straightness test does not depend on the pose)
    assert pooled(vs_good) < 0.1 and pooled(vs_bad) > 10 * pooled(vs_good)
    assert max(v.straight_after for v in vs_bad) > 3 * max(v.straight_after for v in vs_good)


def test_k3_check_command_on_new_photos(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    render_views(tmp_path / "cal", 40, COLS, ROWS, seed=25)
    render_views(tmp_path / "new", 5, COLS, ROWS, seed=77)
    assert cc.main(["calibrate", "cal", "--board", f"{COLS}x{ROWS}", "--square", "0.02", "--camera-name", "syn",
                    "--no-bootstrap"]) == 0
    run = next(p for p in (tmp_path / "calib_out" / "syn").iterdir() if p.name[:2] == "20")
    assert (run / "poses.png").is_file()  # MATLAB-style camera/board plot of the calibration views
    capsys.readouterr()
    # no --board: the board (and square size) come from the calibration file
    assert cc.main(["check", "new", "--camera-name", "syn"]) == 0
    out = capsys.readouterr().out
    assert "Training (the calibration fit)" in out and "Verification (new photos)" in out and "m away" in out
    assert re.search(r"Verification error\s+0\.\d\d px RMS \(0\.\d\d px mean\)\s+GOOD", out)
    # 5 photos near the middle do not test the corners: the check says so instead of passing
    assert re.search(r"Image covered\s+\d of 9 regions\s+POOR", out) and "Verdict: NOT VERIFIED" in out
    assert "do not reach enough of the image" in out
    chk = next((tmp_path / "calib_out" / "syn" / "checks").iterdir())
    for f in ("check.png", "poses.png", "check_results.csv", "summary.txt"):
        assert (chk / f).is_file(), f
    rows = (chk / "check_results.csv").read_text().splitlines()
    assert rows[0].startswith("photo,error_rms_px,error_mean_px") and len(rows) == 6
    # photos at another resolution are refused with a clear message
    render_views(tmp_path / "big", 3, COLS, ROWS, size=(800, 600), seed=5)
    assert cc.main(["check", "big", "--camera-name", "syn"]) == 1
    assert "calibration is for 640x480" in capsys.readouterr().err


def test_k4_guided_check_targets():
    calib = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, PB_D)
    s = cc.CheckSession(COLS, ROWS, calib, Path("unused"), 4.0, mirror=True)
    g = cc.make_object_points(COLS, ROWS, 1.0)[:, :2]

    def board_at(cx, cy, width):
        c = g - g.mean(axis=0)
        return c * (width / np.ptp(c[:, 0])) + [cx, cy]

    assert s.target_reached("center", board_at(W / 2, H / 2, 300), 5.0)[0]
    assert not s.target_reached("center", board_at(W / 2, H / 2, 300), 40.0)[0]  # must face the camera
    assert s.target_reached("tilted", board_at(W / 2, H / 2, 300), 40.0)[0]
    # mirrored preview: a board in the image's top-RIGHT is the screen's top-LEFT
    tr = board_at(W - 170, 110, 300)
    assert s.target_reached("top_left", tr, 0.0)[0] and not s.target_reached("top_right", tr, 0.0)[0]
    assert cc.CheckSession(COLS, ROWS, calib, Path("u"), 4.0, mirror=False).target_reached("top_right", tr, 0.0)[0]
    assert s.target_reached("close", board_at(W / 2, H / 2, 0.7 * W), 0.0)[0]
    s.skip()
    assert s.skipped == ["center"] and s.target[0] == "top_left" and not s.done


def test_k5_guided_check_replay(tmp_path, monkeypatch, capsys):
    """Replays a video as if it were the live camera: photos are taken and checked without a window."""
    monkeypatch.chdir(tmp_path)
    render_views(tmp_path / "cal", 40, COLS, ROWS, seed=25)
    assert cc.main(["calibrate", "cal", "--board", f"{COLS}x{ROWS}", "--camera-name", "syn", "--no-bootstrap",
                    "--no-report"]) == 0
    render_views(tmp_path / "poses", 8, COLS, ROWS, seed=41)
    vw = cv2.VideoWriter(str(tmp_path / "replay.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 480))
    for p in sorted((tmp_path / "poses").glob("*.png")):
        img = cv2.imread(str(p))
        for _ in range(8):  # held still for a moment
            vw.write(img)
    vw.release()
    capsys.readouterr()
    code = cc.main(["check", "--device", str(tmp_path / "replay.avi"), "--no-window", "--camera-name", "syn"])
    out = capsys.readouterr()
    assert code == 0, out.err
    taken = sorted((tmp_path / "captures").iterdir())[0]
    photos = sorted(taken.glob("check_*.png"))
    assert photos and "Verification error" in out.out and "check_01_" in out.out



def test_k6_check_verifies_a_good_calibration_and_pages_the_plots(tmp_path, capsys):
    """Boards all over the image, calibrated and then checked on different photos: VERIFIED."""
    render_views(tmp_path / "cal", 45, COLS, ROWS, seed=51, pos=(0.15, 0.85), dist=(0.5, 0.85))
    render_views(tmp_path / "new", 16, COLS, ROWS, seed=52, pos=(0.15, 0.85), dist=(0.5, 0.85))
    cfg, _ = cio.load_config(None, {"board.cols": COLS, "board.rows": ROWS, "board.square_size_m": 0.02,
                                    "output_dir": str(tmp_path / "out"), "camera_name": "k6",
                                    "advanced.bootstrap_resamples": 0})
    o = cc.run_calibration(cfg, tmp_path / "cal", progress=False)
    capsys.readouterr()
    res = cc.run_check(cfg, tmp_path / "new", o.latest_path, progress=False)
    assert res.verdict == "VERIFIED", res.summary
    assert res.grades["coverage"] == "GOOD" and res.grades["pattern"] == "GOOD" and res.ratio < 1.5
    assert res.mean < res.rms  # mean is MATLAB's number, a little below the RMS
    assert (res.out_dir / "check.png").is_file() and (res.out_dir / "check_2.png").is_file()  # 7 photos a page
    for v in res.views:  # each photo has a full-resolution close-up around its worst corner
        zx, zy = v.zoom_origin
        k = int(np.argmax(v.err))
        assert v.zoom is not None and zx <= v.corners[k, 0] <= zx + v.zoom.shape[1]
        assert zy <= v.corners[k, 1] <= zy + v.zoom.shape[0]
    assert "Training (the calibration fit)" in res.summary and re.search(r"Training .*\d\.\d\d\s+\d\.\d\d\s+\d+", res.summary)


def test_k7_error_pattern_is_found_in_one_region():
    _obj, views, _ = synth_views("plumb_bob", K_TRUE, PB_D, n=12, seed=53, noise=0.1)
    calib = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, PB_D)
    vs, _ = cc.analyze_check_views(calib, _dets(views), COLS, ROWS, None)
    clean = {r["region"]: r for r in cc.error_regions(vs, W, H)}
    assert all(r.get("bias_px", 0) < 0.1 for r in clean.values())
    for v in vs:  # a model error confined to the right third of the image: corners pushed 1 px down
        v.corners = v.corners + np.where(v.corners[:, :1] > 2 * W / 3, [0.0, 1.0], [0.0, 0.0])
    bad = {r["region"]: r for r in cc.error_regions(vs, W, H)}
    hit = [k for k, r in bad.items() if r["corners"] >= cc.PATTERN_MIN_CORNERS and r["bias_px"] > cc.PATTERN_OK_PX]
    assert hit and all(k.endswith("right") for k in hit)


def test_k8_two_rounds_of_check_photos():
    calib = cio.CalibrationResult("t", W, H, "plumb_bob", K_TRUE, PB_D)
    s = cc.CheckSession(COLS, ROWS, calib, Path("unused"), 4.0, mirror=False, rounds=2)
    assert s.total == 14 and s.target[0] == "center" and len(s.this_round()) == 7
    g = cc.make_object_points(COLS, ROWS, 1.0)[:, :2] * 30 + [500, 250]
    s.taken.append("center")
    s.taken_corners["center"] = [g]
    assert s.target[0] == "top_left"  # round 1 goes on before any repeat
    assert not s.is_new("center", g + 5) and s.is_new("center", g + 0.05 * W)  # a repeat must be a new spot
    for name, _ in cc.CHECK_TARGETS[1:]:
        s.taken.append(name)
    assert [t[0] for t in s.this_round()] == [t[0] for t in cc.CHECK_TARGETS] and not s.done  # round 2
    s.skip()
    assert s.skipped == ["center"] and s.target[0] == "top_left"
    with pytest.raises(SystemExit):
        cc.build_parser().parse_args(["check", "--rounds", "x"])
    assert cc.main(["check", "--rounds", "9", "--calibration", "nowhere.yaml"]) == 1


def _saved_calib(path, K, D, sigma, model="plumb_bob", names=None):
    names = names or ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"]
    meta = {"uncertainty": {"parameters": names, "sigma": list(sigma), "sigma_from": "bootstrap: 100 refits"},
            "created": "2026-12-02T10:00:00-05:00"}
    r = cio.CalibrationResult("cmp", W, H, model, np.asarray(K, float), np.asarray(D, float).reshape(1, -1),
                              metadata=meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    cio.save_calibration(r, path)
    return path


def test_c1_compare_two_calibrations(tmp_path):
    cfg, _ = cio.load_config(None, {"output_dir": str(tmp_path / "out"), "camera_name": "cmp"})
    sig = [1.0, 1.0, 1.5, 1.5, 0.002, 0.005, 0.0003, 0.0003, 0.005]
    a = _saved_calib(tmp_path / "a" / "calibration.yaml", K_TRUE, PB_D, sig)
    K2 = K_TRUE.copy()
    K2[0, 0] += 0.3  # well within the uncertainty, and a fraction of a pixel even in the corners
    b = _saved_calib(tmp_path / "b" / "calibration.yaml", K2, PB_D, sig)
    res = cc.run_compare(cfg, a, tmp_path / "b")  # a folder works too
    assert res.verdict == "REPEATABLE" and res.grades == {"params": "GOOD", "angles": "GOOD"}, res.summary
    assert abs(res.rows[0]["z"] - 0.3 / math.sqrt(2)) < 1e-6 and (res.out_dir / "compare.csv").is_file()
    # 1.2 px in fx is still within its sigma, but it moves the corners by about 0.9 px: the angle test says so
    K2b = K_TRUE.copy()
    K2b[0, 0] += 1.2
    r2 = cc.run_compare(cfg, a, _saved_calib(tmp_path / "b2" / "calibration.yaml", K2b, PB_D, sig))
    assert r2.grades == {"params": "GOOD", "angles": "OK"} and r2.verdict == "REPEATABLE, with notes"
    # fx off by 8 combined sigmas: the parameter test fails
    K3 = K_TRUE.copy()
    K3[0, 0] += 8 * math.sqrt(2)
    c = _saved_calib(tmp_path / "c" / "calibration.yaml", K3, PB_D, sig)
    assert cc.run_compare(cfg, a, c).grades["params"] == "POOR"
    # a principal point shift is mostly a rotation (what is left comes from moving the distortion's center)
    K4 = K_TRUE.copy()
    K4[0, 2] += 3.0
    d = _saved_calib(tmp_path / "d" / "calibration.yaml", K4, PB_D, sig)
    r4 = cc.run_compare(cfg, a, d)
    assert r4.rotation_deg > 0.15 and r4.angle_deg < 0.4 * r4.frame_deg
    # different distortion: pixels near the edges point elsewhere
    D5 = PB_D.copy()
    D5[0, 0] += 0.03
    e = _saved_calib(tmp_path / "e" / "calibration.yaml", K_TRUE, D5, sig)
    r5 = cc.run_compare(cfg, a, e)
    assert r5.grades["angles"] == "POOR" and "Verdict: NOT REPEATABLE" in r5.summary


def test_c2_compare_finds_the_two_latest_runs(tmp_path, capsys):
    cfg, _ = cio.load_config(None, {"output_dir": str(tmp_path / "out"), "camera_name": "cmp"})
    with pytest.raises(cio.InputError):
        cc.latest_runs(cfg)
    sig = [1.0, 1.0, 1.5, 1.5, 0.002, 0.005, 0.0003, 0.0003, 0.005]
    cam = tmp_path / "out" / "cmp"
    for stamp in ("20261201_090000", "20261202_090000", "20261203_090000"):
        _saved_calib(cam / stamp / "calibration.yaml", K_TRUE, PB_D, sig)
    assert [p.name for p in cc.latest_runs(cfg)] == ["20261202_090000", "20261203_090000"]
    assert cc.main(["compare", "--output-dir", str(tmp_path / "out"), "--camera-name", "cmp"]) == 0
    out = capsys.readouterr().out
    assert "20261202_090000" in out and "20261203_090000" in out and "Verdict: REPEATABLE" in out
    assert cc.main(["compare", "only_one.yaml", "--output-dir", str(tmp_path / "out")]) == 1
    # different lens models: only the angles are compared
    _saved_calib(tmp_path / "f" / "calibration.yaml", K_TRUE, EQ_D, [1.0] * 8, model="equidistant",
                 names=["fx", "fy", "cx", "cy", "k1", "k2", "k3", "k4"])
    r = cc.run_compare(cfg, cam / "20261203_090000", tmp_path / "f")
    assert "params" not in r.grades and "only the angles are compared" in r.summary
