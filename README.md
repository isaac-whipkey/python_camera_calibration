# camcal: camera calibration in one command

camcal finds your camera's intrinsics (focal length, principal point, lens distortion) from views of a
printed checkerboard. It tells you in plain English whether the result is good and, if not, exactly
what to re-shoot. The output is a ROS `camera_info` YAML that any OpenCV or ROS code can load.

It works with ordinary lenses (`plumb_bob`) and fisheye lenses (`equidistant`). It picks between them
for you, never touches your input files, and runs on OpenCV 4.8+ and 5.x.

---

## 1. Quickstart

```bash
pip install -r requirements.txt          # once (use a virtualenv if you like)
python camcal.py board                   # optional: print board_10x7_*.pdf at 100% and tape it to a clipboard
python camcal.py capture --board 10x7    # follow the on-screen hints; it calibrates when done
python camcal.py inspect                 # look at the result any time
```

`--board` is the number of **inner corners** across x down: squares across minus 1, squares down minus 1.
The board in this repo's video is 10x7 (11 x 8 squares). Set it once in `config.yaml` and you never need
the flag again.

Already have a video or a folder of photos? Calibrate it directly:

```bash
python camcal.py calibrate video/1793996228.36232.avi --board 10x7
```

Every run ends with a summary like this one (real output for the video in this repo):

```text
Frames read             861  (every 3rd of 2,581 frames)
Board found             418  (49%)
Sharp enough            389  (29 blurry: edge width > 4 px)
  Held out to check      79  (2 s time chunks)
  Guard band             43  (within 0.5 s of held-out frames; not used)
  Training pool         267
Training fit             60  (most varied views; 0 outliers dropped)
Final fit                60  (re-selected from all sharp boards; 0 dropped)

Model         plumb_bob  (auto: equidistant was 4.8% worse; tangential terms lowered held-out RMS by 4.6%)
Held-out RMS  0.68 px  -> OK    (GOOD < 0.5, OK 0.5-1.0, POOR > 1.0)
  typical view 0.59 px, over 79 views the fit never saw
Coverage      85% of image grid -> GOOD
  Weakest area: the top-left, the top-right and the bottom-left of the image.
Tilt          72% of views tilted >= 25 deg -> GOOD
Stability     focal length changed 0.1%, principal point 1.6 px between fits -> GOOD

Next step: Usable as is. To get below 0.5 px, capture again with `python camcal.py capture` ...
Saved calib_out/macbook_builtin/20261130_121756/calibration.yaml
Latest copy calib_out/macbook_builtin/latest.yaml
```

Your downstream code should always load `calib_out/<camera_name>/latest.yaml`. It is a copy of the most
recent run; every run also keeps its own dated folder.

## 2. Capture guide

Good input matters more than anything else. Each rule comes with the reason for it.

| Do this | Why |
| --- | --- |
| Mount the printed board on something rigid and flat (clipboard, foam board, glass). | A bent board silently ruins accuracy. |
| Count INNER corners, not squares. The square size is optional; if you give it, measure across 5+ squares and use meters. | Only distances depend on square size. K and D do not. |
| Capture at the resolution you will use later, with the same focus. | A calibration only holds at that resolution and focus setting. |
| Cover the whole image, especially the four corners and the edges. | Lens distortion is strongest there, so that is where it is measured. |
| Tilt the board 30-50 degrees left, right, up and down. Vary the distance and roll it a little. | Straight-on views cannot separate focal length from distance. |
| Hold still about half a second at each pose (`capture` waits for this). For video, 60-90 s is plenty. | Motion blurs corners. |
| Use even light with no glare, and keep the whole board in view. | Glare and cut-off boards are not detected. |

In `capture`, the window shows:

- a checklist: **Good views** (goal 40), **Coverage** (goal 80%) and **Tilted views** (goal 50%), each ticked when met;
- a grid over the image: green cells have 3+ views, yellow cells have some, and the **blue box** is where to
  move the board next;
- a status line: "Hold still...", "Too blurry", "Already have this view: move or tilt the board", or "Saved view N".

From the 12th view on, each new view is checked with a quick fit. A view that looks off (the board moved
or bent) is kept on disk but does not count toward the goals, so the live numbers match the final summary.

It saves a view only when the board is sharp, still and in a new pose. It finishes on its own once all
three goals are met, and you can press **Q** at any point once you're happy (15 views minimum). Keys: **SPACE** saves the current view anyway, **Q** finishes and calibrates, **ESC**
cancels (the views are kept). Views go to `captures/<camera_name>_<time>/` as lossless PNGs.

The preview is mirrored like a selfie camera, so moving the board left moves it left on screen. Only the
display is mirrored; saved views are not. If the camera faces away from you, add `--no-mirror`.

## 3. Reading the summary

| Line | GOOD | OK | POOR | If it is not GOOD |
| --- | --- | --- | --- | --- |
| Held-out RMS: error on frames the fit never saw (see below) | < 0.5 px | 0.5-1.0 px | > 1.0 px | Capture again with `capture`; follow the coverage and tilt hints. |
| Coverage: share of an 8x6 image grid with corners from 3+ views | >= 80% | 60-80% | < 60% | Hold the board in the areas the summary names ("No views at all" first, then "Only 1-2 views"). |
| Tilt: share of views tilted >= 25 degrees to the line of sight | >= 50% | 20-50% | < 20% | Tilt the board 30-50 degrees in every direction. |
| Stability: change between the training-only fit and the final fit | fx, fy within 0.5%; cx, cy within 5 px | | WARNING | Capture more varied views. |

**Held-out RMS** is measured on views set aside before fitting. A held-out view that fails the same
outlier rule as training (above 1 px and 3x the median) is left out of the grade and listed by name, with
the RMS including it shown next to it. At most 10% of held-out views can be left out this way. The
**typical view** line is the median per-view error.

**Coverage** counts only the views in the final fit. If outlier views were dropped, the line also shows
the coverage before they were dropped, so you can see whether the gap is real or just a few bad views.

Other notes you may see:

- **Training RMS ... optimistic**: fewer than 25 sharp boards, so none could be held out. Capture more views.
- **Few boards found**: under 5% of frames had the board. Check the inner-corner count.
- **No ... board found ... looks like a 9x6 board**: camcal tried other sizes for you. Rerun with the `--board` it suggests.
- **Sanity check**: the fitted numbers are not physically believable. Capture again.

Each run also writes `report.png` showing where the board was seen, the error per frame, and the image
before and after undistortion.

## 4. Using the result

```python
from calib_io import load_calibration, Undistorter, pixels_to_rays
import cv2

calib = load_calibration("calib_out/macbook_builtin/latest.yaml")
print(calib.K, calib.D, calib.model)            # K is 3x3; D is (1,5) pinhole or (4,1) fisheye

undistort = Undistorter(calib, balance=0.0)     # builds the remap tables once
cap = cv2.VideoCapture(0)
while True:
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("undistorted", undistort(frame))   # fast per-frame call
    if cv2.waitKey(1) == 27:
        break

rays = pixels_to_rays([[640, 360], [100, 80]], calib)  # unit 3-D bearing vectors (z forward)
```

`balance=0` crops to valid pixels and `balance=1` keeps every pixel (black borders). For fisheye lenses,
`Undistorter(calib, fov_scale=1.2)` zooms out further.

## 5. Config reference

`config.yaml` is optional. Command-line flags override it, and nothing ever writes to it. Unknown or
mistyped keys stop the run immediately with a "did you mean" hint.

| Key | Default | Meaning | Flag |
| --- | --- | --- | --- |
| `camera_name` | `my_camera` | Output folder name: `calib_out/<camera_name>/` | `--camera-name` |
| `model` | `auto` | `auto`, `plumb_bob`, `rational_polynomial` or `equidistant` (fisheye) | `--model` |
| `output_dir` | `./calib_out` | Where results go | `--output-dir` |
| `board.cols`, `board.rows` | 10, 7 | Inner corners across and down | `--board 10x7` |
| `board.square_size_m` | `null` | Square edge in meters (optional) | `--square 0.024` |
| `advanced.detector` | `classic` | `classic` or `sb` (OpenCV's sector-based detector) | `--detector` |
| `advanced.frame_stride` | `null` | Video: analyse every Nth frame (`null`: about 8 per second) | `--stride` |
| `advanced.max_edge_width_px` | 4.0 | Reject blurrier boards; `null` turns the check off | `--max-edge-width` |
| `advanced.max_frames` | 60 | Most views in one fit, picked for variety | `--max-frames` |
| `advanced.workers` | `null` | Detection threads (`null`: CPU count, max 8) | `--workers` |
| `advanced.yaml_matrix_format` | `flat` | `flat` (ROS standard) or `nested` | |
| `advanced.strict_ros` | `false` | `true` writes only the 8 ROS `camera_info` keys | |
| `advanced.record_device` | 0 | Camera number for `capture` and `record` | `--device` |
| `advanced.record_width`, `record_height` | 1280, 720 | Requested camera resolution | `--width`, `--height` |

`auto` fits three candidates on the same frames: `plumb_bob` with and without tangential distortion, and
`equidistant`. It keeps tangential terms (p1, p2) only if they make the held-out error at least 2% lower;
otherwise they are fixed at 0, which makes the principal point much steadier ("plumb_bob, tangential off";
still saved as a standard `plumb_bob` file). It then keeps the pinhole model unless `equidistant` is at
least 5% better. It rejects any fit with fx/fy outside 0.95-1.05 or a principal point more than 10% of the
image from center.

## 6. Output files

Each run creates `calib_out/<camera_name>/<YYYYMMDD_HHMMSS>/` containing:

- `calibration.yaml`: the result (copied to `calib_out/<camera_name>/latest.yaml`)
- `summary.txt`: the text printed at the end of the run
- `report.png`: coverage map, error per frame, undistortion preview
- `detections.npz`: saved board corners. Re-running on the same input with another model or `--max-frames`
  reuses them and finishes in seconds. Use `--no-cache` to force a re-scan.

```yaml
camera_name: macbook_builtin
image_width: 1280
image_height: 720
distortion_model: plumb_bob            # or equidistant (fisheye, 4 coefficients)
camera_matrix: {rows: 3, cols: 3, data: [fx, 0, cx, 0, fy, cy, 0, 0, 1]}
distortion_coefficients: {rows: 1, cols: 5, data: [k1, k2, p1, p2, k3]}
rectification_matrix: {rows: 3, cols: 3, data: [1, 0, 0, 0, 1, 0, 0, 0, 1]}
projection_matrix: {rows: 3, cols: 4, data: [fx, 0, cx, 0, 0, fy, cy, 0, 0, 0, 1, 0]}
# camcal extras (ROS tools ignore them; strict_ros: true leaves them out):
reprojection_error_rms: 0.83   # error on the frames used in the final fit
validation_rms: 0.68           # error on held-out frames (the honest number)
images_used: 60
frames_used: [frame_000084, ...]
model_selected_by: 'auto: equidistant was 4.8% worse; tangential terms lowered held-out RMS by 4.6%'
tangential_distortion_fixed: false   # true when p1 = p2 = 0 was chosen
validation_views: 79           # held-out views counted (any left out as outliers are listed)
board: {cols: 10, rows: 7, square_size_m: null}
source: video/1793996228.36232.avi
opencv_version: 5.0.0
camcal_version: 1.0.0
created: '2026-11-30T12:08:22-05:00'
```

The first eight keys are the standard ROS `camera_info` file, so `camera_info_manager` can load it.
`load_calibration()` also reads the old `calibrate_kb.yaml` and `macbook_calibration.yaml`.

## 7. Troubleshooting

| Problem | Fix |
| --- | --- |
| "No 10x7 board found" | The board size is probably wrong: count inner corners. camcal suggests a size when it can. Also make sure the whole board is in view. |
| `capture` keeps saying "Hold still..." | Rest your elbows on something, or press SPACE to save the current view anyway. |
| `capture` says "No 10x7 board seen yet" | The `--board` size is probably wrong (inner corners), or the board is cut off at the frame edge. |
| "No display found" | You are on SSH or a headless machine. Run `capture` on the computer with the camera, or use `calibrate` on a video. |
| Camera will not open (macOS) | System Settings -> Privacy & Security -> Camera -> enable your terminal app (Terminal, iTerm, VS Code), then quit and reopen it. |
| `record` made an empty file | camcal now sizes the file from the camera's real frames and checks the result. If it still fails, try another `--device`. |
| "Fisheye solver: dropped ill-conditioned view" | One view was too extreme (nearly edge-on). It was removed automatically; nothing to do. |
| POOR verdict | Run `capture` and follow its hints, especially coverage of the image corners and tilting the board. |
| `cv2.imshow` errors | You have `opencv-python-headless`. Run `pip uninstall opencv-python-headless opencv-python` and then `pip install opencv-python`. |
| Want to check the tests | `python -m pytest -q` (about 3 minutes), or `python -m pytest -q -m "not slow"` (under a minute). |

**Advanced: how many frames are enough?** `python camcal.py sweep <video> --board 10x7` fits with 5, 10,
15... frames and plots training against held-out error (`sweep.png`). It prints a recommended
`max_frames` and never writes a calibration file.

## 8. Legacy script map

The original scripts are in `legacy/` for reference.

| Old script | Now |
| --- | --- |
| `recordVideo.py` | `python camcal.py capture` (guided) or `python camcal.py record` (plain video) |
| `vid2ims.py` | Not needed: `calibrate` reads videos directly, without writing thousands of PNGs |
| `calibrateAll.py` | `python camcal.py calibrate <video or folder> --model plumb_bob` |
| `calbrateSteps.py` + `findBestCalibration.py` | `python camcal.py calibrate ...` (held-out check built in); `sweep` for the frame-count curve |
| `loadTestMatrix.py` | `python camcal.py inspect <file>` or `calib_io.load_calibration()` |

What changed and why:

- The old fisheye error used the pinhole projection and the wrong RMS formula.
- The "best" calibration was chosen by training error, which favours small, easy subsets.
- `calbrateSteps.py` deleted images where no board was found. camcal never modifies inputs.
- Every frame was re-detected for every subset size (O(N^2)).
- The sub-pixel corner window is now sized from each board's shortest edge. On the video in this repo,
  that alone lowered held-out error from about 0.79 px with a fixed window to 0.67 px.
