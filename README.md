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
python camcal.py check --rounds 2        # verify it on 14 new photos (guided); see section 4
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
Uncertainty   fx ±2.52, fy ±2.54, cx ±7.70, cy ±2.99 px (1-sigma, bootstrap: 100 refits over 2 s chunks)
Angle 1-sigma calibration, camera frame:      az 0.6212°, el 0.2408° at the center, up to 0.7693°
              calibration, rotation removed: az 0.0401°, el 0.0226° at the center, up to 0.3573°
              corner noise: 0.0458° per point; one pixel = 1.408 mrad (0.0807°) at the center

Next step: Usable as is. To get below 0.5 px, capture again with `python camcal.py capture` ...
Saved calib_out/macbook_builtin/20261201_161711/calibration.yaml
Uncertainty files in calib_out/macbook_builtin/20261201_161711: intrinsics_uncertainty.csv, ...
Latest copy calib_out/macbook_builtin/latest.yaml (and latest.mat)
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

### Machine-vision cameras (Blackfly, Oryx and other GigE or USB3 Vision cameras)

`capture` and `record` open webcams through OpenCV, which cannot talk to machine-vision cameras. Record
with the camera maker's software (SpinView for Teledyne FLIR cameras) and calibrate the result:

1. Set the camera exactly as it will be used: resolution, binning, region of interest. A calibration only
   holds for that image size.
2. Set focus and aperture where they will be in use, then lock them. Turning either ring changes the
   intrinsics.
3. Record an image sequence (PNG or TIFF, not lossy video) while moving the board as in the table above.
   A short exposure keeps the corners sharp.
4. Calibrate the folder and give the frame rate it was recorded at:

```bash
python camcal.py calibrate path/to/blackfly_frames --board 10x7 --camera-name blackfly --fps 30
python camcal.py calibrate path/to/oryx_frames --board 10x7 --camera-name oryx --fps 5
```

`--fps` tells camcal how far apart the frames are in time, so it holds out whole 2-second chunks and
resamples whole chunks in the bootstrap. Without it, numbered images are assumed to be 24 fps.

If the lens is focused far away, a board close to the camera is blurry. Use a larger board farther away,
or allow some blur with `--max-edge-width 6`. On a high-resolution camera the board must still cover a
good part of the image in each view.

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

**Uncertainty** and **Angle 1-sigma** say how well the saved numbers are known, as 1-sigma values. They
are not graded; section 6 explains what each one means and which to use in an error analysis.

Other notes you may see:

- **Training RMS ... optimistic**: fewer than 25 sharp boards, so none could be held out. Capture more views.
- **Few boards found**: under 5% of frames had the board. Check the inner-corner count.
- **No ... board found ... looks like a 9x6 board**: camcal tried other sizes for you. Rerun with the `--board` it suggests.
- **Sanity check**: the fitted numbers are not physically believable. Capture again.
- **The bootstrap spread of fx is 4.3x the analytic estimate**: normal for real data (section 6 explains
  why). The reported 1-sigma values already include it.
- **Numbered images were treated as consecutive video frames at 24 fps**: pass `--fps` if your images were
  recorded at another rate.

Each run also writes `report.png` showing where the board was seen, the error per frame, and the image
before and after undistortion.

## 4. Checking a calibration on new photos

The grade in the summary already comes from views the fit never saw. `check` goes one step further: new
photos, taken in a separate session, with K and D held fixed. Only each photo's board position is solved.

```bash
python camcal.py check --rounds 2              # guided: 14 photos (center, corners, tilted, close, twice)
python camcal.py check new_photos/             # or check photos you already took (SpinView, phone)
python camcal.py check new_photos/ --calibration calib_out/blackfly/latest.yaml
```

Guided mode takes each photo by itself once the board is in the blue box, sharp and still, in any order
within a round. In round 2 each spot must differ a little from round 1. Press S to skip one, SPACE to take
it now, Q to finish early. The board size and square size come from the calibration file.

The summary puts the training and verification errors side by side, then grades six tests:

| Test | Pass if (GOOD) | OK |
| --- | --- | --- |
| Verification error | under 0.5 px RMS | up to 1 px |
| Verification / training | 1.5 or less | up to 2 |
| Straightness after undistortion | under 1 px | up to 2 px |
| Error pattern | no image region with a consistent (same-direction) error over 0.3 px | up to 0.6 px |
| Image covered | all 9 regions of a 3 x 3 grid | 7 regions |
| Board positions | all in front of the camera | |

The verdict is VERIFIED (all GOOD), VERIFIED with notes (some OK), or NOT VERIFIED (any POOR), with what to
do about each failing test. Both the RMS and the mean error are shown; MATLAB reports the mean as its
"mean reprojection error".

It saves `check.png` (7 photos per page; more pages as `check_2.png`...), `poses.png`,
`check_results.csv` and `summary.txt` in `calib_out/<camera_name>/checks/<time>/`:

| Picture | What it shows |
| --- | --- |
| `check.png`, left | Detected corners and the corners K and D predict (orange arrows = error, magnified) |
| `check.png`, middle | The same prediction with distortion turned off (D = 0): the misses toward the edges are what D corrects |
| `check.png`, third | The photo undistorted with K and D, with straight lines through each row and column |
| `check.png`, right | Close-up of the worst corner, MATLAB style: detected (green circle) and reprojected (red plus), one block per pixel |
| `poses.png` | The camera and each board in 3-D, from above and from the side (like MATLAB's `showExtrinsics`) |

Arrows that all point the same way in one part of the image mean the lens model is wrong there, not just
noisy. The close photo tests straightness hardest: a small board is nearly straight even through a strongly
distorting lens. Every calibration run also writes a `poses.png` of the views it used.

### Repeatability: do two calibrations agree?

Calibrate the same camera twice, in two separate sessions, then compare:

```bash
python camcal.py compare --camera-name blackfly              # the two latest runs
python camcal.py compare RUN_FOLDER_A RUN_FOLDER_B           # or any two calibrations
```

| Test | Pass if (GOOD) | OK |
| --- | --- | --- |
| Parameters | every parameter within 2 combined sigmas (sqrt(sigma_A^2 + sigma_B^2)) | within 3 |
| Angles | the two point every pixel within 0.5 px of each other, after removing one common rotation | up to 1 px |

The common rotation is removed because a boresight calibration absorbs it (a shifted principal point
mostly tilts every ray together). The summary still reports the difference in the camera frame. Large
disagreement in one corner usually means a calibration had few views there.

## 5. Using the result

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

## 6. Uncertainty for error analysis

Every calibration also reports how well it is known. Nothing extra to run: it is in the `uncertainty:`
section of `calibration.yaml`, in `latest.mat` for MATLAB, and in CSV files in the run folder. All values
are 1-sigma.

**Angle convention** (also written into every file): camera frame x right, y down, z forward along the
optical axis; `az = atan2(x, z)`, positive to the right; `el = atan2(-y, sqrt(x^2 + z^2))`, positive up;
az = el = 0 at the principal point (cx, cy). `calib_io.pixels_to_azel()` and `azel_to_pixels()` convert
using exactly this convention.

### What is reported

| Output | What it is |
| --- | --- |
| `sigma`, `covariance` | Full covariance of fx, fy, cx, cy and the free distortion terms, in the order of `parameters`. Use the covariance, not just the sigmas: cx and p1, or fx and fy, are strongly correlated. |
| `sigma_analytic`, `covariance_analytic` | The same from the fit's Jacobian (board poses marginalized). Shown for comparison. |
| `reprojection_px` | Corner error statistics for the final fit and for the held-out views: RMS, per-axis mean and spread, median, 95th percentile, max, and RMS in five rings by distance from the principal point. |
| `angles.fov_deg`, `fov_sigma_deg` | Horizontal, vertical and diagonal field of view, edge to edge through the principal point. |
| `angles.points` | At the center, edge midpoints and corners: az/el, the angle one pixel spans (IFOV), and the three angle sigmas below. |
| `cal_sigma` | Angle error from the intrinsics' uncertainty, measured in the camera frame. |
| `rel_sigma` | The same with the best-fit common rotation removed. |
| `det_sigma` | Angle error from corner-detection noise at a single point (held-out RMS per axis, through the lens model). |

Files in the run folder:

- `intrinsics_uncertainty.csv`: one row per parameter: value, sigma, analytic sigma, bootstrap sigma, covariance row.
- `angle_uncertainty.csv`: a 41-column grid over the image: u, v, az, el, IFOV and all angle sigmas with their az/el correlation.
- `residuals.csv`: every corner of the final fit and of the held-out views: detected position, residual
  (detected minus model), error, distance from the principal point, and whether the view was left out.
- `calibration.mat` (also copied to `latest.mat`): all of the above as MATLAB variables, plus
  `bootstrap_samples` (one row per refit).
- `uncertainty.png`: angle-sigma maps, IFOV map, and corner error against distance from the center.

### Analytic or bootstrap?

The **analytic** estimate assumes every corner's error is independent noise and that nothing changes
between views. Real data breaks both: a board that is not perfectly flat, motion blur, rolling shutter
and small focus changes make the errors within one view move together. The **bootstrap** refits the
calibration 100 times on resampled data: whole 2-second chunks of video, or single views for photos. It
sees those effects, and is typically 2-5 times larger. camcal reports the bootstrap as `sigma` whenever it
ran. It adds a few seconds (up to about a minute for fisheye or many views); `--no-bootstrap` skips it.

### Which angle sigma to use

An intrinsic change that turns every ray together, such as cx moving with p1, cannot be told apart from
the camera being mounted at a slightly different angle.

- If you measure the camera-to-body boresight **using these intrinsics** (the usual way), that common
  rotation ends up in the boresight. Use `rel_sigma` for the intrinsics, plus the boresight's own
  uncertainty. Using `cal_sigma` too would count the same error twice.
- If the boresight comes from somewhere independent of these intrinsics (a mechanical drawing), use
  `cal_sigma`.

`rotation_removed_sigma_deg` says how big the removed rotation is about each camera axis.

### Using it in a Monte Carlo

The intrinsics' error is shared by every pixel in an image. Draw **one** set of intrinsics per trial and
use it for every point in that trial. Do not add an independent intrinsic error to each point. Corner
noise (`det_sigma`) is the per-point term.

```python
from calib_io import load_calibration, pixels_to_azel
from calib_uncertainty import sample_calibrations

calib = load_calibration("calib_out/blackfly/latest.yaml")
for trial_calib in sample_calibrations(calib, 1000, seed=0):        # one camera per trial
    azel = pixels_to_azel(detected_pixels, trial_calib)            # (N, 2) degrees
```

```matlab
S = load('calib_out/blackfly/latest.mat');
theta = mvnrnd(S.param_values, S.param_cov);   % one draw per trial, order in S.param_names
% or use a row of S.bootstrap_samples
```

`det_sigma` describes checkerboard corners. A taxiway-light detector has its own noise (blooming,
saturation, light size), so measure it separately. The corner number is a reference for the same optics.

### Detection range

How far away a target spans N pixels follows from the pixel angle: range = size / (N x IFOV). For example:

```bash
python camcal.py inspect --target-size 0.3 --min-pixels 3
```

This prints the range at the image center and the spread across the image, using the calibrated pixel
angle at each point.

## 7. Config reference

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
| `advanced.fps` | `null` | Frame rate of an image folder saved from a video stream (or a video with a wrong header). `null`: the video's own rate; numbered images 24 fps | `--fps` |
| `advanced.max_edge_width_px` | 4.0 | Reject blurrier boards; `null` turns the check off | `--max-edge-width` |
| `advanced.max_frames` | 60 | Most views in one fit, picked for variety | `--max-frames` |
| `advanced.bootstrap_resamples` | 100 | Bootstrap refits for the uncertainty (0 turns it off) | `--no-bootstrap` |
| `advanced.workers` | `null` | Detection and bootstrap threads (`null`: CPU count, max 8) | `--workers` |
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

## 8. Output files

Each run creates `calib_out/<camera_name>/<YYYYMMDD_HHMMSS>/` containing:

- `calibration.yaml`: the result (copied to `calib_out/<camera_name>/latest.yaml`)
- `summary.txt`: the text printed at the end of the run
- `report.png`: coverage map, error per frame, undistortion preview
- `poses.png`: the camera and every board position in the fit, in 3-D (meters with `--square`)
- `calibration.mat`, `intrinsics_uncertainty.csv`, `angle_uncertainty.csv`, `residuals.csv`,
  `uncertainty.png`: the uncertainty outputs (section 6). `calibration.mat` is also copied to `latest.mat`.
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
frame_rate_fps: 24.0
uncertainty:                   # section 6; abbreviated here
  parameters: [fx, fy, cx, cy, k1, k2, p1, p2, k3]
  values: [...]
  sigma: [...]                 # 1-sigma, same order
  sigma_from: 'bootstrap: 100 refits over 2 s chunks'
  covariance: [[...], ...]     # 9 x 9
  sigma_analytic: [...]
  covariance_analytic: [[...], ...]
  reprojection_px: {final_fit: {...}, held_out: {...}}
  angles: {convention: ..., fov_deg: {...}, fov_sigma_deg: {...}, points: [...], max_over_image: {...}}
  files: [intrinsics_uncertainty.csv, angle_uncertainty.csv, residuals.csv, calibration.mat, uncertainty.png]
```

The first eight keys are the standard ROS `camera_info` file, so `camera_info_manager` can load it.
`load_calibration()` also reads the old `calibrate_kb.yaml` and `macbook_calibration.yaml`.

## 9. Troubleshooting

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
| "Install scipy ... calibration.mat" | `pip install scipy`. Everything else works without it. |
| Calibration takes long after "Estimating uncertainty" | The bootstrap refits 100 times. Use `--no-bootstrap` for a quick look. |
| `check` says NOT VERIFIED | Read the reasons under the verdict. Same camera settings as when you calibrated (resolution, zoom, focus)? Then calibrate again with more views near the edges and corners, and check that the board is flat. |
| `compare` says NOT REPEATABLE | Compare both runs' coverage maps (report.png); the corner where they disagree usually had few views. |
| Want to check the tests | `python -m pytest -q` (about 4 minutes), or `python -m pytest -q -m "not slow"` (about a minute). |

**Advanced: how many frames are enough?** `python camcal.py sweep <video> --board 10x7` fits with 5, 10,
15... frames and plots training against held-out error (`sweep.png`). It prints a recommended
`max_frames` and never writes a calibration file.

## 10. Legacy script map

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
