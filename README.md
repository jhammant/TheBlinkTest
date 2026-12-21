# TheBlinkTest

Measure blinks in video, replay each detection and correct the results. The
desktop app runs on your machine. Optional Astra review gives a second opinion
on one short sequence of eye crops at a time.

![TheBlinkTest desktop reviewer with the synthetic demo, eye-openness chart, time-stamped events and frame preview](docs/review.webp)

## Try the desktop app

These instructions are for the development checkout. The published 0.2.x
package predates this reviewer. Use Python 3.10 or later. If pip needs to
compile dlib, install CMake and a C++ compiler first.

```bash
git clone https://github.com/jhammant/TheBlinkTest.git
cd TheBlinkTest
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[gui]'
theblinktest gui --demo
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in
PowerShell. For the CLI alone use `python -m pip install -e .`.
To match the tested desktop dependencies on macOS with Python 3.14,
use `python -m pip install -c requirements-macos-py314.lock -e '.[gui]'`.

The 24-second demo has six synthetic closures. Press **D** to inspect the
single-frame partial movement at 3 seconds. It stays out of the count.
The demo runs the blink state machine on simulated eye opening. It needs no
video, account or network connection. The real detector uses the dlib
landmarks already supplied by `face-recognition-models`.

### Optional Detailed mode

For a closer check of each eyelid, choose **Detailed · MediaPipe** in the
detector menu. It does more work on each frame. Install the extra and
download Google's [Face Landmarker model](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task)
once from the project directory.

```bash
python -m pip install -e '.[gui,detailed]'
theblinktest setup-detailed
theblinktest gui --detailed
theblinktest video interview.mp4 --detailed --summary-csv results.csv
```

The desktop **Download face model** button performs the same setup. The app
verifies the 3.8 MB file against a pinned SHA-256 digest and keeps it in
`~/.cache/blinkcounter/models/`. It also accepts an identical
`blinkcounter/models/face_landmarker.task` in a checkout. No model download
happens during analysis. Both Standard and Detailed run on the computer.
Astra review is a separate, optional step.

Use a fresh virtual environment when upgrading from `opencv-python`. This
version uses [`opencv-contrib-python`](https://pypi.org/project/opencv-contrib-python/4.13.0.92/)
for both detectors. The OpenCV packages share the same `cv2` module and
installing both can break imports. If MediaPipe is unavailable on your
platform, use the default install with `.[gui]`.

## Review a video

1. Start `theblinktest gui` and drop in one or more videos. Paste a direct
   YouTube link or choose a short clip from **Examples**. The queue treats
   sharing and timestamp links for the same video as one full video.
   Choose **Analyze** to start downloads and analysis.
2. Pick a person and click an event. The player jumps to the lowest measured
   eye opening. Click a crop to see that frame at full size. Press **R** for a
   short replay, **Space** for play or pause and **←** or **→** for one frame.
3. Drag along the eye-openness trace to look for missing blinks. Use **Zoom to
   6 s** for detail and **Add blink** at a missed closure. Blank spans indicate
   missing or rejected measurements. Click an amber ring or press **D** to
   check an uncounted dip. Replay it, look for a closure and reopening, then
   choose **Count this dip** to mark a manual blink at the selected low point.
   **Next dip** leaves the count alone. The player’s **Add blink** button
   marks the frame currently on screen.
   To check any measured frame, pause there and choose **Inspect** or press
   **I**. This opens the eye sequence without adding a blink. If an event
   already covers that frame, the reviewer selects it.
4. Use **Next flag** to inspect a shallow dip, a brief closure, a slow return
   or a tracking gap. Flags are review hints. **Keep** confirms a detection,
   **Exclude** removes it from the count, and undo restores the original entry.
5. On clips longer than 60 seconds, choose **By minute** or press **M**.
   Select an interval and choose **Jump to interval** to check the footage.
   The table includes gaps and the short final interval. Each blink goes in
   the minute when it started. For a manual addition the marked frame counts.
   Revising a blink also updates that minute.
6. In **Compare**, verify each suggested match with **Review track**. Different
   people can have the same suggestion. Initially the total shows just the
   highlighted row. To combine clips, check one track per video. Checking
   another in the same video replaces the first. The total divides the checked
   blink counts by their combined usable minutes. Rows marked **No rate**
   contribute neither count nor time. A measured zero contributes its usable
   time. Your checks persist while you review the batch. **Clear checks**
   returns to a single row.
7. **Export CSV** saves individual events and decisions, per-person totals
   or rates by minute. Excluded events stay in the event file. Manual entries have no
   invented onset or duration. Edits live in memory until you leave the review.

For a long clip, **K** keeps a detection and **X** excludes it. Both keys
advance to the next unchecked blink. **F** jumps to the next flagged event.
The on-screen Keep and Exclude buttons leave the current event selected.

Playback is silent. Times use source frame numbers and the encoded frame rate.
The app keeps a four-byte checksum for each decoded frame in memory. When
a seek lands on the wrong image it tries to recover the original frame.
If that fails, playback and review show a message for the missing frame.
For precise work, use constant-frame-rate clips. Events need at least two
low samples, so low frame rates and frame skipping can miss fast closures.

## Optional Astra review

Install the [Codex CLI](https://developers.openai.com/codex/cli/) and sign in
with an account that can use a vision-capable model. The default is
`gpt-6.3-astra`. Set `THEBLINKTEST_MODEL` to a different available Codex
vision model ID if needed. The app never switches providers on failure.

1. Select a detection, an amber ring or use **Inspect** at the frame you
   want to check. Choose **Review with Astra** and inspect the exact image.
   Cancel if the crops include the wrong person or anything you do not want
   to send.
2. **Send eye crops** starts one [non-interactive Codex request](https://developers.openai.com/codex/noninteractive/)
   using your account quota. The app attaches a single numbered image of
   five to nine eye crops and their times relative to the selected frame.
   It does not attach the video, audio, source name or face embeddings.
   The preview stops at scene cuts, track gaps and rejected measurements.
   If too few frames remain, use the player to review the event locally.
3. The reviewer labels each crop and suggests **Likely blink**, **Unlikely
   blink** or **Unclear**. A positive suggestion requires an open–closed–open
   sequence in the returned states. Only your decisions change the count.
4. **View Astra review** reopens the original sheet locally. Click a labeled
   crop to inspect that frame in the player. The event CSV pairs the ordered
   frame numbers with the returned eye states. It contains no images.
   A reviewed frame that you leave uncounted is saved as `Trace` with
   `Counted=0`. Adding that exact frame carries its review into a single
   `Manual` row. Browsing dips locally adds no rows.

Eye crops can identify people. Use footage you have permission to process and
share. The CLI runs in a private temporary directory in read-only, ephemeral
mode. Temporary review files are removed when the request ends. Reviewed
sheets stay in memory for the current review session. Remote
processing is subject to your account's data controls. Missing access, a
timeout or malformed output leaves local review available. No request is sent
during automatic detection, playback or CSV export.

## Command line

```bash
theblinktest gui interview.mp4 second-take.mov
theblinktest video interview.mp4 --events-csv events.csv --summary-csv summary.csv
theblinktest video interview.mp4 --detailed --minutes-csv minutes.csv
theblinktest video interview.mp4 --high-confidence
theblinktest video interview.mp4 --frame-skip 2
theblinktest analyze "David Attenborough" --videos 3 --max-duration 180
blink-analyze "David Attenborough"
```

`analyze` searches YouTube. `video` accepts a file or a direct video URL.
For YouTube, use Python 3.11 or newer, [Deno](https://deno.com/) and
[FFmpeg](https://ffmpeg.org/). The install pins matching versions of
[yt-dlp and its JavaScript support](https://github.com/yt-dlp/yt-dlp/wiki/EJS).
Python 3.10 uses an older compatible pair. Run `python -m pip install -e '.[gui]'`
again after updating an existing checkout.

Time links, Shorts and sharing links with the same video ID reuse the full
download under `~/.cache/blinkcounter/videos/`. The cache keeps one file
per video, even when titles collide. Browser cookies are off by default.
Set `BLINKCOUNTER_COOKIES_BROWSER` explicitly to opt in.
CSV exports include the source path or link, so inspect the file before sharing.

## How detection works

The face tracker periodically re-detects faces and checks for scene changes.
For each track, six landmarks per eye give the eye aspect ratio (EAR), a
measure of eyelid opening relative to eye width. The detector estimates a
rolling open-eye baseline, freezes it during closure and waits for recovery
before emitting a single event. It checks duration, depth, head movement
relative to face size, and measurement quality. Eye regions narrower than
48 pixels across both eyes are too small for the standard measurement.

At 15 or more samples per second, the standard detector checks each closure
against nearby open eyes. This catches changes in the person's baseline and
can recover a brief dip after a squint. A recovered blink requires adjacent
low samples, a visible reopening and an uninterrupted view within one shot.
This pass is disabled when using the optional eye classifier.

The reviewer separately marks pronounced dips in the trace for inspection
when every frame is measured at 15 fps or faster. An amber ring marks a
low point at most 70% of the nearby open-eye levels on both sides, in the
same continuous shot and outside detected blinks. A single low frame can be
enough for this hint. Downward glances, blur and tracking errors can all
produce similar dips. There is no automatic correction.

Detailed runs the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/python)
on each tracked face. It checks for a rise and fall in both eye closure
scores together with a drop in eyelid opening. Scores describe movement
and are not calibrated probabilities. Check partial closures, scene cuts,
small faces and reflections before relying on the result. The demo uses a
synthetic signal regardless of the detector selected.

Rates use the time with usable eye measurements. Coverage divides that time
by the entire clip length. **High confidence only** uses a stricter quality
gate and requires at least three usable seconds per person. If the optional
local CNN and PyTorch are present, this mode also uses the CNN to corroborate
closures. When it loads, the detector label reads **High confidence + CNN** in
the review, video command and CSV files. Its weights are not distributed with
the app. The stricter filter can miss real blinks.

The review screen, **Compare**, command line and summary CSV call out
measurements worth checking. Under 30 usable seconds, a single correction
changes the rate by more than 2 blinks/min. Other prompts flag less than 75%
clip coverage, fewer than 15 samples/s after frame skipping, or an eye region
under 64 pixels wide for most measured frames. Persistent bright patches
over both eyes prompt a glare check. When frame timestamps are available,
three consecutive readings at least 100 ms away from the frame clock
trigger a timing warning. The app still uses frame number divided by fps.
These checks cannot establish that every blink was found. A blank rate means
there was less than one usable second or sampling was too slow for the timing
rules. A measured zero means no blinks were counted in the usable time.

## How accurate is the rate?

For a clear, continuous recording, try **Detailed** at the original frame
rate. Check the face track and aim for at least a minute of usable video.
Decide whether to count partial closures before comparing videos.

| Check | Previous version | Standard | Detailed |
|---|---:|---:|---:|
| Mean absolute error on 9 development videos, blinks/min | 1.29 | 0.53 | 0.47 |
| Complete minutes within 2 blinks/min on those videos | 31/38 | 35/38 | 36/38 |
| Matched events out of 469, within half a second | 394 | 434 | 453 |
| Extra detections on those videos | 42 | 30 | 8 |
| Mean absolute error on 139 matched tracks in previously unseen edits, blinks/min | 13.98 | 13.29 | 9.05 |

All modes saw the same files. The previous version is `d823f51`. The first
four rows use videos seen during development. On 115 new edited clips,
Detailed gave a rate for only 145 of 232 annotated tracks. All three versions
could measure 139 of them. A cut, head turn or small face can hide most of
a blink. Avoid relying on an automatic rate for these clips.

On the nine 30 fps videos, processing every other frame raised Detailed's
mean error from 0.47 to 1.33 blinks/min. Every third frame raised it to
5.13. Use every frame for the final count. All figures exclude manual
edits and Astra advice. See the [benchmarks and reproduction steps](docs/benchmarks.md)
for the sampling tests, YouTube checks, source timing and failure cases.

## Changes from 0.2.x

- The GUI and CLI report measurements. The legacy personality and deception
  scores are no longer part of those outputs. Blink detection benchmarks do
  not validate behavioral or clinical inferences.
- The CSV layout has changed. Summary rows distinguish raw and reviewed
  counts. Event rows include frame numbers, decisions and model suggestions.
- All three CSVs use `Suggested match` in place of `Match`. Only automatic
  cross-video suggestions appear there. The summary's `Selected for comparison`
  column records the checked rows (1 or 0), or stays blank if nothing was
  checked. A checked row still needs a rate to contribute. In Python,
  `MatchedPerson.per_video_rates` omits clips with unavailable rates. Use
  `per_video_ids` for the complete set of candidates.
- The desktop extra uses PyQt6, with native plotting. Local analysis needs no
  first-launch model download. YouTube cookie access is now explicit.

## Development

```bash
python -m pip install -e '.[gui,dev]'
python -m pytest -q
ruff check .
```

The Qt tests run offscreen. Model tests use controlled responses. Historical
video fixtures in `/tmp/blinkcounter_test` are optional and skipped when
absent. The public benchmarks are separate from the test suite.

Experimental training scripts remain available with the `ml` extra. For the
eye-state CNN, supply training crops and run the following command.

```bash
python train_eye_classifier.py --data-dir blinkcounter/training_data
```

## License

MIT for the project code. Dependencies, external datasets and model weights
have their own terms.
