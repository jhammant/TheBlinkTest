# Reproducing the blink measurements

**For a continuous view of one face, measure every frame and check the
partial closures.** On nine development videos, Detailed was within
2 blinks/min on 36 of 38 complete minutes. On 115 previously unseen
edited clips, just 33 of its 145 measurable face tracks were within 2.
The app could not give a comparable rate for a further 87 tracks.

## What the scores mean

The app divides the count by minutes of usable eye measurements. A blank
rate is missing data. A measured zero means no detected blinks during
usable time. Mean absolute error (MAE) averages the absolute difference
between estimated and reference rates across comparable recordings or
tracks. Each gets equal weight. A missed blink and an extra detection
can cancel in the rate. Check both rate and event agreement.

For the labelled tests, the scorer matches each automatic onset to the
nearest unused reference center on the same track. A difference of exactly
0.5 seconds counts in the main test. The tighter test uses 0.2 seconds.
Each label matches at most once. F1 equals twice the matches divided by the
total number of reported and reference events. We pool event counts across
videos. A video with no track contributes all its labels as misses.
The April detector below reports a window center in place of an onset.

The automatic scores exclude manual corrections, review hints and Astra.
Original is the checkout at `a8536db`. Previous is the first reviewer at
`d823f51`. Standard is the default. Its detection
rules were fixed at `5052c98`, followed by Detailed at `e20e7b9`, before
inspecting the withheld results. The new modes share a face tracker.
Detailed refines each tracked face with MediaPipe.

## Talking Face and EyeBlink8

The [Blinking Matters downloads](https://www.blinkingmatters.com/research)
contain 469 blink labels in nine recordings of five people. We decoded
76,356 frames, chose the longest-visible track and used the middle annotated
frame for each positive blink ID in the corresponding `.tag` file. For even
lengths this is the later middle frame. The videos helped tune and test the
detectors. These are development results. Each EyeBlink8 AVI header
claims 49 more frames than the decoder returns. All four versions used
the actual decoded length.

| Version | Matches | Extra | Missed | Precision | Recall | F1 at ±0.5 s | F1 at ±0.2 s |
|---|---:|---:|---:|---:|---:|---:|---:|
| April temporal model (`88074ca`) | 451 | 187 | 18 | 70.7% | 96.2% | 0.815 | 0.696 |
| Original checkout (`a8536db`) | 331 | 210 | 138 | 61.2% | 70.6% | 0.655 | 0.636 |
| Previous version | 394 | 42 | 75 | 90.4% | 84.0% | 0.871 | 0.842 |
| Standard | 434 | 30 | 35 | 93.5% | 92.5% | 0.930 | 0.902 |
| Detailed | 453 | 8 | 16 | 98.3% | 96.6% | 0.974 | 0.935 |

Counts and percentages use ±0.5 seconds. Detailed found 58 of 61
Talking Face blinks with no extra detections, and 395 of 408 EyeBlink8
blinks with eight extras. Standard's weakest recording was EyeBlink8 11
(F1 0.818). Detailed's weakest was EyeBlink8 1 (F1 0.949).

At 30 fps an exact six-frame gap belongs inside the tighter window.
Earlier scores of 0.596 for April, 0.630 for the original checkout and
0.831 for the previous version rejected some boundary cases due to timestamp
rounding. This correction leaves the half-second scores unchanged.

### Error in blinks per minute

The reference uses the entire decoded duration at the encoded frame rate.
For shorter intervals we ran detection continuously, then assigned each
reported onset or reference center to its interval. Only complete,
non-overlapping intervals contribute within each row. The desktop also
shows partial final minutes.

| Interval | Samples | Previous MAE | Standard MAE | Detailed MAE |
|---|---:|---:|---:|---:|
| Whole recording | 9 | 1.29 | 0.53 | 0.47 |
| 15 seconds | 166 | 2.23 | 1.44 | 0.77 |
| 30 seconds | 81 | 1.96 | 1.23 | 0.66 |
| 60 seconds | 38 | 1.43 | 0.90 | 0.53 |
| 120 seconds | 17 | 1.32 | 0.58 | 0.40 |

All three versions were within 2 blinks/min on all nine recordings.
For individual minutes, the corresponding figures were 31, 35 and 36 of 38.
The original checkout reported rates within 2 on three of nine recordings
and averaged 3.71 blinks/min of error using its own time calculation.

The original checkout had no per-minute display. Counting onsets in the
same 38 full minutes gives a fair comparison of **raw counts**. Original
averaged 3.84 blinks of error per minute, Previous 1.58, Standard 0.89
and Detailed 0.50. Detailed was within two counts on 37 minutes. The app
adjusts for missing measurements, which changes that result to 36.

For a comparison with older versions, using the **full file duration for
every detector** gives MAE of 4.07 for April, 3.66 for the original checkout,
1.44 for the previous version, 0.67 for Standard and 0.52 for Detailed.

### Timing and skipped frames

The authors describe Talking Face as 5,000 frames captured at 25 fps. Their
AVI reports 30 fps. At the file's speed, the reference is 21.96 blinks/min
and Detailed reports 20.88. Setting only the AVI timing fields to 25 fps,
we verified all 5,000 decoded images were identical and ran detection again.
Detailed still counted 58 against 61 labels. The rates became 17.40 and
18.30 respectively. All main comparisons use the original download.
Check the recording clock when interpreting rates from a re-encoded clip.

All nine AVI files report 30 fps. We also reran them with a fixed frame
step. These results describe subsampling those files. A native 15 fps
camera may produce different images.

| Frames processed | Samples/s | Standard MAE | Detailed MAE | Detailed matches |
|---|---:|---:|---:|---:|
| Every frame | 30 | 0.53 | 0.47 | 453 |
| Every second frame | 15 | 1.38 | 1.33 | 417 |
| Every third frame | 10 | 5.78 | 5.13 | 283 |
| Every fifth frame | 6 | 10.37 | 10.78 | 71 |
| Every tenth frame | 3 | Unavailable | Unavailable | 0 |

At 3 samples/s, two low samples and a reopening cannot fit the duration
rule. The reviewer leaves the rate blank.

### High confidence mode

This option filters measurements more aggressively. On the same nine videos
it matched 392 labels with 42 extras and MAE 1.35. With the optional local
eye-state CNN it matched 369 with 41 extras and MAE 2.31. All 24 removed
events were on Talking Face, including 23 matched blinks. The EyeBlink8
onsets were unchanged. These runs used the same environment with and without
the local classifier. The tested classifier's SHA-256 was
`76ad49ea6dafe137bc35aea2a723c8fbab5127eff5e6412fd3fb85a2c337e8fd`.

## Edited footage with multiple people

The [MPEblink test set](https://doi.org/10.5281/zenodo.7754768) by Wenzheng
Zeng contains 135 clips. Twenty had been used for earlier checks. The
remaining 115 were held out of tuning. They include 232 annotated face
tracks and 1,361 valid blink intervals in 63,976 frames. One interval
was invalid. This is a project-specific comparison. The
[authors' evaluation](https://wenzhengzeng.github.io/mpeblink/) uses a different method.

| Version | Matched | Extra | Missed | F1 | Rates available | MAE on those rates | Within 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original checkout | 143 | 260 | 1,218 | 0.162 | 124/232 | 15.22 | 17/124 |
| Previous | 153 | 100 | 1,208 | 0.190 | 160/232 | 13.79 | 17/160 |
| Standard | 181 | 101 | 1,180 | 0.220 | 142/232 | 13.13 | 10/142 |
| Detailed | 408 | 111 | 953 | 0.434 | 145/232 | 9.03 | 33/145 |

**All four versions.** Original finished the 115 clips. To assign its
tracks to the annotations we recorded its existing quality checks and
track merges during the run. We excluded eight readings based on less
than a second of usable measurements. On the 112 tracks measurable by
all four, MAE was 15.00 for Original, 13.12 for Previous, 12.71 for
Standard and 8.33 for Detailed. Compared with Original, Detailed improved
71 rates, worsened 31 and tied on 10. Only 28 of the 112 were within 2.

**Three newer versions.** On the same 139 measurable tracks across
96 clips, MAE fell from 13.98 to 13.29 with Standard and 9.05 with Detailed.
Compared with the previous version, Detailed improved 80 rates, worsened
29 and tied on 30. Only 31 of those 139 were within 2. The median usable
time with Detailed was 9.7 seconds. One extra blink in that time changes
the rate by about 6.2 blinks/min.

Of Detailed's 953 misses, 648 had no tracked eye sample during the labelled
closure and 740 had no usable sample, including those 648. A reviewer cannot
recover an unseen closure from an eye trace alone. Even the eight measurable
Detailed tracks without warnings had MAE 5.80. Warnings cannot certify a rate.

On the earlier 20 clips (223 valid intervals, four excluded), MAE was 14.40
on 31/41 tracks for the previous version, 13.74 on 27/41 for Standard
and 6.42 on 30/41 for Detailed. These clips are reported separately.

### A second check on 77 additional clips

[MPEblink 2.0](https://huggingface.co/datasets/Tao-HUST/MPEblink2.0/tree/ed6ea7c2a1b77e4bb0c3ce470f95927465dc58cf)
contains the same first 135 test videos, plus 77 other clips. We used the
same automatic detections for the overlapping files. The annotations
changed in 59, including differences in face boxes, annotated people and
blink intervals. On the same 115 withheld videos, Detailed matched 417
of 1,400 revised labels. On 139 tracks measurable by all three versions
with these labels, MAE was 14.40 for Previous, 13.71 for Standard and
9.20 for Detailed. These are repeat measurements.

The 77 **additional** clips cover 142,511 frames, 419 annotated tracks
and 5,922 valid intervals. We excluded one invalid interval. We kept
the detectors fixed and scored all files, including those without a
measurable face. Each row uses a half-second tolerance for events.

| Version | Matched | Extra | Missed | F1 | Rates available | MAE on those rates | Within 2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous | 1,089 | 670 | 4,833 | 0.284 | 252/419 | 14.44 | 57/252 |
| Standard | 1,359 | 824 | 4,563 | 0.335 | 217/419 | 13.91 | 53/217 |
| Detailed | 2,433 | 584 | 3,489 | 0.544 | 231/419 | 9.70 | 63/231 |

On **209 tracks** from 70 clips measured by all three versions, the
respective errors were 14.76, 13.99 and 9.42 blinks/min. Detailed
improved 101 rates relative to Previous, worsened 50 and tied on 58.
Only 54 of 209 were within 2. We resampled all 77 clip IDs with
replacement 10,000 times, keeping each file's tracks and versions
together. The central 95% of reductions in mean error ranged from
3.13 to 7.90 blinks/min. This measures sensitivity to the choice of clips.
People, settings and films can repeat across files.

**Whole minutes in edited footage.** Thirty clips had at least one
complete minute. We kept the same track assignment from the full file
for each minute. Each face needed at least one second of visible boxes
in that minute to define a reference rate. We split time at exact
minute boundaries, even when a frame straddled the boundary. Detailed
measured 160 of 202 eligible readings. Missing rates remain in this total.

| Comparison | Readings | Previous MAE | Standard MAE | Detailed MAE | Detailed within 2 |
|---|---:|---:|---:|---:|---:|
| Measured by all three | 148 | 15.53 | 14.13 | 7.48 | 33/148 |
| At least 45 seconds visible and measured by all three | 44 | 15.26 | 11.33 | 6.17 | 12/44 |

Rates use unrounded values. Among the 19 measurable Detailed tracks with
no warning, just three were within 2. Even sustained tracking can follow
the wrong face after a cut. Of Detailed's 3,489 missed events, 1,631 had no tracked
sample during the closure. Its recall fell to 190 of 871 labelled blinks
on the 47 clips with four or more annotated faces in at least one frame.

**Label quality.** The primary score keeps each valid row, including
overlapping intervals, in annotation order. Two files had multiple
intervals for the same face with the same center. As separate checks,
keeping one row per center gave Detailed MAE 9.41 on the common tracks,
joining overlapping intervals gave 9.40 and dropping intervals longer
than one second gave 9.38. No detection changed.

### Reproduce the edited-video check

Use the authors' test files under their terms for non-commercial research.
The script expects `MPEblink/test/1/video.mp4` and `annotation.json` through
ID 135. Choose new output paths outside the checkout.

```bash
test_dir=/absolute/path/to/MPEblink/test
python run_mpeblink_validation.py --test-dir "$test_dir" \
  --split unseen --output /tmp/blink-standard.json
python run_mpeblink_validation.py --test-dir "$test_dir" \
  --split unseen --detailed --output /tmp/blink-detailed.json
```

For the [second edition](https://github.com/wenzhengzeng/MPEblink),
use its `test` directory. Each numbered subdirectory contains
`video.mp4` and `annotation_WFLW.json`. Use `v2-overlap` for IDs 1–135
and `v2-added` for IDs 136–212. Both editions use the interval endpoints.
The analyzer never receives the authors' landmarks.

```bash
test_dir=/absolute/path/to/MPEblink2.0/test
python run_mpeblink_validation.py --test-dir "$test_dir" \
  --split v2-added --detailed --output /tmp/blink-additions.json
```

- The script recreates the earlier sample with
  `random.Random(20261221).sample(range(1, 136), 20)`. Use `--split previous`
  for those IDs. It checks the selected files exist before starting.
- The analyzer sees only the video. After detection, the scorer assigns
  each eye region's midpoint to the enclosing reference face box. In an
  overlap it uses the nearest center after scaling by box width and height.
  For event scoring, use the owner at onset. An unassigned event is extra.
  The labelled intervals are zero-based and inclusive.
- For rates, require strictly more than half the track's usable samples
  to belong to the same annotated person. Choose the eligible track with the
  most usable time. Divide the reference count by minutes of visible face
  boxes and compare with the app rate on that track. Missing measurements
  stay in the availability denominator. Pair runs by clip and annotation
  track for the like-for-like comparison.
- Each clip's `minutes` list contains one entry per eligible face and
  complete minute. Pair these by clip, annotation track and `start_s`.
  The top-level `minute_summary` covers every eligible reading, even
  when the detector could not produce a rate.

Credit for both editions goes to Wenzheng Zeng and colleagues. The
[first release](https://doi.org/10.5281/zenodo.7754768) and derived
comparisons here use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
The second edition's dataset card lists Apache 2.0. Keep the original
research data out of the repository.

## A low-resolution check

On 42 reconstructed [UBFC-rPPG face crops](https://huggingface.co/datasets/Horusprg/UBFC-rPPG-Faces),
Detailed matched 238 of 258 [labelled blinks](https://doi.org/10.5281/zenodo.6470925)
with 25 extras. MAE was 0.82 blinks/min, with 38 of 42 rates within 2.
On the 41 sequences measurable by every version, MAE was 2.95 for Previous,
3.54 for Standard and 0.84 for Detailed. These crops already isolate the
face. Earlier project experiments used UBFC, so keep these numbers separate
from the unseen test.

The reconstruction took the first frame of each consecutive five-frame
window and the remaining four frames of the final window. All 42 sequences
matched the original frame counts (81,401 total). The encoded rates of the
reconstructions differed from the sources by less than 0.001 fps. On three
preselected uncropped sequences (subjects 1, 27 and 49), Detailed matched
all 24 labels with four extras. This small cross-check cannot establish
performance on the full uncropped dataset.

Credit for [UBFC-rPPG](https://sites.google.com/view/ybenezeth/ubfcrppg)
goes to S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri and J. Dubois,
“Unsupervised skin tissue segmentation for remote photoplethysmography,”
Pattern Recognition Letters, 2017. Blink annotations by Pedro Constantino
and Diogo Ramalho, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## YouTube checks

We ran four versions on identical downloads of 23 public videos or
excerpts. Previous, Standard and Detailed processed all 57,388 frames.
Original processed 56,747. It stopped after 122 of 763 frames on a
6 fps staring challenge. That zero cannot describe the entire clip.
Only five previously unmeasured single-speaker clips had a
frame-by-frame assessment suitable for a new whole-speaker rate check.
A sixth was a montage with no stable view. One AI assistant examined
chronological eye crops from 7,854 frames and recorded the marks before
looking at the detector outputs. This is a small, subjective check from a
single reviewer. It has no independent human consensus.

| Version | Clear matches / 131 | Partial matches / 30 | Unmatched | MAE, clear only | MAE, including partial |
|---|---:|---:|---:|---:|---:|
| Original checkout | 76 | 20 | 18 | 10.37 | 9.54 |
| Previous | 102 | 25 | 10 | 6.14 | 5.21 |
| Standard | 107 | 26 | 14 | 8.53 | 4.65 |
| Detailed | 119 | 25 | 8 | 6.76 | 2.53 |

Here the scorer pairs the closest available onset and marked low point
within 0.2 seconds, using the track with the most usable time. Three long
holds are separate. Neither reference definition counts those holds.
Reference rates use the marked speaker interval. Detailed found more clear
events but also counted partial movements. For clear-only rates, the previous
version had slightly lower MAE. Check this distinction when reviewing footage.

On three additional longer videos, we checked the first two minutes separately.
Detailed reported 35 and 35 events against 35 and 34 clear closures in a
teaching introduction. On a studio tutorial it reported 13 and 19 against
7 and 9 clear closures, plus 6 and 10 partial ones. A moving lecturer could
not be judged reliably. The other clips are demonstrations and diagnostic
checks. A counter on screen is another algorithm, and an unlabelled clip
cannot establish accuracy.

### How much did checking previews help?

For a second pass on the five speakers, the same AI reviewer saw all 173
nine-frame eye previews from Detailed in random order. This included 152
detections and 21 uncounted dips. The original marks, source names, flags,
frame numbers and detector decisions were hidden. The reviewer had already
seen the videos and aggregate results. This checks consistency with the
earlier marks. It offers no independent validation.

We recorded clear, partial, no blink or unclear for each preview. An
unclear decision left the count unchanged. We applied the decisions to
copies of the original tracks, leaving usable time fixed. The two review
rows use the same decisions. The first applies only the ones reachable
with **F** (31 flags) and **D** (21 dips).

| Applied decisions | Clear matches / 131 | Extra vs clear | MAE, clear only | MAE, including partial |
|---|---:|---:|---:|---:|
| None | 119 | 33 | 6.76 | 2.53 |
| Flags and dips | 118 | 24 | 3.38 | 1.38 |
| All previews | 96 | 11 | 4.81 | 1.62 |

With flags and dips, the clear-only review removed 14 detections and added
four. This brought the rates closer while losing one clear match overall.
On the speaker with glasses, applying every clear-only decision reduced
80 detections to 49 against 73 earlier marks. **Replay the surrounding
frames** before excluding an ambiguous event. No Astra calls were made
for this repeat check.

## Astra review

Astra agreed with the annotation in a single Talking Face integration check.
In a separate blinded check, it received 12 selected EyeBlink8 sequences of
17 eye crops each where the original checkout and previous version disagreed.
It correctly classified four blinks and five non-blinks and marked three
real blinks unclear. This small, selected sample cannot establish an
improvement in full-video rates. The desktop sends a shorter preview of
five to nine crops only after confirmation. Reviewing using **D** or **I**
alone is local.

## Run the Talking Face and EyeBlink8 comparison

Install the project from the [checkout](../README.md) and unpack
[Talking Face](https://www.blinkingmatters.com/files/upload/research/talkingFace.zip)
and [EyeBlink8](https://www.blinkingmatters.com/files/upload/research/eyeblink8.zip)
into an external directory. Follow the datasets' terms of use. Leave videos,
annotations and local reports out of Git.

```text
data/
  talkingFace/talking.avi
  talkingFace/talking.tag
  eyeblink8/{1,2,3,4,8,9,10,11}/   one .avi and .tag pair per folder
```

```bash
data=/absolute/path/to/data
for tolerance in 0.5 0.2
do
  python run_multi_dataset_validation.py --dataset all \
    --talking-face-dir "$data" --eyeblink8-dir "$data/eyeblink8" \
    --ubfc-ann-dir "$data/unused" --tolerance "$tolerance" \
    --output "$data/blink-validation-$tolerance.json"
done
```

For Detailed, follow the [setup instructions](../README.md#optional-detailed-mode)
and add `--detailed` to the validation command. Change the output filenames
to keep both runs. Check that both datasets are found and that the subject
counts are 1 and 8.
The report includes per-clip counts, FPS, frames processed and the detector
name when available. Each subject's `minutes` list includes complete
minutes only. Each dataset has a `minute_summary`. The grand total in
the terminal combines the individual minutes from both datasets.
Older checkouts without eye samples cannot reconstruct usable seconds
per minute. The separate `--use-cnn` benchmark requires PyTorch
and a local `blinkcounter/models/eye_state_classifier.pth`. The evaluator
stops if that classifier is unavailable.

To reproduce previous results, copy the current validation scripts into
a separate checkout of `d823f51` and run them there without `--detailed`.
Use `a8536db` for the original checkout. That detector expects the 68-point
dlib predictor in `blinkcounter/models/`. The current app uses the same weights
bundled with `face-recognition-models`.

To reproduce the historical model, use an isolated checkout of `88074ca`
with its own `train_temporal_blink_model.py` importable and its original
`blinkcounter/models/temporal_blink_model.pth`. Provide the same 68-point
predictor. The replay used PyTorch 2.11.0. Verify that the log reports
`Temporal blink model loaded`. A missing model silently changes the detector.
The temporal weights had the following SHA-256 digest.

```text
3a4e380f229f610e71b5f1dccb2c75ad58b291384c27d679090db077ceb058d6
```

The runs used Python 3.14.6, NumPy 2.4.4, OpenCV 4.13.0.92, dlib 20.0.1,
face-recognition 1.3.0 and face-recognition-models 0.3.0. Detailed uses
MediaPipe 0.10.33 and Face Landmarker float16 v1. The SHA-256
checksums identify the archives used for these measurements.

```text
773a8a8ca2925cada9424009e204225dd5a29ee435e83639b47b458f01d2fb10  talkingFace.zip
856cb82f3437f3c0d94633027cb74cf74186920ca5926aeebb630d715eba9295  eyeblink8.zip
```
