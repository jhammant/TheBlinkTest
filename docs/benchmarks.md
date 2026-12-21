# Reproducing the blink measurements

The comparison uses one Talking Face clip and all eight EyeBlink8 clips from
[Blinking Matters](https://www.blinkingmatters.com/research). The videos
contain 469 annotated blinks. Each run processed all 76,356 frames on the
same computer. These results exclude manual decisions and Astra advice.

## Results

The last checkout at `a8536db` used a different detector from the April
model at `88074ca`. Replaying the latter with its original 13-frame temporal
network reproduced the archived 0.944 Talking Face F1 and all eight saved
EyeBlink8 rows. The baseline and update used the default detector in each
version with the optional eye classifier switched off.

| Video set | Detector | Matched | Extra | Missed | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Talking Face | April model | 59 | 5 | 2 | 92.2% | 96.7% | 0.944 |
| Talking Face | Baseline | 37 | 2 | 24 | 94.9% | 60.7% | 0.740 |
| Talking Face | Updated | 55 | 2 | 6 | 96.5% | 90.2% | 0.932 |
| EyeBlink8 | April model | 392 | 182 | 16 | 68.3% | 96.1% | 0.798 |
| EyeBlink8 | Baseline | 294 | 208 | 114 | 58.6% | 72.1% | 0.646 |
| EyeBlink8 | Updated | 339 | 40 | 69 | 89.4% | 83.1% | 0.861 |
| Combined | April model | 451 | 187 | 18 | 70.7% | 96.2% | 0.815 |
| Combined | Baseline | 331 | 210 | 138 | 61.2% | 70.6% | 0.655 |
| Combined | Updated | 394 | 42 | 75 | 90.4% | 84.0% | 0.871 |

The default window is ±0.5 seconds. Compared with the April model, the
update produced 145 fewer false alarms but missed 57 more annotated blinks.
The same detections scored as follows within the tighter ±0.2-second window.

| Detector | Matched | Extra | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| April model | 385 | 253 | 84 | 60.3% | 82.1% | 0.696 |
| Baseline | 321 | 220 | 148 | 59.3% | 68.4% | 0.636 |
| Updated | 381 | 55 | 88 | 87.4% | 81.2% | 0.842 |

At 30 fps, an exact six-frame gap belongs inside the 0.2-second window.
The scorer allows for roundoff when subtracting timestamps. Earlier scores
on this set were 0.596, 0.630 and 0.831 because some exact boundary cases
were rejected. A zero tolerance still requires identical timestamps.
The change does not affect the ±0.5-second results on this set.

## Reading the numbers

- For each positive blink ID in a `.tag` file, take the middle annotated
  frame. Convert frame indices to seconds using the encoded FPS of that
  file. The AVI files tested here report 30 fps.
- Pick the longest-visible person in each clip. The April model reports its
  window center. The other versions report detection onsets. For each
  timestamp take the nearest unused reference center within tolerance. Each
  reference can match once. A clip without a track contributes all its
  references as misses.
- Sum counts across clips before computing precision, recall and F1. F1 is
  twice the number of matches divided by the total number of detected and
  annotated events. It measures agreement between events.
- These are development results. Talking Face and EyeBlink8 clip 2 helped
  tune the detector, and the suite was used for regression checks. The
  weakest updated clip was EyeBlink8 11, with 30 matches, 17 extra events
  and 13 misses (F1 0.667). The sample is small. It cannot establish
  performance on unseen people, arbitrary camera angles or edited footage.

## Blink rates

The app divides the blink count by minutes of usable eye measurements.
For the nine development videos, the reference rate uses the full duration
at the encoded frame rate. Each video contributes equally to the mean
absolute error. Missed blinks and false detections can cancel in a rate.

| Sample | Mean absolute error (blinks/min) | Within 2 blinks/min |
|---|---:|---:|
| Whole development videos | 1.29 | 9 of 9 |
| Complete, non-overlapping minutes in those videos | 1.43 | 31 of 38 |
| Matched face tracks in 20 additional clips | 14.40 | 4 of 31 |

Using full video duration for both detectors on the nine videos, the mean
absolute error fell from 3.66 at `a8536db` to 1.44 in the update. For the
one-minute check, detection ran continuously. Each onset or reference
center counted once in the minute containing it. We omitted partial minutes.

The last row is a separate stress test on [MPEblink](https://zenodo.org/records/7754768).
We sampled 20 clips from the 135 sorted numeric test IDs with Python's
`random.Random(20261221).sample(ids, 20)` and excluded four invalid blink
intervals. After detection, we associated a track with an annotated person
if the midpoint between the eyes fell inside their face box in more than
half its usable frames. We took the longest eligible track by usable time
for each person and compared its rate to the label count per visible minute.
Only 31 of 41 annotated tracks had a match. Median usable time was about
10 seconds, where a single extra blink changes the rate by 6 blinks/min.
These figures use our rate calculation, separate from MPEblink's official
evaluation.

## Astra review

Astra agreed with the annotation in a single Talking Face integration check.
In a separate blinded check, we sent 12 sequences of 17 eye crops each from
EyeBlink8 where the baseline and update disagreed. Astra correctly classified
four blinks and five non-blinks and marked three real blinks unclear. This
small, selected sample cannot establish an improvement in full-video rates.
The automatic benchmarks require no remote model requests.

## Run the comparison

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

Check that both datasets are found and that the subject counts are 1 and 8.
The report includes per-clip counts, FPS, frames processed and the detector
name when available. The separate `--use-cnn` benchmark requires PyTorch
and a local `blinkcounter/models/eye_state_classifier.pth`. The evaluator
stops if that classifier is unavailable. To reproduce
the baseline, run the same evaluator with the `blinkcounter` package from
`a8536db` in a separate checkout. That detector expects the 68-point dlib
predictor in `blinkcounter/models/`. The updated detector uses the same
weights bundled with `face-recognition-models`.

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
face-recognition 1.3.0 and face-recognition-models 0.3.0. The SHA-256
checksums identify the archives used for these measurements.

```text
773a8a8ca2925cada9424009e204225dd5a29ee435e83639b47b458f01d2fb10  talkingFace.zip
856cb82f3437f3c0d94633027cb74cf74186920ca5926aeebb630d715eba9295  eyeblink8.zip
```
