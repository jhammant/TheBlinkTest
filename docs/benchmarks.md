# Reproducing the blink measurements

The comparison uses one Talking Face clip and all eight EyeBlink8 clips from
[Blinking Matters](https://www.blinkingmatters.com/research). The videos
contain 469 annotated blinks. Both runs processed every frame in standard
mode on the same computer. Neither run used the optional CNN, manual edits
or Astra.

## Results

The baseline is a fresh run of `a8536db`. Historical scores in the earlier
README did not reproduce with these inputs and settings. Use the measured
baseline when comparing the two implementations.

| Video set | Detector | Matched | Extra | Missed | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Talking Face | Baseline | 37 | 2 | 24 | 94.9% | 60.7% | 0.740 |
| Talking Face | Updated | 55 | 2 | 6 | 96.5% | 90.2% | 0.932 |
| EyeBlink8 | Baseline | 294 | 208 | 114 | 58.6% | 72.1% | 0.646 |
| EyeBlink8 | Updated | 339 | 40 | 69 | 89.4% | 83.1% | 0.861 |
| Combined | Baseline | 331 | 210 | 138 | 61.2% | 70.6% | 0.655 |
| Combined | Updated | 394 | 42 | 75 | 90.4% | 84.0% | 0.871 |

The default matching window is ±0.5 seconds. It allows some timing error and
can pair nearby unrelated events. A tighter ±0.2-second window gave these
results using the same detected timestamps.

| Detector | Matched | Extra | Missed | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 318 | 223 | 151 | 58.8% | 67.8% | 0.630 |
| Updated | 376 | 60 | 93 | 86.2% | 80.2% | 0.831 |

## Reading the numbers

- For each positive blink ID in a `.tag` file, take the middle annotated
  frame. Convert frame indices to seconds using the encoded FPS of that
  file. The AVI files tested here report 30 fps.
- Pick the longest-visible person in each clip. For each detected onset,
  take the nearest unused reference center within the tolerance. Each
  reference can match once. A clip without a track contributes all its
  references as misses.
- Sum counts across clips before computing precision, recall and F1. F1 is
  twice the number of matches divided by the total number of detected and
  annotated events. It measures event agreement, not frame-level accuracy.
- These are development results. Talking Face and EyeBlink8 clip 2 helped
  tune the detector, and the suite was used for regression checks. The
  weakest updated clip was EyeBlink8 11, with 30 matches, 17 extra events
  and 13 misses (F1 0.667). The sample is small. It cannot establish
  performance on unseen people, arbitrary camera angles or edited footage.
- A separate integration check used one Talking Face eye sequence around
  40 seconds. Astra suggested a blink in agreement with that annotation.
  One example cannot establish a model accuracy score or an improvement in
  detection. No remote request is needed to reproduce the table.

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
The report includes per-clip counts, FPS and frames processed. To reproduce
the baseline, run the same evaluator with the `blinkcounter` package from
`a8536db` in a separate checkout. That detector expects the 68-point dlib
predictor in `blinkcounter/models/`. The updated detector uses the same
weights bundled with `face-recognition-models`.

The runs used Python 3.14.6, NumPy 2.4.4, OpenCV 4.13.0.92, dlib 20.0.1,
face-recognition 1.3.0 and face-recognition-models 0.3.0. The SHA-256
checksums identify the archives used for these measurements.

```text
773a8a8ca2925cada9424009e204225dd5a29ee435e83639b47b458f01d2fb10  talkingFace.zip
856cb82f3437f3c0d94633027cb74cf74186920ca5926aeebb630d715eba9295  eyeblink8.zip
```
