# Releasing 0.3.0

Work through these in order, in one sitting. The README on `main` tells people
to install 0.3.0, so publish soon after merging.

## 1. Check the package in a clean environment

The unit test workflow builds the wheel, installs it with its dependencies on
Python 3.12 and runs `theblinktest --help`. Wait for it to pass on `main`.
Then build the files to publish from a clean checkout of that commit.

```bash
python -m pip install build twine
python -m build
python -m twine check dist/theblinktest-0.3.0*
```

Install the wheel in a new virtual environment and open the demo.

```bash
python3 -m venv /tmp/theblinktest-0.3.0
/tmp/theblinktest-0.3.0/bin/python -m pip install "$(ls "$PWD"/dist/theblinktest-0.3.0-*.whl)[gui]"
(cd /tmp && /tmp/theblinktest-0.3.0/bin/theblinktest gui --demo)
```

## 2. Publish

```bash
python -m twine upload dist/theblinktest-0.3.0*
git tag v0.3.0
git push origin v0.3.0
gh release create v0.3.0 --title "TheBlinkTest 0.3.0" --notes-file notes.md
```

Put the release text below in `notes.md` first.

## 3. Yank the 0.2.x releases

On PyPI, open **Manage project → Releases** and yank 0.2.2. Versions 0.2.0 and
0.2.1 make the same claims, so yank those too. Otherwise a request for an
older version falls back to one of them. Yanking hides a version from new
installs. Anyone who has pinned it can still install it.

Reason to give for each:

> Withdrawn. This version prints a psychopathy risk assessment and a deception
> signal that our measurements do not support, and overstates its accuracy.
> Use 0.3.0 or later.

## 4. Update the GitHub page

Description:

> Count the blinks in a video, check each one frame by frame and export the
> results. Runs on your own computer.

Topics: `blink-detection`, `computer-vision`, `eye-tracking`, `video-analysis`,
`face-landmarks`, `mediapipe`, `dlib`, `opencv`, `pyqt6`, `python`

```bash
gh repo edit jhammant/TheBlinkTest \
  --description "Count the blinks in a video, check each one frame by frame and export the results. Runs on your own computer." \
  --add-topic blink-detection,computer-vision,eye-tracking,video-analysis,face-landmarks,mediapipe,dlib,opencv,pyqt6,python
```

## Release text

> TheBlinkTest counts the blinks in a video and lets you check each one.
>
> **What we've withdrawn.** Versions 0.2.0 to 0.2.2 printed a psychopathy risk
> assessment and a deception signal. The repository also had a table of blink
> rates for public figures. None of it was supported by what we could measure,
> so it's gone. Please don't use those results to describe anyone.
>
> **What's new.** The detector has been rebuilt, and the desktop app lets you
> replay every blink, remove a wrong one and add a missed one. On nine videos of
> one continuous face, with 469 blinks, the F1 score is 0.930 with Standard and
> 0.974 with Detailed. The old version scores 0.655 on the same videos. Its
> README claimed 0.944 on one of them and 0.798 on the other eight.
>
> **What it still can't do.** It is unreliable on edited footage with cuts,
> several people or small faces. On 115 clips like that, only 33 of the 145
> rates Detailed could give were within 2 blinks a minute of the reference.
>
> Install it with `pip install 'theblinktest[gui]'`, then try
> `theblinktest gui --demo`. pip builds dlib from source, so install CMake and a
> C++ compiler first.
