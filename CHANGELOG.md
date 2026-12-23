# Changelog

## 0.3.0

### Withdrawn

- **The psychopathy risk assessment and the deception signal are gone.** Earlier
  versions turned a blink rate into a score for psychopathic traits and a hint
  about lying. That was wrong. Nothing we measured supports either claim, and
  our benchmarks only test whether blinks are counted correctly. Please don't
  use results from 0.2.x to describe anyone.
- **The tables of blink rates for public figures and the 100-person study are
  gone**, along with the scripts that made them. They came from the old detector
  and labelled real people on the strength of rates it could not measure well.
- **The accuracy claim for 0.2.x is withdrawn.** Its README gave F1
  scores of 0.944 on one video and 0.798 on eight others. Measured again on
  those nine videos, the released code scores 0.655 overall.

### Changed

- The detector is new. On the same nine videos Standard scores 0.930 and the
  optional Detailed mode scores 0.974. Both are still unreliable on edited
  footage. The [benchmarks](https://github.com/jhammant/TheBlinkTest/blob/main/docs/benchmarks.md)
  give the method and the limits.
- The desktop app is now a reviewer. Replay each detection, keep or exclude it,
  add a missed blink and check the rate minute by minute.
- The CSV layout has changed. Summary rows separate raw and reviewed counts.
  Event rows include frame numbers, decisions and model suggestions.
- All three CSVs use `Suggested match` in place of `Match`. Only automatic
  cross-video suggestions appear there. The summary's `Selected for comparison`
  column records the checked rows (1 or 0), or stays blank if nothing was
  checked. A checked row still needs a rate to contribute.
- In Python, `MatchedPerson.per_video_rates` omits clips with unavailable rates.
  Use `per_video_ids` for the complete set of candidates.
- `blinkcounter.core.assessment` has been removed. There is no replacement.
- The desktop extra uses PyQt6, with native plotting. Standard analysis needs no
  model download on first launch. YouTube cookies are used only if you ask.
