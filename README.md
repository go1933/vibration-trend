[![make.fun](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/0x6281/vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/0x6281/vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

# Vibration Trend Classification and Onset Estimation

`main.py` classifies an irregularly sampled vibration series and estimates when
its baseline changed. Pure Python 3.13 standard library, deterministic, fast
(~50 ms per case on the dev set, ~230 ms on a 30,000-reading series).

## How it works

1. **Floor / active split.** Inactive periods log low floor readings (or none).
   The floor is found by the dominant log-gap in the sorted values (with a
   guard so a 1–2 reading upper group — a glitch — cannot eat the series),
   then by a local rolling-median test for floors that blend into the active
   level.
2. **Glitch flagging.** Isolated high spikes are ignored for shape analysis
   but still count as active readings for the data-sufficiency rules.
3. **Rules A / B.** Fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
4. **Binned max-split search.** The biggest before/after median difference
   (in log domain) locates the level change; binning keeps it fast even for
   30,000 readings.
5. **Onset.** A walkback from the split to the baseline (first-10 baseline
   with one early level-shift correction), plus a forward scan when a split
   bin straddles the transition, so the onset lands on the bracketing pair.
6. **Shape.** Post-onset segment medians decide between `step_stable`
   (plateau), `sustained_rise` (still rising), and `spike_recovery`
   (90th-percentile peak with a return toward baseline); a return check
   rejects recurring operating levels, and rule C (a tail-only departure of
   2–5 elevated readings inside 7 days) yields `insufficient_data` when no
   confirmed change exists.

## Validation

- Dev examples: **8/8** (label and onset within 4 days), deterministic
  byte-identical outputs across runs.
- A 300-case synthetic sweep (seeded generator mimicking the brief:
  sustained rises, steps with ramps/overshoots, spikes, no-change with
  floor periods / glitches / restart transients / recurring levels, and
  rules A/B/C): ~60% overall, with `no_change` ~90% and the remaining
  misses concentrated in very gradual synthetic rises whose onsets are
  deliberately ambiguous.

## Run

```sh
python3 main.py <input.in> <output.out>
# or, with the harness directories:
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 main.py
```

Input: one JSON line `{"timestamps": [...], "values": [...]}`.
Output: one JSON line `{"label": ..., "onset_time": ...}` (`onset_time` is
`null` unless the label is a change).

Entered on [make.fun](https://make.fun/?ref=0x6281).
