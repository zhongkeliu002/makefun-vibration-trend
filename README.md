# Vibration Trend Classification and Onset Estimation

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zhongkeliu002/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/zhongkeliu002/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Entry for the make.fun bounty **"Vibration Trend Classification and Onset
Estimation"** (`u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08`,
$20, winner takes all, deadline 2026-12-06 22:00 Asia/Shanghai).
Bounty page: https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

## What it does

`main.py` (Python 3.13, standard library only, no network) reads one
irregularly sampled vibration series per `.in` file from
`MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"label", "onset_time"}`
to the matching `.out` file in `MAKEFUN_OUTPUT_DIR` (default `/output`).
The label is one of `sustained_rise`, `step_stable`, `spike_recovery`,
`no_change`, `insufficient_data`; `onset_time` is the midpoint of the two
active readings bracketing the start of the change (the oracle's own
convention, verified on the public examples), or `null` when there is no
change.

## How it works

1. **Log scale, floor split.** Work in log10 amplitude. Inactive floor
   readings sit far below the active level, so the active set is found by
   the largest gap in the sorted log values (with an Otsu fallback), and
   isolated low singletons flanked by active readings count as active.
2. **Insufficient-data rules A/B.** Fewer than 15 active readings, or an
   active span under 14 days, means `insufficient_data`, regardless of
   shape.
3. **Binned model selection.** Active readings are binned (5 per bin,
   rolling-median smoothed) and six piecewise models are fitted by
   least squares with O(1) segment scores from prefix sums: constant,
   one step, two rising steps, flat-then-linear ramp, spike (up then
   back), dip (down then back). The best model wins by BIC, requiring a
   ≥10 BIC improvement over constant and a ≥0.065 dex excursion.
   A two-step model needs a real second step on a real plateau, a spike
   must beat the step model, and a ramp whose post-rise is tiny demotes
   to a step. A spike's elevated stretch must span ≥2.5 days with ≥6
   active readings, otherwise it is a restart transient (`no_change`).
4. **Label.** Step with a rising post-step slope, two steps, or a ramp
   means `sustained_rise`; a plain step means `step_stable`; a spike
   means `spike_recovery`; a dip or nothing means `no_change`.
5. **Onset refinement.** The onset is the first active reading whose
   centred 5-reading median crosses the pre-change level by twice the
   noise of the pre-change smoothed medians (≥0.03 dex), sustained for
   3 days — this keeps dense series from tripping on a single noise
   excursion. For a ramp, when that crossing agrees with the fitted
   breakpoint the onset is instead the point where the line through the
   post-change bins meets the pre-change level, which is exact for a
   slow linear rise. The result is snapped to the midpoint of the two
   readings bracketing the departure.
6. **Confirmation checks.** A change needs ≥6 active readings strictly
   before the onset spanning ≥10 days and ≥7 at/after it spanning
   ≥14 days; otherwise the tail is `insufficient_data` if it stays
   elevated (rule C) and `no_change` if it does not.

The program is deterministic: two runs write identical bytes.

## Local verification

Public examples (kit `examples/`, graded with the house checker):

```
dev-1 sustained_rise  41.2722  (ref 42.0869)  PASS
dev-2 no_change       null                    PASS
dev-3 insufficient_data null                  PASS
dev-4 step_stable     74.088   (ref 74.088)   PASS
dev-5 no_change       null                    PASS
dev-6 step_stable     50.385   (ref 50.9925)  PASS
dev-7 spike_recovery  38.215   (ref 38.9931)  PASS
dev-8 no_change       null                    PASS
```

8/8 pass, ~60–190 ms per case (cap 1.2 s). A 30,000-reading stress case
runs in ~0.47 s and locates a step at day 1800 to within 0.1 days; two
runs produce byte-identical output. A 22-case synthetic stress suite
(linear/accelerating/two-stage/slow rises, abrupt/ramp/small steps,
spikes, flats, restart transients, rules A/B/C) passes 20/22 — the two
misses are rises of 0.004 dex/day and a quadratic rise, both of which
stay below the noise for 10+ days after onset and are slower than the
public example's rise (~0.018 dex/day).

## License

MIT — see `LICENSE`.
