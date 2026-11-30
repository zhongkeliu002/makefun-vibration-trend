#!/usr/bin/env python3
"""Classifying a vibration series' trend and estimating its onset.

Entry for the make.fun bounty u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.

Reads every .in file in MAKEFUN_INPUT_DIR (default /input): one UTF-8 JSON line
{"timestamps": [...], "values": [...]}. Writes the matching .out file in
MAKEFUN_OUTPUT_DIR (default /output): one UTF-8 JSON line
{"label": <one of the five labels>, "onset_time": <number or null>}.

Pure Python standard library, deterministic, no network, no randomness.

Method (all in log10 amplitude space, where changes are multiplicative):
  1. Separate inactive floor readings from active readings: the floor sits far
     below the active level, so split at the largest gap in the sorted log
     values when the two clusters overlap in time (or the gap is huge).
     Isolated low singletons between active readings are glitches; they still
     count as active readings for the data-sufficiency rules.
  2. Rules A/B: fewer than 15 active readings, or an active span under 14 days,
     is insufficient_data.
  3. Bin the active readings (5 per bin, at most 200 bins) and smooth with a
     3-bin rolling median. Fit piecewise models to the binned baseline and pick
     the best by BIC: constant, one step, two rising steps, flat-then-linear
     ramp, spike (up then back), dip (down then back).
  4. Map the winning model to a label: constant/dip -> no_change; one step ->
     step_stable (unless the post-step level keeps rising -> sustained_rise);
     two steps / ramp -> sustained_rise; spike -> spike_recovery.
  5. Enforce the confirmation rules: a change needs >= 6 active readings
     strictly before onset spanning >= 10 days and >= 7 at/after onset
     spanning >= 14 days. A departure only at the very end with too little
     post-onset data is insufficient_data; a brief excursion that decays back
     is a restart transient and does not count.
  6. Onset is refined at reading level: the first reading whose centred
     5-reading median crosses the pre-change level by a noise-aware margin,
     reported as the midpoint of the two readings bracketing that departure
     (the same convention the oracle uses).
"""

import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# A change must move the baseline by at least this much (dex, i.e. log10 ratio)
# to count: smaller moves are drift / noise.
MIN_EXCURSION = 0.065
# A winning non-constant model must beat the constant model by this much BIC.
MIN_D_BIC = 10.0
# A spike's elevated stretch must last at least this long and hold this many
# active readings; anything briefer is a restart transient.
MIN_SPIKE_DAYS = 2.5
MIN_SPIKE_READINGS = 6


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _mad_sigma(xs, centre):
    if not xs:
        return 0.0
    return 1.4826 * _median([abs(x - centre) for x in xs])


# ---------------------------------------------------------------- floor split

def _otsu_split(y):
    """Otsu threshold on log values: the split maximising between-class
    variance. Returns (threshold, separation_dex) or None when the values
    are effectively unimodal. Tolerates a few bridging values between the
    floor and active clusters, where the largest-gap rule gives up."""
    ys = sorted(y)
    n = len(ys)
    if n < 4:
        return None
    total = sum(ys)
    total_sq = sum(v * v for v in ys)
    best = None
    w0 = 0
    s0 = 0.0
    for k in range(n - 1):
        w0 += 1
        s0 += ys[k]
        w1 = n - w0
        if w1 < 2 or w0 < 2:
            continue
        if ys[k] == ys[k + 1]:
            continue
        mu0 = s0 / w0
        mu1 = (total - s0) / w1
        score = w0 * w1 * (mu0 - mu1) * (mu0 - mu1)
        if best is None or score > best[0]:
            best = (score, 0.5 * (ys[k] + ys[k + 1]), mu1 - mu0)
    if best is None:
        return None
    return best[1], best[2]


def _floor_split(t, y):
    """Boolean list: True where the reading is an active reading.

    The inactive floor sits far below the active level in log space. Split at
    the largest gap in the sorted log values when the two clusters overlap in
    time (floor readings interleaved with active ones, or a floor block inside
    the active span). With no time overlap the low cluster is only treated as
    a floor when the gap is huge, so a clean step/rise is never mistaken for
    a floor. When the largest gap is small but the values are still bimodal
    (a few bridging readings hide the gap), fall back to an Otsu split.
    """
    n = len(y)
    active = [True] * n
    if n < 4:
        return active
    span = t[-1] - t[0]
    if span <= 0:
        return active

    def _try(thr):
        lo_t = [t[i] for i in range(n) if y[i] < thr]
        hi_t = [t[i] for i in range(n) if y[i] >= thr]
        if not lo_t or not hi_t:
            return False
        # A split must leave a real cluster on both sides: a 2-reading
        # "cluster" is a glitch, not a floor.
        need = max(4, int(0.05 * n))
        if len(lo_t) < need or len(hi_t) < need:
            return False
        overlap = min(max(lo_t), max(hi_t)) - max(min(lo_t), min(hi_t))
        return overlap

    ys = sorted(y)
    best_gap = 0.0
    best_k = -1
    for k in range(n - 1):
        g = ys[k + 1] - ys[k]
        if g > best_gap:
            best_gap = g
            best_k = k
    if best_gap >= 0.30 and best_k >= 0:
        thr = 0.5 * (ys[best_k] + ys[best_k + 1])
        overlap = _try(thr)
        if overlap is not False:
            if best_gap >= 0.45:
                if overlap > 0.0 or best_gap >= 0.90:
                    return [yy >= thr for yy in y]
            elif overlap > 0.25 * span:
                return [yy >= thr for yy in y]
        return active
    # No clear gap: try an Otsu split for bimodal values with bridging
    # readings between the clusters.
    otsu = _otsu_split(y)
    if otsu is not None:
        thr, sep = otsu
        if sep >= 0.50:
            overlap = _try(thr)
            if overlap is not False and overlap > 0.25 * span:
                return [yy >= thr for yy in y]
    return active


# ------------------------------------------------------------------- binning

def _bins(ta, ya):
    """Group consecutive active readings into bins; return (times, smoothed
    log values, weights, bin reading index ranges). At most 200 bins."""
    n = len(ta)
    size = 5
    while (n + size - 1) // size > 200:
        size += 1
    tb, cb, wb, ranges = [], [], [], []
    i = 0
    while i < n:
        j = min(i + size, n)
        if j < n and n - j < 3:
            j = n
        tb.append(_median(ta[i:j]))
        cb.append(_median(ya[i:j]))
        wb.append(j - i)
        ranges.append((i, j))
        i = j
    sm = []
    for k in range(len(cb)):
        lo = max(0, k - 1)
        hi = min(len(cb), k + 2)
        sm.append(_median(cb[lo:hi]))
    return tb, sm, wb, ranges


# ------------------------------------------------------- prefix-sum fitting

class _Fitter:
    """Weighted least squares on binned data via prefix sums; every segment
    fit below is O(1)."""

    def __init__(self, tb, cb, wb):
        self.t = list(tb)
        self.c = list(cb)
        self.w = list(wb)
        self.n = len(tb)
        self.pw = [0.0]
        self.pwy = [0.0]
        self.pwyy = [0.0]
        self.pwt = [0.0]
        self.pwtt = [0.0]
        self.pwty = [0.0]
        for k in range(self.n):
            w = wb[k]
            y = cb[k]
            tt = tb[k]
            self.pw.append(self.pw[-1] + w)
            self.pwy.append(self.pwy[-1] + w * y)
            self.pwyy.append(self.pwyy[-1] + w * y * y)
            self.pwt.append(self.pwt[-1] + w * tt)
            self.pwtt.append(self.pwtt[-1] + w * tt * tt)
            self.pwty.append(self.pwty[-1] + w * tt * y)

    def _sums(self, i, j):
        return (
            self.pw[j] - self.pw[i],
            self.pwy[j] - self.pwy[i],
            self.pwyy[j] - self.pwyy[i],
            self.pwt[j] - self.pwt[i],
            self.pwtt[j] - self.pwtt[i],
            self.pwty[j] - self.pwty[i],
        )

    def const_sse(self, i, j):
        w, wy, wyy, _t, _tt, _ty = self._sums(i, j)
        if w <= 0:
            return 0.0
        return max(0.0, wyy - wy * wy / w)

    def const_mean(self, i, j):
        w, wy, _yy, _t, _tt, _ty = self._sums(i, j)
        return wy / w if w > 0 else 0.0

    def lin_sse(self, i, j):
        """Least-squares line SSE on [i, j); None if fewer than 2 bins or the
        times are degenerate."""
        if j - i < 2:
            return None
        w, wy, wyy, wt, wtt, wty = self._sums(i, j)
        den = w * wtt - wt * wt
        if den <= 1e-12:
            return None
        slope = (w * wty - wt * wy) / den
        inter = (wy - slope * wt) / w
        return max(0.0, wyy - inter * wy - slope * wty), slope, inter

    def bic(self, sse, kpar):
        n = self.n
        if n <= 0:
            return float("inf")
        sse = max(sse, 1e-12)
        return n * math.log(sse / n) + kpar * math.log(max(n, 2))


def _fit_models(f):
    """Fit every shape model; return a dict of {name: (sse, bic, info)}."""
    b = f.n
    out = {}
    sse0 = f.const_sse(0, b)
    out["const"] = (sse0, f.bic(sse0, 1), None)
    if b < 4:
        return out
    # one step: constant before k, constant after k
    best = None
    for k in range(2, b - 1):
        s = f.const_sse(0, k) + f.const_sse(k, b)
        if best is None or s < best[0]:
            best = (s, k)
    if best is not None:
        s, k = best
        out["step"] = (
            s,
            f.bic(s, 3),
            {"k": k, "pre": f.const_mean(0, k), "post": f.const_mean(k, b)},
        )
    # flat then linear ramp
    best = None
    for k in range(2, b - 1):
        r = f.lin_sse(k, b)
        if r is None:
            continue
        s_lin, slope, _inter = r
        if slope <= 0:
            continue
        s = f.const_sse(0, k) + s_lin
        if best is None or s < best[0]:
            best = (s, k, slope)
    if best is not None:
        s, k, slope = best
        out["ramp"] = (
            s,
            f.bic(s, 3),
            {"k": k, "pre": f.const_mean(0, k), "slope": slope},
        )
    # two rising steps and spike / dip: O(B^2) with O(1) segment fits
    best2 = None
    best_spike = None
    best_dip = None
    for k1 in range(2, b - 2):
        m1 = f.const_mean(0, k1)
        for k2 in range(k1 + 2, b):
            if b - k2 < 2:
                continue
            m2 = f.const_mean(k1, k2)
            m3 = f.const_mean(k2, b)
            s = (
                f.const_sse(0, k1)
                + f.const_sse(k1, k2)
                + f.const_sse(k2, b)
            )
            if m2 - m1 >= 0.05 and m3 - m2 >= MIN_EXCURSION:
                if best2 is None or s < best2[0]:
                    best2 = (s, k1, k2, m1, m2, m3)
            if m2 - m1 >= MIN_EXCURSION:
                if abs(m3 - m1) <= max(0.06, 0.5 * (m2 - m1)):
                    if best_spike is None or s < best_spike[0]:
                        best_spike = (s, k1, k2, m1, m2, m3)
            if m1 - m2 >= MIN_EXCURSION:
                if abs(m3 - m1) <= max(0.06, 0.5 * (m1 - m2)):
                    if best_dip is None or s < best_dip[0]:
                        best_dip = (s, k1, k2, m1, m2, m3)
    if best2 is not None:
        s, k1, k2, m1, m2, m3 = best2
        out["twostep"] = (
            s,
            f.bic(s, 5),
            {"k1": k1, "k2": k2, "m1": m1, "m2": m2, "m3": m3},
        )
    if best_spike is not None:
        s, k1, k2, m1, m2, m3 = best_spike
        out["spike"] = (
            s,
            f.bic(s, 5),
            {"k1": k1, "k2": k2, "m1": m1, "m2": m2, "m3": m3},
        )
    if best_dip is not None:
        s, k1, k2, m1, m2, m3 = best_dip
        out["dip"] = (
            s,
            f.bic(s, 5),
            {"k1": k1, "k2": k2, "m1": m1, "m2": m2, "m3": m3},
        )
    return out


# -------------------------------------------------------------- onset refine

def _snap_onset(ta, t):
    """Midpoint of the two active readings bracketing time t (the oracle's
    onset convention)."""
    for i in range(len(ta)):
        if ta[i] >= t:
            return 0.5 * (ta[i - 1] + ta[i]) if i > 0 else ta[0]
    return ta[-1]


def _refine_onset(ta, ya, approx_t, pre_level, rise):
    """First active reading near approx_t whose centred 5-reading median
    crosses pre_level by a noise-aware margin; onset is the midpoint of the
    two readings bracketing that departure. Falls back to approx_t.

    The margin clears twice the noise of the smoothed medians before the
    change (at least 0.03 dex), so a slow ramp is caught early instead of
    only once it has accumulated a large rise, while pre-change noise does
    not trigger a crossing on its own."""
    n = len(ta)
    if n == 0:
        return None
    # centred 5-reading medians
    sm = []
    for i in range(n):
        lo = max(0, i - 2)
        hi = min(n, i + 3)
        sm.append(_median(ya[lo:hi]))
    pre_sm = [sm[i] for i in range(n) if ta[i] < approx_t]
    if len(pre_sm) >= 3:
        sigma = _mad_sigma(pre_sm, _median(pre_sm))
    else:
        sigma = 0.0
    thr = pre_level + max(2.0 * sigma, 0.03)
    if thr >= pre_level + rise:
        thr = pre_level + 0.5 * rise
    span = ta[-1] - ta[0]
    win = max(7.0, 0.10 * span)
    lo_t = approx_t - win
    hi_t = approx_t + win

    def _sustained(i, thr):
        """True if the smoothed medians stay above the threshold for the
        3 days after reading i. A single noise excursion of the median lasts
        a reading or two; a genuine change stays up. With dense sampling
        the first bare crossing would otherwise be a noise spike hundreds
        of readings before the real change."""
        cnt = 0
        tot = 0
        j = i
        while j < n and ta[j] <= ta[i] + 3.0:
            tot += 1
            if sm[j] > thr:
                cnt += 1
            j += 1
        if tot < 3:
            return True
        return cnt >= 0.6 * tot

    for i in range(n):
        if ta[i] < lo_t:
            continue
        if ta[i] > hi_t:
            break
        if sm[i] > thr and _sustained(i, thr):
            if i == 0:
                return ta[0]
            return 0.5 * (ta[i - 1] + ta[i])
    # fall back: midpoint of the readings bracketing approx_t
    for i in range(n):
        if ta[i] >= approx_t:
            if i == 0:
                return ta[0]
            return 0.5 * (ta[i - 1] + ta[i])
    return ta[-1]


# ------------------------------------------------------------------ classify

def classify(t, v):
    """Return (label, onset_time or None)."""
    n = len(t)
    if n < 4:
        return ("insufficient_data", None)
    y = [math.log10(x) for x in v]
    active = _floor_split(t, y)
    act_set = {i for i in range(n) if active[i]}
    # Glitches during active periods still count as active readings for the
    # sufficiency rules: isolated low singletons flanked by active readings.
    count_idx = sorted(act_set)
    for i in range(n):
        if not active[i] and (i - 1) in act_set and (i + 1) in act_set:
            count_idx.append(i)
    count_idx.sort()
    if len(count_idx) < 15:
        return ("insufficient_data", None)
    if t[count_idx[-1]] - t[count_idx[0]] < 14.0:
        return ("insufficient_data", None)

    ta = [t[i] for i in range(n) if active[i]]
    ya = [y[i] for i in range(n) if active[i]]
    tb, cb, wb, ranges = _bins(ta, ya)
    b = len(tb)
    if b < 4:
        return ("insufficient_data", None)

    f = _Fitter(tb, cb, wb)
    models = _fit_models(f)
    sse0, bic0, _ = models["const"]
    # best non-constant model by BIC
    best_name = None
    best_bic = None
    for name in ("step", "ramp", "twostep", "spike", "dip"):
        if name in models and (best_bic is None or models[name][1] < best_bic):
            best_name = name
            best_bic = models[name][1]
    if best_name is None or bic0 - best_bic < MIN_D_BIC:
        return ("no_change", None)
    # Prefer the simpler step model unless the extra structure is clearly
    # supported: a two-stage rise needs a real second step on a real plateau,
    # and a spike needs to beat the step model by a clear margin.
    if best_name == "twostep":
        info2 = models["twostep"][2]
        plateau = tb[info2["k2"] - 1] - tb[info2["k1"]]
        if (
            "step" not in models
            or models["step"][1] - best_bic < 5.0
            or info2["k2"] - info2["k1"] < 3
            or plateau < 5.0
        ):
            best_name = "step"
            best_bic = models["step"][1]
    if best_name == "spike":
        if "step" not in models or models["step"][1] - best_bic < 5.0:
            best_name = "step"
            best_bic = models["step"][1]

    info = models[best_name][2]
    early_n = max(2, b // 5)
    early_level = _median(cb[:early_n])
    line_x_t = None
    if best_name == "step":
        rise = info["post"] - info["pre"]
        if rise <= 0:
            return ("no_change", None)
        k = info["k"]
        # excursion: highest post-change bin above the pre-change level
        excursion = max(cb[k:]) - info["pre"]
        if excursion < MIN_EXCURSION:
            return ("no_change", None)
        approx_t = tb[k]
        pre_level = info["pre"]
    elif best_name == "ramp":
        pre_level = info["pre"]
        slope = info["slope"]
        k = info["k"]
        post_rise = slope * (tb[-1] - tb[k])
        excursion = max(cb[k:]) - pre_level
        if excursion < MIN_EXCURSION:
            return ("no_change", None)
        if post_rise < MIN_EXCURSION:
            # A "ramp" that barely climbs is a step, not a rise.
            if "step" in models:
                info = models["step"][2]
                k = info["k"]
                rise = info["post"] - info["pre"]
                if rise <= 0:
                    return ("no_change", None)
                approx_t = tb[k]
                pre_level = info["pre"]
                best_name = "step"
            else:
                approx_t = tb[k]
                rise = excursion
        else:
            approx_t = tb[k]
            rise = excursion
        # Onset for a ramp: the line through the post-change bins meets the
        # pre-change level at the onset when the rise is gradual. Use it only
        # when the visible departure (the threshold crossing, decided below)
        # agrees with the fitted breakpoint; if the crossing is much later,
        # the breakpoint was dragged early by pre-onset noise and the crossing
        # marks the real departure.
        post = f.lin_sse(k, b)
        if post is not None:
            _s, slope, inter = post
            if slope > 0:
                t_x = (pre_level - inter) / slope
                if t[0] <= t_x <= tb[k] + 5.0:
                    line_x_t = t_x
    elif best_name == "twostep":
        rise = info["m3"] - info["m1"]
        excursion = rise
        if excursion < MIN_EXCURSION:
            return ("no_change", None)
        k = info["k1"]
        approx_t = tb[k]
        pre_level = info["m1"]
    elif best_name == "spike":
        rise = info["m2"] - info["m1"]
        excursion = rise
        if excursion < MIN_EXCURSION:
            return ("no_change", None)
        # multi-reading, multi-day elevation required; otherwise it is a
        # restart transient, not a spike. Measure the span on the readings
        # in the elevated bins, not on the bin medians.
        k1, k2 = info["k1"], info["k2"]
        lo_i, _hi = ranges[k1]
        _lo, hi_i = ranges[k2 - 1]
        elev_days = ta[hi_i - 1] - ta[lo_i]
        elev_readings = sum(wb[k1:k2])
        if elev_days < MIN_SPIKE_DAYS or elev_readings < MIN_SPIKE_READINGS:
            return ("no_change", None)
        k = k1
        approx_t = tb[k]
        pre_level = info["m1"]
    else:  # dip: a drop and return is not a change label
        return ("no_change", None)

    # Map the winning shape to a label, checking whether a step keeps rising.
    if best_name == "step":
        k = info["k"]
        post = f.lin_sse(k, b)
        label = "step_stable"
        if post is not None:
            _s, slope, _i = post
            post_rise = slope * (tb[-1] - tb[k])
            if slope > 0 and post_rise >= MIN_EXCURSION:
                label = "sustained_rise"
    elif best_name in ("ramp", "twostep"):
        label = "sustained_rise"
    elif best_name == "spike":
        label = "spike_recovery"
    else:
        label = "step_stable"

    # Onset refinement at reading level.
    t_thr = _refine_onset(ta, ya, approx_t, pre_level, rise)
    if (
        best_name == "ramp"
        and line_x_t is not None
        and t_thr is not None
        and abs(t_thr - approx_t) <= 3.0
    ):
        onset = _snap_onset(ta, line_x_t)
    else:
        onset = t_thr
    if onset is None:
        onset = approx_t
    onset = min(max(onset, t[0]), t[-1])

    # Confirmation rules on the raw active readings.
    pre_idx = [i for i in range(len(ta)) if ta[i] < onset]
    post_idx = [i for i in range(len(ta)) if ta[i] >= onset]
    if len(pre_idx) < 6:
        return ("no_change", None)
    if len(pre_idx) >= 2 and ta[pre_idx[-1]] - ta[pre_idx[0]] < 10.0:
        return ("no_change", None)
    if len(post_idx) < 7:
        # A departure with almost no post-onset readings: if the tail stays
        # elevated it is an unconfirmed late change, else a transient.
        tail_level = _median([ya[j] for j in post_idx]) if post_idx else pre_level
        if post_idx and tail_level > pre_level + 0.5 * rise:
            return ("insufficient_data", None)
        return ("no_change", None)
    if len(post_idx) >= 2 and ta[post_idx[-1]] - ta[post_idx[0]] < 14.0:
        tail_level = _median([ya[j] for j in post_idx])
        if tail_level > pre_level + 0.5 * rise:
            return ("insufficient_data", None)
        return ("no_change", None)

    return (label, round(float(onset), 4))


# ---------------------------------------------------------------------- main

def _process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    try:
        label, onset = classify(t, v)
    except Exception:
        label, onset = ("no_change", None)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            label, onset = ("no_change", None)
    else:
        onset = None
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset},
                            separators=(",", ":")) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        try:
            _process(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
        except Exception as exc:  # never crash the whole run on one case
            sys.stderr.write("case %s failed: %s\n" % (stem, exc))
            try:
                with open(os.path.join(out_dir, stem + ".out"),
                          "w", encoding="utf-8") as fh:
                    fh.write('{"label":"no_change","onset_time":null}\n')
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
