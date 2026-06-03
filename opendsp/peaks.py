"""Peak detection — scipy.signal.find_peaks subset.

Local-maxima detection with optional height/distance/prominence/width
filters. Matches scipy's convention (strict-left, non-strict-right
local maxima) and uses Wim Spalt's two-sided prominence walk.
"""
from __future__ import annotations

import numpy as np


def _local_maxima(x: np.ndarray) -> np.ndarray:
    """Strict-left, non-strict-right local maxima (matches scipy's convention).

    A peak at i satisfies x[i-1] < x[i] >= x[i+1]; for plateaus the peak
    is recorded at the left edge (the rising sample). Returns sample
    indices as int64.
    """
    if x.size < 3:
        return np.empty(0, dtype=np.int64)
    n = x.size
    peaks = []
    i = 1
    while i < n - 1:
        if x[i] > x[i - 1]:
            j = i
            while j < n - 1 and x[j] == x[j + 1]:
                j += 1
            if j < n and x[j] > x[j + 1] if j + 1 < n else False:
                peaks.append(i)
            elif j < n - 1 and x[j] > x[j + 1]:
                peaks.append(i)
            i = j + 1
        else:
            i += 1
    return np.asarray(peaks, dtype=np.int64)


def _peak_prominences(x: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    """Vertical prominence of each peak (Wim Spalt's two-sided walk).

    For each peak i: walk left until you find a sample greater than x[i]
    (or hit the start) — left base = min along that walk. Same to the
    right. Prominence = x[i] − max(left_base, right_base).
    """
    proms = np.empty(peaks.size, dtype=np.float64)
    n = x.size
    for idx, p in enumerate(peaks):
        peak_h = x[p]
        i = p
        left_min = peak_h
        while i > 0:
            i -= 1
            if x[i] > peak_h:
                break
            if x[i] < left_min:
                left_min = x[i]
        i = p
        right_min = peak_h
        while i < n - 1:
            i += 1
            if x[i] > peak_h:
                break
            if x[i] < right_min:
                right_min = x[i]
        proms[idx] = peak_h - max(left_min, right_min)
    return proms


def _peak_widths(x, peaks, proms, rel_height: float = 0.5):
    """Width of each peak at ``rel_height`` of its prominence below
    the peak top. Linear interpolation between integer samples gives
    sub-sample crossings (ips = "interpolated position").
    """
    widths = np.empty(peaks.size, dtype=np.float64)
    n = x.size
    for idx, p in enumerate(peaks):
        height_line = x[p] - rel_height * proms[idx]
        i = p
        while i > 0 and x[i] > height_line:
            i -= 1
        if x[i] <= height_line and i + 1 <= p:
            x0, x1 = x[i], x[i + 1]
            left_ips = i + (height_line - x0) / (x1 - x0) if x1 != x0 else float(i)
        else:
            left_ips = float(i)
        j = p
        while j < n - 1 and x[j] > height_line:
            j += 1
        if x[j] <= height_line and j - 1 >= p:
            x0, x1 = x[j - 1], x[j]
            right_ips = (j - 1) + (height_line - x0) / (x1 - x0) if x1 != x0 else float(j)
        else:
            right_ips = float(j)
        widths[idx] = right_ips - left_ips
    return widths


def find_peaks(
    x,
    height=None,
    distance: int | None = None,
    prominence=None,
    width=None,
):
    """Find local maxima with optional height/distance/width filters and
    prominence calculation. scipy.signal.find_peaks subset.

    Args:
        x: 1-D signal.
        height: scalar minimum or (min, max) tuple — drop peaks outside.
        distance: minimum spacing in samples; greedy from largest peak.
        prominence: scalar min, (min, max), or (None, None) to compute
            without filtering. When set, the second return value's
            ``"prominences"`` key holds the prominence array.
        width: scalar minimum or (min, max) tuple — peak width measured
            at half-prominence (rel_height = 0.5). Setting ``width``
            forces prominence computation.

    Returns: (peaks, properties_dict).
    """
    x = np.asarray(x, dtype=np.float64)
    peaks = _local_maxima(x)
    props: dict[str, np.ndarray] = {}

    if height is not None:
        if np.isscalar(height):
            mask = x[peaks] >= float(height)
        else:
            lo, hi = height
            mask = np.ones(peaks.size, dtype=bool)
            if lo is not None:
                mask &= x[peaks] >= float(lo)
            if hi is not None:
                mask &= x[peaks] <= float(hi)
        peaks = peaks[mask]

    if distance is not None and distance > 1 and peaks.size > 1:
        order = np.argsort(x[peaks])[::-1]
        keep = np.ones(peaks.size, dtype=bool)
        for rank_idx in order:
            if not keep[rank_idx]:
                continue
            p = peaks[rank_idx]
            for j in range(peaks.size):
                if j == rank_idx or not keep[j]:
                    continue
                if abs(int(peaks[j]) - int(p)) < distance:
                    keep[j] = False
        peaks = peaks[keep]

    if prominence is not None or width is not None:
        proms = _peak_prominences(x, peaks)
        props["prominences"] = proms
        if prominence is not None and not (
            isinstance(prominence, tuple) and prominence == (None, None)
        ):
            if np.isscalar(prominence):
                mask = proms >= float(prominence)
            else:
                lo, hi = prominence
                mask = np.ones(proms.size, dtype=bool)
                if lo is not None:
                    mask &= proms >= float(lo)
                if hi is not None:
                    mask &= proms <= float(hi)
            peaks = peaks[mask]
            proms = proms[mask]
            props["prominences"] = proms

    if width is not None:
        widths = _peak_widths(x, peaks, props["prominences"])
        props["widths"] = widths
        if not (isinstance(width, tuple) and width == (None, None)):
            if np.isscalar(width):
                mask = widths >= float(width)
            else:
                lo, hi = width
                mask = np.ones(widths.size, dtype=bool)
                if lo is not None:
                    mask &= widths >= float(lo)
                if hi is not None:
                    mask &= widths <= float(hi)
            peaks = peaks[mask]
            props["widths"] = widths[mask]
            props["prominences"] = props["prominences"][mask]

    return peaks, props


def argrelmax(a, order: int = 1) -> np.ndarray:
    """scipy.signal.argrelmax(a, np.greater_equal, order=order) drop-in.

    Sample indices where a[i] is >= every neighbour within ±order.
    Used by detect-peaks helpers that need the looser ">=" definition
    (scipy's strict greater-than is too strict for plateaus).
    """
    n = len(a)
    if n < 2:
        return np.empty(0, dtype=np.int64)
    is_max = np.ones(n, dtype=bool)
    for k in range(1, int(order) + 1):
        is_max[k:] &= a[k:] >= a[:-k]
        is_max[:-k] &= a[:-k] >= a[k:]
    return np.where(is_max)[0]


__all__ = ["find_peaks", "argrelmax"]
