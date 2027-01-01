"""Generic DSP utilities — interpolation, resampling, smoothing, bandpass.

The functions here are modality-agnostic (ECG, EEG, ABP, PPG, NIRS all
use them). Higher-level modality libraries (openecg, openeeg, openvital)
import from here rather than re-implementing.
"""
from __future__ import annotations

import math
from math import factorial

import numpy as np

from opendsp.iir import butter, filtfilt


# -- NaN-aware utilities -----------------------------------------------------

def interp_undefined(a):
    """Linear interpolation of NaN samples in a 1-D signal.

    Accepts numpy arrays or Python lists (with ``None`` treated as NaN).
    Returns a numpy array. If all samples are NaN, the input is returned
    unchanged.
    """
    if not isinstance(a, np.ndarray):
        a = [x if x is not None else np.nan for x in a]
        a = np.array(a)
    valid_mask = ~np.isnan(a)
    if not np.any(valid_mask):
        return a
    return np.interp(np.arange(len(a)), np.arange(len(a))[valid_mask], a[valid_mask])


def find_nearest(a, value):
    """Find the nearest value in a *sorted* numpy array.

    >>> find_nearest([10, 20, 30, 40, 50], 21)
    20
    >>> find_nearest([10, 20, 30, 40, 50], 27)
    30
    """
    idx = np.searchsorted(a, value)
    if idx > 0 and (idx == len(a) or math.fabs(value - a[idx - 1]) < math.fabs(value - a[idx])):
        return a[idx - 1]
    return a[idx]


# -- Smoothing ---------------------------------------------------------------

def _uniform_filter1d(x, N):
    """Centered N-sample boxcar — scipy.ndimage.uniform_filter1d substitute."""
    if N <= 1:
        return np.asarray(x, dtype=np.float64)
    return np.convolve(x, np.ones(int(N)) / float(N), mode="same")


def moving_average(x, N):
    """Centered N-sample moving average with edge padding.

    Pads ``N//2`` samples on the left and ``N - 1 - N//2`` on the right
    (edge mode), then averages every full window of N samples, which gives
    the original length back. Equivalent to
    ``scipy.ndimage.uniform_filter1d`` with mode='nearest'.
    """
    x = np.asarray(x, dtype=np.float64)
    x = np.pad(x, (N // 2, N - 1 - N // 2), mode="edge")
    return np.convolve(x, np.ones(N) / N, mode="valid")


def savitzky_golay(y, window_size: int, order: int, deriv: int = 0, rate: float = 1.0):
    """Savitzky-Golay smoothing / differentiating filter.

    Args:
        y: input signal (1-D).
        window_size: odd window length.
        order: polynomial order (< window_size − 1).
        deriv: derivative order to extract (0 = smoothed value).
        rate: sampling rate, used to scale the deriv coefficients.

    Reference: http://scipy.github.io/old-wiki/pages/Cookbook/SavitzkyGolay
    """
    try:
        window_size = np.abs(int(window_size))
        order = np.abs(int(order))
    except ValueError as e:
        raise ValueError("window_size and order have to be of type int") from e

    if window_size % 2 != 1 or window_size < 1:
        raise TypeError("window_size must be a positive odd number")
    if window_size < order + 2:
        raise TypeError("window_size is too small for the polynomial order")

    order_range = range(order + 1)
    half_window = (window_size - 1) // 2
    b = np.asarray(
        [[k ** i for i in order_range] for k in range(-half_window, half_window + 1)],
        dtype=np.float64,
    )
    m = np.linalg.pinv(b)[deriv] * (rate ** deriv) * factorial(deriv)
    firstvals = y[0] - np.abs(y[1:half_window + 1][::-1] - y[0])
    lastvals = y[-1] + np.abs(y[-half_window - 1:-1][::-1] - y[-1])
    y_padded = np.concatenate((firstvals, y, lastvals))
    return np.convolve(m[::-1], y_padded, mode="valid")


# -- Bandpass convenience ----------------------------------------------------

def band_pass(data, srate, fl, fh, order: int = 5):
    """Zero-phase Butterworth bandpass filter.

    Convenience wrapper around ``butter`` + ``filtfilt``. If ``fl > fh``,
    the arguments are swapped (so callers can be sloppy about order).
    """
    if fl > fh:
        return band_pass(data, srate, fh, fl, order=order)
    nyq = 0.5 * srate
    b, a = butter(order, [fl / nyq, fh / nyq], btype="band")
    return filtfilt(b, a, data)


def remove_baseline_wander(
    sig: np.ndarray, fs: float, cutoff_hz: float = 0.5, order: int = 4
) -> np.ndarray:
    """Zero-phase Butterworth high-pass to suppress baseline wander.

    cutoff_hz=0.5 Hz preserves P (~5-10 Hz) and T (~1-5 Hz) energy while
    removing electrode/respiration drift (<0.5 Hz). order=4 + filtfilt =
    effective 8th-order zero-phase response. Matches AHA ECG monitoring
    convention. The output has zero DC.

    Edge handling: filtfilt's reflect-pad keeps boundary samples free of
    transient ringing — safe to apply per-window.
    """
    nyq = 0.5 * float(fs)
    b, a = butter(order, cutoff_hz / nyq, btype="high")
    return filtfilt(b, a, sig)


# -- Resampling --------------------------------------------------------------

def resample(data, dest_len: int, avg: bool = False):
    """Resample a 1-D signal to a target length.

    Args:
        data: input signal.
        dest_len: target sample count.
        avg: if True, downsample by averaging each output bin's source range.
            Slightly slower than nearest-sample but reduces aliasing.

    Upsampling always uses linear interpolation.
    """
    if dest_len == 0:
        return []

    src_len = len(data)
    if src_len == 0:
        return np.zeros(dest_len)
    if dest_len == 1:
        return np.array([float(np.mean(data))]) if avg else np.array([data[0]])
    if src_len == 1:
        return np.full(dest_len, data[0])

    if not isinstance(data, np.ndarray):
        data = np.array(data)
    if src_len == dest_len:
        return np.copy(data)

    if src_len < dest_len:  # upsample → linear interpolate
        ret = []
        for x in range(dest_len):
            srcx = x / (dest_len - 1) * (src_len - 1)
            srcx1 = math.floor(srcx)
            srcx2 = math.ceil(srcx)
            factor_ = srcx - srcx1
            ret.append(data[srcx1] * (1 - factor_) + data[srcx2] * factor_)
        return np.array(ret)

    if avg:
        ret = []
        for x in range(dest_len):
            src_from = int(x * src_len / dest_len)
            src_to = int((x + 1) * src_len / dest_len)
            ret.append(float(np.mean(data[src_from:src_to])))
        return np.array(ret)

    ret = []
    for x in range(dest_len):
        srcx = int(x * src_len / dest_len)
        ret.append(data[srcx])
    return np.array(ret)


def resample_hz(data, srate_from, srate_to, avg: bool = False):
    """Resample from ``srate_from`` Hz to ``srate_to`` Hz."""
    dest_len = int(math.ceil(len(data) / srate_from * srate_to))
    return resample(data, dest_len, avg)


# -- Amplitude normalization -------------------------------------------------

def rank_normalize(sig: np.ndarray, lo: float = -1.0, hi: float = 1.0) -> np.ndarray:
    """Per-window rank-based normalization (amplitude-invariant).

    Replaces each sample value with its (ties=average) rank within the
    window, rescaled to ``[lo, hi]`` uniformly. Monotonic-preserving —
    boundary transitions in the original signal map to rank-level shifts
    of the same sign — but invariant to the per-window amplitude that
    breaks z-norm on extreme cases (e.g. R-spikes with z-score > +5 force
    P/T/baseline to collapse near zero after z-norm).

    Numpy-only implementation: matches ``scipy.stats.rankdata(method=
    "average")`` bit-for-bit on the no-NaN inputs biosignal pipelines feed
    in. Ties get the mean of the ranks they span.

    Returns float32 of the same shape.
    """
    arr = np.asarray(sig, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr.astype(np.float32)
    sorter = np.argsort(arr, kind="stable")
    inv = np.empty(n, dtype=np.intp)
    inv[sorter] = np.arange(n)
    sorted_arr = arr[sorter]
    obs = np.concatenate([[True], sorted_arr[1:] != sorted_arr[:-1]])
    dense = obs.cumsum()[inv]
    count = np.concatenate([np.nonzero(obs)[0], [n]])
    one_based_avg = 0.5 * (count[dense] + count[dense - 1] + 1)
    denom = max(n - 1, 1)
    zero_based = one_based_avg - 1.0
    return ((zero_based / denom) * (hi - lo) + lo).astype(np.float32)


__all__ = [
    "interp_undefined", "find_nearest",
    "moving_average", "savitzky_golay",
    "band_pass", "remove_baseline_wander",
    "resample", "resample_hz",
    "rank_normalize",
]
