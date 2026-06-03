"""opendsp — numpy-only DSP primitives for biosignal analysis.

A small, focused subset of scipy.signal / PyWavelets that biosignal
pipelines actually use, with optional speed backends (scipy, numba,
torchaudio). Shared DSP layer underneath the open biosignal family
(openvital, openecg, openeeg).
"""
from __future__ import annotations

from opendsp.iir import (
    butter, lfilter, lfilter_zi, filtfilt, lfilter_backend,
)
from opendsp.peaks import find_peaks, argrelmax
from opendsp.wavelets import wavedec, waverec, cwt
from opendsp.util import (
    interp_undefined, find_nearest,
    moving_average, savitzky_golay,
    band_pass, remove_baseline_wander,
    resample, resample_hz,
    rank_normalize,
)

__version__ = "0.1.0"

__all__ = [
    # IIR
    "butter", "lfilter", "lfilter_zi", "filtfilt", "lfilter_backend",
    # Peaks
    "find_peaks", "argrelmax",
    # Wavelets
    "wavedec", "waverec", "cwt",
    # Util
    "interp_undefined", "find_nearest",
    "moving_average", "savitzky_golay",
    "band_pass", "remove_baseline_wander",
    "resample", "resample_hz",
    "rank_normalize",
    "__version__",
]
