"""find_peaks smoke tests + scipy parity (light)."""
from __future__ import annotations

import numpy as np
import pytest

import opendsp


def test_find_peaks_basic():
    x = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0])
    peaks, _ = opendsp.find_peaks(x)
    np.testing.assert_array_equal(peaks, [1, 3, 5])


def test_find_peaks_height_filter():
    x = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0])
    peaks, _ = opendsp.find_peaks(x, height=1.5)
    np.testing.assert_array_equal(peaks, [3, 5])


def test_find_peaks_distance():
    x = np.array([0.0, 1.0, 0.0, 2.0, 0.0, 3.0, 0.0])
    peaks, _ = opendsp.find_peaks(x, distance=3)
    # Greedy from largest (idx 5 height 3 wins over idx 3 height 2; idx 1 also kept).
    assert 5 in peaks
    assert 3 not in peaks  # within distance 3 of idx 5


def test_find_peaks_prominence():
    x = np.array([0.0, 1.0, 0.5, 2.0, 1.5, 3.0, 0.0])
    peaks, props = opendsp.find_peaks(x, prominence=0.0)
    assert "prominences" in props
    # All three peaks have positive prominence.
    assert (props["prominences"] > 0).all()


def test_find_peaks_matches_scipy_simple():
    scipy_signal = pytest.importorskip("scipy.signal")
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.standard_normal(500))
    p1, _ = opendsp.find_peaks(x, height=0.0)
    p2, _ = scipy_signal.find_peaks(x, height=0.0)
    np.testing.assert_array_equal(p1, p2)


def test_argrelmax_plateau():
    x = np.array([0.0, 1.0, 1.0, 1.0, 0.0])
    idx = opendsp.argrelmax(x, order=1)
    # All three plateau samples are >= both neighbours.
    np.testing.assert_array_equal(idx, [1, 2, 3])
