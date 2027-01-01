"""Butterworth / lfilter / filtfilt parity vs scipy.signal."""
from __future__ import annotations

import numpy as np
import pytest

import opendsp


# scipy is only required for parity checks, not for opendsp itself.
scipy_signal = pytest.importorskip("scipy.signal")


@pytest.mark.parametrize("N", [2, 4, 6, 8])
def test_butter_low_matches_scipy(N):
    b1, a1 = opendsp.butter(N, 0.25, btype="low")
    b2, a2 = scipy_signal.butter(N, 0.25, btype="low")
    np.testing.assert_allclose(b1, b2, atol=1e-12)
    np.testing.assert_allclose(a1, a2, atol=1e-12)


@pytest.mark.parametrize("N", [2, 4, 6, 8])
def test_butter_high_matches_scipy(N):
    b1, a1 = opendsp.butter(N, 0.1, btype="high")
    b2, a2 = scipy_signal.butter(N, 0.1, btype="high")
    np.testing.assert_allclose(b1, b2, atol=1e-12)
    np.testing.assert_allclose(a1, a2, atol=1e-12)


@pytest.mark.parametrize("N", [2, 4])
def test_butter_band_matches_scipy(N):
    b1, a1 = opendsp.butter(N, [0.05, 0.4], btype="band")
    b2, a2 = scipy_signal.butter(N, [0.05, 0.4], btype="band")
    np.testing.assert_allclose(b1, b2, atol=1e-10)
    np.testing.assert_allclose(a1, a2, atol=1e-10)


@pytest.mark.parametrize("N", [1, 2, 3, 4])
def test_butter_stop_matches_scipy(N):
    b1, a1 = opendsp.butter(N, [0.1, 0.2], btype="stop")
    b2, a2 = scipy_signal.butter(N, [0.1, 0.2], btype="bandstop")
    np.testing.assert_allclose(b1, b2, atol=1e-10)
    np.testing.assert_allclose(a1, a2, atol=1e-10)


def test_lfilter_matches_scipy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(2048)
    b, a = opendsp.butter(4, 0.1, btype="low")
    y1 = opendsp.lfilter(b, a, x)
    y2 = scipy_signal.lfilter(b, a, x)
    # Tolerance depends on backend: scipy backend is bit-identical;
    # numpy fallback differs by ~1e-12 on this signal length.
    np.testing.assert_allclose(y1, y2, atol=1e-9)


def test_filtfilt_matches_scipy():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(2048)
    b, a = opendsp.butter(4, [0.05, 0.4], btype="band")
    y1 = opendsp.filtfilt(b, a, x)
    y2 = scipy_signal.filtfilt(b, a, x)
    np.testing.assert_allclose(y1, y2, atol=1e-8)


def test_filtfilt_zero_phase_on_sinusoid():
    """Sanity: filtfilt has zero group delay (no phase shift)."""
    fs = 128
    t = np.arange(0, 4.0, 1.0 / fs)
    x = np.sin(2 * np.pi * 5.0 * t)
    b, a = opendsp.butter(4, 10.0 / (fs / 2), btype="low")
    y = opendsp.filtfilt(b, a, x)
    # Peak-aligned within 1 sample (zero phase delay).
    peak_x = int(np.argmax(x[64:192])) + 64
    peak_y = int(np.argmax(y[64:192])) + 64
    assert abs(peak_x - peak_y) <= 1


def test_lfilter_zi_steady_state():
    """lfilter_zi makes a constant input give a constant output from t=0."""
    b, a = opendsp.butter(4, 0.1, btype="low")
    zi = opendsp.lfilter_zi(b, a)
    x = np.ones(100)
    y, _ = opendsp.lfilter(b, a, x, zi=zi * x[0])
    # With proper initial conditions, output should be ~1 throughout.
    np.testing.assert_allclose(y, np.ones(100), atol=1e-10)


def test_butter_rejects_bad_args():
    with pytest.raises(ValueError):
        opendsp.butter(4, 1.5, btype="low")  # Wn out of (0, 1)
    with pytest.raises(ValueError):
        opendsp.butter(4, [0.5, 0.3], btype="band")  # low > high
    with pytest.raises(ValueError):
        opendsp.butter(4, 0.5, btype="zigzag")


def test_lfilter_backend_name():
    """The active backend should be reported and be one of the candidates."""
    name = opendsp.lfilter_backend()
    assert name in ("scipy", "numba", "torch", "numpy")
