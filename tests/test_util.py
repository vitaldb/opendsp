"""Generic-utility smoke tests."""
from __future__ import annotations

import numpy as np
import pytest

import opendsp


def test_interp_undefined_fills_nan():
    x = np.array([0.0, np.nan, 2.0, np.nan, 4.0])
    y = opendsp.interp_undefined(x)
    np.testing.assert_allclose(y, [0.0, 1.0, 2.0, 3.0, 4.0])


def test_interp_undefined_accepts_none_list():
    x = [0.0, None, 2.0, None, 4.0]
    y = opendsp.interp_undefined(x)
    np.testing.assert_allclose(y, [0.0, 1.0, 2.0, 3.0, 4.0])


def test_interp_undefined_all_nan():
    x = np.array([np.nan, np.nan, np.nan])
    y = opendsp.interp_undefined(x)
    assert np.all(np.isnan(y))


def test_find_nearest():
    a = np.array([10, 20, 30, 40, 50])
    assert opendsp.find_nearest(a, 21) == 20
    assert opendsp.find_nearest(a, 27) == 30
    assert opendsp.find_nearest(a, 9) == 10
    assert opendsp.find_nearest(a, 51) == 50


def test_moving_average_preserves_length():
    rng = np.random.default_rng(6)
    x = rng.standard_normal(200)
    y = opendsp.moving_average(x, N=10)
    assert len(y) == len(x)


@pytest.mark.parametrize("N", [1, 2, 3, 10, 25])
def test_moving_average_matches_scipy(N):
    ndimage = pytest.importorskip("scipy.ndimage")
    x = np.random.default_rng(6).standard_normal(200)
    y = opendsp.moving_average(x, N)
    np.testing.assert_allclose(
        y, ndimage.uniform_filter1d(x, N, mode="nearest"), atol=1e-12)


def test_savitzky_golay_smooths_noise():
    rng = np.random.default_rng(7)
    t = np.linspace(0, 1, 500)
    clean = np.sin(2 * np.pi * 2 * t)
    noisy = clean + 0.5 * rng.standard_normal(t.size)
    smoothed = opendsp.savitzky_golay(noisy, window_size=51, order=3)
    # Smoothed signal is closer to clean than noisy is.
    assert np.std(smoothed - clean) < np.std(noisy - clean)


def test_band_pass_rejects_outofband_tone():
    fs = 128
    t = np.arange(0, 4.0, 1.0 / fs)
    x_inband = np.sin(2 * np.pi * 10.0 * t)
    x_outofband = np.sin(2 * np.pi * 50.0 * t)
    x = x_inband + x_outofband
    y = opendsp.band_pass(x, srate=fs, fl=5.0, fh=15.0, order=4)
    # 50 Hz should be > 30 dB attenuated; reconstructed should match in-band.
    err = np.std(y[64:-64] - x_inband[64:-64])
    assert err < 0.1


def test_resample_hz_length():
    x = np.arange(1000, dtype=float)
    y = opendsp.resample_hz(x, srate_from=500, srate_to=128)
    assert len(y) == int(np.ceil(1000 / 500 * 128))


def test_resample_upsample_linear():
    x = np.array([0.0, 1.0, 2.0])
    y = opendsp.resample(x, dest_len=5)
    np.testing.assert_allclose(y, [0.0, 0.5, 1.0, 1.5, 2.0])


def test_rank_normalize_range_and_monotonic():
    rng = np.random.default_rng(8)
    x = rng.standard_normal(100)
    y = opendsp.rank_normalize(x, lo=-1.0, hi=1.0)
    assert y.min() == pytest.approx(-1.0)
    assert y.max() == pytest.approx(1.0)
    # Rank-preserving: argsort identical.
    np.testing.assert_array_equal(np.argsort(x), np.argsort(y))


def test_remove_baseline_wander_zero_dc():
    rng = np.random.default_rng(9)
    fs = 500
    t = np.arange(0, 4.0, 1.0 / fs)
    x = np.sin(2 * np.pi * 10.0 * t) + 5.0  # 5 V DC offset
    y = opendsp.remove_baseline_wander(x, fs=fs, cutoff_hz=0.5, order=4)
    # DC should be removed (mean ~ 0).
    assert abs(np.mean(y)) < 0.05
