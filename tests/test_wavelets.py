"""DWT / IDWT smoke tests."""
from __future__ import annotations

import numpy as np
import pytest

import opendsp


def test_wavedec_returns_correct_structure():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(256)
    coeffs = opendsp.wavedec(x, "db2", level=4)
    # [cA_4, cD_4, cD_3, cD_2, cD_1]
    assert len(coeffs) == 5


def test_waverec_approximates_input():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(256)
    coeffs = opendsp.wavedec(x, "db2", level=3)
    y = opendsp.waverec(coeffs, "db2")
    # Perfect reconstruction within a few samples (mode=symmetric is not
    # bit-perfect at boundaries; check the interior).
    n = min(len(x), len(y))
    interior = slice(8, n - 8)
    np.testing.assert_allclose(y[interior], x[interior], atol=1e-9)


def test_wavedec_matches_pywt():
    pywt = pytest.importorskip("pywt")
    rng = np.random.default_rng(5)
    x = rng.standard_normal(128)
    ours = opendsp.wavedec(x, "db2", level=3)
    theirs = pywt.wavedec(x, "db2", level=3, mode="symmetric")
    assert len(ours) == len(theirs)
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(a, b, atol=1e-12)


def test_cwt_gaus1_step_response():
    """CWT gaus1 on a step: |response| peaks at the step location."""
    x = np.concatenate([np.zeros(400), np.ones(400)])
    coef = opendsp.cwt(x, scales=[8.0], wavelet="gaus1")
    assert coef.shape == (1, 800)
    # Peak |response| should land at/near the step (sample 400).
    peak_idx = int(np.argmax(np.abs(coef[0])))
    assert abs(peak_idx - 400) < 4
    # 50 samples away (~6 scales away), response is much smaller.
    assert abs(coef[0, 350]) < abs(coef[0, peak_idx]) * 0.1
    assert abs(coef[0, 450]) < abs(coef[0, peak_idx]) * 0.1


def test_cwt_rejects_unknown_wavelet():
    with pytest.raises(ValueError):
        opendsp.cwt(np.zeros(64), scales=[4.0], wavelet="db2")
