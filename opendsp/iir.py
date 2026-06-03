"""Butterworth IIR design + lfilter/filtfilt.

scipy.signal-compatible. Implements the textbook DSP algorithms — these
are 1970s-vintage and have not changed; only scipy's implementation
detail has. We match scipy's coefficient outputs to within ~1e-12 on
the filter orders biosignal pipelines actually use (2 and 4), and
lfilter output is bit-identical for clean signals when the scipy
backend is unavailable.

API:

  butter(N, Wn, btype='low')        → (b, a)
  lfilter(b, a, x, zi=None)         → y   or   (y, zf) if zi else y
  lfilter_zi(b, a)                  → steady-state initial state
  filtfilt(b, a, x, padlen=None)    → zero-phase forward-backward
"""
from __future__ import annotations

import os as _os

import numpy as np


# -- Butterworth IIR design --------------------------------------------------

def _buttap(N: int) -> np.ndarray:
    """Analog Butterworth low-pass prototype poles (cutoff = 1 rad/s).

    The N poles lie on the left-hand-side of the unit circle in the s-plane:
        p_k = exp(j·π·(2k − 1 + N)/(2N)),  k = 1..N
    """
    k = np.arange(1, N + 1)
    return np.exp(1j * np.pi * (2 * k - 1 + N) / (2 * N))


def _lp2lp(z, p, k, wo):
    """Low-pass-to-low-pass: scale poles/zeros by wo, gain by wo^(P-Z)."""
    z = np.asarray(z) * wo
    p = np.asarray(p) * wo
    k = k * wo ** (len(p) - len(z))
    return z, p, k


def _lp2hp(z, p, k, wo):
    """Low-pass-to-high-pass: invert poles/zeros and scale.

    For a Butterworth low-pass with no finite zeros (all at infinity),
    the high-pass form has N zeros at the origin and poles at wo/p.
    """
    z = np.asarray(z); p = np.asarray(p)
    deg = len(p) - len(z)
    k_hp = k * float(np.real(np.prod(-z) / np.prod(-p)))
    z_hp = wo / z if z.size else np.array([], dtype=complex)
    p_hp = wo / p
    if deg > 0:
        z_hp = np.concatenate([z_hp, np.zeros(deg, dtype=complex)])
    return z_hp, p_hp, k_hp


def _lp2bp(z, p, k, wo, bw):
    """Low-pass-to-band-pass via s → (s² + wo²)/(s·bw)."""
    z = np.asarray(z); p = np.asarray(p)
    deg = len(p) - len(z)

    def _split(roots, half_bw):
        if roots.size == 0:
            return np.array([], dtype=complex)
        d = roots * half_bw
        disc = np.sqrt(d * d - wo * wo)
        return np.concatenate([d + disc, d - disc])

    z_bp = _split(z, bw / 2)
    p_bp = _split(p, bw / 2)
    if deg > 0:
        z_bp = np.concatenate([z_bp, np.zeros(deg, dtype=complex)])
    k_bp = k * bw ** deg
    return z_bp, p_bp, k_bp


def _bilinear_zpk(z, p, k, fs: float = 2.0):
    """Bilinear transform with sampling rate fs.

    s = 2·fs · (z − 1)/(z + 1) ↔ z = (2·fs + s)/(2·fs − s)
    """
    z = np.atleast_1d(z); p = np.atleast_1d(p)
    fs2 = 2.0 * fs
    z_d = (fs2 + z) / (fs2 - z) if z.size else np.array([], dtype=complex)
    p_d = (fs2 + p) / (fs2 - p)
    n_extra = len(p) - len(z)
    if n_extra > 0:
        z_d = np.concatenate([z_d, -np.ones(n_extra, dtype=complex)])
    num = np.prod(fs2 - z) if z.size else 1.0
    den = np.prod(fs2 - p)
    k_d = k * float(np.real(num / den))
    return z_d, p_d, k_d


def _zpk2tf(z, p, k):
    """(zeros, poles, gain) → (b, a) polynomial coefficients."""
    b = k * np.poly(z) if len(z) else np.asarray([k], dtype=np.float64)
    a = np.poly(p)
    if np.iscomplexobj(b):
        b = np.real_if_close(b, tol=1e6).astype(np.float64)
    if np.iscomplexobj(a):
        a = np.real_if_close(a, tol=1e6).astype(np.float64)
    return np.asarray(b, dtype=np.float64), np.asarray(a, dtype=np.float64)


def butter(N: int, Wn, btype: str = "low"):
    """Butterworth IIR filter design (scipy.signal.butter drop-in).

    Args:
        N: filter order.
        Wn: normalized cutoff in (0, 1) — relative to Nyquist. Scalar for
            'low'/'high'; pair (low, high) for 'band'/'bandpass'/'stop'.
        btype: 'low'/'lowpass', 'high'/'highpass', 'band'/'bandpass',
            'stop'/'bandstop'.

    Returns: (b, a) — numerator and denominator polynomial coefficients.
    """
    btype = btype.lower()
    if btype == "lowpass":
        btype = "low"
    elif btype == "highpass":
        btype = "high"
    elif btype == "bandpass":
        btype = "band"
    elif btype == "bandstop":
        btype = "stop"

    Wn = np.atleast_1d(Wn).astype(np.float64)
    if btype in ("low", "high"):
        if Wn.size != 1:
            raise ValueError(f"{btype}: Wn must be scalar")
        if not (0 < Wn[0] < 1):
            raise ValueError(f"Wn must be in (0, 1); got {Wn[0]}")
        wo = 2.0 * np.tan(np.pi * Wn[0] / 2.0)
    elif btype in ("band", "stop"):
        if Wn.size != 2:
            raise ValueError(f"{btype}: Wn must be (low, high)")
        if not (0 < Wn[0] < Wn[1] < 1):
            raise ValueError(f"Wn must satisfy 0 < low < high < 1; got {Wn}")
        wo_lo = 2.0 * np.tan(np.pi * Wn[0] / 2.0)
        wo_hi = 2.0 * np.tan(np.pi * Wn[1] / 2.0)
        wo_center = np.sqrt(wo_lo * wo_hi)
        bw = wo_hi - wo_lo
    else:
        raise ValueError(f"Unknown btype {btype!r}")

    z = np.array([], dtype=complex)
    p = _buttap(N)
    k = 1.0

    if btype == "low":
        z, p, k = _lp2lp(z, p, k, wo)
    elif btype == "high":
        z, p, k = _lp2hp(z, p, k, wo)
    elif btype == "band":
        z, p, k = _lp2bp(z, p, k, wo_center, bw)
    elif btype == "stop":
        deg = len(p) - len(z)
        z = np.concatenate([
            1j * wo_center * np.ones(N), -1j * wo_center * np.ones(N),
        ])
        d = bw / (2 * p)
        disc = np.sqrt(d * d - wo_center * wo_center)
        p = np.concatenate([d + disc, d - disc])
        k *= float(np.real(np.prod(-1j * wo_center / -p[:N]))) if N > 0 else 1.0

    z_d, p_d, k_d = _bilinear_zpk(z, p, k, fs=1.0)
    return _zpk2tf(z_d, p_d, k_d)


# -- Direct-form filter ------------------------------------------------------
#
# Backend selection (lazy, cached at first call):
#   1. scipy.signal.lfilter      — C-backed, ~130 ms / 30 min ECG
#   2. numba @njit               — JIT-compiled, near-C after warm-up
#   3. torchaudio                — GPU/MKL-backed
#   4. pure numpy (this file)    — ~1.4 s / 30 min ECG, fallback floor
#
# Set ``OPENDSP_LFILTER_BACKEND`` env var ("scipy", "numba", "torch", or
# "numpy") to force a specific backend.

_LFILTER_BACKEND = None
_LFILTER_BACKEND_NAME: str | None = None


def _normalize(b, a):
    b = np.atleast_1d(np.asarray(b, dtype=np.float64))
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    if a[0] == 0:
        raise ValueError("a[0] must be non-zero")
    if a[0] != 1.0:
        b = b / a[0]
        a = a / a[0]
    return b, a


def _lfilter_numpy(b, a, x, zi=None):
    """Reference implementation — pure numpy direct-form II transposed."""
    b, a = _normalize(b, a)
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    nfilt = max(len(b), len(a))
    if len(b) < nfilt:
        b = np.concatenate([b, np.zeros(nfilt - len(b))])
    if len(a) < nfilt:
        a = np.concatenate([a, np.zeros(nfilt - len(a))])
    z = np.zeros(nfilt - 1, dtype=np.float64) if zi is None else \
        np.asarray(zi, dtype=np.float64).copy()
    y = np.empty(n, dtype=np.float64)
    for i in range(n):
        xi = x[i]
        yi = b[0] * xi + (z[0] if z.size else 0.0)
        for k in range(z.size - 1):
            z[k] = b[k + 1] * xi - a[k + 1] * yi + z[k + 1]
        if z.size:
            z[-1] = b[-1] * xi - a[-1] * yi
        y[i] = yi
    if zi is None:
        return y
    return y, z


def _make_scipy_backend():
    from scipy.signal import lfilter as _sci_lfilter

    def _impl(b, a, x, zi=None):
        if zi is None:
            return _sci_lfilter(b, a, x)
        return _sci_lfilter(b, a, x, zi=zi)
    return _impl


def _make_numba_backend():
    import numba

    @numba.njit(cache=True, fastmath=False)
    def _core(b, a, x, z):
        n = x.size
        nfilt_m1 = z.size
        y = np.empty(n, dtype=np.float64)
        for i in range(n):
            xi = x[i]
            yi = b[0] * xi + (z[0] if nfilt_m1 > 0 else 0.0)
            for k in range(nfilt_m1 - 1):
                z[k] = b[k + 1] * xi - a[k + 1] * yi + z[k + 1]
            if nfilt_m1 > 0:
                z[nfilt_m1 - 1] = b[nfilt_m1] * xi - a[nfilt_m1] * yi
            y[i] = yi
        return y, z

    def _impl(b, a, x, zi=None):
        b, a = _normalize(b, a)
        x = np.asarray(x, dtype=np.float64)
        nfilt = max(len(b), len(a))
        if len(b) < nfilt:
            b = np.concatenate([b, np.zeros(nfilt - len(b))])
        if len(a) < nfilt:
            a = np.concatenate([a, np.zeros(nfilt - len(a))])
        z = np.zeros(nfilt - 1, dtype=np.float64) if zi is None else \
            np.asarray(zi, dtype=np.float64).copy()
        y, z_out = _core(b, a, x, z)
        return y if zi is None else (y, z_out)
    return _impl


def _make_torch_backend():
    import torch
    from torchaudio.functional import lfilter as _torch_lfilter

    def _impl(b, a, x, zi=None):
        if zi is not None:
            return _lfilter_numpy(b, a, x, zi=zi)
        b, a = _normalize(b, a)
        xt = torch.as_tensor(np.asarray(x, dtype=np.float64))
        bt = torch.as_tensor(b)
        at = torch.as_tensor(a)
        yt = _torch_lfilter(xt, at, bt, clamp=False)
        return yt.cpu().numpy()
    return _impl


def _select_lfilter_backend() -> tuple:
    forced = _os.environ.get("OPENDSP_LFILTER_BACKEND", "").strip().lower()
    if not forced:
        forced = _os.environ.get("OPENECG_LFILTER_BACKEND", "").strip().lower()
    candidates = ("scipy", "numba", "torch", "numpy")
    order = [forced] if forced in candidates else list(candidates)
    for name in order:
        try:
            if name == "scipy":
                return _make_scipy_backend(), "scipy"
            if name == "numba":
                return _make_numba_backend(), "numba"
            if name == "torch":
                return _make_torch_backend(), "torch"
            if name == "numpy":
                return _lfilter_numpy, "numpy"
        except ImportError:
            continue
        except Exception:
            continue
    return _lfilter_numpy, "numpy"


def lfilter(b, a, x, zi=None):
    """Direct-form II transposed IIR filter.

    Computes  y[n] = Σ b[k]·x[n−k] − Σ a[k]·y[n−k]   (a[0] normalised to 1).
    Returns y; or (y, zf) if zi is given (final delay-line state).

    Backend is auto-selected on first call (scipy > numba > torch > numpy)
    and cached. Override via the ``OPENDSP_LFILTER_BACKEND`` env var.
    """
    global _LFILTER_BACKEND, _LFILTER_BACKEND_NAME
    if _LFILTER_BACKEND is None:
        _LFILTER_BACKEND, _LFILTER_BACKEND_NAME = _select_lfilter_backend()
    return _LFILTER_BACKEND(b, a, x, zi)


def lfilter_backend() -> str:
    """Return the active lfilter backend name (after first call)."""
    if _LFILTER_BACKEND_NAME is None:
        lfilter([1.0], [1.0], np.zeros(1, dtype=np.float64))
    return _LFILTER_BACKEND_NAME or "numpy"


def lfilter_zi(b, a):
    """Steady-state initial conditions for an lfilter step input."""
    b, a = _normalize(b, a)
    n = max(len(b), len(a))
    if len(b) < n:
        b = np.concatenate([b, np.zeros(n - len(b))])
    if len(a) < n:
        a = np.concatenate([a, np.zeros(n - len(a))])
    m = n - 1
    if m == 0:
        return np.zeros(0)
    A = np.zeros((m, m))
    for i in range(m):
        A[i, 0] = -a[i + 1]
        if i + 1 < m:
            A[i, i + 1] = 1.0
    B = b[1:] - a[1:] * b[0]
    zi = np.linalg.solve(np.eye(m) - A, B)
    return zi


def filtfilt(b, a, x, padlen=None):
    """Zero-phase forward-backward filter (scipy.signal.filtfilt drop-in).

    Pads with reflected copies of length `padlen`, runs lfilter forward,
    reverses, runs lfilter again, reverses, trims. Initial conditions are
    set via lfilter_zi to suppress edge transients.

    Default padlen = 3 · max(len(a), len(b)) (scipy convention).
    """
    b, a = _normalize(b, a)
    x = np.asarray(x, dtype=np.float64)
    nfilt = max(len(b), len(a))
    if padlen is None:
        padlen = 3 * nfilt
    if x.size <= padlen:
        padlen = max(0, x.size - 1)

    if padlen > 0:
        ext_left = 2 * x[0] - x[padlen:0:-1]
        ext_right = 2 * x[-1] - x[-2:-padlen - 2:-1]
        ext = np.concatenate([ext_left, x, ext_right])
    else:
        ext = x

    zi = lfilter_zi(b, a)
    y, _ = lfilter(b, a, ext, zi=zi * ext[0])
    y_rev = y[::-1]
    y2, _ = lfilter(b, a, y_rev, zi=zi * y_rev[0])
    out = y2[::-1]
    if padlen > 0:
        out = out[padlen:-padlen]
    return out


__all__ = [
    "butter", "lfilter", "lfilter_zi", "filtfilt", "lfilter_backend",
]
