# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Weighted Degree Kernel (Raetsch & Sonnenburg 2004; Sonnenburg et al. 2007).

    k(x, y) = sum_{s=-S}^{S} delta_s sum_{k=1}^{d} beta_k sum_i [x[i:i+k] == y[i+s:i+s+k]]
    beta_k  = 2 (d - k + 1) / (d (d + 1))

``shift_weighting`` sets delta_s: "uniform" is delta_s = 1, as in Harry, and is
not positive semi-definite in general when S > 0.  "inverse" is delta_0 = 1 and
delta_s = 1 / (2 (|s| + 1)), the weights of the WD kernel with shifts (Raetsch,
Sonnenburg & Schoelkopf 2005), and is positive semi-definite for every S.

Only the first min(|x|, |y|) positions are compared ("the remaining strings
of the longer string are ignored", Section 3.2).  This follows Harry's
``kern_wdegree``: maximal runs of matching positions of length l contribute
the closed-form weight w(l) = sum_k beta_k * max(l - k + 1, 0).
"""
from __future__ import annotations

import time

import numba
import numpy as np
from numba import njit, prange

from .base import encode, normalize_gram

SHIFT_WEIGHTINGS = ("uniform", "inverse")


@njit(cache=True)
def _weight(length, degree):
    if length <= degree:
        return length * (-length * length + 3.0 * degree * length + 3.0 * degree + 1.0) / (
            3.0 * degree * (degree + 1.0))
    return (3.0 * length - degree + 1.0) / 3.0


@njit(cache=True)
def wdk_pair(x, y, degree, shift, inverse=False):
    """Weighted Degree kernel value of two encoded sequences."""
    k = 0.0
    lx = x.shape[0]
    ly = y.shape[0]
    for s in range(-shift, shift + 1):
        delta = 0.5 / (abs(s) + 1) if inverse and s != 0 else 1.0
        if s <= 0:
            L = max(min(lx, ly + s), 0)
            xs = 0
            ys = -s
        else:
            L = max(min(lx - s, ly), 0)
            xs = s
            ys = 0
        start = -1
        for i in range(L):
            if x[xs + i] == y[ys + i]:
                if start == -1:
                    start = i
                continue
            if start == -1:
                continue
            k += delta * _weight(i - start, degree)
            start = -1
        if start != -1:
            k += delta * _weight(L - start, degree)
    return k


@njit(parallel=True, cache=True)
def _wdk_all(data, offsets, degree, shift, inverse, K):
    N = offsets.shape[0] - 1
    for i in prange(N):
        x = data[offsets[i]:offsets[i + 1]]
        for j in range(i, N):
            v = wdk_pair(x, data[offsets[j]:offsets[j + 1]], degree, shift, inverse)
            K[i, j] = v
            K[j, i] = v


def _is_inverse(shift_weighting):
    if shift_weighting not in SHIFT_WEIGHTINGS:
        raise ValueError(f"shift_weighting must be one of {SHIFT_WEIGHTINGS}, got {shift_weighting!r}")
    return shift_weighting == "inverse"


def wdk_gram(docs, degree: int = 3, shift: int = 0, granularity: str = "char",
             normalize: bool = True, verbose: bool = False, label: str = "wdk",
             shift_weighting: str = "uniform"):
    """Weighted Degree kernel Gram matrix at character or token granularity.

    With ``shift > 0``, ``shift_weighting="inverse"`` keeps the kernel positive
    semi-definite; "uniform" (Harry's definition) does not in general."""
    inverse = _is_inverse(shift_weighting)
    data, offsets = encode(docs, granularity)
    N = len(docs)
    K = np.zeros((N, N))
    old = numba.get_parallel_chunksize()
    numba.set_parallel_chunksize(8)
    t0 = time.perf_counter()
    try:
        _wdk_all(data, offsets, int(degree), int(shift), inverse, K)
    finally:
        numba.set_parallel_chunksize(old)
    if normalize:
        normalize_gram(K)
    if verbose:
        print(f"    [{label}] done in {time.perf_counter() - t0:.1f}s", flush=True)
    return K
