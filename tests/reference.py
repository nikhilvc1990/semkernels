# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Slow, obviously-correct reference implementations used by the tests."""
from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict


def ssk_feature_map(s, n, lam):
    """phi_u(s) = sum_{i: s[i] = u} lam^{l(i)}, l(i) = i_n - i_1 + 1."""
    phi = defaultdict(float)
    for idx in itertools.combinations(range(len(s)), n):
        u = tuple(s[i] for i in idx)
        phi[u] += lam ** (idx[-1] - idx[0] + 1)
    return phi


def ssk_bruteforce(s, t, n, lam):
    a = ssk_feature_map(s, n, lam)
    b = ssk_feature_map(t, n, lam)
    return sum(v * b[u] for u, v in a.items() if u in b)


def ssk_harry(x, y, length, lam):
    """Line-by-line port of Harry's src/measures/kern_subsequence.c."""
    if len(x) == 0 and len(y) == 0:
        return 1.0
    if len(x) == 0 or len(y) == 0:
        return 0.0
    X, Y = len(x), len(y)
    dps = [[lam * lam if x[i] == y[j] else 0.0 for j in range(Y)] for i in range(X)]
    dp = [[0.0] * (Y + 1) for _ in range(X + 1)]
    kern = [0.0] * length
    for l in range(length):
        kern[l] = 0.0
        for i in range(X):
            for j in range(Y):
                dp[i + 1][j + 1] = (dps[i][j] + lam * dp[i][j + 1] + lam * dp[i + 1][j]
                                    - lam * lam * dp[i][j])
                if x[i] == y[j]:
                    kern[l] += dps[i][j]
                    dps[i][j] = lam * lam * dp[i][j]
    return kern[length - 1]


def spectrum_bruteforce(s, t, n):
    a = Counter(tuple(s[i:i + n]) for i in range(len(s) - n + 1))
    b = Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))
    return float(sum(v * b[u] for u, v in a.items()))


def wdk_bruteforce(x, y, degree, shift=0, shift_weighting="uniform"):
    """Textbook definition: sum_s delta_s sum_k beta_k sum_i [x[i:i+k] == y[i+s:i+s+k]],
    positions restricted to the overlapping (compared) region."""
    beta = [0.0] + [2.0 * (degree - k + 1) / (degree * (degree + 1)) for k in range(1, degree + 1)]
    total = 0.0
    for s in range(-shift, shift + 1):
        delta = 1 / (2 * (abs(s) + 1)) if shift_weighting == "inverse" and s else 1.0
        if s <= 0:
            L, xs, ys = max(min(len(x), len(y) + s), 0), 0, -s
        else:
            L, xs, ys = max(min(len(x) - s, len(y)), 0), s, 0
        for k in range(1, degree + 1):
            for i in range(L - k + 1):
                if list(x[xs + i:xs + i + k]) == list(y[ys + i:ys + i + k]):
                    total += delta * beta[k]
    return total


def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[-1]


def normalize(k, kxx, kyy):
    return k / math.sqrt(kxx * kyy) if kxx > 0 and kyy > 0 else 0.0
