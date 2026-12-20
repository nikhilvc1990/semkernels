# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Rectangular (train-test) kernel matrices K(X_new, X_train).

Ported from the topicstriker and semantictextkernels train-test PRs.
For every kernel of :data:`semkernels.kernels.KERNELS`,
:func:`cross_kernel` returns the M x N matrix ``K[i, j] = k(new_i, train_j)``
without computing the (M + N) x (M + N) Gram matrix of both sets.  With
``normalize=True`` (the default, as for the Gram functions) the cosine
normalisation uses the self-similarities k(x, x) of the new documents and of
the training documents, so the result equals the corresponding block of the
normalised Gram matrix of the concatenated corpus.

What is "fitted" on the training documents
------------------------------------------
The string kernels themselves learn nothing from data: symbol alphabets and
n-gram vocabularies are only an indexing device, and features that occur in
just one of the two sets contribute nothing to a cross term.  The only
data-dependent statistic is the IDF of the word kernel with
``weighting="tfidf"``: it is estimated on ``docs_train`` alone, and words of a
new document that are not in the training vocabulary are dropped (also from
its self-similarity), as in scikit-learn's ``TfidfVectorizer.transform``.

Topic models, Word2Vec and TF-IDF are fitted on training data only by
:class:`semkernels.TextKernel`, which then calls :func:`cross_kernel`.
"""
from __future__ import annotations

import time

import numba
import numpy as np
from numba import njit, prange

from .base import as_strings, encode, l2_normalize_rows
from .coefficients import COEFFICIENT_NAMES, COEFFICIENTS, _coefficient, check_coefficient_params
from .explicit import char_ngram_features, token_ngram_features, word_features
from .ssk import (
    _check_sparse_memory,
    _grid_matrix,
    _ssk_phi_all,
    choose_backend,
    ssk_dp_pair,
    ssk_sparse_features,
)
from .wdk import _is_inverse, wdk_pair


# ------------------------------------------------------------------ helpers
def normalize_cross(K: np.ndarray, diag_new, diag_train) -> np.ndarray:
    """In-place cosine normalisation of a rectangular kernel matrix.

    Follows :func:`semkernels.kernels.base.normalize_gram`: rows (columns)
    of objects with k(x, x) <= 0 are set to 0.  (The unit self-similarity the
    Gram version assigns to such objects lives on the Gram diagonal, which a
    cross matrix does not have.)
    """
    dn = np.asarray(diag_new, dtype=float)
    dt = np.asarray(diag_train, dtype=float)
    bad_n = ~(dn > 0)
    bad_t = ~(dt > 0)
    K /= np.sqrt(np.where(bad_n, 1.0, dn))[:, None]
    K /= np.sqrt(np.where(bad_t, 1.0, dt))[None, :]
    K[bad_n, :] = 0.0
    K[:, bad_t] = 0.0
    return K


def _row_sq(X) -> np.ndarray:
    return np.asarray(X.multiply(X).sum(axis=1)).ravel()


def _split_cross(X, M):
    """Cross matrix and self-similarities from a joint feature matrix whose
    first M rows are the new documents."""
    Xn, Xt = X[:M], X[M:]
    if hasattr(Xn, "multiply"):  # sparse
        K = (Xn @ Xt.T).toarray().astype(float, copy=False)
        return K, _row_sq(Xn), _row_sq(Xt)
    return Xn @ Xt.T, np.einsum("ij,ij->i", Xn, Xn), np.einsum("ij,ij->i", Xt, Xt)


def _finish(K, dn, dt, normalize, verbose, label, t0):
    if normalize:
        normalize_cross(K, dn, dt)
    if verbose:
        print(f"    [{label}] cross {K.shape[0]}x{K.shape[1]} done in "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
    return K


# ------------------------------------------------------------- explicit maps
def word_cross(docs_new, docs_train, weighting: str = "count", normalize: bool = True,
               verbose: bool = False, label: str = "wk"):
    """Word (bag-of-words) kernel between new and training documents."""
    t0 = time.perf_counter()
    docs_new, docs_train = list(docs_new), list(docs_train)
    if weighting == "tfidf":
        from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

        from .explicit import _identity
        cv = CountVectorizer(analyzer=_identity, lowercase=False, dtype=np.float64)
        tf = TfidfTransformer(norm=None, sublinear_tf=True)
        Xt = tf.fit_transform(cv.fit_transform(docs_train)).tocsr()
        Xn = tf.transform(cv.transform(docs_new)).tocsr()
        K = np.asarray((Xn @ Xt.T).todense(), dtype=float)
        dn, dt = _row_sq(Xn), _row_sq(Xt)
    else:
        X = word_features(docs_new + docs_train, weighting)
        K, dn, dt = _split_cross(X, len(docs_new))
    return _finish(K, dn, dt, normalize, verbose, label, t0)


def spectrum_cross(docs_new, docs_train, n: int = 3, granularity: str = "char",
                   normalize: bool = True, verbose: bool = False, label: str = "sk"):
    """Spectrum / n-gram kernel between new and training documents."""
    t0 = time.perf_counter()
    joint = list(docs_new) + list(docs_train)
    if granularity == "char":
        X = char_ngram_features(joint, n)
    elif granularity == "token":
        X = token_ngram_features(joint, n)
    else:
        raise ValueError(f"granularity must be 'char' or 'token', got {granularity!r}")
    K, dn, dt = _split_cross(X.tocsr(), len(docs_new))
    return _finish(K, dn, dt, normalize, verbose, label, t0)


# ----------------------------------------------------------------------- SSK
@njit(parallel=True, cache=True)
def _ssk_dp_cross(data, offsets, M, n, lam, levels, K, dn, dt):
    """K[l, i, j] = K_{levels[l]}(new_i, train_j); dn, dt self-similarities.
    Documents 0..M-1 of (data, offsets) are the new ones."""
    N = offsets.shape[0] - 1 - M
    total = M * N + M + N
    for p in prange(total):
        out = np.empty(n)
        if p < M * N:
            i = p // N
            j = M + p % N
        else:  # self-similarities: new docs 0..M-1, then training docs M..M+N-1
            i = p - M * N
            j = i
        ssk_dp_pair(data[offsets[i]:offsets[i + 1]], data[offsets[j]:offsets[j + 1]], n, lam, out)
        for li in range(levels.shape[0]):
            v = out[levels[li] - 1]
            if p < M * N:
                K[li, i, j - M] = v
            elif p < M * N + M:
                dn[li, i] = v
            else:
                dt[li, i - M] = v


def ssk_cross(docs_new, docs_train, n: int = 3, lam: float = 0.1, granularity: str = "char",
              normalize: bool = True, lengths=None, backend: str = "auto",
              max_features: int = 300_000, max_feature_bytes: float = 4e9,
              verbose: bool = False, label: str = "ssk"):
    """Cross matrix of the SSK; arguments as :func:`topicstriker.kernels.ssk_gram`
    (a dict {length: K} is returned when ``lengths`` is given)."""
    want = sorted(set(int(x) for x in lengths)) if lengths is not None else [int(n)]
    M = len(docs_new)
    data, offsets = encode(list(docs_new) + list(docs_train), granularity)
    T = offsets.shape[0] - 1
    syms, compact = np.unique(data, return_inverse=True)
    A = int(syms.shape[0]) if syms.shape[0] else 1
    if backend == "auto":
        backend = choose_backend(data, offsets, T, want, lam, granularity, max_features,
                                 max_feature_bytes)
    elif backend == "sparse":
        _check_sparse_memory(data, offsets, want, lam, max_feature_bytes)
    t0 = time.perf_counter()
    out = {}
    if backend == "features":
        compact = compact.astype(np.int64)
        for L in want:
            Phi = np.zeros((T, A ** L))
            old = numba.get_parallel_chunksize()
            numba.set_parallel_chunksize(4)
            try:
                _ssk_phi_all(compact, offsets, A, L, float(lam), Phi)
            finally:
                numba.set_parallel_chunksize(old)
            out[L] = _split_cross(Phi, M)
    elif backend == "sparse":
        for L in want:
            out[L] = _split_cross(ssk_sparse_features(data, offsets, L, lam), M)
    elif backend == "grid":
        for L in want:
            out[L] = _grid_cross(data, offsets, M, L, float(lam))
    elif backend == "dp":
        N = T - M
        levels = np.asarray(want, dtype=np.int64)
        K = np.zeros((len(want), M, N))
        dn = np.zeros((len(want), M))
        dt = np.zeros((len(want), N))
        _ssk_dp_cross(data, offsets, M, max(want), float(lam), levels, K, dn, dt)
        out = {L: (K[k], dn[k], dt[k]) for k, L in enumerate(want)}
    else:
        raise ValueError(f"unknown backend {backend!r}")
    res = {}
    for L in want:
        K, dn, dt = out[L]
        K = np.ascontiguousarray(K, dtype=float)
        res[L] = _finish(K, dn, dt, normalize, False, label, t0)
    if verbose:
        print(f"    [{label}] {backend} cross {M}x{T - M} done in "
              f"{time.perf_counter() - t0:.1f}s", flush=True)
    return res if lengths is not None else res[want[0]]


def _grid_cross(data, offsets, M, L, lam):
    """(K, diag_new, diag_train) with the exact sparse-grid DP (lengths >= 2)."""
    if L < 2:
        raise ValueError("the 'grid' backend needs subsequence length >= 2")
    T = offsets.shape[0] - 1
    N = T - M
    lens = np.diff(offsets)
    maxlen = int(lens.max()) if T else 0
    V = int(data.max()) + 1 if data.size else 1
    powl = lam ** np.arange(max(maxlen, 2) + 2, dtype=np.float64)
    K = np.zeros((M, N))
    if M and N:
        _grid_matrix(data, offsets, np.arange(M, dtype=np.int64), np.arange(M, T, dtype=np.int64),
                     int(L), powl, V, maxlen, K)
    diag = np.zeros(T)
    if T:
        D1 = np.zeros((1, 1))
        for i in range(T):
            if lens[i]:
                idx = np.array([i], dtype=np.int64)
                _grid_matrix(data, offsets, idx, idx, int(L), powl, V, maxlen, D1)
                diag[i] = D1[0, 0]
    # empty documents: k = 0 (unified convention), not Harry's 1
    K[np.ix_(lens[:M] == 0, lens[M:] == 0)] = 0.0
    return K, diag[:M], diag[M:]


# ----------------------------------------------------------------------- WDK
@njit(parallel=True, cache=True)
def _wdk_cross(data, offsets, M, degree, shift, inverse, K, dn, dt):
    N = offsets.shape[0] - 1 - M
    for i in prange(M + N):
        x = data[offsets[i]:offsets[i + 1]]
        if i < M:
            dn[i] = wdk_pair(x, x, degree, shift, inverse)
            for j in range(N):
                K[i, j] = wdk_pair(x, data[offsets[M + j]:offsets[M + j + 1]], degree, shift, inverse)
        else:
            dt[i - M] = wdk_pair(x, x, degree, shift, inverse)


def wdk_cross(docs_new, docs_train, degree: int = 3, shift: int = 0, granularity: str = "char",
              normalize: bool = True, verbose: bool = False, label: str = "wdk",
              shift_weighting: str = "uniform"):
    """Weighted Degree kernel (with optional shift) between new and training documents."""
    inverse = _is_inverse(shift_weighting)
    t0 = time.perf_counter()
    M, N = len(docs_new), len(docs_train)
    data, offsets = encode(list(docs_new) + list(docs_train), granularity)
    K = np.zeros((M, N))
    dn = np.zeros(M)
    dt = np.zeros(N)
    _wdk_cross(data, offsets, M, int(degree), int(shift), inverse, K, dn, dt)
    return _finish(K, dn, dt, normalize, verbose, label, t0)


# ----------------------------------------------------------------------- DSK
def dsk_cross(docs_new, docs_train, dist: str = "levenshtein", type: str = "linear",
              gamma: float = 1.0, degree: float = 1.0, granularity: str = "char",
              normalize: bool = True, verbose: bool = False, label: str = "dsk",
              workers: int = -1):
    """Distance Substitution kernel (Levenshtein) between new and training documents."""
    from rapidfuzz.distance import Levenshtein
    from rapidfuzz.process import cdist

    if dist != "levenshtein":
        raise ValueError("only the Levenshtein distance is implemented")
    if granularity == "char":
        sn, st = as_strings(docs_new), as_strings(docs_train)
    elif granularity == "token":
        sn, st = [list(d) for d in docs_new], [list(d) for d in docs_train]
    else:
        raise ValueError(granularity)
    t0 = time.perf_counter()
    M, N = len(sn), len(st)
    if M and N:
        D = cdist(sn, st, scorer=Levenshtein.distance, dtype=np.int32,
                  workers=workers).astype(np.float64)
    else:
        D = np.zeros((M, N))
    ln = np.array([len(s) for s in sn], dtype=float)
    lt = np.array([len(s) for s in st], dtype=float)
    if type in ("linear", "poly"):
        K = 0.5 * (ln[:, None] ** 2 + lt[None, :] ** 2 - D ** 2)
        dn, dt = ln ** 2, lt ** 2          # d(x, x) = 0
        if type == "poly":
            K = (1.0 + gamma * K) ** degree
            dn = (1.0 + gamma * dn) ** degree
            dt = (1.0 + gamma * dt) ** degree
    elif type == "neg":
        if normalize:
            raise ValueError("l2 normalisation is undefined for the 'neg' substitution "
                             "(k(x,x) = 0); use normalize=False")
        K = -(D ** degree)
        dn, dt = np.zeros(M), np.zeros(N)
    elif type == "rbf":
        K = np.exp(-gamma * D ** 2)
        dn, dt = np.ones(M), np.ones(N)
    else:
        raise ValueError(f"unknown substitution type {type!r}")
    return _finish(K, dn, dt, normalize, verbose, label, t0)


# -------------------------------------------------------------- coefficients
def coefficient_cross(docs_new, docs_train, coefficient: str = "JC", normalize: bool = True,
                      granularity: str = "token") -> np.ndarray:
    """Cross matrix of a set-similarity coefficient (no normalisation needed:
    coefficients have a unit diagonal; ``normalize`` and ``granularity`` are
    accepted as in :func:`coefficient_gram`)."""
    check_coefficient_params(normalize, granularity)
    coefficient = coefficient.upper()
    if coefficient not in COEFFICIENTS:
        raise KeyError(f"unknown coefficient {coefficient!r}; choose from {sorted(COEFFICIENTS)}")
    M, N = len(docs_new), len(docs_train)
    B = word_features(list(docs_new) + list(docs_train), weighting="binary").tocsr()
    Bn, Bt = B[:M], B[M:]
    A = (Bn @ Bt.T).toarray().astype(np.float64) if M and N else np.zeros((M, N))
    out = np.empty((M, N))
    _coefficient(A, np.asarray(Bn.sum(axis=1), dtype=np.float64).ravel(),
                 np.asarray(Bt.sum(axis=1), dtype=np.float64).ravel(),
                 COEFFICIENTS[coefficient], out)
    return out


# ---------------------------------------------------------------- embeddings
def linear_cross(X_new, X_train) -> np.ndarray:
    """``X_new X_train^T`` for dense or sparse matrices."""
    K = X_new @ X_train.T
    if hasattr(K, "toarray"):
        K = K.toarray()
    return np.asarray(K, dtype=np.float64)


def cosine_cross(E_new, E_train) -> np.ndarray:
    """Cosine similarities between the rows of ``E_new`` and ``E_train``
    (zero rows have similarity 0), the cross version of
    :func:`semkernels.kernels.cosine_gram`."""
    import scipy.sparse as sp

    if sp.issparse(E_new) or sp.issparse(E_train):
        from sklearn.preprocessing import normalize
        return linear_cross(normalize(sp.csr_matrix(E_new, dtype=np.float64)),
                            normalize(sp.csr_matrix(E_train, dtype=np.float64)))
    return l2_normalize_rows(E_new) @ l2_normalize_rows(E_train).T


CROSS_KERNELS = {
    "wk": word_cross,
    "ngk": spectrum_cross,
    "sk": spectrum_cross,
    "ssk": ssk_cross,
    "dsk": dsk_cross,
    "wdk": wdk_cross,
}
for _code in COEFFICIENT_NAMES:
    CROSS_KERNELS[_code.lower()] = (lambda c: lambda a, b, **kw: coefficient_cross(a, b, c, **kw))(_code)
