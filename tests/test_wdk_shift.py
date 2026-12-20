# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Positive semi-definiteness of the weighted degree kernel with shifts."""
import warnings

import numpy as np
import pytest

from semkernels import TextKernel, compute_kernel, cross_kernel
from semkernels.kernels import may_be_indefinite, wdk_gram

# smallest corpus found on which uniform shift weights give a negative eigenvalue
DOCS = [list("aba"), list("bab"), list("ab")]


def min_eig(K):
    return np.linalg.eigvalsh((K + K.T) / 2).min()


def small_vocab_docs(seed, n=40, vocab=3):
    rng = np.random.default_rng(seed)
    return [[f"w{i}" for i in rng.integers(0, vocab, rng.integers(3, 16))] for _ in range(n)]


def test_uniform_shift_weights_are_indefinite():
    assert min_eig(compute_kernel("wdk", DOCS, degree=1, shift=1)) < -0.4
    assert min_eig(compute_kernel("wdk", DOCS, degree=1, shift=0)) > 0


@pytest.mark.parametrize("shift", [1, 2, 3, 5, 8, 20])
@pytest.mark.parametrize("degree", [1, 3])
def test_inverse_shift_weights_are_psd(degree, shift):
    for docs in [DOCS] + [small_vocab_docs(seed) for seed in range(5)]:
        K = compute_kernel("wdk", docs, degree=degree, shift=shift, shift_weighting="inverse")
        assert min_eig(K) > -1e-9


def test_weighting_has_no_effect_without_shift():
    docs = small_vocab_docs(0)
    assert np.array_equal(compute_kernel("wdk", docs), compute_kernel("wdk", docs, shift_weighting="inverse"))


def test_textkernel_warns_only_for_uniform_shifts():
    with pytest.warns(UserWarning, match="positive semi-definite"):
        TextKernel(preprocess=None, text_kernel="wdk", kernel_params={"shift": 1}).fit(DOCS)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for params in ({}, {"shift": 1, "shift_weighting": "inverse"}):
            TextKernel(preprocess=None, text_kernel="wdk", kernel_params=params).fit(DOCS)
        TextKernel(preprocess=None, text_kernel="wdk", kernel_params={"shift": 1}, psd="clip").fit(DOCS)


def test_may_be_indefinite():
    assert may_be_indefinite("WDK", shift=2)
    assert not may_be_indefinite("wdk")
    assert not may_be_indefinite("wdk", shift=2, shift_weighting="inverse")
    assert may_be_indefinite("dsk") and not may_be_indefinite("ssk")


def test_bad_shift_weighting():
    with pytest.raises(ValueError, match="shift_weighting"):
        wdk_gram(DOCS, shift=1, shift_weighting="linear")
    with pytest.raises(ValueError, match="shift_weighting"):
        cross_kernel("wdk", DOCS, DOCS, shift=1, shift_weighting="linear")
