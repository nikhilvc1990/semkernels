# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Text kernels on token sequences.

Every Gram-matrix function takes a list of token lists (pre-processed
documents or topic sequences) and returns a dense N x N matrix.

String kernels (``granularity="char"`` works on ``" ".join(tokens)``, Harry's
"bytes"; ``granularity="token"`` works on word ids, Harry's "tokens"):

  wk    Word Kernel (inner product of word counts, Sally's default embedding)
  sk    Spectrum Kernel (contiguous n-gram counts); ``ngk`` is the same function
  ssk   String Subsequence Kernel (Lodhi et al., 2002)
  wdk   Weighted Degree Kernel (Sonnenburg et al., 2007)
  dsk   Distance Substitution Kernel over the Levenshtein distance

Set-similarity coefficients on token sets: oc, sc, jc, bbc, sdc, ssc, skc.

Embedding kernels take a feature matrix instead: :func:`cosine_gram`,
:func:`linear_gram`.

Every kernel also has a train-test form, :func:`cross_kernel`, returning the
M x N matrix K(new, train) (``cosine_cross`` / ``linear_cross`` for
embeddings).
"""
from __future__ import annotations

import copy
from functools import partial

from .base import clip_spectrum, cosine_gram, l2_normalize_rows, linear_gram, normalize_gram, psd_projector
from .coefficients import COEFFICIENT_NAMES, COEFFICIENTS, coefficient_gram
from .cross import (
    CROSS_KERNELS,
    coefficient_cross,
    cosine_cross,
    dsk_cross,
    linear_cross,
    normalize_cross,
    spectrum_cross,
    ssk_cross,
    wdk_cross,
    word_cross,
)
from .dsk import dsk_gram
from .explicit import (
    char_ngram_features,
    explicit_gram,
    spectrum_gram,
    token_ngram_features,
    word_features,
    word_gram,
)
from .ssk import ssk_gram
from .wdk import wdk_gram

STRING_KERNELS = {
    "wk": ("Word Kernel", word_gram),
    "ngk": ("N-Gram Kernel", spectrum_gram),
    "sk": ("Spectrum Kernel", spectrum_gram),
    "ssk": ("String Subsequence Kernel", ssk_gram),
    "dsk": ("Distance Substitution Kernel", dsk_gram),
    "wdk": ("Weighted Degree Kernel", wdk_gram),
}
KERNELS = dict(STRING_KERNELS)
for _code, _name in COEFFICIENT_NAMES.items():
    KERNELS[_code.lower()] = (_name, partial(coefficient_gram, coefficient=_code))

# Kernels that are not positive semi-definite in general (checked numerically:
# negative eigenvalues on ordinary corpora).  Simpson and second Kulczynski
# divide by min / mean of the set sizes; the distance substitution kernel is
# PSD only for type="rbf" with a negative-definite distance, which the
# Levenshtein distance is not.  Use TextKernel(psd="clip") or clip_spectrum().
# "wdk" depends on its parameters: see may_be_indefinite().
NON_PSD_KERNELS = frozenset({"sc", "skc", "dsk"})

# Kernel parameter presets shared by the papers.
#
# "harry-example": the configuration of Harry's own text-categorisation example
#   (examples/reuters/harry.cfg): word tokens, l2 normalisation, n-gram /
#   subsequence / degree length 2, lambda 0.1, linear Levenshtein DSK.  Used by
#   TopicStriKer (Experiments B/C) and by Semantic Text Kernels.
# "harry-defaults": Harry's built-in defaults: characters, no normalisation,
#   length 3, lambda 0.1, degree 3.
PRESETS = {
    "harry-example": {
        "wk": {"weighting": "count", "normalize": True},
        "sk": {"n": 2, "granularity": "token", "normalize": True},
        "ngk": {"n": 2, "granularity": "token", "normalize": True},
        "ssk": {"n": 2, "lam": 0.1, "granularity": "token", "normalize": True},
        "dsk": {"dist": "levenshtein", "type": "linear", "granularity": "token",
                "normalize": True},
        "wdk": {"degree": 2, "shift": 0, "granularity": "token", "normalize": True},
    },
    "harry-defaults": {
        "wk": {"weighting": "count", "normalize": False},
        "sk": {"n": 3, "granularity": "char", "normalize": False},
        "ngk": {"n": 3, "granularity": "char", "normalize": False},
        "ssk": {"n": 3, "lam": 0.1, "granularity": "char", "normalize": False},
        "dsk": {"dist": "levenshtein", "type": "linear", "granularity": "char",
                "normalize": False},
        "wdk": {"degree": 3, "shift": 0, "granularity": "char", "normalize": False},
    },
}
DEFAULT_PRESET = "harry-example"


def kernel_params(name: str, preset: str | None = DEFAULT_PRESET, **overrides) -> dict:
    """Parameters of kernel ``name`` from ``preset`` with ``overrides`` applied."""
    name = name.lower()
    params = copy.deepcopy(PRESETS[preset].get(name, {})) if preset else {}
    params.update(overrides)
    return params


def may_be_indefinite(name: str, preset: str | None = DEFAULT_PRESET, **params) -> bool:
    """Whether kernel ``name`` with these parameters is not positive semi-definite
    in general: the :data:`NON_PSD_KERNELS`, and ``wdk`` with uniformly weighted shifts."""
    key = name.lower()
    if key == "wdk":
        p = kernel_params(key, preset, **params)
        return p.get("shift", 0) > 0 and p.get("shift_weighting", "uniform") == "uniform"
    return key in NON_PSD_KERNELS


def compute_kernel(name: str, docs, preset: str | None = DEFAULT_PRESET, **params):
    """Gram matrix of kernel ``name`` (see :data:`KERNELS`) on token lists ``docs``.

    Parameters not given are taken from ``preset`` (``None``: function defaults)."""
    key = name.lower()
    if key not in KERNELS:
        raise KeyError(f"unknown kernel {name!r}; choose from {sorted(KERNELS)}")
    return KERNELS[key][1](docs, **kernel_params(key, preset, **params))


def cross_kernel(name: str, docs_new, docs_train, preset: str | None = DEFAULT_PRESET, **params):
    """M x N matrix K(docs_new, docs_train) of kernel ``name``; equal to the
    (new, train) block of :func:`compute_kernel` on the joint corpus (with
    zero, not unit, entries for documents of zero self-similarity)."""
    key = name.lower()
    if key not in CROSS_KERNELS:
        raise KeyError(f"unknown kernel {name!r}; choose from {sorted(CROSS_KERNELS)}")
    return CROSS_KERNELS[key](docs_new, docs_train, **kernel_params(key, preset, **params))


__all__ = ["cross_kernel", "CROSS_KERNELS", "cosine_cross", "linear_cross", "normalize_cross",
           "word_cross", "spectrum_cross", "ssk_cross", "wdk_cross", "dsk_cross",
           "coefficient_cross", "KERNELS", "STRING_KERNELS", "COEFFICIENTS", "COEFFICIENT_NAMES", "PRESETS",
           "DEFAULT_PRESET", "compute_kernel", "kernel_params", "normalize_gram",
           "ssk_gram", "wdk_gram", "dsk_gram", "word_gram", "spectrum_gram", "coefficient_gram",
           "explicit_gram", "word_features", "char_ngram_features", "token_ngram_features",
           "linear_gram", "cosine_gram", "l2_normalize_rows", "clip_spectrum", "psd_projector",
           "NON_PSD_KERNELS", "may_be_indefinite"]
