# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""Train-test kernel matrices K(X_new, X_train) and the inductive estimator
(ported from topicstriker tests/test_cross.py)."""
import math
from collections import Counter

import numpy as np
import pytest
import reference as ref
from test_string_kernels import random_docs

from semkernels import TopicStringKernel
from semkernels.kernels import compute_kernel as _compute_kernel
from semkernels.kernels import cross_kernel as _cross_kernel
from semkernels.topics import GibbsLDA, topic_sequences


# these tests use the kernel functions' own defaults, not a preset
def cross_kernel(name, a, b, **params):
    return _cross_kernel(name, a, b, preset=None, **params)


def compute_kernel(name, docs, **params):
    return _compute_kernel(name, docs, preset=None, **params)


def split_docs(seed, n_new=7, n_train=11, **kw):
    docs = random_docs(n_new + n_train, seed=seed, **kw)
    return docs[:n_new], docs[n_new:]


# brute-force pairwise reference kernels (unnormalised), per granularity
def _seqs(docs, granularity):
    return [" ".join(d) for d in docs] if granularity == "char" else [list(d) for d in docs]


def brute(name, a, b, granularity="char", **p):
    if name == "wk":
        ca, cb = Counter(a), Counter(b)
        return float(sum(v * cb[w] for w, v in ca.items()))
    if name in ("sk", "ngk"):
        return ref.spectrum_bruteforce(a, b, p.get("n", 3))
    if name == "ssk":
        return ref.ssk_bruteforce(a, b, p.get("n", 3), p.get("lam", 0.1))
    if name == "wdk":
        return ref.wdk_bruteforce(a, b, p.get("degree", 3), p.get("shift", 0),
                                  p.get("shift_weighting", "uniform"))
    if name == "dsk":
        d = ref.levenshtein(a, b)
        lin = 0.5 * (len(a) ** 2 + len(b) ** 2 - d ** 2)
        t = p.get("type", "linear")
        if t == "linear":
            return lin
        if t == "poly":
            return (1 + p.get("gamma", 1.0) * lin) ** p.get("degree", 1.0)
        if t == "rbf":
            return math.exp(-p.get("gamma", 1.0) * d ** 2)
    raise KeyError(name)


def brute_cross(name, new, train, granularity="char", normalize=True, **p):
    gran = "token" if name == "wk" else granularity
    sn, st = _seqs(new, gran), _seqs(train, gran)
    K = np.array([[brute(name, a, b, **p) for b in st] for a in sn])
    if normalize:
        dn = [brute(name, a, a, **p) for a in sn]
        dt = [brute(name, b, b, **p) for b in st]
        K = np.array([[ref.normalize(K[i, j], dn[i], dt[j]) for j in range(len(st))]
                      for i in range(len(sn))])
    return K


CASES = [
    ("wk", {}),
    ("sk", {"n": 2}),
    ("sk", {"n": 3, "granularity": "token"}),
    ("ngk", {"n": 4}),
    ("ssk", {"n": 2, "lam": 0.4, "backend": "features"}),
    ("ssk", {"n": 3, "lam": 0.4, "backend": "dp"}),
    ("ssk", {"n": 3, "lam": 0.2, "backend": "sparse", "granularity": "token"}),
    ("ssk", {"n": 2, "lam": 0.5, "backend": "dp", "granularity": "token"}),
    ("ssk", {"n": 2, "lam": 0.5, "backend": "grid", "granularity": "token"}),
    ("ssk", {"n": 3, "lam": 0.7, "backend": "grid", "granularity": "token"}),
    ("wdk", {"degree": 3}),
    ("wdk", {"degree": 2, "shift": 1, "granularity": "token"}),
    ("wdk", {"degree": 3, "shift": 2, "shift_weighting": "inverse"}),
    ("dsk", {}),
    ("dsk", {"type": "poly", "gamma": 0.01, "degree": 2}),
    ("dsk", {"type": "rbf", "gamma": 0.01, "granularity": "token"}),
]


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("name,params", CASES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CASES)])
def test_cross_matches_bruteforce(name, params, normalize):
    new, train = split_docs(seed=21)
    K = cross_kernel(name, new, train, normalize=normalize, verbose=False, **params)
    assert K.shape == (len(new), len(train))
    p = {k: v for k, v in params.items() if k not in ("backend", "granularity")}
    want = brute_cross(name, new, train, granularity=params.get("granularity", "char"),
                       normalize=normalize, **p)
    assert np.allclose(K, want, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name,params", CASES, ids=[f"{n}-{i}" for i, (n, _) in enumerate(CASES)])
def test_cross_equals_block_of_joint_gram(name, params):
    new, train = split_docs(seed=22, allow_empty=False)
    K = cross_kernel(name, new, train, verbose=False, **params)
    G = compute_kernel(name, new + train, verbose=False, **params)
    assert np.allclose(K, G[:len(new), len(new):], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("backend", ["dp", "features", "sparse"])
def test_ssk_cross_lengths_dict(backend):
    new, train = split_docs(seed=23, alphabet="abc")
    Ks = cross_kernel("ssk", new, train, lengths=[1, 2, 3], lam=0.2, backend=backend,
                      normalize=False, verbose=False)
    for n in (1, 2, 3):
        assert np.allclose(Ks[n], brute_cross("ssk", new, train, normalize=False, n=n, lam=0.2))


def test_cross_handles_empty_documents_and_sets():
    new = [[], ["ab"]]
    train = [["ab", "c"], []]
    K = cross_kernel("ssk", new, train, n=2, lam=0.5, verbose=False)
    assert np.all(K[0] == 0) and np.all(K[:, 1] == 0) and K[1, 0] > 0
    assert cross_kernel("wdk", [], train, verbose=False).shape == (0, 2)
    assert cross_kernel("dsk", new, [], verbose=False).shape == (2, 0)


def test_word_tfidf_idf_is_fitted_on_training_docs_only():
    train = [["a", "b"], ["a", "c"], ["a", "b", "b"]]
    new = [["a", "b", "zzz"], ["c", "c"]]
    K = cross_kernel("wk", new, train, weighting="tfidf", normalize=False, verbose=False)
    # sklearn smooth idf on the training set; "zzz" is unknown and dropped
    df = Counter(w for d in train for w in set(d))
    idf = {w: math.log((1 + len(train)) / (1 + c)) + 1 for w, c in df.items()}

    def vec(d):
        return {w: (1 + math.log(c)) * idf[w] for w, c in Counter(d).items() if w in idf}

    for i, a in enumerate(new):
        for j, b in enumerate(train):
            va, vb = vec(a), vec(b)
            assert K[i, j] == pytest.approx(sum(v * vb.get(w, 0.0) for w, v in va.items()))
    # adding the new documents must not change K: nothing is learned from them
    K2 = cross_kernel("wk", new + [["zzz", "c"]] * 5, train, weighting="tfidf",
                      normalize=False, verbose=False)
    assert np.allclose(K2[:2], K)


# --------------------------------------------------------------- LDA fold-in
def planted(seed, n_docs, doc_len=40):
    rng = np.random.default_rng(seed)
    a = [f"a{i}" for i in range(10)]
    b = [f"b{i}" for i in range(10)]
    docs = [list(rng.choice(a if d % 2 == 0 else b, size=doc_len)) for d in range(n_docs)]
    return docs, np.arange(n_docs) % 2


def test_lda_transform_recovers_topics_and_leaves_model_unchanged():
    train, _ = planted(0, 40)
    test, y = planted(1, 10)
    lda = GibbsLDA(2, n_iter=100, seed=1).fit(train)
    phi, theta = lda.topic_word_.copy(), lda.doc_topic_.copy()
    th = lda.transform(test + [["unknown", "words"]])
    assert np.array_equal(lda.topic_word_, phi) and np.array_equal(lda.doc_topic_, theta)
    assert np.allclose(th.sum(axis=1), 1.0)
    assert np.allclose(th[-1], 0.5)                  # no known word -> prior mean
    # each test document is assigned to the same topic as training docs of its class
    train_topic = {0: lda.doc_topic_[0].argmax(), 1: lda.doc_topic_[1].argmax()}
    assert all(th[i].argmax() == train_topic[y[i]] for i in range(10))
    assert th[:10].max(axis=1).min() > 0.9
    assert np.array_equal(th, lda.transform(test + [["unknown", "words"]]))  # deterministic


def test_topic_sequences_accepts_external_theta():
    train, _ = planted(0, 20)
    lda = GibbsLDA(2, n_iter=50, seed=1).fit(train)
    a = topic_sequences(train, lda, 5)
    b = topic_sequences(train, lda, 5, theta=lda.doc_topic_)
    assert a.sequences == b.sequences
    with pytest.raises(ValueError):
        topic_sequences(train[:3], lda, 5, theta=lda.doc_topic_)


# ---------------------------------------------------------------- estimator
@pytest.mark.parametrize("kernel,params", [("ssk", {"n": 2, "lam": 0.3}), ("sk", {"n": 3}),
                                           ("wdk", {}), ("dsk", {}), ("wk", {})])
def test_estimator_train_test_matches_bruteforce(kernel, params):
    rng = np.random.default_rng(5)
    train, _ = planted(0, 30, doc_len=12)
    test, _ = planted(1, 6, doc_len=12)
    test = [d + [f"x{rng.integers(3)}"] for d in test]  # unseen words in test docs
    est = TopicStringKernel(text_kernel=kernel, kernel_params=params, kernel_preset=None,
                            n_topics=2, n_top_words=4, lda_params={"n_iter": 50}, seed=3,
                            preprocess=None)
    G = est.fit_transform(train)
    K = est.transform(test)
    assert est.lda_.n_tokens_ == sum(len(d) for d in train)       # fitted on train only
    assert set(est.lda_.vocab_) == {w for d in train for w in d}
    assert G.shape == (30, 30) and K.shape == (6, 30)
    seq_new = est._represent(test)["docs"]
    seq_train = est.train_["docs"]
    assert all(set(s) <= {w for d in train for w in d} for s in seq_new)
    p = dict(params)
    assert np.allclose(K, brute_cross(kernel, seq_new, seq_train, **p), rtol=1e-9, atol=1e-12)
    assert np.allclose(G, compute_kernel(kernel, seq_train, verbose=False, **p))


def test_estimator_without_topics_is_plain_cross_kernel():
    new, train = split_docs(seed=24)
    est = TopicStringKernel(text_kernel="ssk", kernel_params={"n": 2, "lam": 0.5},
                            kernel_preset=None, topic_reduction=False, preprocess=None).fit(train)
    assert not hasattr(est, "lda_")
    assert np.allclose(est.transform(new), brute_cross("ssk", new, train, n=2, lam=0.5))


def test_estimator_in_sklearn_pipeline():
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import SVC

    docs, y = planted(2, 40, doc_len=15)
    docs = [d + ["common"] * 3 for d in docs]
    pipe = make_pipeline(TopicStringKernel(text_kernel="ssk", kernel_params={"n": 2, "lam": 0.3},
                                           kernel_preset=None, n_topics=2, n_top_words=6,
                                           lda_params={"n_iter": 50}, preprocess=None),
                         SVC(kernel="precomputed"))
    scores = cross_val_score(pipe, np.array(docs, dtype=object), y, cv=4)
    assert scores.mean() >= 0.95
