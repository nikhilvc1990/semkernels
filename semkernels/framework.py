# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2023-2026 Nikhil V. Chandran, V. S. Anoop and S. Asharaf
"""One framework for text kernels, embeddings and topic models.

:class:`TextKernel` is a scikit-learn transformer that combines up to three
kernel components, each learned from the training documents only:

``text``       a string kernel or set-similarity coefficient
               (:data:`semkernels.kernels.KERNELS`) on the documents, or on
               their *topic sequences* when ``topic_reduction=True``
               (TopicStriKer Algorithm 1, STK Algorithm 3)
``embedding``  the cosine kernel of document embeddings: Word2Vec or TF-IDF
               fitted on the training documents, a (frozen or fine-tuned)
               transformer, or precomputed vectors
``topic``      the Topic-Weighted Kernel term: thresholded LDA topic
               proportions weighted by each topic's word mass

    K = w_text K_text + w_embedding K_embedding + w_topic K_topic

``fit(X_train)`` fits the pre-processor-free models (LDA, Word2Vec, TF-IDF,
fine-tuned encoder) on the training texts; ``fit_transform`` returns
K(train, train) and ``transform(X_new)`` returns K(new, train), so it plugs
into ``SVC(kernel="precomputed")`` and any ``sklearn`` Pipeline, grid search
or cross-validation without test documents leaking into a model.

The three methods of the research are presets of this class with the papers'
defaults: :class:`TopicStringKernel`, :class:`SemanticTextKernel` and
:class:`TopicWeightedKernel`.  Every parameter can be changed, and any mix of
components is allowed (e.g. a topic-sequence SSK plus a TWK topic term plus
BERT embeddings).

Inputs ``X`` are raw strings (tokenised with ``preprocess``) or token lists.
"""
from __future__ import annotations

import inspect
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .kernels import (
    DEFAULT_PRESET,
    compute_kernel,
    cosine_cross,
    cosine_gram,
    cross_kernel,
    may_be_indefinite,
)
from .kernels.base import clip_spectrum, linear_gram, psd_projector
from .kernels.cross import linear_cross
from .topics.lda import make_lda
from .topics.sequences import topic_sequences
from .topics.weights import filter_topics, topic_contributions, topic_weights

COMPONENTS = ("text", "embedding", "topic")
EMBEDDINGS = (None, "word2vec", "tfidf", "transformer", "precomputed")


class TextKernel(TransformerMixin, BaseEstimator):
    """Configurable kernel on texts: text, embedding and topic components.

    See the module docstring for the model.  ``fit`` learns every
    data-dependent part (LDA, Word2Vec, TF-IDF, a fine-tuned encoder) from the
    training documents only; ``fit_transform`` returns K(train, train) and
    ``transform`` returns K(new, train).

    Parameters
    ----------
    preprocess : str, dict or None, default="topicstriker"
        Pre-processing preset name (``"topicstriker"``, ``"stk"``, ``"twk"``,
        ``"light"``), a dict of :class:`~semkernels.Preprocessor` arguments
        (it may contain ``"preset"``), or None when the inputs are already
        token lists.
    n_topics : int, default=40
        Number of LDA topics. The topic model is fitted only when
        ``topic_reduction`` or ``topic_weighting`` is on.
    lda_backend : {"gibbs", "gensim"}, default="gibbs"
        Numba collapsed Gibbs sampler (no extra dependency) or gensim's
        variational LDA.
    lda_params : dict or None, default=None
        Extra arguments for the LDA back-end, e.g. ``{"n_iter": 300}``.
    topic_reduction : bool, default=False
        Reduce every document to its topic sequence (TopicStriKer Algorithm 1)
        before the text and embedding components.
    n_top_words : int, default=50
        Top words per topic used to build topic sequences.
    mu : float, default=0.05
        Minimum topic proportion for a topic to count as one of a document's
        topics in the reduction.
    reduction_fallback : {"original", "top_topic", "empty"}, default="original"
        What a document becomes when none of its words belong to its topics:
        the original document, the words of its most probable topic (possibly
        none), or an empty sequence.
    text_kernel : str or None, default="ssk"
        Name of the string kernel or similarity coefficient
        (see :data:`semkernels.kernels.KERNELS`); None disables the text
        component.
    kernel_preset : str or None, default="harry-example"
        Parameter preset for the text kernel (``"harry-example"`` or
        ``"harry-defaults"``).
    kernel_params : dict or None, default=None
        Overrides for the text kernel's parameters, e.g.
        ``{"n": 3, "lam": 0.5, "granularity": "token"}``.
    embedding : {None, "word2vec", "tfidf", "transformer", "precomputed"}, default=None
        Document embedding for the embedding component (cosine kernel); None
        disables it.
    embedding_params : dict or None, default=None
        Settings for the embedding. ``"word2vec"``: arguments of
        :func:`~semkernels.embeddings.word2vec.train_word2vec`.
        ``"tfidf"``: ``TfidfVectorizer`` arguments. ``"transformer"``:
        ``model_name``, ``pooling`` (``"mean"`` or ``"cls"``), ``max_length``,
        ``batch_size_encode``, ``finetune`` (bool; fine-tunes on the labels
        passed to ``fit``) and any
        :class:`~semkernels.embeddings.transformer.FinetuneConfig` field.
        ``"precomputed"``: ``{"texts": [...], "vectors": array}`` to look
        vectors up by raw text, or pass ``embeddings=`` to ``fit`` and
        ``transform`` instead.
    topic_weighting : bool, default=False
        Add the Topic-Weighted Kernel topic component.
    tau : float, default=0.05
        Topic proportions below ``tau`` are set to zero in the topic component.
    topn : int, default=10
        Words per topic used to compute each topic's weight ``C_topic``.
    weights : dict or None, default=None
        Weight of each component, ``{"text": a, "embedding": b, "topic": c}``.
        None averages the active components. When given, it must have an entry
        for every active component (extra entries for inactive components are
        ignored), so that turning a component on never silently gives it
        weight zero.
    seed : int, default=0
        Random seed for LDA and Word2Vec (fine-tuning uses ``embedding_params["seed"]``).
    psd : {None, "clip"}, default=None
        ``"clip"`` sets the negative eigenvalues of the training kernel to zero
        (spectrum clipping) and maps ``transform`` consistently into the same
        positive part. Use it with kernels that are not positive semi-definite
        (see :func:`semkernels.kernels.may_be_indefinite`). :meth:`kernel`
        always returns the raw kernel.

    Attributes
    ----------
    lda_ : GibbsLDA or GensimLDA
        Fitted topic model, when a topic component or reduction is on.
    train_ : dict
        Representation of the training documents used by ``transform``.

    Examples
    --------
    >>> from sklearn.pipeline import make_pipeline
    >>> from sklearn.svm import SVC
    >>> k = TextKernel(preprocess="light", text_kernel="jc", embedding="tfidf")
    >>> model = make_pipeline(k, SVC(kernel="precomputed"))  # doctest: +SKIP
    >>> model.fit(train_texts, y_train).predict(test_texts)  # doctest: +SKIP
    """

    def __init__(self, preprocess="topicstriker", n_topics: int = 40, lda_backend: str = "gibbs",
                 lda_params: dict | None = None, topic_reduction: bool = False,
                 n_top_words: int = 50, mu: float = 0.05, reduction_fallback: str = "original",
                 text_kernel: str | None = "ssk", kernel_preset: str | None = DEFAULT_PRESET,
                 kernel_params: dict | None = None, embedding: str | None = None,
                 embedding_params: dict | None = None, topic_weighting: bool = False,
                 tau: float = 0.05, topn: int = 10, weights: dict | None = None, seed: int = 0,
                 psd: str | None = None):
        self.preprocess = preprocess
        self.n_topics = n_topics
        self.lda_backend = lda_backend
        self.lda_params = lda_params
        self.topic_reduction = topic_reduction
        self.n_top_words = n_top_words
        self.mu = mu
        self.reduction_fallback = reduction_fallback
        self.text_kernel = text_kernel
        self.kernel_preset = kernel_preset
        self.kernel_params = kernel_params
        self.embedding = embedding
        self.embedding_params = embedding_params
        self.topic_weighting = topic_weighting
        self.tau = tau
        self.topn = topn
        self.weights = weights
        self.seed = seed
        self.psd = psd

    # ---------------------------------------------------------------- set-up
    def active_components(self) -> list:
        """Names of the enabled components, in the order text, embedding, topic."""
        out = []
        if self.text_kernel is not None:
            out.append("text")
        if self.embedding is not None:
            out.append("embedding")
        if self.topic_weighting:
            out.append("topic")
        return out

    def component_weights(self) -> dict:
        """Weight of each active component (uniform when ``weights`` is None)."""
        active = self.active_components()
        if not active:
            raise ValueError("no kernel component: set text_kernel, embedding or topic_weighting")
        if self.weights is None:
            return {c: 1.0 / len(active) for c in active}
        unknown = set(self.weights) - set(COMPONENTS)
        if unknown:
            raise ValueError(f"unknown weight keys {sorted(unknown)}; use {COMPONENTS}")
        missing = [c for c in active if c not in self.weights]
        if missing:
            raise ValueError(
                f"weights={self.weights} has no entry for the active component(s) {missing}; "
                f"pass weights with an entry for each of {active}, or weights=None to average them")
        return {c: float(self.weights[c]) for c in active}

    def _check(self):
        if self.embedding not in EMBEDDINGS:
            raise ValueError(f"embedding must be one of {EMBEDDINGS}, got {self.embedding!r}")
        if self.psd not in (None, "clip"):
            raise ValueError(f"psd must be None or 'clip', got {self.psd!r}")
        self.component_weights()

    def _preprocessor(self):
        if self.preprocess is None:
            return None
        if not hasattr(self, "_pre"):
            from .preprocess import PRESETS, Preprocessor
            if isinstance(self.preprocess, str):
                self._pre = Preprocessor.from_preset(self.preprocess)
            else:
                cfg = dict(self.preprocess)
                preset = cfg.pop("preset", None)
                self._pre = Preprocessor(**{**(PRESETS[preset] if preset else {}), **cfg})
        return self._pre

    def tokenize(self, X) -> list:
        """Token lists of ``X`` (strings are pre-processed, token lists kept)."""
        pre = None
        out = []
        for d in X:
            if isinstance(d, str):
                if pre is None:
                    pre = self._preprocessor()
                    if pre is None:
                        raise ValueError("got raw strings but preprocess=None")
                out.append(pre(d))
            else:
                out.append(list(d))
        return out

    @staticmethod
    def _raw(X) -> list:
        return [d if isinstance(d, str) else " ".join(d) for d in X]

    # ------------------------------------------------------------ embeddings
    _embedding_defaults: dict = {}

    def _embedding_params(self) -> dict:
        return {**self._embedding_defaults.get(self.embedding, {}), **(self.embedding_params or {})}

    def _fit_embedding(self, docs, raw, y, embeddings):
        p = self._embedding_params()
        if self.embedding == "word2vec":
            from .embeddings.word2vec import train_word2vec
            p.setdefault("seed", self.seed)
            self.word2vec_ = train_word2vec(docs, **p)
        elif self.embedding == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.tfidf_ = TfidfVectorizer(analyzer=_identity, **p).fit(docs)
        elif self.embedding == "transformer" and p.pop("finetune", False):
            from .embeddings.transformer import FinetuneConfig, finetune
            if y is None:
                raise ValueError("embedding_params['finetune'] needs the labels y in fit()")
            fields = set(inspect.signature(FinetuneConfig).parameters)
            p.pop("pooling", None)
            p.pop("batch_size_encode", None)
            cfg = FinetuneConfig(**{k: v for k, v in p.items() if k in fields})
            _, y_enc = np.unique(np.asarray(y), return_inverse=True)
            self.encoder_ = finetune(raw, y_enc, cfg)
        elif self.embedding == "precomputed" and embeddings is None and "vectors" in p:
            texts = p.get("texts")
            if texts is None:
                raise ValueError("precomputed lookup needs embedding_params['texts']")
            self._lookup = {t: i for i, t in enumerate(texts)}

    def _embed(self, docs, raw, embeddings):
        p = self._embedding_params()
        if self.embedding is None:
            return None
        if embeddings is not None:
            E = np.asarray(embeddings, dtype=np.float64)
            if E.shape[0] != len(docs):
                raise ValueError(f"{E.shape[0]} embeddings for {len(docs)} documents")
            return E
        if self.embedding == "word2vec":
            from .embeddings.word2vec import document_embeddings
            return document_embeddings(self.word2vec_, docs)
        if self.embedding == "tfidf":
            return self.tfidf_.transform(docs)
        if self.embedding == "transformer":
            from .embeddings import transformer as tr
            pooling = p.get("pooling", "mean")
            max_length = p.get("max_length", 256)
            bs = p.get("batch_size_encode", 32)
            if hasattr(self, "encoder_"):
                model, tok = self.encoder_
                return tr.encode(model, tok, raw, max_length=max_length, batch_size=bs,
                                 bf16=tr.fast_bf16(), pooling=pooling)
            return tr.pretrained_embeddings(p.get("model_name", "bert-base-uncased"), raw,
                                            max_length=max_length, batch_size=bs, pooling=pooling)
        # precomputed
        if "vectors" not in p:
            raise ValueError("embedding='precomputed' needs embeddings= or "
                             "embedding_params={'texts': ..., 'vectors': ...}")
        lookup = getattr(self, "_lookup", None) or {t: i for i, t in enumerate(p["texts"])}
        try:
            rows = [lookup[t] for t in raw]
        except KeyError as e:
            raise KeyError(f"no precomputed embedding for text {str(e)[:60]}...") from None
        return np.asarray(p["vectors"], dtype=np.float64)[rows]

    # ----------------------------------------------------------- represent
    def _represent(self, X, embeddings=None, theta=None) -> dict:
        docs = self.tokenize(X)
        rep = {"n": len(docs)}
        if hasattr(self, "lda_"):
            if theta is None:
                theta = np.asarray(self.lda_.transform(docs))
            rep["theta"] = theta
        if self.topic_reduction:
            res = topic_sequences(docs, self.lda_, self.n_top_words, mu=self.mu,
                                  fallback=self.reduction_fallback, theta=theta)
            rep["docs"] = res.sequences
            rep["reduction_stats"] = res.stats
        else:
            rep["docs"] = docs
        if self.embedding is not None:
            emb_docs = rep["docs"] if self.embedding in ("word2vec", "tfidf") else docs
            rep["embedding"] = self._embed(emb_docs, self._raw(X), embeddings)
        if self.topic_weighting:
            rep["topic"] = filter_topics(theta, self.tau) * np.sqrt(
                topic_weights(self.topic_contrib_))[None, :]
        return rep

    # ----------------------------------------------------------------- API
    def fit(self, X, y=None, embeddings=None) -> "TextKernel":
        """Fit every data-dependent model on the training documents ``X``.
        ``embeddings``: vectors of ``X`` for ``embedding="precomputed"``."""
        self._check()
        for attr in ("lda_", "word2vec_", "tfidf_", "encoder_", "_lookup", "_pre", "psd_basis_"):
            if hasattr(self, attr):
                delattr(self, attr)
        docs = self.tokenize(X)
        raw = self._raw(X)
        theta = None
        if self.topic_reduction or self.topic_weighting:
            params = dict(self.lda_params or {})
            params.setdefault("seed", self.seed)
            self.lda_ = make_lda(self.n_topics, self.lda_backend, **params).fit(docs)
            theta = np.asarray(self.lda_.doc_topic_)
            if self.topic_weighting:
                self.topic_contrib_ = topic_contributions(self.lda_, self.topn)
        if self.embedding is not None:
            # Word2Vec learns from the full training documents (as in STK);
            # TF-IDF from the (possibly reduced) documents it will vectorise.
            emb_docs = docs
            if self.topic_reduction and self.embedding == "tfidf":
                emb_docs = topic_sequences(docs, self.lda_, self.n_top_words, mu=self.mu,
                                           fallback=self.reduction_fallback,
                                           theta=theta).sequences
            self._fit_embedding(emb_docs, raw, y, embeddings)
        self.train_ = self._represent(X, embeddings, theta=theta)
        self.n_train_ = self.train_["n"]
        if (self.psd is None and self.text_kernel is not None
                and may_be_indefinite(self.text_kernel, self.kernel_preset,
                                      **(self.kernel_params or {}))):
            warnings.warn(f"text_kernel={self.text_kernel!r} is not positive semi-definite in "
                          f"general; pass psd='clip' to clip its negative eigenvalues",
                          UserWarning, stacklevel=2)
        return self

    def _component_gram(self, c, rep):
        if c == "text":
            return compute_kernel(self.text_kernel, rep["docs"], preset=self.kernel_preset,
                                  **(self.kernel_params or {}))
        if c == "embedding":
            return cosine_gram(rep["embedding"])
        return linear_gram(rep["topic"])

    def _component_cross(self, c, a, b):
        if c == "text":
            return cross_kernel(self.text_kernel, a["docs"], b["docs"], preset=self.kernel_preset,
                                **(self.kernel_params or {}))
        if c == "embedding":
            return cosine_cross(a["embedding"], b["embedding"])
        return linear_cross(a["topic"], b["topic"])

    def _combine(self, parts: dict) -> np.ndarray:
        K = None
        for c, w in self.component_weights().items():
            Kc = np.asarray(parts[c], dtype=np.float64)
            K = w * Kc if K is None else K + w * Kc
        return K

    def components_gram(self, rep=None) -> dict:
        """Unweighted Gram matrix of every active component."""
        rep = self.train_ if rep is None else rep
        return {c: self._component_gram(c, rep) for c in self.active_components()}

    def gram(self) -> np.ndarray:
        """K(train, train)."""
        self._fitted()
        K = self._combine(self.components_gram())
        if self.psd == "clip":
            self.psd_basis_ = psd_projector(K)
            K = self._project(K)
            K = (K + K.T) / 2
        return K

    def _project(self, K):
        P = self.psd_basis_
        return (K @ P) @ P.T

    def fit_transform(self, X, y=None, embeddings=None, **fit_params) -> np.ndarray:
        """Fit on ``X`` and return the training Gram matrix K(train, train)."""
        return self.fit(X, y, embeddings=embeddings).gram()

    def transform(self, X, embeddings=None) -> np.ndarray:
        """K(X, train): M x N, for ``SVC(kernel="precomputed").predict``."""
        self._fitted()
        rep = self._represent(X, embeddings)
        K = self._combine({c: self._component_cross(c, rep, self.train_)
                           for c in self.active_components()})
        if self.psd == "clip":
            if not hasattr(self, "psd_basis_"):
                self.gram()
            K = self._project(K)
        return K

    def kernel(self, X_a, X_b=None, embeddings_a=None, embeddings_b=None) -> np.ndarray:
        """Kernel between arbitrary document sets with the fitted models:
        Gram matrix of ``X_a`` if ``X_b`` is None, else K(X_a, X_b).  The raw
        kernel: ``psd`` is not applied here."""
        self._fitted()
        a = self._represent(X_a, embeddings_a)
        if X_b is None:
            return self._combine(self.components_gram(a))
        b = self._represent(X_b, embeddings_b)
        return self._combine({c: self._component_cross(c, a, b) for c in self.active_components()})

    def compute(self, X, embeddings=None, fit_idx=None) -> np.ndarray:
        """Transductive N x N Gram matrix of all documents ``X``, with the
        models fitted on ``X[fit_idx]`` (default: all documents)."""
        if fit_idx is None:
            return self.fit_transform(X, embeddings=embeddings)
        fit_idx = np.asarray(fit_idx)
        X = list(X)
        E_fit = None if embeddings is None else np.asarray(embeddings)[fit_idx]
        self.fit([X[i] for i in fit_idx], embeddings=E_fit)
        theta = None
        if hasattr(self, "lda_"):
            theta = np.asarray(self.lda_.transform(self.tokenize(X)))
            theta[fit_idx] = self.train_["theta"]
        rep = self._represent(X, embeddings, theta=theta)
        self.all_ = rep
        K = self._combine(self.components_gram(rep))
        return clip_spectrum(K) if self.psd == "clip" else K

    # ---------------------------------------------------------- inspection
    @property
    def sequences_(self):
        """Documents seen by the text kernel (topic sequences if reduced) of
        the last fit / compute."""
        return getattr(self, "all_", self.train_)["docs"]

    @property
    def stats_(self):
        """Topic-reduction statistics of the fitted documents (empty without topic reduction)."""
        return getattr(self, "all_", self.train_).get("reduction_stats", {})

    def _fitted(self):
        if not hasattr(self, "train_"):
            raise RuntimeError("call fit() first")


def _identity(x):
    return x


# --------------------------------------------------------------- presets
def _preset(name: str, doc: str, embedding_defaults: dict | None = None, **defaults):
    """Subclass of TextKernel with other defaults (sklearn-compatible).

    ``embedding_defaults`` maps an embedding name to the preset's default
    ``embedding_params`` for it; they apply only when that embedding is used,
    under any ``embedding_params`` the caller passes."""
    base = inspect.signature(TextKernel.__init__)
    params = [p.replace(default=defaults[p.name]) if p.name in defaults else p
              for p in base.parameters.values()]

    def __init__(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        args = dict(bound.arguments)
        args.pop("self")
        TextKernel.__init__(self, **args)

    sig = base.replace(parameters=params)
    __init__.__signature__ = sig
    return type(name, (TextKernel,), {"__init__": __init__, "__doc__": doc,
                                      "__module__": __name__,
                                      "_embedding_defaults": dict(embedding_defaults or {})})


TopicStringKernel = _preset(
    "TopicStringKernel",
    """Topic String Kernel (TopicStriKer, Results in Engineering 17, 2023).

    LDA (fitted on the training documents) reduces every document to its
    topic sequence; a string kernel (default SSK, Harry's text preset) is
    computed on the sequences.  Paper settings: BBC 40 topics / 50 words,
    Reuters 15 / 25, 20 Newsgroups 200 / 200; mu = 0.05; 300 Gibbs sweeps.
    All :class:`TextKernel` parameters apply.""",
    preprocess="topicstriker", n_topics=40, n_top_words=50, mu=0.05, topic_reduction=True,
    text_kernel="ssk", embedding=None, topic_weighting=False)

SemanticTextKernel = _preset(
    "SemanticTextKernel",
    """Semantic Text Kernel (Eng. Appl. of AI 166, 2026).

    Uniform average of a text kernel and the cosine kernel of document
    embeddings (default Word2Vec with the paper's settings; use
    ``embedding="transformer"`` with ``pooling="cls"`` for BERT, or
    ``"precomputed"``).  ``topic_reduction=True`` adds the paper's topic-space
    reduction (200 topics, 30 words, tau 0.05, fallback to the top topic).
    All :class:`TextKernel` parameters apply.""",
    preprocess="stk", n_topics=200, n_top_words=30, mu=0.05, reduction_fallback="top_topic",
    topic_reduction=False, text_kernel="ssk", embedding="word2vec",
    embedding_defaults={"word2vec": {"vector_size": 300, "window": 5, "min_count": 1, "sg": 0,
                                     "epochs": 20, "finetune_epochs": 0}},
    weights={"text": 0.5, "embedding": 0.5}, seed=42)

TopicWeightedKernel = _preset(
    "TopicWeightedKernel",
    """Topic-Weighted Kernel.

    ``K = sum_t theta_it theta_jt w_t (+ E_i . E_j)`` over topics above
    ``tau`` in both documents, ``w_t`` the probability mass of the topic's
    ``topn`` words.  ``embedding=None`` is TWK Base, ``"word2vec"`` TWK
    Word2Vec, ``"transformer"`` (``finetune=True``) or ``"precomputed"`` TWK
    BERT.  The paper selects n_topics in (10, 20, 50, 100, 250) and tau in
    (0.01, 0.05, 0.1) by inner CV.  All :class:`TextKernel` parameters apply.""",
    preprocess="twk", n_topics=50, tau=0.05, topn=10, topic_weighting=True, text_kernel=None,
    embedding=None, weights={"topic": 1.0, "embedding": 1.0}, seed=42)

METHODS = {"custom": TextKernel, "tsk": TopicStringKernel, "stk": SemanticTextKernel,
           "twk": TopicWeightedKernel}


def make_kernel(method: str = "custom", **params) -> TextKernel:
    """A :class:`TextKernel` (``method="custom"``) or one of the presets
    (``tsk``, ``stk``, ``twk``) with ``params`` overriding its defaults."""
    if method not in METHODS:
        raise KeyError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    return METHODS[method](**params)
