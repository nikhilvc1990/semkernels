# The TextKernel framework

{class}`semkernels.TextKernel` combines up to three components, each learned
from the training documents only:

| Component | Turn on with | What it is |
|---|---|---|
| text | `text_kernel="ssk"` (any of 13 kernels) | A string kernel or set coefficient on the documents, or on their LDA topic sequences with `topic_reduction=True` |
| embedding | `embedding="word2vec"`, `"tfidf"`, `"transformer"` or `"precomputed"` | Cosine kernel of document vectors |
| topic | `topic_weighting=True` | TWK term: thresholded topic proportions weighted by topic word mass |

$$K = w_{\text{text}} K_{\text{text}} + w_{\text{embedding}} K_{\text{embedding}} + w_{\text{topic}} K_{\text{topic}}$$

When `weights` is not set, the active components are averaged.

## Train and test kernels

`fit(X_train)` fits LDA, Word2Vec, TF-IDF or a fine-tuned encoder on the
training texts. `fit_transform` returns K(train, train) and
`transform(X_new)` returns K(new, train). Because the estimator follows the
scikit-learn API, `clone`, `GridSearchCV` and `cross_val_score` all work, and
each fold refits the models on its own training part.

Single kernels also have train/test forms:
{func}`semkernels.cross_kernel` returns the (new, train) block of the joint Gram
matrix without computing the rest.

## Inputs and pre-processing

Inputs are raw strings, tokenised by the `preprocess` setting, or token lists
with `preprocess=None`. The presets `topicstriker`, `stk` and `twk` reproduce
each paper's pipeline; `light` only lower-cases and tokenises. See
{class}`semkernels.Preprocessor`.

## Conventions

- Gram matrices are cosine-normalised. A document with zero self-similarity
  (for example an empty topic sequence) gets a unit diagonal and zero
  similarity to every other document.
- String kernels work at character or token granularity
  (`kernel_params={"granularity": "token"}`).
- Component weights: with `weights=None` the active components are averaged.
  An explicit `weights` dict must name every active component, so turning on a
  component a preset does not weight (for example `topic_weighting=True` on
  `SemanticTextKernel`) raises an error instead of silently getting weight 0.

## Positive semi-definiteness

Most kernels in the library are positive semi-definite (PSD). These are not in
general, and show negative eigenvalues on ordinary corpora
(`semkernels.kernels.NON_PSD_KERNELS`):

| Kernel | Why |
|---|---|
| `sc` (Simpson) | divides by the smaller set size |
| `skc` (second Kulczynski) | averages two asymmetric ratios |
| `dsk` (Levenshtein distance substitution) | the edit distance is not negative-definite, so no `type` is guaranteed PSD |
| `wdk` with `shift > 0` | matches at every shift count equally; `shift_weighting="inverse"` is PSD (not in `NON_PSD_KERNELS`, since `shift=0` is PSD) |

An SVM still trains on an indefinite matrix, but the optimisation is no longer
convex and results can be unstable. `TextKernel(psd="clip")` sets the negative
eigenvalues of the training kernel to zero and maps `transform` into the same
positive part, so train and test kernels stay consistent. For matrices you
compute yourself, `semkernels.kernels.clip_spectrum(K)` does the same.
`TextKernel` warns when one of these kernels is used without `psd="clip"`.

## Memory

A dense N x N float64 Gram matrix takes 8 N^2 bytes (about 2.8 GB for 18,800
documents), and a combined kernel holds one per active component. The `sparse`
SSK back-end enumerates every index tuple of each document; for word tokens
with `n=3` and `lam=0.1` this is roughly 25 to 30 KB per token. `backend="auto"` estimates this
(`semkernels.kernels.ssk.ssk_sparse_bytes`) and uses `grid` instead when it
would exceed `max_feature_bytes` (default 4 GB). Forcing `backend="sparse"`
over that budget gives a `ResourceWarning`.
