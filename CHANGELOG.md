# Changelog

All notable changes are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/).

## [Unreleased]

### Changed
- Renamed the package from `textkernels` to `semkernels`: import it as
  `import semkernels`, run the CLI as `semkernels`, and install extras as
  `semkernels[gensim]` etc. The GitHub repository is now
  `nikhilvc1990/semkernels`.

### Added
- BSD 3-Clause license, `CITATION.cff`, contributing guide, code of conduct,
  issue and pull request templates.
- Sphinx documentation site (user guide and API reference) with a GitHub Pages
  workflow.
- Test coverage reporting, a lint job, tests on Linux, macOS and Windows and on
  Python 3.10-3.13, and a package build check (`python -m build` + `twine check`).
- Release workflow that publishes to PyPI through trusted publishing when a
  GitHub release is published (the tag must match the package version), and
  to TestPyPI when run by hand.
- Draft JOSS paper (`paper/paper.md`) and a runnable example.
- Docstrings for every public function; `TextKernel` parameters documented in
  numpydoc form.
- SPDX license headers in every source file.
- `TextKernel(psd="clip")`, `clip_spectrum`, `psd_projector` and
  `NON_PSD_KERNELS`: spectrum clipping for the kernels that are not positive
  semi-definite (`sc`, `skc`, `dsk`), with a warning when they are used
  without it. Documented in the framework guide with a memory section.
- `shift_weighting="inverse"` for the weighted degree kernel: shifts weighted
  by 1 / (2 (|s| + 1)), which keeps `wdk` positive semi-definite for `shift > 0`.

### Changed
- Requires Python 3.10 or newer (3.9 is end-of-life and no longer on GitHub's Ubuntu runners).
- Minimum versions: `xgboost>=1.7.6` (1.6 fails to import without setuptools'
  `pkg_resources`) and `transformers>=4.56` (the fine-tuning code passes
  `dtype=`, which older versions reject). A CI job now tests the oldest
  allowed versions on Python 3.10 (`ci/oldest-deps.txt`).
- An explicit `weights` dict must name every active component. Before, a
  component the dict left out (for example the topic term of
  `SemanticTextKernel(topic_weighting=True)` or the text term of
  `TopicWeightedKernel(text_kernel="ssk")`) silently got weight 0.
- `backend="auto"` for the SSK no longer picks the `sparse` back-end when its
  estimated memory exceeds `max_feature_bytes`; it uses `grid` (tokens) or
  `dp` instead. Forcing `sparse` over budget gives a `ResourceWarning`.

### Fixed
- Similarity coefficients (`oc`, `sc`, `jc`, `bbc`, `sdc`, `ssc`, `skc`)
  accept `normalize` and `granularity="token"`, so shared `kernel_params`
  no longer crash `compute_kernel`, `cross_kernel` and `TextKernel`.

### Fixed
- `SemanticTextKernel` with a non-Word2Vec embedding (e.g. `embedding="tfidf"`)
  failed because the preset's Word2Vec settings were passed to the other
  embedding. They now apply only when `embedding="word2vec"`.
- `TextKernel` now warns for `wdk` with `shift > 0` and the default uniform shift
  weights, which is not positive semi-definite in general.
- Removed an unused SSK helper that referenced an undefined function.

## [0.2.0] - 2026-12-06

### Added
- `TextKernel` framework: text, embedding and topic components, fitted on
  training documents only, with `transform` returning K(new, train).
- `TopicStringKernel`, `SemanticTextKernel` and `TopicWeightedKernel` presets.
- `cross_kernel` for all 13 kernels.
- Per-dataset JSON/YAML configs, `evaluate` and `tune`, and the `semkernels`
  command line tool.

## [0.1.0] - 2026-12-06

### Added
- First unified package: string kernels and similarity coefficients, Gibbs and
  gensim LDA, topic sequences, TWK, pre-processing presets, embeddings,
  classifiers, MKL and statistics, ported from the three research code bases.
