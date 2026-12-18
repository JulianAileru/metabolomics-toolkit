# metabolomics-toolkit

Utilities for untargeted metabolomics data: QC-based feature filtering
(Broadhurst et al. criteria), descriptive QC statistics, batch-effect assessment
(PVCA), normalization, multivariate analysis (PCA, OPLS-DA), differential
abundance testing, and per-metabolite linear and logistic regression.

---

## Repository Structure

```
metabolomics-toolkit/
├── src/
│   └── metabolomics_toolkit/
│       ├── __init__.py                  # Public API
│       ├── qc.py                        # CV, D_ratio, detection_rate, generate_stats, run_pvca (R pvca)
│       ├── normalization.py             # TIC
│       ├── multivariate.py              # pca_plot, OPLSDA (R ropls)
│       ├── differential_abundance.py    # DifferentialAbundance class
│       └── regression.py                # MetaboliteRegression class
├── tests/
│   ├── test_imports.py
│   ├── test_qc_and_pvca.py
│   └── test_regression.py
├── pyproject.toml                       # Package metadata + pixi workspace
└── pixi.lock                            # Pinned, reproducible environment
```

---

## Installation

### pixi (recommended)

```bash
git clone https://github.com/JulianAileru/metabolomics-toolkit.git
cd metabolomics-toolkit
pixi install                 # Python deps + R, ropls, pvca, Biobase + this package (editable)
pixi install -e notebooks    # + jupyterlab, ipykernel, pyarrow, openpyxl
pixi run setup-r             # once per environment: R data package needed by OPLSDA
pixi run test                # tests (incl. R backend)
```

Supported platforms: Linux (x86-64) and macOS (Apple Silicon). For the notebooks
environment, run `pixi run -e notebooks setup-r` as well.

Run code with `pixi run python my_script.py`, or open a shell with `pixi shell`.
To use the environment from Jupyter: `pixi run -e notebooks kernel` registers a
`metabolomics-toolkit (pixi)` kernel.

To use the toolkit from another pixi project, add it as a PyPI dependency:

```toml
[pypi-dependencies]
metabolomics-toolkit = { path = "repos/metabolomics-toolkit", editable = true }
# or: { git = "https://github.com/JulianAileru/metabolomics-toolkit.git" }
```

For `OPLSDA` / `run_pvca` that project also needs `rpy2`, `r-base`,
`bioconductor-ropls`, `bioconductor-pvca`, `bioconductor-biobase`
(channels `conda-forge` + `bioconda`).
`OPLSDA` also needs the R package `GenomeInfoDbData`, which pixi doesn't install by
default; copy the `setup-r` task from this repo's `pyproject.toml`.

### pip

```bash
pip install -e .        # core
pip install -e ".[r]"   # + rpy2 (you must provide R with ropls, pvca, Biobase)
```

---

## Usage

```python
from metabolomics_toolkit import CV, D_ratio, generate_stats, pca_plot, OPLSDA, DifferentialAbundance

# or import a module
from metabolomics_toolkit import qc
from metabolomics_toolkit.qc import run_pvca
```

### Regression

One model per metabolite. `data` is samples x features; `metadata` is indexed by sample.

```python
from metabolomics_toolkit import MetaboliteRegression

reg = MetaboliteRegression(data, metadata)

# metabolite ~ age + sex + batch
res = reg.fit_linear('age', covariates=['sex', 'C(batch)'])

# bmi ~ metabolite + sex
res = reg.fit_linear('bmi', covariates=['sex'], metabolite_as='predictor')

# Case/Control ~ metabolite + age
res = reg.fit_logistic(('sample_type', 'Case', 'Control'), covariates=['age'])

reg.volcano_plot(res)
reg.forest_plot(res, top_n=20)

# one metabolite, using the most recent fit
print(reg.feature_summary('feat_12').summary())
reg.plot_feature('feat_12')
```

Reading the estimates (metabolites are log2-transformed by default):

| Model | `estimate` | With `standardize=True` |
|---|---|---|
| `fit_linear('age')` | change in log2 metabolite per year | change in SDs of log2 metabolite per year |
| `fit_linear('bmi', metabolite_as='predictor')` | change in BMI per doubling | change in BMI per SD of log2 metabolite |
| `fit_logistic(...)` | log odds per doubling (`odds_ratio` = exp) | log odds per SD of log2 metabolite |

- Missing values are dropped per metabolite; `n` is the number of samples used.
- Check `status`: anything but `ok` was not fitted, and the reason is given.
- Samples are assumed independent, so use one sample per subject.

### Upgrading from 0.1.0

Imports from the top level (`from metabolomics_toolkit import CV`) are unchanged.
The old modules were removed:

| 0.1.0 | 0.2.0 |
|---|---|
| `broadhurst`, `common_stats` | `qc` |
| `dimensionality_reduction` | `multivariate` (`run_pvca` is now in `qc`) |
| `functions` | `normalization` (`TIC`), `qc` (everything else) |

**Rerun any PVCA results from 0.1.0.** `run_pvca` passed the matrix to R in the
wrong order, mixing values across samples and features.
