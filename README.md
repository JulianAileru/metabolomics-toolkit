# metabolomics-toolkit

Utilities for untargeted metabolomics data: QC-based feature filtering
(Broadhurst et al. criteria), descriptive QC statistics, batch-effect assessment
(PVCA), normalization, multivariate analysis (PCA, OPLS-DA), differential
abundance testing, and per-metabolite linear and logistic regression.
`UntargetedStudy` brings these together with ADAP-KDB annotations and MS/MS
spectra, keeping every table aligned as you filter.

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
│       ├── regression.py                # MetaboliteRegression class
│       ├── annotations.py               # get_best_match, tidy_annotations (ADAP-KDB)
│       └── study.py                     # UntargetedStudy
├── tests/
│   ├── test_imports.py
│   ├── test_qc_and_pvca.py
│   ├── test_regression.py
│   └── test_study.py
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
pip install -e ".[msp]" # + spectral-annotation, for MS/MS spectra in UntargetedStudy
```

---

## Usage

### UntargetedStudy

```python
from metabolomics_toolkit import UntargetedStudy

study = UntargetedStudy(
    data,                     # samples x features (numeric)
    metadata,                 # indexed by sample; QC samples may be missing
    annotations,              # ADAP-KDB export: all candidates, or one best match per feature
    msp='spectra.msp',        # optional MS/MS spectra
    mzml_dir='raw/mzML',      # optional; stored for later use
)
print(study)                  # samples, features, annotation levels, spectra

clean = study.filter_cv(30).filter_detection_rate(80).tic()
named = clean.filter_annotation(min_level='PD_A').filter_msms()
named.history                 # each step with sample and feature counts

res = clean.fit_logistic(('sample_type', 'Case', 'Control'), covariates=['age'])
clean.volcano_plot(res)       # compound names for features at PD_A or better
clean.forest_plot(res)
clean.plot_msms('0.64_175.0956n')
named.write_msp('named_features.msp')
```

- Filters return a new study; the original is unchanged. Annotations, spectra
  and metadata follow every filter.
- `study.features` has one row per feature: compound, ontology level, adduct,
  ID columns, `n_tied_compounds` and `n_msms`. `fit_*` results come with these
  columns; `study.annotate(table)` adds them to any table indexed by feature.
- Also: `qc_stats`, `pvca`, `pca_plot`, `oplsda`, `fit_differential`,
  `fit_linear`, `feature_summary`, `plot_feature`.
- **Filtering and FDR:** filtering features before a test corrects over fewer
  features; filtering the results afterwards keeps the correction over
  everything tested. Choose deliberately.

**Annotations.** With every candidate match, `get_best_match` picks one per
feature by ontology level, then MS/MS score, |RT error|, |ppm error|, and
library (HMDB experimental MS/MS preferred). `n_tied_compounds > 1` means
several compounds tie on all of these, so the name shown is one of them.
Names lose their library ID (`9750 (L-Citrulline)` -> `L-Citrulline`).

| Level | Evidence (ADAP-KDB) |
|---|---|
| `OL_1` | in-house library: MS/MS + neutral mass + RT |
| `OL_2a` | in-house library: neutral mass + RT |
| `OL_2b` | in-house library: MS/MS + RT |
| `PD_A` | public database: MS/MS + neutral mass |
| `PD_B` | public database: predicted MS/MS + neutral mass |
| `PD_C` | public database: isotope pattern + neutral mass |
| `PD_D` | public database: neutral mass only (putative) |
| `NM` | no match |

**MS/MS spectra.** The MSP file is read with `spectral-annotation`'s `MspFile`.
Spectra are matched to features by the field holding the feature ID, usually
`Name` or `Comment`; by default the field matching the most features is used
(`msp_id_field` overrides it). All spectra of a feature are kept.

### Functions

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
