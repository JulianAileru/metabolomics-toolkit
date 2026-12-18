# metabolomics-toolkit

Utilities for untargeted metabolomics data: QC-based feature filtering
(Broadhurst et al. criteria), descriptive QC statistics, batch-effect assessment
(PVCA), normalization, multivariate analysis (PCA, OPLS-DA), and differential
abundance testing.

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
│       └── differential_abundance.py    # DifferentialAbundance class
├── tests/
│   ├── test_imports.py
│   └── test_qc_and_pvca.py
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
pixi run test                # tests (incl. R backend)
```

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
