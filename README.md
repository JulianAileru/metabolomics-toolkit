# metabolomics-toolkit

Utilities for untargeted metabolomics data: QC-based feature filtering
(Broadhurst et al. criteria), descriptive QC statistics, dimensionality
reduction (PCA, OPLS-DA, PVCA) and differential abundance testing.

---

## Repository Structure

```
metabolomics-toolkit/
├── src/
│   └── metabolomics_toolkit/
│       ├── __init__.py                  # Public API
│       ├── broadhurst.py                # CV, D_ratio, detection_rate QC filters
│       ├── common_stats.py              # skew / kurtosis / outliers / generate_stats
│       ├── dimensionality_reduction.py  # pca_plot, OPLSDA (R ropls), run_pvca (R pvca)
│       ├── differential_abundance.py    # DifferentialAbundance class
│       └── functions.py                 # Legacy monolith (TIC + older copies of the above)
├── tests/
│   └── test_imports.py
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
pixi run test                # smoke tests (incl. R backend)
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
from metabolomics_toolkit import broadhurst
from metabolomics_toolkit.dimensionality_reduction import run_pvca
```

Replaces the old pattern of `sys.path.append(".../metabolomics-toolkit")`
followed by `from broadhurst import *`.
