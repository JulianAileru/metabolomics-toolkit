import importlib

import numpy as np
import pandas as pd
import pytest

import metabolomics_toolkit as mt
from metabolomics_toolkit.qc import _r_matrix_values

LAYOUT = {
    "qc": ["CV", "D_ratio", "detection_rate", "num_outliers", "calc_skew",
           "calc_kurtosis", "generate_stats", "run_pvca"],
    "normalization": ["TIC"],
    "multivariate": ["pca_plot", "OPLSDA"],
    "differential_abundance": ["DifferentialAbundance"],
    "regression": ["MetaboliteRegression"],
    "annotations": ["ONTOLOGY_LEVELS", "get_best_match", "tidy_annotations"],
    "study": ["UntargetedStudy"],
}


@pytest.mark.parametrize("module", LAYOUT)
def test_layout(module):
    mod = importlib.import_module(f"metabolomics_toolkit.{module}")
    for name in LAYOUT[module]:
        assert getattr(mod, name) is getattr(mt, name)


def test_layout_covers_public_api():
    assert sorted(sum(LAYOUT.values(), [])) == sorted(mt.__all__)


def test_generate_stats():
    rng = np.random.default_rng(0)
    idx = [f"run_NIST_{i}" for i in range(6)] + [f"run_S_{i}" for i in range(10)]
    df = pd.DataFrame(rng.lognormal(10, 0.3, (16, 4)), index=idx, columns=list("abcd"))
    out = mt.generate_stats(df)
    cv = mt.CV(df)
    pd.testing.assert_frame_equal(out[cv.columns], cv)
    assert len(out) == 4


def test_pvca_matrix_order():
    # R's matrix(values, nrow=features, ncol=samples) fills column by column
    df = pd.DataFrame(np.arange(12.0).reshape(4, 3))
    as_r = _r_matrix_values(df).reshape((3, 4), order="F")
    np.testing.assert_array_equal(as_r, df.values.T)


def test_pvca_detects_batch_effect():
    """End to end through R: 0.1.0 scrambled the matrix and hid batch effects."""
    pytest.importorskip("rpy2", reason="needs the R backend (pixi environment)")
    rng = np.random.default_rng(0)
    n, p = 40, 200
    idx = [f"S{i}" for i in range(n)]
    info = pd.DataFrame({"batch": np.repeat(["B1", "B2"], n // 2),
                         "treatment": np.tile(["ctrl", "treat"], n // 2)}, index=idx)
    X = rng.normal(14, 1, (n, p))
    X += (info["batch"] == "B2").values[:, None] * rng.normal(0, 2, p)
    data = pd.DataFrame(X, index=idx, columns=[f"m{i}" for i in range(p)])
    out = mt.run_pvca(data, info, ["batch", "treatment"], threshold=0.6)
    share = out.set_index("source")["variance_proportion"]
    assert share["batch"] > 0.4
    assert share["treatment"] < 0.1
