import numpy as np
import pandas as pd

import metabolomics_toolkit as mt


def test_public_api():
    for name in mt.__all__:
        assert hasattr(mt, name), name


def _toy():
    rng = np.random.default_rng(0)
    idx = [f"run_NIST_{i}" for i in range(5)] + [f"run_S_{i}" for i in range(10)]
    return pd.DataFrame(rng.lognormal(10, 0.3, (15, 4)), index=idx,
                        columns=[f"feat{j}" for j in range(4)])


def test_qc_stats_run():
    df = _toy()
    assert len(mt.calc_skew(df)) == df.shape[1]
    assert len(mt.detection_rate(df)) == df.shape[1]


def test_r_backend_available():
    from rpy2.robjects.packages import importr
    for pkg in ("ropls", "pvca", "Biobase"):
        importr(pkg)
