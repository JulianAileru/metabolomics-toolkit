"""Quality control for untargeted metabolomics: QC-sample feature filters (CV,
D-ratio, detection rate; criteria from Broadhurst et al. 2018, Metabolomics
14:72), descriptive QC statistics, and PVCA for assessing batch effects."""

import warnings

import numpy as np
import pandas as pd
from scipy.stats import skew as scipy_skew, kurtosis as scipy_kurtosis

warnings.simplefilter("ignore", FutureWarning)


def CV(data, log2=False, threshold=30, qc="_NIST_", filter_by='nonparametric', apply_filter=False):
    qc_data = data[data.index.str.contains(qc)].apply(pd.to_numeric)
    if log2:
        ss = qc_data.var(axis=0, ddof=1, skipna=True)
        cv_param = 100 * np.sqrt(np.exp((np.log(2)**2) * ss) - 1)
        cv_nonparam = cv_param
    else:
        cv_param = 100 * (qc_data.std(axis=0, ddof=1) / qc_data.mean(axis=0))
        mad = 1.4826 * qc_data.apply(lambda x: np.median(np.abs(x - np.median(x))))
        cv_nonparam = (mad / qc_data.median()) * 100
    cv_table = pd.DataFrame({
        'CV_parametric': cv_param,
        'CV_nonparametric': cv_nonparam
    })
    if not apply_filter:
        return cv_table
    else:
        col = 'CV_parametric' if filter_by == 'parametric' else 'CV_nonparametric'
        selected = cv_table[cv_table[col] <= threshold].index
        return data.loc[:, selected]


def D_ratio(data, qc="_NIST_", biological='_S_', threshold=50, filter_by='nonparametric', apply_filter=False):
    qc_data = data[data.index.str.contains(qc)].apply(pd.to_numeric)
    sample_data = data[data.index.str.contains(biological)].apply(pd.to_numeric)
    d_param = (qc_data.std(ddof=1) / sample_data.std(ddof=1)) * 100
    mad_qc = qc_data.apply(lambda x: np.median(np.abs(x - np.median(x))))
    mad_bio = sample_data.apply(lambda x: np.median(np.abs(x - np.median(x))))
    d_nonparam = (mad_qc / mad_bio) * 100
    d_table = pd.DataFrame({
        'D_ratio_parametric': d_param,
        'D_ratio_nonparametric': d_nonparam
    })
    if not apply_filter:
        return d_table
    else:
        col = 'D_ratio_parametric' if filter_by == 'parametric' else 'D_ratio_nonparametric'
        selected = d_table[d_table[col] <= threshold].index
        return data.loc[:, selected]


def detection_rate(data,qc='_NIST_'):
    qc_data = data[data.index.str.contains(qc)].apply(pd.to_numeric)
    detection = 1 - (qc_data.isna().sum(axis=0) / qc_data.shape[0])
    detection_rate = detection * 100
    return detection_rate


def calc_kurtosis(data, qc="_NIST_"):
    qc_data = data[data.index.str.contains(qc)].apply(pd.to_numeric)
    return qc_data.apply(lambda x: scipy_kurtosis(x.dropna()))


def calc_skew(data, qc="_NIST_"):
    qc_data = data[data.index.str.contains(qc)].apply(pd.to_numeric)
    return qc_data.apply(lambda x: scipy_skew(x.dropna()))

def num_outliers(data, qc='_NIST_'):
    qc_data = data[data.index.str.contains(qc)].apply(pd.to_numeric)
    Q1 = qc_data.quantile(0.25)
    Q3 = qc_data.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - (3 * IQR)
    upper_bound = Q3 + (3 * IQR)
    outliers = ((qc_data < lower_bound) | (qc_data > upper_bound)).sum()
    return outliers


def generate_stats(data, qc='_NIST_', biological='_S_',skew_thresh=2.0,kurt_thresh=2.0):
    cv_table = CV(data, qc=qc, apply_filter=False)
    d_table = D_ratio(data, qc=qc, biological=biological, apply_filter=False)
    kurt = calc_kurtosis(data, qc=qc)
    sk = calc_skew(data, qc=qc)
    outliers = num_outliers(data,qc=qc)
    stats = pd.concat([cv_table, d_table], axis=1)
    stats['kurtosis'] = kurt
    stats['skewness'] = sk
    stats['approx_normal'] = (sk.abs() < skew_thresh) & (kurt.abs() < kurt_thresh)
    stats['Number of Outliers in QC Samples'] = outliers
    return stats


def _r_matrix_values(data):
    """
    Flatten a samples x features table into the order R's matrix() expects for
    a features x samples matrix. R fills column by column and each column is
    one sample, so values must run through all features of the first sample,
    then all features of the second, and so on.
    """
    return data.values.flatten()


def run_pvca(
    data: pd.DataFrame,
    sample_info: pd.DataFrame,
    batch_factors: list[str],
    threshold: float = 0.3,
) -> pd.DataFrame:
    """
    Run PVCA on a feature matrix and return variance proportions per factor.
 
    Parameters
    ----------
    data : pd.DataFrame
        Feature matrix with shape (n_samples, n_features).
        Rows = samples, columns = features (metabolites, genes, etc.).
    sample_info : pd.DataFrame
        Sample metadata with shape (n_samples, n_factors).
        Must contain columns named in `batch_factors`.
        Index should match `data.index`.
    batch_factors : list[str]
        Column names in `sample_info` to include as sources of variation.
        Two-way interactions between all pairs are automatically included
        by PVCA.
    threshold : float, default 0.6
        Minimum cumulative proportion of variance that the selected
        principal components must explain (0 < threshold <= 1).
 
    Returns
    -------
    pd.DataFrame
        DataFrame with columns ["source", "variance_proportion"], sorted
        descending by variance proportion. Sources include main effects,
        pairwise interactions, and "resid" (residual).
 
    Example
    -------
    >>> import pandas as pd, numpy as np
    >>> # Simulated metabolomics matrix: 40 samples x 200 metabolites
    >>> np.random.seed(42)
    >>> n_samples, n_features = 40, 200
    >>> data = pd.DataFrame(
    ...     np.random.randn(n_samples, n_features),
    ...     index=[f"S{i}" for i in range(n_samples)],
    ...     columns=[f"met_{i}" for i in range(n_features)],
    ... )
    >>> sample_info = pd.DataFrame({
    ...     "batch": np.repeat(["B1", "B2"], n_samples // 2),
    ...     "treatment": np.tile(["ctrl", "treat"], n_samples // 2),
    ... }, index=data.index)
    >>> result = run_pvca(data, sample_info, ["batch", "treatment"], threshold=0.6)
    >>> print(result)
    """

    # ── Validate inputs ──────────────────────────────────────────────
    if not 0 < threshold <= 1:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")
 
    missing = set(batch_factors) - set(sample_info.columns)
    if missing:
        raise ValueError(
            f"batch_factors {missing} not found in sample_info columns"
        )
 
    if not data.index.equals(sample_info.index):
        raise ValueError(
            "data.index and sample_info.index must match (same samples, same order)"
        )
 
    # ── Build the ExpressionSet in R ─────────────────────────────────
    # pvca expects an ExpressionSet where:
    #   - assayData: features x samples matrix (note: transposed from our input)
    #   - phenoData: sample metadata as an AnnotatedDataFrame
    import rpy2.robjects as ro
    from rpy2.robjects.packages import importr
    importr("Biobase")
    importr("pvca")

    # Convert feature matrix to R (features x samples)
    expr_matrix = ro.r["matrix"](
        ro.FloatVector(_r_matrix_values(data)),
        nrow=data.shape[1],
        ncol=data.shape[0],
    )
    # Set dimnames
    ro.r.assign("expr_mat", expr_matrix)
    ro.r(
        f'rownames(expr_mat) <- c({",".join(repr(c) for c in data.columns)})'
    )
    ro.r(
        f'colnames(expr_mat) <- c({",".join(repr(s) for s in data.index)})'
    )
 
    # Build phenoData
    pheno_dict = {}
    for col in sample_info.columns:
        vals = sample_info[col].astype(str).tolist()
        pheno_dict[col] = ro.StrVector(vals)
 
    r_df = ro.DataFrame(pheno_dict)
    ro.r.assign("pheno_df", r_df)
    ro.r(
        f'rownames(pheno_df) <- c({",".join(repr(s) for s in sample_info.index)})'
    )
 
    # Create AnnotatedDataFrame and ExpressionSet
    ro.r(
        """
        pheno_ad <- new("AnnotatedDataFrame", data = pheno_df)
        eset <- ExpressionSet(assayData = expr_mat, phenoData = pheno_ad)
        """
    )
 
    # ── Run PVCA ─────────────────────────────────────────────────────
    batch_factors_r = ro.StrVector(batch_factors)
    ro.r.assign("batch_factors", batch_factors_r)
    ro.r.assign("pct_threshold", threshold)
 
    ro.r(
        """
        pvca_result <- pvcaBatchAssess(eset, batch.factors = batch_factors, threshold = pct_threshold)
        """
    )
 
    # ── Extract results ──────────────────────────────────────────────
    labels = list(ro.r("pvca_result$label"))
    values = list(ro.r("pvca_result$dat"))
 
    result = (
        pd.DataFrame({"source": labels, "variance_proportion": values})
        .sort_values("variance_proportion", ascending=False)
        .reset_index(drop=True)
    )
 
    return result
