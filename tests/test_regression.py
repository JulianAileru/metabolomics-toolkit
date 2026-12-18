import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf

from metabolomics_toolkit import DifferentialAbundance, MetaboliteRegression

CASE = ("group", "Case", "Control")
N = 80


@pytest.fixture
def toy():
    rng = np.random.default_rng(1)
    idx = [f"s{i}" for i in range(N)]
    meta = pd.DataFrame({
        "age": rng.normal(50, 10, N),
        "sex": rng.choice(["F", "M"], N),
        "batch": np.tile(["b1", "b2", "b3", "b4"], N // 4),
        "group": rng.choice(["Case", "Control"], N),
    }, index=idx)
    logs = rng.normal(12, 1, (N, 6))
    logs[:, 0] += 0.05 * meta["age"]
    logs[:, 1] += 0.8 * (meta["group"] == "Case")
    data = pd.DataFrame(2 ** logs, index=idx, columns=[f"f{i}" for i in range(6)])
    meta["bmi"] = 25 + 1.5 * (logs[:, 2] - 12) + rng.normal(0, 2, N)
    return data, meta


def merged(data, meta, feature):
    df = meta.copy()
    df["m"] = np.log2(data[feature] + 1)
    df["case"] = (df["group"] == "Case").astype(float)
    return df.dropna(subset=["m"])


def check(row, ref, term, rtol=1e-5):
    ci = ref.conf_int().loc[term]
    np.testing.assert_allclose(
        row[["estimate", "std_error", "p_value", "ci_low", "ci_high"]].astype(float),
        [ref.params[term], ref.bse[term], ref.pvalues[term], ci[0], ci[1]], rtol=rtol)


def test_linear_response_matches_statsmodels(toy):
    res = MetaboliteRegression(*toy).fit_linear("age", covariates=["sex", "C(batch)"])
    for f in res.index:
        check(res.loc[f], smf.ols("m ~ age + sex + C(batch)", merged(*toy, f)).fit(), "age")
    assert res.index[0] == "f0"


def test_linear_predictor_matches_statsmodels(toy):
    res = MetaboliteRegression(*toy).fit_linear("bmi", covariates=["age"], metabolite_as="predictor")
    for f in res.index:
        check(res.loc[f], smf.ols("bmi ~ m + age", merged(*toy, f)).fit(), "m")
    assert res.index[0] == "f2"


def test_logistic_matches_statsmodels(toy):
    reg = MetaboliteRegression(*toy)
    res = reg.fit_logistic(CASE, covariates=["age", "sex"])
    for f in res.index:
        ref = smf.logit("case ~ m + age + sex", merged(*toy, f)).fit(disp=0)
        check(res.loc[f], ref, "m")
        assert res.at[f, "odds_ratio"] == pytest.approx(np.exp(ref.params["m"]), rel=1e-5)
        # the diagnostic refit reports the same scale as the table
        assert reg.feature_summary(f).params[f] == pytest.approx(res.at[f, "estimate"], rel=1e-5)
    assert (res["n_level"] + res["n_ref"] == res["n"]).all()


def test_two_group_matches_differential_abundance(toy):
    data, meta = toy
    res = MetaboliteRegression(data, meta).fit_linear(CASE, covariates=["age"])
    da = DifferentialAbundance(data, meta).fit(CASE, covariates=["age"]).loc[res.index]
    np.testing.assert_allclose(res["estimate"], da["log2FC"])
    np.testing.assert_allclose(res["p_value"], da["p_value"])
    np.testing.assert_allclose(res["p_adj"], da["p_adj"])


def test_missing_values_dropped_per_feature(toy):
    data, meta = toy
    data.iloc[:15, 3] = np.nan
    res = MetaboliteRegression(data, meta).fit_linear("age", covariates=["sex"])
    assert res.at["f3", "n"] == N - 15 and res.at["f0", "n"] == N
    check(res.loc["f3"], smf.ols("m ~ age + sex", merged(data, meta, "f3")).fit(), "age")


@pytest.mark.parametrize("lost", ["b1", "b4"])
def test_covariate_level_lost_to_missingness(toy, lost):
    data, meta = toy
    data.loc[meta["batch"] == lost, "f3"] = np.nan
    res = MetaboliteRegression(data, meta).fit_linear("age", covariates=["C(batch)"])
    assert res.at["f3", "status"] == "ok"
    check(res.loc["f3"], smf.ols("m ~ age + C(batch)", merged(data, meta, "f3")).fit(), "age")


def test_failure_statuses_do_not_affect_fdr(toy):
    data, meta = toy
    clean = MetaboliteRegression(data, meta).fit_logistic(CASE)
    case = meta["group"] == "Case"
    bad = data.copy()
    bad["low"] = data["f0"].where(np.arange(N) < 5)
    bad["const"] = 100.0
    bad["perfect"] = np.where(case, 1000.0, 10.0) + np.arange(N)
    # quasi-complete: only cases have nonzero values
    bad["quasi"] = np.where(case & (np.arange(N) % 2 == 0), 1000.0, 0.0)
    res = MetaboliteRegression(bad, meta).fit_logistic(CASE)
    assert res["status"].drop(clean.index).to_dict() == {
        "low": "low_n", "const": "constant", "perfect": "separation", "quasi": "separation"}
    stats = ["estimate", "std_error", "p_value", "p_adj", "odds_ratio"]
    assert res.loc[["low", "const", "perfect", "quasi"], stats].isna().all(axis=None)
    np.testing.assert_allclose(res.loc[clean.index, "p_adj"], clean["p_adj"])


def test_rank_deficient(toy):
    data, meta = toy
    meta["age_months"] = meta["age"] * 12
    res = MetaboliteRegression(data, meta).fit_linear("age", covariates=["age_months"])
    assert (res["status"] == "rank_deficient").all()


def test_covariates_that_separate_outcome_raise(toy):
    data, meta = toy
    meta.loc[meta["batch"] == "b2", "group"] = "Case"
    with pytest.raises(ValueError, match="covariates alone"):
        MetaboliteRegression(data, meta).fit_logistic(CASE, covariates=["C(batch)"])


def test_standardize_rescales_only(toy):
    data, meta = toy
    reg = MetaboliteRegression(data, meta)
    sd = np.log2(data + 1).std()
    raw, std = (reg.fit_logistic(CASE, standardize=s).loc[data.columns] for s in (False, True))
    np.testing.assert_allclose(std["estimate"], raw["estimate"] * sd, rtol=1e-6)
    np.testing.assert_allclose(std["p_value"], raw["p_value"], rtol=1e-6)
    raw, std = (reg.fit_linear("age", standardize=s).loc[data.columns] for s in (False, True))
    np.testing.assert_allclose(std["estimate"], raw["estimate"] / sd)
    np.testing.assert_allclose(std["p_value"], raw["p_value"])


def test_input_errors(toy):
    data, meta = toy
    reg = MetaboliteRegression(data, meta)
    with pytest.raises(ValueError, match="fit_logistic"):
        reg.fit_linear(CASE, metabolite_as="predictor")
    with pytest.raises(ValueError, match="not numeric"):
        reg.fit_linear("sex")
    with pytest.raises(ValueError, match="not found"):
        reg.fit_linear("nope")
    with pytest.raises(ValueError, match="not found"):
        reg.fit_logistic(("group", "Case", "Typo"))
    with pytest.raises(ValueError, match="tuple"):
        reg.fit_logistic("group")
    with pytest.raises(ValueError, match="negative"):
        MetaboliteRegression(data - 1e6, meta).fit_linear("age")
    with pytest.raises(ValueError, match="first"):
        reg.feature_summary("f0")


@pytest.mark.parametrize("fit", [
    lambda r: r.fit_linear("age"),
    lambda r: r.fit_linear(CASE),
    lambda r: r.fit_linear("bmi", covariates=["sex"], metabolite_as="predictor"),
    lambda r: r.fit_logistic(CASE, covariates=["age", "sex"]),
])
def test_plots_run(toy, tmp_path, fit):
    reg = MetaboliteRegression(*toy)
    res = fit(reg)
    reg.volcano_plot(res, output_file=tmp_path / "v.png")
    reg.forest_plot(res, output_file=tmp_path / "f.png")
    reg.plot_feature("f1", output_file=tmp_path / "d.png")
    assert len(list(tmp_path.iterdir())) == 3
    plt.close("all")
