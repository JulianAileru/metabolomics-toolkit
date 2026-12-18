import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from metabolomics_toolkit import (CV, DifferentialAbundance, MetaboliteRegression, UntargetedStudy,
                                  get_best_match, tidy_annotations)

pytest.importorskip("spectral_annotation", reason="MSP support needs spectral-annotation")
from spectral_annotation.msp import MspFile  # noqa: E402

CASE = ("group", "Case", "Control")
HMDB = "HMDB (v5) Experimental MS/MS Spectra"
COLUMNS = ["Query Signal Name", "Ontology Level", "Fragmentation Score by matching with Experimental spectra",
           "Retention Time Error (min)", "Precursor Mass Error (ppm)", "Library Category", "Compound Name",
           "Matching Adduct", "Chemical Formula", "HMDB ID", "Kegg ID", "PubChem ID"]


def row(feature, level, compound, msms=0.0, rt=0.0, ppm=0.0, library="Other", hmdb=None):
    return [feature, level, msms, rt, ppm, library, compound, "[M+H]+", "C1", hmdb, None, 1.0]


# Each feature isolates one ranking rule; the expected winner is listed first
# in the comment and placed second in the table, so row order can't explain it.
CANDIDATES = pd.DataFrame([
    row("f0", "PD_D", "Foo"), row("f0", "OL_1", "1 (Alanine)"),                      # level
    row("f1", "NM", "Nope"), row("f1", "PD_D", "Tie A"), row("f1", "PD_D", "Tie B"),   # tie of 2
    row("f2", "OL_2a", "Low", msms=500), row("f2", "OL_2a", "High", msms=900),          # MS/MS score
    row("f3", "PD_A", "Far", rt=0.10), row("f3", "PD_A", "Near", rt=-0.05),             # |RT error|
    row("f4", "NM", "N"), row("f4", "PD_C", "C"), row("f4", "PD_B", "B"),               # PD_B > PD_C > NM
    row("f5", "NM", "0 (Placeholder)", ppm=0.0),                                        # no match
    row("f6", "PD_A", "Other lib"), row("f6", "PD_A", "Hmdb lib", library=HMDB),        # library
    row("f7", "PD_D", "Off", ppm=5), row("f7", "PD_D", "On", ppm=-1),                   # |ppm error|
    row("PID", "PD_D", "junk"),                                                         # not a feature
], columns=COLUMNS)
BEST = {"f0": "Alanine", "f1": "Tie A", "f2": "High", "f3": "Near", "f4": "B", "f6": "Hmdb lib", "f7": "On"}


def msp_text(id_field="Name"):
    blocks = []
    for feature, peaks in [("f0", [(50.0, 10.0), (90.0, 100.0)]), ("f0", [(60.0, 5.0)]),
                           ("f2", [(70.0, 20.0), (80.0, 40.0)]), ("not_a_feature", [(10.0, 1.0)])]:
        head = f"Name: {feature}" if id_field == "Name" else f"Name: Unknown ({feature})\nComment: {feature}"
        lines = "\n".join(f"{mz} {i}" for mz, i in peaks)
        blocks.append(f"{head}\nPrecursorMZ: 100.5\nNum Peaks: {len(peaks)}\n{lines}")
    return "\n\n".join(blocks) + "\n"


@pytest.fixture
def toy(tmp_path):
    rng = np.random.default_rng(0)
    qc = [f"run_NIST_{i}" for i in range(4)]
    bio = [f"run_S_{i}" for i in range(40)]
    features = [f"f{i}" for i in range(10)]
    logs = rng.normal(12, 1, (44, 10))
    logs[:4] = 12 + rng.normal(0, 0.05, (4, 10))      # tight QCs ...
    logs[:4, 9] = 12 + rng.normal(0, 2, 4)            # ... except f9
    meta = pd.DataFrame({"group": np.tile(["Case", "Control"], 20), "age": rng.normal(50, 10, 40)}, index=bio)
    logs[4:, 0] += 1.5 * (meta["group"] == "Case").values
    data = pd.DataFrame(2 ** logs, index=qc + bio, columns=features)
    msp = tmp_path / "spectra.msp"
    msp.write_text(msp_text())
    return data, meta, msp


@pytest.fixture
def study(toy):
    data, meta, msp = toy
    return UntargetedStudy(data, meta, CANDIDATES, msp=msp)


# ------------------------------------------------------------- annotations

def test_best_match_ranking():
    best = get_best_match(CANDIDATES).set_index("Query Signal Name")
    for feature, compound in BEST.items():
        assert compound in best.at[feature, "Compound Name"], feature
    assert best.at["f1", "n_tied_compounds"] == 2
    assert (best.drop(index="f1")["n_tied_compounds"] == 1).all()


def test_best_match_needs_adap_columns():
    with pytest.raises(ValueError, match="missing column"):
        get_best_match(CANDIDATES.drop(columns="Ontology Level"))


def test_tidy_annotations():
    tidy = tidy_annotations(get_best_match(CANDIDATES))
    assert tidy.at["f0", "compound"] == "Alanine"
    assert tidy.at["f0", "pubchem"] == "1"
    assert tidy.at["f5", "ontology_level"] == "NM"
    assert tidy.loc["f5"].drop(["ontology_level", "n_tied_compounds"]).isna().all()
    with pytest.raises(ValueError, match="get_best_match"):
        tidy_annotations(CANDIDATES)


def test_raw_and_best_match_input_agree(toy):
    data, meta, _ = toy
    raw = UntargetedStudy(data, meta, CANDIDATES)
    best = UntargetedStudy(data, meta, get_best_match(CANDIDATES).drop(columns="n_tied_compounds"))
    assert raw.candidates is not None and best.candidates is None
    pd.testing.assert_series_equal(raw.features["compound"], best.features["compound"])
    assert best.features["n_tied_compounds"].isna().all()
    assert "PID" not in raw.features.index
    assert raw.features.loc[["f8", "f9"], "ontology_level"].isna().all()


# ------------------------------------------------------------------- MSP

@pytest.mark.parametrize("id_field", ["Name", "Comment"])
def test_msp_id_detection(toy, tmp_path, id_field):
    data, meta, _ = toy
    path = tmp_path / f"{id_field}.msp"
    path.write_text(msp_text(id_field))
    st = UntargetedStudy(data, meta, msp=path)
    assert st.features["n_msms"].to_dict() == {f"f{i}": {0: 2, 2: 1}.get(i, 0) for i in range(10)}
    assert set(st.spectra) == {"f0", "f2"}


def test_msp_id_field_override(toy, tmp_path):
    data, meta, _ = toy
    path = tmp_path / "comment.msp"
    path.write_text(msp_text("Comment"))
    assert UntargetedStudy(data, msp=path, msp_id_field="Comment").features["n_msms"].sum() == 3
    with pytest.raises(ValueError, match="No MSP spectrum"):
        UntargetedStudy(data, msp=path, msp_id_field="Name")


def test_msp_accepts_mspfile(toy):
    data, _, msp = toy
    st = UntargetedStudy(data, msp=MspFile(msp, ion_mode="P"))
    assert st.features["n_msms"].sum() == 3


def test_write_msp_round_trip(study, tmp_path):
    kept = study.filter_features(["f2", "f0"])
    out = tmp_path / "out.msp"
    assert kept.write_msp(out) == 3
    back = MspFile(out, ion_mode="P").spectra
    expected = [(f, s.Peaks) for f in ["f0", "f2"] for s in study.spectra[f]]
    assert [(s.Name, s.Peaks) for s in back] == expected
    assert study.spectra["f0"][0].Name == "f0"     # originals untouched


# --------------------------------------------------------------- filtering

def test_filters_keep_tables_aligned(study):
    st = study.filter_annotation("PD_D").filter_msms().filter_samples(study.data.index[:30])
    assert list(st.data.columns) == ["f0", "f2"]
    assert list(st.features.index) == ["f0", "f2"]
    assert set(st.spectra) == {"f0", "f2"}
    assert set(st.candidates["Query Signal Name"]) == {"f0", "f2"}
    assert list(st.metadata.index) == [s for s in st.data.index if s in study.metadata.index]
    assert st.history["step"].tolist() == ["start", "annotation>=PD_D", "msms>=1", "filter_samples"]
    assert st.history["features"].tolist() == [10, 7, 2, 2]
    assert study.data.shape == (44, 10) and len(study.spectra) == 2   # original unchanged


@pytest.mark.parametrize("level,expected", [
    ("OL_1", ["f0"]), ("OL_2a", ["f0", "f2"]), ("PD_A", ["f0", "f2", "f3", "f6"]),
    ("PD_B", ["f0", "f2", "f3", "f4", "f6"]), ("PD_D", ["f0", "f1", "f2", "f3", "f4", "f6", "f7"]),
])
def test_filter_annotation_levels(study, level, expected):
    assert list(study.filter_annotation(level).data.columns) == expected


def test_filter_annotation_ties_and_errors(study, toy):
    assert "f1" not in study.filter_annotation("PD_D", exclude_ties=True).data.columns
    with pytest.raises(ValueError, match="min_level"):
        study.filter_annotation("NM")
    with pytest.raises(ValueError, match="no annotations"):
        UntargetedStudy(toy[0]).filter_annotation()


def test_qc_filters_match_functions(study):
    expected = CV(study.data, qc="_NIST_", threshold=30, apply_filter=True).columns
    kept = study.filter_cv(30)
    assert list(kept.data.columns) == list(expected) and "f9" not in expected
    data = study.data.copy()
    data.iloc[:3, 4] = np.nan
    assert "f4" not in UntargetedStudy(data).filter_detection_rate(80).data.columns
    with pytest.raises(ValueError, match="QC pattern"):
        study.filter_cv(qc="_POOL_")


def test_feature_and_sample_selection(study):
    assert list(study.filter_features(study.features["n_msms"] > 0).data.columns) == ["f0", "f2"]
    with pytest.raises(KeyError):
        study.filter_features(["nope"])
    tic = study.tic()
    assert np.allclose(tic.data.sum(axis=1), study.data.sum(axis=1).mean())


# ---------------------------------------------------------- analyses, plots

def test_wrappers_match_originals(study):
    res = study.fit_logistic(CASE, covariates=["age"])
    plain = MetaboliteRegression(study.data, study.metadata).fit_logistic(CASE, covariates=["age"])
    pd.testing.assert_frame_equal(res[plain.columns], plain)
    assert res.at["f0", "compound"] == "Alanine" and res.index[0] == "f0"
    assert res.attrs == plain.attrs
    assert study.feature_summary("f0").params["f0"] == pytest.approx(res.at["f0", "estimate"])

    diff = study.fit_differential(CASE)
    plain = DifferentialAbundance(study.data, study.metadata).fit(CASE)
    pd.testing.assert_frame_equal(diff[plain.columns], plain)


def test_plots_use_names(study, tmp_path):
    res = study.fit_linear(CASE)
    fig = study.volcano_plot(res, top_n=10)
    texts = {t.get_text() for t in fig.axes[0].texts}
    assert "Alanine" in texts and "f1" in texts and "Tie A" not in texts   # PD_D not named
    fig = study.forest_plot(res, top_n=10, name_level="PD_D")
    ticks = {t.get_text() for t in fig.axes[0].get_yticklabels()}
    assert {"Alanine", "Tie A", "f8"} <= ticks
    study.plot_msms("f0", output_file=tmp_path / "msms.png")
    study.plot_msms("f0", spectrum=1)
    with pytest.raises(ValueError, match="no MS/MS"):
        study.plot_msms("f1")
    plt.close("all")


def test_duplicate_names_get_ids():
    from metabolomics_toolkit.differential_abundance import display_names
    assert display_names(["a", "b", "c"], {"a": "X", "b": "X"}) == ["X (a)", "X (b)", "c"]


def test_pvca_wrapper(study):
    """Samples without metadata (the QCs) are dropped before run_pvca."""
    pytest.importorskip("rpy2")
    rng = np.random.default_rng(1)
    data = pd.DataFrame(rng.normal(14, 1, (44, 200)), index=study.data.index)  # PVCA needs many features
    meta = study.metadata.assign(batch=np.repeat(["B1", "B2"], 20))
    out = UntargetedStudy(data, meta).pvca(["batch", "group"], threshold=0.6)
    assert set(out["source"]) >= {"batch", "group", "resid"}


# ------------------------------------------------------------------ errors

def test_construction_errors(toy, tmp_path):
    data, meta, _ = toy
    with pytest.raises(ValueError, match="non-numeric"):
        UntargetedStudy(data.assign(label="x"))
    with pytest.raises(ValueError, match="duplicates"):
        UntargetedStudy(pd.concat([data, data.iloc[:1]]))
    with pytest.raises(ValueError, match="ADAP-KDB"):
        UntargetedStudy(data, annotations=pd.DataFrame({"x": [1]}))
    with pytest.raises(ValueError, match="mzml_dir"):
        UntargetedStudy(data, mzml_dir=tmp_path / "missing")
    with pytest.raises(ValueError, match="no metadata"):
        UntargetedStudy(data).fit_linear("age")


def test_mzml_dir(toy, tmp_path):
    (tmp_path / "a.mzML").write_text("")
    (tmp_path / "b.txt").write_text("")
    st = UntargetedStudy(toy[0], mzml_dir=tmp_path)
    assert [p.name for p in st.mzml_files] == ["a.mzML"]
    assert "mzML" in repr(st)
