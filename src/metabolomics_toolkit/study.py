"""UntargetedStudy: one object holding a study's feature table, sample metadata,
annotations and MS/MS spectra, kept aligned through filtering."""

import copy
import dataclasses
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .annotations import FEATURE_ID, ONTOLOGY_LEVELS, get_best_match, level_rank, tidy_annotations
from .differential_abundance import DifferentialAbundance
from .multivariate import OPLSDA, pca_plot
from .normalization import TIC
from .qc import CV, D_ratio, detection_rate, generate_stats, run_pvca
from .regression import MetaboliteRegression


class UntargetedStudy:
    """
    A study's data, kept aligned: filtering features also filters their
    annotations and spectra, and filtering samples also filters metadata.
    Filters return a new study and leave the original unchanged.

    data : pd.DataFrame, samples x features
        Peak intensities. Decides which samples and features the study has.
    metadata : pd.DataFrame, optional
        Indexed by sample. Rows for samples not in `data` are dropped;
        samples without metadata (e.g. pooled QCs) are kept.
    annotations : pd.DataFrame, optional
        ADAP-KDB export: either every candidate match (feature IDs repeat;
        `get_best_match` is applied) or one best match per feature.
    msp : str, Path or spectral_annotation MspFile, optional
        MS/MS spectra. Needs the `msp` extra (spectral-annotation).
    mzml_dir : str or Path, optional
        Folder of raw mzML files. Stored for later use; nothing is read yet.
    ion_mode : 'P' or 'N'
        Passed to MspFile when reading `msp`.
    msp_id_field : 'auto' or str
        Spectrum field holding the feature ID, e.g. 'Name' or 'Comment'.
        'auto' picks the field that matches the most feature IDs.

    Attributes: data, metadata, features (per-feature annotation columns and
    n_msms), candidates (all annotation rows, if given), spectra (feature ->
    list of Spectrum), mzml_dir, history.
    """

    def __init__(self, data, metadata=None, annotations=None, msp=None, mzml_dir=None,
                 ion_mode='P', msp_id_field='auto'):
        for name, index in (('data.index (samples)', data.index), ('data.columns (features)', data.columns)):
            if not index.is_unique:
                raise ValueError(f"{name} contains duplicates: {list(index[index.duplicated()][:5])}")
        non_numeric = [c for c in data.columns if not pd.api.types.is_numeric_dtype(data[c])]
        if non_numeric:
            raise ValueError(f"data has {len(non_numeric)} non-numeric column(s), e.g. {non_numeric[:5]}; "
                             "move them to metadata")
        self.data = data
        self.metadata = self._align_metadata(metadata)
        self.features = pd.DataFrame(index=pd.Index(data.columns, name='feature'))
        self.candidates = None
        self.spectra = None
        self.mzml_dir = None
        self._regression = None

        if annotations is not None:
            self._add_annotations(annotations)
        if msp is not None:
            self._add_spectra(msp, ion_mode, msp_id_field)
        if mzml_dir is not None:
            self.mzml_dir = Path(mzml_dir)
            if not self.mzml_dir.is_dir():
                raise ValueError(f"mzml_dir is not a folder: {self.mzml_dir}")
        self._history = [{'step': 'start', 'samples': data.shape[0], 'features': data.shape[1]}]

    # ------------------------------------------------------------ building

    def _align_metadata(self, metadata):
        if metadata is None:
            return None
        if not metadata.index.is_unique:
            raise ValueError("metadata index (samples) contains duplicates")
        extra = metadata.index.difference(self.data.index)
        if len(extra):
            print(f"Metadata: dropping {len(extra)} sample(s) not in data")
        missing = self.data.index.difference(metadata.index)
        if len(missing):
            print(f"Metadata: {len(missing)} sample(s) in data have no metadata (e.g. {list(missing[:3])})")
        return metadata.loc[[s for s in self.data.index if s in metadata.index]]

    def _add_annotations(self, annotations):
        if FEATURE_ID not in annotations.columns:
            raise ValueError(f"annotations must be an ADAP-KDB export with a '{FEATURE_ID}' column")
        rows = annotations[annotations[FEATURE_ID].notna()]
        extra = pd.Index(rows[FEATURE_ID].unique()).difference(self.data.columns)
        if len(extra):
            print(f"Annotations: dropping {len(extra)} feature(s) not in data (e.g. {list(extra[:3])})")
        if rows[FEATURE_ID].duplicated().any():
            self.candidates = rows[rows[FEATURE_ID].isin(self.data.columns)]
            best = get_best_match(self.candidates)
        else:
            best = rows
        tidy = tidy_annotations(best).reindex(self.data.columns)
        tidy.index.name = 'feature'
        print(f"Annotations: {tidy['ontology_level'].notna().sum()} of {len(tidy)} features have an ontology level")
        self.features = self.features.join(tidy)

    def _add_spectra(self, msp, ion_mode, id_field):
        if isinstance(msp, (str, Path)):
            try:
                from spectral_annotation.msp import MspFile
            except ImportError as e:
                raise ImportError("Reading MSP files needs spectral-annotation: "
                                  "pip install 'metabolomics-toolkit[msp]'") from e
            msp = MspFile(msp, ion_mode=ion_mode)
        spectra = list(msp)

        fields = [_spectrum_fields(s) for s in spectra]
        features = set(self.data.columns)
        if id_field == 'auto':
            counts = pd.Series([k for f in fields for k, v in f.items() if v in features]).value_counts()
            if counts.empty:
                raise ValueError("No MSP spectrum field matches a feature ID in data; pass msp_id_field")
            id_field = counts.index[0]
        key = id_field.lower()

        by_feature = {}
        for spectrum, f in zip(spectra, fields):
            feature = f.get(key)
            if feature in features:
                by_feature.setdefault(feature, []).append(spectrum)
        n_kept = sum(map(len, by_feature.values()))
        if not n_kept:
            raise ValueError(f"No MSP spectrum has a feature ID from data in field '{id_field}'")
        print(f"MSP: matched {n_kept} of {len(spectra)} spectra to {len(by_feature)} features "
              f"by '{id_field}'; dropped {len(spectra) - n_kept}")
        self.spectra = by_feature
        self._msp_ion_mode = msp.ion_mode
        self.features['n_msms'] = [len(by_feature.get(f, [])) for f in self.data.columns]

    # ------------------------------------------------------------- display

    @property
    def history(self):
        """Each step so far with the sample and feature counts after it."""
        return pd.DataFrame(self._history)

    @property
    def mzml_files(self):
        """The .mzML files in mzml_dir."""
        if self.mzml_dir is None:
            raise ValueError("This study has no mzml_dir")
        return sorted(p for p in self.mzml_dir.iterdir() if p.suffix.lower() == '.mzml')

    def __repr__(self):
        lines = [f"UntargetedStudy: {self.data.shape[0]} samples x {self.data.shape[1]} features"]
        if self.metadata is not None:
            lines.append(f"  metadata: {self.metadata.shape[1]} columns, {len(self.metadata)} samples")
        if 'ontology_level' in self.features:
            counts = self.features['ontology_level'].value_counts()
            levels = ', '.join(f"{lv} {counts[lv]}" for lv in ONTOLOGY_LEVELS if lv in counts)
            lines.append(f"  annotations: {levels}; none {self.features['ontology_level'].isna().sum()}")
        if self.spectra is not None:
            lines.append(f"  MS/MS: {sum(map(len, self.spectra.values()))} spectra for "
                         f"{len(self.spectra)} features")
        if self.mzml_dir is not None:
            lines.append(f"  mzML: {self.mzml_dir}")
        if len(self._history) > 1:
            lines.append("  steps: " + " -> ".join(h['step'] for h in self._history[1:]))
        return "\n".join(lines)

    # ------------------------------------------------- filters (new study)

    def _derive(self, step, data=None, features=None):
        new = copy.copy(self)
        new.data = self.data if data is None else data
        if features is not None:
            new.data = new.data.loc[:, features]
            new.features = self.features.loc[features]
            if self.spectra is not None:
                new.spectra = {f: self.spectra[f] for f in features if f in self.spectra}
            if self.candidates is not None:
                new.candidates = self.candidates[self.candidates[FEATURE_ID].isin(features)]
        if self.metadata is not None:
            new.metadata = self.metadata.loc[[s for s in new.data.index if s in self.metadata.index]]
        new._regression = None
        new._history = self._history + [{'step': step, 'samples': new.data.shape[0],
                                         'features': new.data.shape[1]}]
        return new

    def _feature_list(self, keep):
        if isinstance(keep, pd.Series) and keep.dtype == bool:
            keep = keep.index[keep]
        keep = set(keep)
        unknown = keep - set(self.data.columns)
        if unknown:
            raise KeyError(f"{len(unknown)} feature(s) not in this study, e.g. {sorted(unknown)[:3]}")
        return [f for f in self.data.columns if f in keep]

    def filter_features(self, features, step='filter_features'):
        """Keep the given features: a list of IDs, or a boolean Series indexed by feature."""
        return self._derive(step, features=self._feature_list(features))

    def filter_samples(self, samples, step='filter_samples'):
        """Keep the given samples: a list of IDs, or a boolean Series indexed by sample."""
        if isinstance(samples, pd.Series) and samples.dtype == bool:
            samples = samples.index[samples]
        samples = set(samples)
        unknown = samples - set(self.data.index)
        if unknown:
            raise KeyError(f"{len(unknown)} sample(s) not in this study, e.g. {sorted(unknown)[:3]}")
        return self._derive(step, data=self.data.loc[[s for s in self.data.index if s in samples]])

    def filter_annotation(self, min_level='PD_A', exclude_ties=False):
        """
        Keep features annotated at `min_level` or better (ONTOLOGY_LEVELS
        order). Unannotated and NM features are dropped. exclude_ties=True
        also drops features whose best match ties between several compounds
        (features loaded from a best-match table have no tie count and are
        kept).
        """
        self._need('ontology_level', 'annotations')
        if min_level not in ONTOLOGY_LEVELS[:-1]:
            raise ValueError(f"min_level must be one of {ONTOLOGY_LEVELS[:-1]}")
        rank = level_rank(self.features['ontology_level']).set_axis(self.features.index)
        keep = rank <= ONTOLOGY_LEVELS.index(min_level)
        if exclude_ties:
            keep &= ~(self.features['n_tied_compounds'] > 1)
        return self._derive(f"annotation>={min_level}" + (" no ties" if exclude_ties else ""),
                            features=self._feature_list(keep))

    def filter_msms(self, min_spectra=1):
        """Keep features with at least `min_spectra` MS/MS spectra."""
        self._need('n_msms', 'msp')
        return self._derive(f"msms>={min_spectra}",
                            features=self._feature_list(self.features['n_msms'] >= min_spectra))

    def filter_cv(self, threshold=30, qc='_NIST_', filter_by='nonparametric', log2=False):
        """Keep features with QC CV (%) <= threshold. See qc.CV; features with no CV are dropped."""
        table = CV(self.data, log2=log2, qc=self._qc(qc))
        column = 'CV_parametric' if filter_by == 'parametric' else 'CV_nonparametric'
        return self._derive(f"CV<={threshold}", features=self._feature_list(table[column] <= threshold))

    def filter_d_ratio(self, threshold=50, qc='_NIST_', biological='_S_', filter_by='nonparametric'):
        """Keep features with D-ratio (%) <= threshold. See qc.D_ratio."""
        table = D_ratio(self.data, qc=self._qc(qc), biological=biological)
        column = 'D_ratio_parametric' if filter_by == 'parametric' else 'D_ratio_nonparametric'
        return self._derive(f"D_ratio<={threshold}", features=self._feature_list(table[column] <= threshold))

    def filter_detection_rate(self, min_rate=80, qc='_NIST_'):
        """Keep features detected (non-missing) in at least min_rate % of QC samples."""
        rate = detection_rate(self.data, qc=self._qc(qc))
        return self._derive(f"detection>={min_rate}", features=self._feature_list(rate >= min_rate))

    def tic(self, scale=True):
        """Total ion current normalization (normalization.TIC)."""
        return self._derive('tic', data=TIC(self.data, scale=scale))

    def _qc(self, qc):
        if not self.data.index.str.contains(qc).any():
            raise ValueError(f"No sample name contains the QC pattern {qc!r}")
        return qc

    def _need(self, column, source):
        if column not in self.features:
            raise ValueError(f"This study has no {source}")

    # ---------------------------------------------------------- annotation

    def annotate(self, table):
        """Add the study's per-feature columns to a table indexed by feature ID."""
        extra = self.features.columns.difference(table.columns, sort=False)
        out = table.join(self.features[extra])
        out.attrs = dict(table.attrs)
        return out

    def feature_names(self, name_level='PD_A'):
        """Compound name for features annotated at `name_level` or better; NaN otherwise."""
        if 'compound' not in self.features:
            return pd.Series(np.nan, index=self.features.index, dtype=object)
        if name_level not in ONTOLOGY_LEVELS[:-1]:
            raise ValueError(f"name_level must be one of {ONTOLOGY_LEVELS[:-1]}")
        rank = level_rank(self.features['ontology_level']).set_axis(self.features.index)
        return self.features['compound'].where(rank <= ONTOLOGY_LEVELS.index(name_level))

    # ------------------------------------------------------------- MS/MS

    def get_spectra(self, feature):
        """All MS/MS spectra for a feature (empty list if none)."""
        if self.spectra is None:
            raise ValueError("This study has no msp")
        if feature not in self.data.columns:
            raise KeyError(f"Feature {feature!r} not in this study")
        return self.spectra.get(feature, [])

    def plot_msms(self, feature, spectrum='most_intense', top_peaks=5, output_file=None):
        """
        Stick plot of one MS/MS spectrum for a feature, relative to its
        largest peak. `spectrum` is an index into get_spectra(feature), or
        'most_intense' for the spectrum with the highest total intensity.
        The precursor m/z is dashed; the `top_peaks` largest peaks are
        labelled. Returns the matplotlib Figure.
        """
        spectra = self.get_spectra(feature)
        if not spectra:
            raise ValueError(f"Feature {feature!r} has no MS/MS spectra")
        if spectrum == 'most_intense':
            spectrum = int(np.argmax([sum(i for _, i in s.Peaks) for s in spectra]))
        chosen = spectra[spectrum]
        if not chosen.Peaks:
            raise ValueError(f"Spectrum {spectrum} of {feature!r} has no peaks")
        mz, intensity = np.array(chosen.Peaks, dtype=float).T
        relative = 100 * intensity / intensity.max()

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.vlines(mz, 0, relative, color='#1f77b4', lw=1.2)
        if chosen.PrecursorMz:
            ax.axvline(chosen.PrecursorMz, ls='--', c='grey', lw=1, label=f"precursor {chosen.PrecursorMz:.4f}")
            ax.legend(fontsize=8, frameon=False)
        for i in np.argsort(relative)[::-1][:top_peaks]:
            ax.annotate(f"{mz[i]:.4f}", (mz[i], relative[i]), xytext=(0, 2), textcoords='offset points',
                        ha='center', fontsize=7)
        ax.set(xlabel='m/z', ylabel='Relative intensity (%)', ylim=(0, 110))
        ax.spines[['top', 'right']].set_visible(False)
        info = self.features.loc[feature]
        name = info.get('compound')
        level = info.get('ontology_level')
        label = f"{name} ({level})" if isinstance(name, str) else (level if isinstance(level, str) else 'no annotation')
        ax.set_title(f"{feature}: {label}\nspectrum {spectrum + 1} of {len(spectra)}", fontsize=10)
        fig.tight_layout()
        if output_file:
            fig.savefig(output_file, bbox_inches='tight', dpi=150)
        return fig

    def write_msp(self, path):
        """
        Write every spectrum of the study's current features to an MSP file,
        each named by its feature ID. Returns the number of spectra written.
        """
        if self.spectra is None:
            raise ValueError("This study has no msp")
        from spectral_annotation.msp import MspFile
        spectra = [dataclasses.replace(s, Name=f) for f in self.data.columns for s in self.spectra.get(f, [])]
        Path(path).write_text(MspFile(path=None, ion_mode=self._msp_ion_mode, spectra=spectra).to_msp())
        return len(spectra)

    # ----------------------------------------------------------- analyses

    def _need_metadata(self):
        if self.metadata is None:
            raise ValueError("This study has no metadata")
        return self.metadata

    def qc_stats(self, qc='_NIST_', biological='_S_', **kwargs):
        """qc.generate_stats on this study's data."""
        return generate_stats(self.data, qc=self._qc(qc), biological=biological, **kwargs)

    def pvca(self, batch_factors, threshold=0.3):
        """qc.run_pvca, using samples with every batch factor present."""
        metadata = self._need_metadata()
        complete = metadata.dropna(subset=list(batch_factors))
        dropped = len(self.data) - len(complete)
        if dropped:
            print(f"PVCA: dropping {dropped} sample(s) without {list(batch_factors)}")
        return run_pvca(self.data.loc[complete.index], complete, list(batch_factors), threshold=threshold)

    def pca_plot(self, hue, **kwargs):
        """multivariate.pca_plot; `hue` is a metadata column or list of them."""
        return pca_plot(self.data, self._need_metadata(), [hue] if isinstance(hue, str) else hue, **kwargs)

    def oplsda(self, y_var, **kwargs):
        """multivariate.OPLSDA. VIP scores can be passed to `annotate`."""
        return OPLSDA(self.data, self._need_metadata(), y_var=y_var, **kwargs)

    def fit_differential(self, contrast, **kwargs):
        """DifferentialAbundance(...).fit, with the study's feature columns added."""
        results = DifferentialAbundance(self.data, self._need_metadata()).fit(contrast, **kwargs)
        return self.annotate(results)

    def fit_linear(self, variable, **kwargs):
        """MetaboliteRegression.fit_linear, with the study's feature columns added."""
        self._regression = MetaboliteRegression(self.data, self._need_metadata())
        return self.annotate(self._regression.fit_linear(variable, **kwargs))

    def fit_logistic(self, outcome, **kwargs):
        """MetaboliteRegression.fit_logistic, with the study's feature columns added."""
        self._regression = MetaboliteRegression(self.data, self._need_metadata())
        return self.annotate(self._regression.fit_logistic(outcome, **kwargs))

    def feature_summary(self, feature):
        """Statsmodels result for one feature from the most recent fit_linear / fit_logistic."""
        return self._last_regression().feature_summary(feature)

    def plot_feature(self, feature, **kwargs):
        """Diagnostic plots for one feature from the most recent fit_linear / fit_logistic."""
        return self._last_regression().plot_feature(feature, **kwargs)

    def _last_regression(self):
        if self._regression is None:
            raise ValueError("Run fit_linear or fit_logistic on this study first")
        return self._regression

    # -------------------------------------------------------------- plots

    def volcano_plot(self, results, name_level='PD_A', **kwargs):
        """
        Volcano plot of fit_differential / fit_linear / fit_logistic results,
        labelled with compound names for features at `name_level` or better.
        Other arguments go to the underlying volcano_plot.
        """
        labels = self.feature_names(name_level)
        if 'log2FC' in results.columns or 'FC' in results.columns:
            return DifferentialAbundance.volcano_plot(results, labels=labels, **kwargs)
        return MetaboliteRegression.volcano_plot(results, labels=labels, **kwargs)

    def forest_plot(self, results, name_level='PD_A', **kwargs):
        """MetaboliteRegression.forest_plot with compound names, as in volcano_plot."""
        return MetaboliteRegression.forest_plot(results, labels=self.feature_names(name_level), **kwargs)


def _spectrum_fields(spectrum):
    """Lower-cased field -> value for a spectrum's Name, Comments and unparsed fields."""
    fields = {'name': spectrum.Name, 'comments': spectrum.Comments}
    for entry in spectrum.Unannotated or []:
        for key, value in entry.items():
            fields.setdefault(key.lower(), value)
    return {k: v.strip() if isinstance(v, str) else v for k, v in fields.items() if v}
