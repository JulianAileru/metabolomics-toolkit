"""Per-metabolite linear and logistic regression with covariates."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
from scipy import stats
from scipy.optimize import linprog
from sklearn.metrics import roc_auc_score, roc_curve
from statsmodels.tools.sm_exceptions import PerfectSeparationError

from .differential_abundance import DifferentialAbundance, display_names

_POSITIVE, _NEGATIVE, _NEUTRAL = '#d62728', '#1f77b4', '#7f7f7f'  # as in DifferentialAbundance.volcano_plot


class MetaboliteRegression:
    """
    Fits one regression model per metabolite, with optional covariates.

    fit_linear   : metabolite ~ variable + covariates, or
                   numeric outcome ~ metabolite + covariates
    fit_logistic : two-level outcome ~ metabolite + covariates (odds ratios)

    Samples are assumed independent: with several samples per subject the
    standard errors will generally be wrong.

    data : pd.DataFrame, shape (n_samples, n_features)
        Peak intensity matrix, samples x signals.
    metadata : pd.DataFrame
        Sample metadata indexed by sample, holding outcomes, exposures and
        covariates.

    Each feature uses the samples in which it was measured. Features that
    can't be fitted get NaN statistics, are left out of the FDR correction,
    and say why in the 'status' column:
        low_n          - fewer than min_n samples, or no residual df
        constant       - the metabolite or the outcome doesn't vary
        rank_deficient - the effect can't be separated from the covariates
        separation     - the outcome is predicted perfectly for some or all
                         samples, so the odds ratio is infinite or unstable
        not_converged  - the logistic fit failed for another reason
    """

    def __init__(self, data, metadata):
        for name, index in (('data.index', data.index), ('data.columns', data.columns),
                            ('metadata.index', metadata.index)):
            if not index.is_unique:
                raise ValueError(f"{name} contains duplicates")
        self.data = data
        self.metadata = metadata
        self.results_ = {}
        self.last_model_ = None
        self._last = None

    # ------------------------------------------------------------- fitting

    def fit_linear(self, variable, covariates=None, metabolite_as='response', applylog=True,
                   pseudocount=1, standardize=False, min_n=10, conf_level=0.95):
        """
        Ordinary least squares for every metabolite.

        variable : str or tuple (column, level, reference)
            Numeric metadata column, or a two-group comparison (only with
            metabolite_as='response').
        covariates : list[str], optional
            Patsy terms to adjust for, e.g. ['age', 'sex', 'C(batch)']. Wrap
            number-coded categories in C(), or they are treated as continuous.
        metabolite_as : 'response' or 'predictor'
            'response':  metabolite ~ variable + covariates. The estimate is
                the change in the metabolite per unit of `variable` (or level
                minus reference).
            'predictor': variable ~ metabolite + covariates. The estimate is
                the change in `variable` per unit of the metabolite.
        applylog : bool
            log2(x + pseudocount) the metabolite, so one unit is a doubling.
            With pseudocount=0, zeros are treated as missing.
        standardize : bool
            Scale the metabolite to SD 1 (after any log) within each fit, so
            its unit is 1 SD. p-values don't change.
        min_n : int
            Minimum number of samples for a feature to be fitted.
        conf_level : float
            Confidence level of ci_low / ci_high.

        Returns a DataFrame indexed by signal, sorted by p_value: estimate,
        std_error, statistic (t), p_value, p_adj (BH), ci_low, ci_high, n,
        status. Also cached in `self.results_`, keyed by model formula.
        """
        if metabolite_as not in ('response', 'predictor'):
            raise ValueError(f"metabolite_as must be 'response' or 'predictor', got {metabolite_as!r}")
        if metabolite_as == 'predictor' and not isinstance(variable, str):
            raise ValueError("a two-group outcome needs logistic regression; use fit_logistic")
        return self._fit('linear', variable, covariates, metabolite_as, applylog,
                         pseudocount, standardize, min_n, conf_level)

    def fit_logistic(self, outcome, covariates=None, applylog=True, pseudocount=1,
                     standardize=False, min_n=10, conf_level=0.95):
        """
        Logistic regression, outcome ~ metabolite + covariates, for every
        metabolite.

        outcome : tuple (column, level, reference)
            `level` is modelled as the event, so an odds ratio above 1 means
            higher metabolite values go with higher odds of `level`.

        Other arguments are as in `fit_linear`. With the defaults the odds
        ratio is per doubling of the metabolite; with standardize=True, per SD.

        Returns the same columns as `fit_linear`, where estimate and its
        interval are log odds and statistic is a Wald z, plus odds_ratio,
        or_ci_low, or_ci_high, n_level and n_ref.
        """
        if isinstance(outcome, str):
            raise ValueError("outcome must be a tuple (column, level, reference)")
        return self._fit('logistic', outcome, covariates, 'predictor', applylog,
                         pseudocount, standardize, min_n, conf_level)

    def _fit(self, kind, variable, covariates, metabolite_as, applylog, pseudocount,
             standardize, min_n, conf_level):
        if isinstance(covariates, str):
            raise ValueError("covariates must be a list, e.g. ['age', 'sex']")
        if not 0 < conf_level < 1:
            raise ValueError(f"conf_level must be between 0 and 1, got {conf_level}")
        covariates = list(covariates or [])

        target, label = self._resolve_variable(variable)
        design = self._covariate_design(target, covariates)
        target = target.loc[design.index]
        Y = self._metabolite_values(design.index, applylog, pseudocount)

        if kind == 'logistic':
            if target.nunique() < 2:
                raise ValueError(f"Only one outcome group is left for {label}")
            if self._is_separated(target.values, self._independent_columns(design).values):
                raise ValueError("the covariates alone predict the outcome perfectly for some samples (for example, "
                                 "a batch containing only one group); drop or merge those covariate levels")

        unit = ('SD of ' if standardize else '') + ('log2 ' if applylog else '') + 'metabolite'
        left, right = ('metabolite', label) if metabolite_as == 'response' else (label, 'metabolite')
        formula = ' + '.join([f"{left} ~ {right}"] + covariates)
        spec = dict(kind=kind, metabolite_as=metabolite_as, target=target, design=design, Y=Y, label=label,
                    variable=variable, covariates=covariates, standardize=standardize, min_n=min_n, unit=unit,
                    formula=formula)

        alpha = 1 - conf_level
        rows = [self._result_row(self._fit_feature(spec, f), kind, alpha) for f in Y.columns]
        results = pd.DataFrame(rows, index=Y.columns)
        results.insert(4, 'p_adj', DifferentialAbundance.benjamini_hochberg(results['p_value'].values))
        results = results.sort_values('p_value')

        if kind == 'logistic':
            effect = f'per {unit}' if standardize else ('per doubling' if applylog else 'per unit of metabolite')
        elif metabolite_as == 'response':
            effect = (f'Change in {unit} per unit of {label}' if isinstance(variable, str)
                      else f'Difference in {unit} ({label})')
        else:
            effect = f'Change in {label} per ' + (unit if standardize or not applylog else 'doubling of metabolite')
        results.attrs = {'formula': formula, 'effect': effect, 'conf_level': conf_level}

        failed = results['status'].value_counts().drop('ok', errors='ignore')
        print(f"Model: {formula}  ({kind}, {len(design)} samples, {len(results)} features)")
        if len(failed):
            print("Not fitted: " + ", ".join(f"{k}={v}" for k, v in failed.items()))

        self.results_[formula] = results
        self.last_model_ = formula
        self._last = spec
        return results

    def _resolve_variable(self, variable):
        """Return the variable as a float Series (two-group: level=1, reference=0) and its label."""
        column = variable if isinstance(variable, str) else variable[0]
        if column not in self.metadata.columns:
            raise ValueError(f"Column '{column}' not found in metadata")
        values = self.metadata[column]

        if isinstance(variable, str):
            if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
                raise ValueError(f"Column '{column}' is not numeric; convert it, or pass "
                                 "(column, level, reference) to compare two groups")
            return values.astype(float).replace([np.inf, -np.inf], np.nan), column

        if len(variable) != 3:
            raise ValueError("a two-group variable must be a tuple (column, level, reference)")
        _, level, reference = variable
        if level == reference:
            raise ValueError("level and reference must differ")
        for group in (level, reference):
            if not (values == group).any():
                raise ValueError(f"Level {group!r} not found in metadata column '{column}'")
        others = set(values.dropna().unique()) - {level, reference}
        if others:
            print(f"Dropping {values.isin(others).sum()} sample(s) outside contrast levels {others} for '{column}'")
        coded = pd.Series(np.nan, index=values.index)
        coded[(values == level).fillna(False).astype(bool)] = 1.0
        coded[(values == reference).fillna(False).astype(bool)] = 0.0
        return coded, f"{column}[{level} vs {reference}]"

    def _covariate_design(self, target, covariates):
        """Intercept + covariates, for samples in data with the variable and all covariates present."""
        available = target.index[target.notna()]
        samples = self.data.index.intersection(available)
        absent = len(available) - len(samples)
        if absent:
            print(f"Dropping {absent} sample(s) not present in data")
        if not len(samples):
            raise ValueError("No samples are shared between data and metadata")
        design = patsy.dmatrix(' + '.join(['1'] + covariates), data=self.metadata.loc[samples],
                               return_type='dataframe')
        if len(design) < len(samples):
            print(f"Dropping {len(samples) - len(design)} sample(s) with a missing covariate")
        if design.empty:
            raise ValueError("No samples have complete covariates")
        return design

    def _metabolite_values(self, samples, applylog, pseudocount):
        Y = self.data.loc[samples].apply(pd.to_numeric).astype(float)
        if applylog:
            if (Y < 0).any(axis=None):
                raise ValueError("data contains negative values, so it can't be log-transformed; "
                                 "use applylog=False if it is already log-transformed or scaled")
            with np.errstate(divide='ignore'):
                Y = np.log2(Y + pseudocount)
        return Y.replace([np.inf, -np.inf], np.nan)

    def _fit_feature(self, spec, feature, original_scale=False):
        """
        Fit one feature. Logistic models are fitted on a centred, SD-1
        metabolite for numerical stability; 'scale' converts the estimate back.
        original_scale=True refits on the reported scale instead, so the
        statsmodels result agrees with the results table.
        """
        metabolite = spec['Y'][feature]
        keep = metabolite.notna()
        x, target, design = metabolite[keep], spec['target'][keep], spec['design'][keep]
        logistic = spec['kind'] == 'logistic'
        out = dict(n=len(x), result=None, scale=1.0, term=None)
        if logistic:
            out.update(n_level=int((target == 1).sum()), n_ref=int((target == 0).sum()))

        if len(x) < max(spec['min_n'], 2):
            return {**out, 'status': 'low_n'}
        if self._is_constant(x) or (spec['metabolite_as'] == 'predictor' and self._is_constant(target)):
            return {**out, 'status': 'constant'}

        sd = x.std(ddof=1)
        if spec['standardize']:
            x = (x - x.mean()) / sd
            sd = 1.0

        if spec['metabolite_as'] == 'response':
            y, predictor, term = x, target, spec['label']
        else:
            y, predictor, term = target, x, str(feature)
        if logistic and not original_scale:
            predictor = (predictor - predictor.mean()) / sd
            out['scale'] = sd

        # A covariate level can vanish once missing samples are dropped, so
        # drop redundant covariate columns rather than failing the feature.
        X = self._independent_columns(design)
        if term in X.columns:
            term = f"{term} (metabolite)" if spec['metabolite_as'] == 'predictor' else f"{term} (variable)"
        X = X.assign(**{term: predictor})
        if self._rank(X.values) < X.shape[1]:
            return {**out, 'status': 'rank_deficient'}
        if len(X) <= X.shape[1]:
            return {**out, 'status': 'low_n'}
        out.update(term=term, X=X, y=y)

        if not logistic:
            return {**out, 'status': 'ok', 'result': sm.OLS(y, X).fit()}

        with warnings.catch_warnings(), np.errstate(all='ignore'):
            warnings.simplefilter('ignore')
            try:
                result = sm.Logit(y, X).fit(disp=0, maxiter=100)
                ok = result.mle_retvals['converged'] and np.isfinite(result.bse).all()
                suspicious = not ok or np.abs(X.values @ result.params.values).max() > 10
            except (np.linalg.LinAlgError, PerfectSeparationError):
                ok, suspicious = False, True
        if suspicious and self._is_separated(y.values, X.values):
            return {**out, 'status': 'separation'}
        if not ok:
            return {**out, 'status': 'not_converged'}
        return {**out, 'status': 'ok', 'result': result}

    @staticmethod
    def _result_row(fit, kind, alpha):
        row = dict.fromkeys(['estimate', 'std_error', 'statistic', 'p_value', 'ci_low', 'ci_high'], np.nan)
        if fit['status'] == 'ok':
            result, term, scale = fit['result'], fit['term'], fit['scale']
            ci = result.conf_int(alpha=alpha).loc[term] / scale
            row.update(estimate=result.params[term] / scale, std_error=result.bse[term] / scale,
                       statistic=result.tvalues[term], p_value=result.pvalues[term],
                       ci_low=ci.iloc[0], ci_high=ci.iloc[1])
        if kind == 'logistic':
            with np.errstate(over='ignore'):
                row.update(odds_ratio=np.exp(row['estimate']), or_ci_low=np.exp(row['ci_low']),
                           or_ci_high=np.exp(row['ci_high']))
            row.update(n_level=fit['n_level'], n_ref=fit['n_ref'])
        row.update(n=fit['n'], status=fit['status'])
        return row

    @staticmethod
    def _is_constant(values):
        return np.ptp(values.values) <= 1e-10 * max(1.0, np.abs(values.values).max())

    @staticmethod
    def _rank(X):
        norms = np.linalg.norm(X, axis=0)
        return np.linalg.matrix_rank(X / np.where(norms > 0, norms, 1))

    @classmethod
    def _independent_columns(cls, design):
        """Drop columns that are linear combinations of earlier ones."""
        if cls._rank(design.values) == design.shape[1]:
            return design
        kept = []
        for i in range(design.shape[1]):
            if cls._rank(design.values[:, kept + [i]]) == len(kept) + 1:
                kept.append(i)
        return design.iloc[:, kept]

    @staticmethod
    def _is_separated(y, X):
        """
        Complete or quasi-complete separation: some direction b never points
        the wrong way for any sample and points the right way for at least one.
        """
        signed = np.where(y == 1, 1.0, -1.0)[:, None] * X / np.abs(X).max(axis=0)
        lp = linprog(-signed.sum(axis=0), A_ub=-signed, b_ub=np.zeros(len(y)), bounds=(-1, 1))
        return bool(lp.success and -lp.fun > 1e-6)

    # --------------------------------------------------------------- plots

    @staticmethod
    def volcano_plot(results, effect_thresh=0.0, p_thresh=0.05, use_adjusted=True, top_n=10,
                     title=None, output_file=None, labels=None):
        """
        -log10(p) against the estimate (log odds ratio for logistic results).

        effect_thresh : |estimate| needed, besides significance, to be coloured.
        p_thresh, use_adjusted : significance cutoff, on p_adj or raw p_value.
            The dashed line marks the largest raw p-value meeting the cutoff.
        top_n : number of top hits to label.
        labels : dict or Series, optional
            Feature -> display name (e.g. compound names); IDs otherwise.

        Returns the matplotlib Figure.
        """
        df = results.dropna(subset=['p_value'])
        if df.empty:
            raise ValueError("results contains no fitted features")
        nonzero = df.loc[df['p_value'] > 0, 'p_value']
        neg_log_p = -np.log10(df['p_value'].replace(0, nonzero.min() if len(nonzero) else np.nextafter(0, 1)))
        significant = df['p_adj' if use_adjusted else 'p_value'] < p_thresh
        hit = significant & (df['estimate'].abs() >= effect_thresh)

        fig, ax = plt.subplots()
        for label, mask, color in (('Not significant', ~hit, _NEUTRAL),
                                   ('Positive', hit & (df['estimate'] > 0), _POSITIVE),
                                   ('Negative', hit & (df['estimate'] < 0), _NEGATIVE)):
            ax.scatter(df.loc[mask, 'estimate'], neg_log_p[mask], c=color, s=20, alpha=0.7,
                       label=f"{label} ({mask.sum()})")
        if significant.any():
            ax.axhline(neg_log_p[significant].min(), ls='--', c='grey', lw=1)
        if effect_thresh > 0:
            for x in (-effect_thresh, effect_thresh):
                ax.axvline(x, ls='--', c='grey', lw=1)
        effect = results.attrs.get('effect', '')
        if 'odds_ratio' in df:
            ax.set_xlabel(f"Log odds ratio {effect}".strip())
        else:
            ax.set_xlabel(effect or 'Estimate')
        ax.set_ylabel('-log10(p-value)')
        ax.set_title(title or results.attrs.get('formula', 'Regression'))
        ax.legend(fontsize=8, title=f"{'FDR' if use_adjusted else 'p'} < {p_thresh:g}", title_fontsize=8)
        fig.tight_layout()
        _label_points(ax, df['estimate'], neg_log_p, df['p_value'].nsmallest(top_n).index, labels)
        return _finish(fig, output_file)

    @staticmethod
    def forest_plot(results, top_n=20, title=None, output_file=None, labels=None):
        """
        Estimates with confidence intervals for the top_n features by p-value,
        most significant at the top. Logistic results are shown as odds ratios
        on a log axis. `labels` maps feature -> display name, as in
        `volcano_plot`. Returns the matplotlib Figure.
        """
        df = results.dropna(subset=['p_value']).nsmallest(top_n, 'p_value').iloc[::-1]
        if df.empty:
            raise ValueError("results contains no fitted features")
        logistic = 'odds_ratio' in df
        columns = ['odds_ratio', 'or_ci_low', 'or_ci_high'] if logistic else ['estimate', 'ci_low', 'ci_high']
        mid, low, high = (df[c].values for c in columns)

        fig, ax = plt.subplots(figsize=(6.5, 1.5 + 0.28 * len(df)))
        pos = np.arange(len(df))
        ax.hlines(pos, low, high, color=_NEUTRAL, lw=2)
        ax.scatter(mid, pos, color=_NEGATIVE, s=35, zorder=3)
        ax.axvline(1 if logistic else 0, ls='--', c='grey', lw=1)
        ax.set_yticks(pos, display_names(df.index, labels))
        effect = results.attrs.get('effect', '')
        interval = f"{100 * results.attrs['conf_level']:g}% CI" if 'conf_level' in results.attrs else 'CI'
        if logistic:
            ax.set_xscale('log')
            spread = high.max() / low.min()
            ax.xaxis.set_major_locator(MaxNLocator(6) if spread < 4 else
                                       LogLocator(subs=(1, 2, 5) if spread < 1000 else (1,)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xlabel(f"Odds ratio {effect}".strip() + f" ({interval}, log scale)")
        else:
            ax.set_xlabel(f"{effect or 'Estimate'} ({interval})")
        ax.set_title(title or results.attrs.get('formula', 'Regression'))
        return _finish(fig, output_file)

    # --------------------------------------------- single-feature diagnostics

    def _refit(self, feature):
        if self._last is None:
            raise ValueError("Run fit_linear or fit_logistic first")
        if feature not in self._last['Y'].columns:
            raise ValueError(f"Feature {feature!r} not found in data")
        fit = self._fit_feature(self._last, feature, original_scale=True)
        if fit['status'] != 'ok':
            raise ValueError(f"Feature {feature!r} could not be fitted: {fit['status']}")
        return fit

    def feature_summary(self, feature):
        """
        Refit one feature with the settings of the most recent fit and return
        the statsmodels result, e.g. `print(reg.feature_summary('f1').summary())`.
        """
        return self._refit(feature)['result']

    def plot_feature(self, feature, output_file=None):
        """
        Diagnostic plots for one feature, using the most recent fit.

        Linear: the fitted relationship (adjusted for covariates, if any),
        residuals vs fitted values, and a normal Q-Q plot of the residuals.
        Logistic: the metabolite by group, the fitted probability curve with
        covariates at their means, and the ROC curve of the whole model. That
        AUC is measured on the samples used for fitting, so it is optimistic.

        Returns the matplotlib Figure.
        """
        fit, spec = self._refit(feature), self._last
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        (self._plot_logistic if spec['kind'] == 'logistic' else self._plot_linear)(axes, fit, spec)
        row = self.results_[spec['formula']].loc[feature]
        effect = f"OR={row['odds_ratio']:.3g}" if spec['kind'] == 'logistic' else f"estimate={row['estimate']:.3g}"
        fig.suptitle(f"{feature}: {spec['formula']}\n{effect}, p={row['p_value']:.2g}, "
                     f"FDR={row['p_adj']:.2g}, n={fit['n']}", fontsize=11)
        return _finish(fig, output_file)

    @staticmethod
    def _plot_linear(axes, fit, spec):
        result, X, y, term = fit['result'], fit['X'], fit['y'], fit['term']
        x_label, y_label = spec['label'], spec['unit']
        if spec['metabolite_as'] == 'predictor':
            x_label, y_label = y_label, x_label
        x = X[term]
        if spec['covariates']:
            others = X.drop(columns=term)
            x, y = sm.OLS(x, others).fit().resid, sm.OLS(y, others).fit().resid
            x_label, y_label, intercept = f"{x_label} (adjusted)", f"{y_label} (adjusted)", 0.0
        else:
            intercept = result.params.drop(term).iloc[0]
        ends = np.array([x.min(), x.max()])

        axes[0].scatter(x, y, s=20, alpha=0.7, c=_NEGATIVE)
        axes[0].plot(ends, intercept + result.params[term] * ends, c=_POSITIVE, lw=2)
        axes[0].set(xlabel=x_label, ylabel=y_label, title='Fitted relationship')
        if not isinstance(spec['variable'], str) and not spec['covariates']:
            axes[0].set_xticks([0, 1], [str(spec['variable'][2]), str(spec['variable'][1])])

        axes[1].scatter(result.fittedvalues, result.resid, s=20, alpha=0.7, c=_NEGATIVE)
        axes[1].axhline(0, ls='--', c='grey', lw=1)
        axes[1].set(xlabel='Fitted value', ylabel='Residual', title='Residuals vs fitted')

        (theory, ordered), (slope, start, _) = stats.probplot(result.resid)
        axes[2].scatter(theory, ordered, s=20, alpha=0.7, c=_NEGATIVE)
        axes[2].plot(theory, start + slope * theory, ls='--', c='grey', lw=1)
        axes[2].set(xlabel='Normal quantile', ylabel='Residual', title='Normal Q-Q')

    @staticmethod
    def _plot_logistic(axes, fit, spec):
        result, X, y, term = fit['result'], fit['X'], fit['y'], fit['term']
        _, level, reference = spec['variable']
        x = X[term]
        groups = [(0, reference, _NEGATIVE), (1, level, _POSITIVE)]
        rng = np.random.default_rng(0)

        axes[0].boxplot([x[y == code] for code, _, _ in groups], positions=[0, 1], widths=0.5,
                        showfliers=False, medianprops={'color': 'black'})
        for code, _, color in groups:
            values = x[y == code]
            axes[0].scatter(code + rng.uniform(-0.12, 0.12, len(values)), values, s=18, alpha=0.6, c=color)
        axes[0].set_xticks([0, 1], [f"{name} (n={(y == code).sum()})" for code, name, _ in groups])
        axes[0].set(ylabel=spec['unit'], title='Metabolite by group')

        grid = np.linspace(x.min(), x.max(), 200)
        curve = pd.DataFrame(np.tile(X.mean().values, (len(grid), 1)), columns=X.columns)
        curve[term] = grid
        axes[1].plot(grid, result.predict(curve), c='black', lw=2)
        for code, name, color in groups:
            axes[1].scatter(x[y == code], y[y == code], s=18, alpha=0.5, c=color, label=str(name))
        axes[1].set(xlabel=spec['unit'], ylabel=f"P({level})", ylim=(-0.05, 1.05),
                    title='Fitted probability' + (' (covariates at means)' if spec['covariates'] else ''))
        axes[1].legend(fontsize=8)

        predicted = result.predict(X)
        fpr, tpr, _ = roc_curve(y, predicted)
        axes[2].plot(fpr, tpr, c='black', lw=2)
        axes[2].plot([0, 1], [0, 1], ls='--', c='grey', lw=1)
        axes[2].set(xlabel='False positive rate', ylabel='True positive rate',
                    title=f"ROC, full model (in-sample AUC={roc_auc_score(y, predicted):.2f})")


def _label_points(ax, x, y, features, labels=None):
    """Label points, moving a label down while it overlaps an earlier one."""
    renderer = ax.figure.canvas.get_renderer()
    placed = []
    for feature, name in zip(features, display_names(features, labels)):
        text = ax.annotate(name, (x[feature], y[feature]), xytext=(5, 2), textcoords='offset points', fontsize=7)
        for step in range(1, 15):
            box = text.get_window_extent(renderer)
            if not any(box.overlaps(other) for other in placed):
                break
            text.set_position((5, 2 - 4 * step))
        placed.append(text.get_window_extent(renderer))


def _finish(fig, output_file):
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    if output_file:
        fig.savefig(output_file, bbox_inches='tight', dpi=150)
    return fig
