"""Multivariate analysis: PCA and OPLS-DA (via R ropls)."""

import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import warnings
warnings.simplefilter("ignore", FutureWarning)

def pca_plot(data, metadata,hue , title=None,output_file=None,ignore_blanks=True,applylog=True,backend='seaborn',plot_3d=False,y_var_type='categorical',palette='tab10',verbose=False):
    """
    For each hue in the list, selects samples present in both data and metadata
    (with non-null values for that column), runs PCA, and plots a scatterplot.

    hue options: 'timepoint' (uses 'timepoint_r'), 'sample_type', 'instrument'
    plot_3d: if True, uses PC3 as z-axis (only supported with backend='plotly')
    """
    n_components = 3 if (plot_3d and backend == 'plotly') else 2
    pca = PCA(n_components=n_components)
    scaler = StandardScaler()
    if ignore_blanks:
        data = data[~data.index.str.contains("_B_")]
    col_map = {
        'timepoint': 'timepoint_r',
        'sample_type': 'sample_type',
        'instrument': 'instrument',
    }

    for i,h in enumerate(hue):
        col = col_map.get(h, h)
        if col not in metadata.columns:
            raise ValueError(f"Column '{col}' not found in metadata")

        # Select samples present in both data index and metadata, with non-null hue values
        aligned_meta = metadata.reindex(data.index).dropna(subset=[col])
        dropped = data.index.difference(aligned_meta.index)
        if verbose:
            for s in dropped:
                print(f"Dropping sample '{s}': missing value for hue='{col}'")
        filtered_data = data.loc[aligned_meta.index]

        if filtered_data.empty:
            print(f"No samples found for hue='{h}', skipping.")
            continue

        cols = ['PC1', 'PC2', 'PC3'] if n_components == 3 else ['PC1', 'PC2']
        pca_coords = pca.fit_transform(scaler.fit_transform(np.log2(filtered_data + 1) if applylog else filtered_data))
        pca_df = pd.DataFrame(pca_coords, columns=cols, index=filtered_data.index)
        if y_var_type == 'continuous':
            pca_df[col] = pd.to_numeric(aligned_meta[col], errors='coerce')
        else:
            pca_df[col] = aligned_meta[col].astype(str)

        var_pct = pca.explained_variance_ratio_ * 100
        var1, var2 = var_pct[0], var_pct[1]
        n_samples, n_signals = filtered_data.shape
        plot_title = (
            f"{title} — colored by {h}\nSignals:{n_signals} Samples:{n_samples}"
            if title else f'{h}\nSignals:{n_signals} Samples:{n_samples}'
        )

        color_kw = (
            {'color_continuous_scale': palette}
            if y_var_type == 'continuous'
            else {'color_discrete_sequence': getattr(px.colors.qualitative, palette, None)}
        )
        if backend == 'plotly':
            if plot_3d:
                var3 = var_pct[2]
                fig = px.scatter_3d(
                    pca_df, x='PC1', y='PC2', z='PC3', color=col,
                    title=plot_title,
                    labels={
                        'PC1': f'PC1 ({var1:.1f}%)',
                        'PC2': f'PC2 ({var2:.1f}%)',
                        'PC3': f'PC3 ({var3:.1f}%)',
                    },
                    hover_name=pca_df.index,
                    **color_kw,
                )
            else:
                fig = px.scatter(
                    pca_df, x='PC1', y='PC2', color=col,
                    title=plot_title,
                    labels={'PC1': f'PC1 ({var1:.1f}%)', 'PC2': f'PC2 ({var2:.1f}%)'},
                    hover_name=pca_df.index,
                    **color_kw,
                )
            fig.show()
            if output_file and i < len(output_file):
                fig.write_html(output_file[i])
        else:
            plt.figure()
            plt.title(plot_title)
            sns.scatterplot(data=pca_df, x='PC1', y='PC2', hue=col, palette=palette)
            plt.xlabel(f"PC1 ({var1:.1f}%)")
            plt.ylabel(f"PC2 ({var2:.1f}%)")
            plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            plt.tight_layout()
            if output_file and i < len(output_file):
                plt.savefig(output_file[i], bbox_inches='tight')
    return pca_df
        


def OPLSDA(data,metadata,y_var='timepoint_r',applylog=True,permI=100,y_var_type='categorical',palette='tab10',orthoI=None,predI=1,plot=True):
    import rpy2.robjects as ro
    from rpy2.robjects import pandas2ri
    from rpy2.robjects.packages import importr
    from rpy2.robjects.conversion import localconverter
    ropls = importr('ropls')

    aligned_meta = metadata.reindex(data.index).dropna(subset=[y_var])
    dropped = data.index.difference(aligned_meta.index)
    for s in dropped:
        print(f"Dropping sample '{s}': missing value for y_var='{y_var}'")
    X = data.loc[aligned_meta.index].copy()
    if applylog:
        X = np.log2(X+1)
    # Y: response vector aligned to X
    Y = aligned_meta[y_var]

    if y_var_type == 'continuous':
        Y = pd.to_numeric(Y, errors='coerce')
    else:
        # Normalise float-encoded labels ("1.0" -> "1") so ropls treats them as
        # clean class names rather than numeric-looking strings.
        def _to_clean_str(v):
            try:
                return str(int(float(v)))
            except (ValueError, TypeError):
                return str(v)
        Y = Y.map(_to_clean_str)

    # --- Convert to R objects ---
    with localconverter(ro.default_converter + pandas2ri.converter):
        X_r = ro.conversion.py2rpy(X)          # R matrix (samples x features)
        Y_r = ro.FloatVector(Y.tolist()) if y_var_type == 'continuous' else ro.StrVector(Y.tolist())
    # Explicitly set R colnames from pandas columns.
    # pandas2ri does NOT reliably transfer column names as R colnames,
    # and ropls uses them to populate rownames on loadings/VIP vectors.
    X_r.colnames = ro.StrVector(list(X.columns))
    # --- Run OPLS-DA (1 predictive + orthogonal components) ---
    oplsda_model = ropls.opls(
        X_r,
        Y_r,
        predI  = ro.NA_Integer if predI is None else predI,
        orthoI = ro.NA_Integer if orthoI is None else orthoI,
        permI  = permI,
    )
    
    
    # Get feature names actually used by the model before converting to numpy.
    # ropls may exclude near-zero variance features, so the VIP vector length
    # can be smaller than X.columns.  rownames are also NULL in some ropls
    # versions when no features are excluded, so we try multiple sources.
    P_load_r = ropls.getLoadingMN(oplsda_model)
    vip_r    = ropls.getVipVn(oplsda_model)
    n_vip    = len(vip_r)

    if n_vip == 0:
        print("OPLS-DA: no significant predictive component found; model was not built.")
        return None

    included_features = None
    for names_src in (P_load_r.rownames, vip_r.names):
        try:
            candidate = list(names_src)
            if len(candidate) == n_vip:
                included_features = candidate
                break
        except TypeError:
            continue

    if included_features is None:
        if n_vip == len(X.columns):
            included_features = list(X.columns)
        else:
            raise ValueError(
                f"ropls excluded {len(X.columns) - n_vip} feature(s) but "
                "rownames are unavailable; cannot map VIP scores to feature names."
            )

    with localconverter(ro.default_converter + pandas2ri.converter):
        # Scores (T scores = predictive, To = orthogonal)
        T_scores  = ro.conversion.rpy2py(ropls.getScoreMN(oplsda_model))
        To_scores = ro.conversion.rpy2py(ropls.getScoreMN(oplsda_model, orthoL=True))

        # Loadings
        P_load  = ro.conversion.rpy2py(P_load_r)
        Po_load = ro.conversion.rpy2py(ropls.getLoadingMN(oplsda_model, orthoL=True))

        # VIP scores (predictive importance)
        vip = ro.conversion.rpy2py(ropls.getVipVn(oplsda_model))
        model_df = ro.conversion.rpy2py(oplsda_model.slots["modelDF"])
    T_df  = pd.DataFrame(T_scores,  index=X.index)
    To_df = pd.DataFrame(To_scores, index=X.index)
    vip_s = pd.Series(vip, index=included_features, name='VIP')
    display = pd.concat([T_df, To_df.iloc[:, 0]], axis=1)
    display.columns=['Predictive',"Orthogonal"]
    display['sample_type'] = metadata.loc[display.index, y_var]
    if plot:
        sns.scatterplot(display,x='Predictive',y='Orthogonal',hue='sample_type',palette=palette)
        plt.title("OPLS-DA\n Predictive Component")
    return {"Predictive":T_df,"Orthogonal":To_df,"Predictive_Loadings":P_load,"Orthogonal_Loadings":Po_load,"VIP_Scores":vip_s,"Model_Statistics":model_df}
