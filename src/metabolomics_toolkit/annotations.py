"""ADAP-KDB annotations: pick one best match per feature and tidy it into a
feature-indexed table."""

import numpy as np
import pandas as pd

# Confidence order, highest first (ADAP-KDB export dictionary):
#   OL_1   in-house library: MS/MS similarity + neutral mass error + RT error
#   OL_2a  in-house library: neutral mass error + RT error
#   OL_2b  in-house library: MS/MS similarity + RT error
#   PD_A   public database: MS/MS similarity + neutral mass error
#   PD_B   public database: predicted MS/MS similarity + neutral mass error
#   PD_C   public database: isotopic distribution similarity + neutral mass error
#   PD_D   public database: neutral mass error only (putative)
#   NM     no match
ONTOLOGY_LEVELS = ['OL_1', 'OL_2a', 'OL_2b', 'PD_A', 'PD_B', 'PD_C', 'PD_D', 'NM']

FEATURE_ID = 'Query Signal Name'
_LEVEL = 'Ontology Level'
_MSMS = 'Fragmentation Score by matching with Experimental spectra'
_RT_ERROR = 'Retention Time Error (min)'
_PPM_ERROR = 'Precursor Mass Error (ppm)'
_LIBRARY = 'Library Category'
_COMPOUND = 'Compound Name'
_HMDB_MSMS_LIBRARY = 'HMDB (v5) Experimental MS/MS Spectra'


def get_best_match(annotations):
    """
    Pick one annotation per feature from an ADAP-KDB export, which has one
    row per candidate match.

    Candidates are ranked by, in order:
        ontology level (ONTOLOGY_LEVELS order; missing levels rank last),
        MS/MS score against experimental spectra (|score|, highest first),
        |RT error|, |ppm error| (smallest first),
        library (HMDB experimental MS/MS spectra preferred).
    Remaining ties keep the export's row order.

    Adds `n_tied_compounds`: the number of different compounds tied with the
    best match on every ranking criterion. Above 1, the chosen name is one of
    several equally good candidates.

    Returns one row per feature, with the export's columns.
    """
    required = [FEATURE_ID, _LEVEL, _MSMS, _RT_ERROR, _PPM_ERROR, _LIBRARY, _COMPOUND]
    missing = [c for c in required if c not in annotations.columns]
    if missing:
        raise ValueError(f"Not an ADAP-KDB export: missing column(s) {missing}")

    number = lambda column: pd.to_numeric(annotations[column], errors='coerce').abs()
    keys = pd.DataFrame({
        'level': annotations[_LEVEL].map({level: i for i, level in enumerate(ONTOLOGY_LEVELS)}),
        'msms': number(_MSMS),
        'rt_error': number(_RT_ERROR),
        'ppm_error': number(_PPM_ERROR),
        'library': (annotations[_LIBRARY] != _HMDB_MSMS_LIBRARY).astype(int),
    }, index=annotations.index)
    order = keys.sort_values(list(keys.columns), ascending=[True, False, True, True, True]).index

    # Rows tied with their feature's best row share a rank group.
    group = keys.groupby([annotations[FEATURE_ID]] + [keys[c] for c in keys], dropna=False, sort=False).ngroup()
    ranked = pd.DataFrame({'feature': annotations[FEATURE_ID], 'group': group,
                           'compound': annotations[_COMPOUND]}).loc[order]
    best_group = ranked.drop_duplicates('feature').set_index('feature')['group']
    tied = ranked[ranked['group'].values == best_group.reindex(ranked['feature']).values]
    n_tied = tied.groupby('feature', dropna=False)['compound'].nunique()

    best = annotations.loc[order].drop_duplicates(subset=FEATURE_ID).copy()
    best['n_tied_compounds'] = best[FEATURE_ID].map(n_tied).fillna(0).astype(int).values
    return best


def tidy_annotations(best):
    """
    Turn best matches (one ADAP-KDB row per feature) into a table indexed by
    feature ID with short column names: compound, ontology_level, adduct,
    n_tied_compounds, formula, ppm_error, rt_error, msms_score, hmdb, kegg,
    pubchem, library.

    Compound names lose their library ID prefix ('9750 (L-Citrulline)' ->
    'L-Citrulline'); a missing name falls back to the HMDB ID. On rows with
    no match (NM, or no ontology level) the match details are blanked, since
    ADAP-KDB fills them with placeholders. `n_tied_compounds` is NaN if the
    input didn't come from `get_best_match`.
    """
    if not best[FEATURE_ID].is_unique:
        raise ValueError(f"'{FEATURE_ID}' has repeated features; run get_best_match first")
    get = lambda column: best[column] if column in best.columns else pd.Series(np.nan, index=best.index)
    number = lambda column: pd.to_numeric(get(column), errors='coerce')

    name = get(_COMPOUND).str.replace(r"^\d+ \((.*)\)$", r"\1", regex=True)
    tidy = pd.DataFrame({
        'compound': name.fillna(get('HMDB ID')),
        'ontology_level': get(_LEVEL),
        'adduct': get('Matching Adduct'),
        'n_tied_compounds': number('n_tied_compounds'),
        'formula': get('Chemical Formula'),
        'ppm_error': number(_PPM_ERROR),
        'rt_error': number(_RT_ERROR),
        'msms_score': number(_MSMS),
        'hmdb': get('HMDB ID'),
        'kegg': get('Kegg ID'),
        'pubchem': get('PubChem ID').astype('string').str.replace(r"\.0$", "", regex=True),
        'library': get(_LIBRARY),
    })
    tidy.index = pd.Index(best[FEATURE_ID], name='feature')

    no_match = ~tidy['ontology_level'].isin(ONTOLOGY_LEVELS[:-1])
    tidy.loc[no_match, tidy.columns.drop(['ontology_level', 'n_tied_compounds'])] = np.nan
    tidy.loc[no_match & tidy['n_tied_compounds'].notna(), 'n_tied_compounds'] = 0
    return tidy


def level_rank(levels):
    """Position of each ontology level in ONTOLOGY_LEVELS (0 = best); NaN if unknown."""
    return pd.Series(levels).map({level: i for i, level in enumerate(ONTOLOGY_LEVELS)})
