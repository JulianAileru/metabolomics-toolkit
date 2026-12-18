"""Sample normalization."""

import numpy as np


def TIC(data, scale=True):
    n_samples, n_signals = data.shape
    print(f"Signals:{n_signals}\nSamples:{n_samples}")
    scaler = data.sum(axis=1).mean()
    tic = data.div(data.sum(axis=1), axis=0)
    if not np.isclose(tic.sum(axis=1), 1.0).all():
        raise ValueError("Total ion intensity should sum to 1")
    if scale:
        tic = tic * scaler
    return tic
