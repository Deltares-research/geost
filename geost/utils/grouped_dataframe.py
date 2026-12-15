import numpy as np
import pandas as pd


def weighted_mean(weights: np.ndarray):
    """
    Create an aggregation function that computes a weighted mean, ignoring NaN values.

    The returned function is intended for use with pandas groupby aggregation. The
    weights are looked up by the index of the values passed to it.

    Parameters
    ----------
    weights : np.ndarray
        Weights for all rows of the original DataFrame, indexed by the DataFrame's
        (integer) index.

    Returns
    -------
    Callable[[pd.Series], float]
        Function that takes a Series of values and returns their weighted mean,
        excluding NaN values.

    """

    def average(values: pd.Series):
        w = weights[values.index]
        is_nan = np.isnan(values)
        return np.average(values[~is_nan], weights=w[~is_nan])

    return average
