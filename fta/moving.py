"""Single-series indicators that need only pandas."""
from numbers import Integral

import pandas as pd


def sma(data, period=200):
    """Trailing mean of one ordered close series, preserving warm-up NaNs.

    Accept a Series or a DataFrame with one close column, ignoring case and outer whitespace.
    A missing observation makes the entire window incomplete.
    """
    if isinstance(period, bool) or not isinstance(period, Integral) or period < 1:
        raise ValueError("period must be a positive integer")
    if isinstance(data, pd.DataFrame):
        matches = [i for i, name in enumerate(data.columns) if str(name).strip().lower() == "close"]
        if len(matches) != 1:
            raise ValueError("expected exactly one close column")
        data = data.iloc[:, matches[0]]
    if not isinstance(data, pd.Series):
        raise TypeError("pass a pandas Series or DataFrame")
    if isinstance(data.index, (pd.DatetimeIndex, pd.PeriodIndex)):
        if not data.index.is_monotonic_increasing or not data.index.is_unique:
            raise ValueError("time index must be unique and sorted oldest first")
    values = pd.to_numeric(data, errors="raise")
    return values.rolling(int(period), min_periods=int(period)).mean().rename("sma")
