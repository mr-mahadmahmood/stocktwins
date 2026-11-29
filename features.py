"""Behaviour measures shared by build_data.py and app.py."""
import numpy as np
import pandas as pd

RETURN_FEATURES = [
    "ann_return",
    "ann_vol",
    "return_per_risk",
    "beta",
    "market_corr",
    "skew",
    "kurtosis",
    "max_drawdown",
]
FEATURES = RETURN_FEATURES + ["log_volume"]
MARKET = "^GSPC"


def return_features(returns):
    """One row per company, built from a table of daily returns.

    `returns` has dates as rows, tickers as columns, plus the market column.
    """
    market = returns[MARKET]
    stocks = returns.drop(columns=MARKET)

    out = pd.DataFrame(index=stocks.columns)
    out["ann_return"] = stocks.mean() * 252
    out["ann_vol"] = stocks.std() * np.sqrt(252)
    out["return_per_risk"] = out["ann_return"] / out["ann_vol"]
    out["beta"] = stocks.apply(lambda s: s.cov(market)) / market.var()
    out["market_corr"] = stocks.corrwith(market)
    out["skew"] = stocks.skew()
    out["kurtosis"] = stocks.kurtosis()

    growth = (1 + stocks).cumprod()
    # The starting value (1.0) also counts as a high point.
    peak = growth.cummax().clip(lower=1)
    out["max_drawdown"] = (growth / peak - 1).min()
    return out


def clip_outliers(frame, columns):
    """Winsorize: pull the most extreme 1% on each side back to the limit."""
    out = frame.copy()
    out[columns] = out[columns].clip(
        out[columns].quantile(0.01), out[columns].quantile(0.99), axis=1
    )
    return out


def residual_returns(returns, tickers):
    """Daily returns with the market's effect removed: r - beta * r_market.

    What is left is each company's own movement, which is what companies in the
    same industry tend to share.
    """
    market = returns[MARKET]
    stocks = returns[list(tickers)]
    beta = stocks.apply(lambda s: s.cov(market)) / market.var()
    return stocks - np.outer(market, beta)
