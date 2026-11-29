"""Run once on your laptop: downloads prices and saves the files the app reads."""
import json
import os
from datetime import date
from io import StringIO

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from features import FEATURES, MARKET, clip_outliers, return_features

START = "2019-01-01"
END = "2026-01-01"  # the end date is not included, so data runs to 31 Dec 2025
MIN_COMPANIES = 400
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def main():
    os.makedirs("data", exist_ok=True)

    print("Reading the S&P 500 list from Wikipedia...")
    response = requests.get(WIKI, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    response.raise_for_status()
    table = pd.read_html(StringIO(response.text))[0]
    table["Symbol"] = table["Symbol"].str.replace(".", "-", regex=False)
    tickers = table["Symbol"].tolist()

    print(f"Downloading prices for {len(tickers)} companies (1 to 3 minutes)...")
    data = yf.download(
        tickers + [MARKET], start=START, end=END, auto_adjust=True, progress=False
    )

    prices = data["Close"]
    raw_prices = prices.copy()
    if MARKET not in prices or prices[MARKET].isna().all():
        raise SystemExit("Market index did not download. Wait a few minutes and retry.")

    # Keep only real trading days, then drop companies with short history.
    prices = prices[prices[MARKET].notna()]
    prices = prices.dropna(axis=1, thresh=int(0.95 * len(prices)))
    gaps_filled = int(prices.isna().sum().sum())
    prices = prices.ffill().dropna(axis=1)
    gaps_filled -= int(prices.isna().sum().sum())
    stocks = [c for c in prices.columns if c != MARKET]

    if len(stocks) < MIN_COMPANIES:
        raise SystemExit(
            f"Only {len(stocks)} companies downloaded. Yahoo is probably "
            "rate-limiting. Wait a few minutes and run this again."
        )

    returns = prices.pct_change().dropna()

    features = return_features(returns[stocks + [MARKET]])
    features["log_volume"] = np.log(data["Volume"][stocks].mean())

    crash = prices.loc["2020-02-19":"2020-03-23", stocks]
    features["crash_return"] = crash.iloc[-1] / crash.iloc[0] - 1

    unclipped = features[FEATURES].copy()
    features = clip_outliers(features, FEATURES)
    clipped = {c: int((~np.isclose(unclipped[c], features[c])).sum()) for c in FEATURES}

    info = table.set_index("Symbol")
    features["name"] = info["Security"].reindex(features.index)
    features["sector"] = info["GICS Sector"].reindex(features.index)
    features.index.name = "ticker"

    features.to_csv("data/features.csv")
    returns[stocks + [MARKET]].round(5).to_csv("data/returns.csv.gz")

    # A record of each processing step, shown on the "Data pipeline" page.
    sample = [t for t in ["AAPL", "MSFT", "JPM", "XOM", "KO", MARKET] if t in prices]
    raw_prices[sample].dropna(how="all").head(8).round(2).to_csv("data/sample_prices.csv")
    names = table.set_index("Symbol")["Security"]
    dropped = [
        {
            "ticker": t,
            "name": names.get(t, ""),
            "days with a price": int(raw_prices[t].notna().sum()) if t in raw_prices else 0,
        }
        for t in tickers
        if t not in stocks
    ]
    record = {
        "built_on": date.today().isoformat(),
        "companies_listed": len(tickers),
        "companies_kept": len(stocks),
        "trading_days": len(returns),
        "gaps_filled": gaps_filled,
        "clipped": clipped,
        "dropped": dropped,
    }
    with open("data/pipeline.json", "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(f"Saved {len(features)} companies and {len(returns)} trading days.")


if __name__ == "__main__":
    main()
