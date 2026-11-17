import itertools
import json
from pathlib import Path

import pandas as pd


def most_corr(prices):
    """Return the ticker pair with the highest Pearson correlation of daily returns."""
    returns = prices.pct_change()
    corr = returns.corr()
    tickers = list(prices.columns)
    if len(tickers) < 2:
        raise ValueError("At least two ticker columns are required")

    pairs = []
    for ticker_1, ticker_2 in itertools.combinations(tickers, 2):
        value = corr.loc[ticker_1, ticker_2]
        if pd.notna(value):
            pairs.append((float(value), ticker_1, ticker_2))
    if not pairs:
        raise ValueError("No finite pairwise return correlations are available")

    # Stable column-order tie breaking makes the result deterministic.
    _, ticker_1, ticker_2 = max(pairs, key=lambda item: item[0])
    return ticker_1, ticker_2


def main():
    prices = pd.read_csv(Path(__file__).with_name("data.csv"))
    pair = most_corr(prices)
    pd.DataFrame([pair], columns=["Ticker 1", "Ticker 2"]).to_csv(
        Path(__file__).with_name("most_corr_output.csv"), index=False
    )

    correlations = prices.pct_change().corr()
    results = {
        "n_price_rows": int(len(prices)),
        "n_tickers": int(len(prices.columns)),
        "most_correlated_pair": str(f"{pair[0]}-{pair[1]}"),
        "top_pair_corr": float(correlations.loc[pair[0], pair[1]]),
    }

    # These comparisons describe the named pairs in this input's ticker set.
    named_pairs = [("Ticker4", "Ticker5"), ("Ticker2", "Ticker3"), ("Ticker1", "Ticker5")]
    if all(ticker in correlations.columns for pair_names in named_pairs for ticker in pair_names):
        results.update(
            {
                "corr_ticker4_ticker5": float(correlations.loc["Ticker4", "Ticker5"]),
                "corr_ticker2_ticker3": float(correlations.loc["Ticker2", "Ticker3"]),
                "corr_ticker1_ticker5": float(correlations.loc["Ticker1", "Ticker5"]),
            }
        )
    else:
        raise ValueError("The report requires columns Ticker1 through Ticker5")

    with Path(__file__).with_name("results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
