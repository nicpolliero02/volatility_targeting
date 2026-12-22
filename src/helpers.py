import numpy as np
import pandas as pd
import yfinance as yf
from loguru import logger
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def get_index_data(source: str) -> pd.DataFrame:
    """
    Function to create a dataFrame containing index levels

    :param source: path to the CSV file containing the index levels or ticker of the index in Yahoo Finance
    :return: pd.DataFrame containing the index closing levels indexed by date
    """
    if Path(source).is_file():
        logger.info(f"Retrieving index levels from CSV file {source}")
        try:
            index_data = pd.read_csv(source)
        except FileNotFoundError:
            logger.info(
                f"Unable to read file: {source}, proceeding through Yahoo Finance API"
            )
    else:
        try:
            index_raw_data = yf.download(
                source,
                period="max",
                interval="1d",
                auto_adjust=False,
                multi_level_index=False,
            )
            logger.info(f"Index levels for {source} downloaded from Yahoo Finance API")
            index_data = index_raw_data["Close"].reset_index()
        except Exception:
            raise ValueError(
                "Please provide as input either the path to the index "
                "levels or the index ticker in Yahoo Finance"
            )
    index_data.rename(columns={"Date": "date", "Close": "index_levels"}, inplace=True)
    index_data["date"] = pd.to_datetime(index_data["date"])
    return index_data.sort_values(by=["date"], ascending=True)


def get_interest_rates_data(path: str) -> pd.DataFrame:
    """
    Function to create a dataFrame containing risk-free interest rates
    :param path: path to the CSV file containing the risk-free interest rates
    :return: pd.DataFrame containing the risk-free interest rates indexed by date
    """
    logger.info(f"Retrieving risk free rates data from CSV file {path}")
    try:
        rf_rates = pd.read_csv(path)
    except FileNotFoundError:
        raise ValueError(
            "Please provide as input the path to the file containing risk-free interest rates."
        )
    rf_rates.columns = rf_rates.columns.str.strip().str.lower()
    rf_rates["rate"] = (rf_rates["rate"] / 100).ffill()
    rf_rates["date"] = pd.to_datetime(rf_rates["date"])
    return rf_rates.sort_values(by=["date"], ascending=True)


def get_index_and_rates(index_levels_source: str, rf_rates_source: str) -> pd.DataFrame:
    """
    Function to create a dataFrame containing index and risk-free interest rates
    :param index_levels_source:
    :param rf_rates_source: path to the CSV file containing the risk-free interest rates
    :return: pd.DataFrame containing index closing levels and risk-free interest rates indexed by date
    """
    index_levels = get_index_data(index_levels_source)
    rf_rates = get_interest_rates_data(rf_rates_source)
    return index_levels.merge(rf_rates, on="date", how="inner")


def compute_stats(backtest_data: pd.DataFrame) -> dict:
    """
    Function to return standard statistics for the volatility-targeting strategy and the benchmark index
    :param backtest_data: pd.DataFrame containing backtest data
    :return: dict containing annualized volatility and returns, Sharpe ratio, drawdown and volatility reduction statistics
    """
    logger.info(f"Computing stats for the two strategies")
    trading_days = 252

    min_date = pd.to_datetime(backtest_data["date"].min())
    max_date = pd.to_datetime(backtest_data["date"].max())
    n_years = (max_date - min_date).days / 365.25

    backtest_data["portfolio_return"] = backtest_data["portfolio_value"].pct_change()
    cagr_targeted = (
        backtest_data["portfolio_value"].iloc[-1]
        / backtest_data["portfolio_value"].iloc[0]
    ) ** (1 / n_years) - 1
    cagr_benchmark = (
        backtest_data["index_levels"].iloc[-1] / backtest_data["index_levels"].iloc[0]
    ) ** (1 / n_years) - 1

    vol_targeted = backtest_data["portfolio_return"].std() * np.sqrt(trading_days)
    vol_benchmark = backtest_data["returns"].std() * np.sqrt(trading_days)

    sharpe_targeted = (
        (backtest_data["portfolio_return"] - backtest_data["risk_free_return"]).mean()
        / (backtest_data["portfolio_return"]).std()
    ) * np.sqrt(trading_days)
    sharpe_benchmark = (
        (backtest_data["returns"] - backtest_data["risk_free_return"]).mean()
        / (backtest_data["returns"]).std()
    ) * np.sqrt(trading_days)

    cumulative_targeted = (1 + backtest_data["portfolio_return"]).cumprod()
    cumulative_benchmark = (1 + backtest_data["returns"]).cumprod()

    max_drawdown_targeted = (
        cumulative_targeted / cumulative_targeted.cummax()
    ).min() - 1
    max_drawdown_benchmark = (
        cumulative_benchmark / cumulative_benchmark.cummax()
    ).min() - 1
    logger.info("Finished computing stats for the two strategies")

    var95_targeted = backtest_data["portfolio_return"].quantile(0.05)
    var95_benchmark = backtest_data["returns"].quantile(0.05)

    var99_targeted = backtest_data["portfolio_return"].quantile(0.01)
    var99_benchmark = backtest_data["returns"].quantile(0.01)

    stats = {
        "cagr_targeted": cagr_targeted,
        "cagr_benchmark": cagr_benchmark,
        "vol_targeted": vol_targeted,
        "vol_benchmark": vol_benchmark,
        "vol_reduction": (1 - vol_targeted / vol_benchmark),
        "sharpe_targeted": sharpe_targeted,
        "sharpe_benchmark": sharpe_benchmark,
        "max_drawdown_targeted": max_drawdown_targeted,
        "max_drawdown_benchmark": max_drawdown_benchmark,
        "var95_targeted": var95_targeted,
        "var95_benchmark": var95_benchmark,
        "var99_targeted": var99_targeted,
        "var99_benchmark": var99_benchmark,
    }
    return stats


def plot_backtest(backtest_data: pd.DataFrame):
    """
    Function to plot the strategy performance against the benchmark
    :param backtest_data: pd.DataFrame containing backtest data
    :return: None
    """
    data = backtest_data.copy()
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values("date")

    fig, ax = plt.subplots(figsize=(12, 6))

    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.plot(
        data["date"],
        data["index_levels"],
        label="Index level",
        color="steelblue",
        linewidth=1.5,
    )
    ax.plot(
        data["date"],
        data["portfolio_value"],
        label="Portfolio value",
        color="darkorange",
        linewidth=1.5,
    )

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    ax.set_title("Index Levels vs Portfolio Value")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.25, color="gray")
    ax.legend()

    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    mdata = get_index_and_rates(
        r"/Users/nicola/Downloads/fste100.csv", r"/Users/nicola/Downloads/uk_rate.csv"
    )
    print("AA")
