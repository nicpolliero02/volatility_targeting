import pandas as pd

from src.volatility_target import VolatilityTarget
from src.conditional_voltarget import ConditionalVolTarget
from src.helpers import compute_stats, plot_backtest
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


def compare_strategies(
    conditional_strategy: pd.DataFrame, standard_strategy: pd.DataFrame
) -> dict[str, float]:
    stats_conditional_strategy = compute_stats(conditional_strategy)
    stats_standard_strategy = compute_stats(standard_strategy)
    sharpe_improvement = (
        stats_conditional_strategy["sharpe_targeted"]
        - stats_standard_strategy["sharpe_targeted"]
    )
    vol_reduction_improvement = (
        stats_conditional_strategy["vol_reduction"]
        - stats_standard_strategy["vol_reduction"]
    )
    return_improvement = (
        stats_conditional_strategy["cagr_targeted"]
        - stats_standard_strategy["cagr_targeted"]
    )
    drawdown_improvement = (
        stats_conditional_strategy["max_drawdown_targeted"]
        - stats_standard_strategy["max_drawdown_targeted"]
    )
    return {
        "return_improvement": return_improvement,
        "vol_reduction_improvement": vol_reduction_improvement,
        "sharpe_improvement": sharpe_improvement,
        "drawdown_improvement": drawdown_improvement,
    }


def plot_comparison(
    conditional_strategy: pd.DataFrame, standard_strategy: pd.DataFrame
) -> None:
    """
    Function to plot the performance of the conditional and standard
    volatility-targeting strategies against the benchmark.

    :param conditional_strategy: pd.DataFrame containing the backtest data
        of the conditional volatility-targeting strategy.
    :param standard_strategy: pd.DataFrame containing the backtest data of
        the standard volatility-targeting strategy.
    :return: None
    """
    conditional_data = conditional_strategy.copy()
    standard_data = standard_strategy.copy()
    conditional_data["date"] = pd.to_datetime(conditional_data["date"])
    standard_data["date"] = pd.to_datetime(standard_data["date"])
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(
        standard_data["date"],
        standard_data["index_levels"],
        label="Benchmark index",
        color="steelblue",
        linewidth=1.5,
    )
    ax.plot(
        standard_data["date"],
        standard_data["portfolio_value"],
        label="Standard volatility target",
        color="darkorange",
        linewidth=1.5,
    )
    ax.plot(
        conditional_data["date"],
        conditional_data["portfolio_value"],
        label="Conditional volatility target",
        color="seagreen",
        linewidth=1.5,
    )
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax.set_title("Benchmark vs Standard and Conditional Volatility Targeting")
    ax.set_xlabel("Date")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.25, color="gray")
    ax.legend()

    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    start_date = "2000-01-01"
    end_date = "2025-12-31"
    target_volatility = 0.15
    index_source = r"INDEX_SOURCE"
    risk_free_source = r"RATES_SOURCE"
    method = "METHOD"
    relative_buffer = 0.05
    max_leverage = 1.5
    trading_cost = 0.0005

    standard_target = VolatilityTarget(
        index_data_source=index_source,
        risk_free_rate_source=risk_free_source,
        start_date=start_date,
        end_date=end_date,
        target_volatility=target_volatility,
        relative_buffer=relative_buffer,
    )

    conditional_target = ConditionalVolTarget(
        index_data_source=index_source,
        risk_free_rate_source=risk_free_source,
        start_date=start_date,
        end_date=end_date,
        target_volatility=target_volatility,
        upper_quantile=0.80,
        lower_quantile=0.20,
        min_estimation_window=950,
        relative_buffer=relative_buffer,
    )
    standard_backtest = standard_target.backtest(method)
    conditional_backtest = conditional_target.backtest(method)


    print("Standard Targeting Stats")
    print(compute_stats(standard_backtest))
    print("Conditional Volatility Targeting Stats")
    print(compute_stats(conditional_backtest))
    print("Comparison Stats")
    print(compare_strategies(conditional_backtest, standard_backtest))
    plot_comparison(conditional_backtest, standard_backtest)
