import pandas as pd
import numpy as np
import time
from loguru import logger

from src.helpers import compute_stats, plot_backtest
from src.volatility_target import VolatilityTarget


class ConditionalVolTarget(VolatilityTarget):
    """
    Volatility-targeting strategy that adjusts the risky-asset exposure
    only in extreme volatility regimes.
    The strategy first estimates low and high volatility thresholds
    using only observations available before the backtest start date.
    During the backtest, the target exposure is equal to 1 when the volatility forecast lies between
    the two thresholds and equal to the conventional volatility-targeting weight when the
    forecast lies below the lower threshold or above the upper threshold.

    Additional args and attributes:
        min_estimation_window (int): Minimum number of valid rolling volatility estimates
            used to estimate the thresholds.  Defaults to 1000.
        max_regime_observations (int): Maximum number of valid rolling volatility estimates
            used to estimate the thresholds.  Defaults at 5000
        lower_quantile (float): Quantile used to define the low-volatility
            regime. Defaults to 0.20.
        upper_quantile (float): Quantile used to define the high-volatility
            regime. Defaults to 0.80.

    """
    def __init__(
        self,
        *args,
        min_estimation_window: int = 1000,
        max_estimation_window: int = 5000,
        lower_quantile: float = 0.20,
        upper_quantile: float = 0.80,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        lower_quantile = self._convert_quantile(lower_quantile, "lower_quantile")
        upper_quantile = self._convert_quantile(upper_quantile, "upper_quantile")
        if lower_quantile >= upper_quantile:
            raise ValueError(
                "upper_quantile must be strictly greater than lower_quantile."
            )

        minimum_position = min_estimation_window + 60
        start_position = self.index_data["date"].searchsorted(
            pd.to_datetime(self.start_date),
            side="left",
        )
        if start_position < minimum_position:
            raise ValueError(
                "Not enough pre-start data to estimate volatility regimes. "
                f"The strategy requires at least {minimum_position} "
                "observations before the start date, but only "
                f"{start_position} are available."
            )
        self.min_estimation_window = min_estimation_window
        self.max_estimation_window = max_estimation_window
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    @staticmethod
    def _convert_quantile(value: float, name: str) -> float:
        """
        Converts a percentage quantile into a decimal quantile and
        checks that it lies between zero and one.
        :param value: value of the quantile
        :param name: name of the quantile
        :return: value of the quintile, eventually rescaled to a decimal
        """
        if value < 0:
            raise ValueError(f"{name} must be non-negative.")
        if value > 1:
            value /= 100
        if not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1.")
        return value

    def _estimate_regime_thresholds(self) -> dict[str, float]:
        """
        Estimates the low- and high-volatility regime thresholds using the
        rolling-volatility estimates available before the backtest start date.
        :return: dictionary containing the labeled thresholds
        """
        self._estimate_rolling_volatility()
        volatility_estimates = self.index_data["estimated_volatility"].dropna()
        start_position = self.index_data["date"].searchsorted(
            pd.to_datetime(self.start_date),
            side="left",
        )
        pre_start_volatilities = volatility_estimates.iloc[:start_position]

        regime_volatilities = pre_start_volatilities.iloc[-self.max_estimation_window :]
        lower_threshold = regime_volatilities.quantile(self.lower_quantile)
        upper_threshold = regime_volatilities.quantile(self.upper_quantile)
        return {
            "lower_threshold": lower_threshold,
            "upper_threshold": upper_threshold,
        }

    def _calculate_conditional_weight(
        self,
        vol_estimate: float,
        regime: str,
    ) -> float:
        """
        Calculates the target risky-asset weight under conditional
        volatility targeting, setting it to 1 if we are in a medium-volatility regime.
        :param vol_estimate: Estimated annualized volatility for the following day
        :param regime: Regime to calculate the conditional volatility targeting
        :return: Target weight for the strategy
        """
        if regime.strip() == "medium":
            return 1.0
        else:
            return super()._calculate_risky_weight(vol_estimate)

    def _assign_volatility_regimes(
        self, backtest_data: pd.DataFrame, volatility_column: str
    ) -> pd.DataFrame:
        """
        Function to assign volatility regimes based on day-ahead volatility estimates
        :param backtest_data: DataFrame containing the historical data used
        :param volatility_column: Name of the column containing the volatility estimates
        :return: backtest data enriched with volatility regimes based on historical data
        """
        thresholds = self._estimate_regime_thresholds()
        backtest_data["volatility_regime"] = backtest_data[volatility_column].apply(
            lambda x: (
                "low"
                if x < thresholds["lower_threshold"]
                else "high"
                if x > thresholds["upper_threshold"]
                else "medium"
            )
        )
        return backtest_data

    def _run_backtest(
        self, backtest_data: pd.DataFrame, volatility_column: str
    ) -> pd.DataFrame:
        """
        Helper function to run the conditional volatility targeting backtest, defining the regimes and
        applying the target weights, rebalancing buffer, risk-free returns and transaction costs.
        :param backtest_data: DataFrame containing the historical data used
        :param volatility_column: Name of the column containing the volatility estimates
        :return: DataFrame containing the backtest results, including portfolio
            values, weights, returns, and transaction costs time series.
        """
        backtest_data = self._assign_volatility_regimes(
            backtest_data, volatility_column
        )
        backtest_data["target_weight"] = backtest_data.apply(
            lambda row: self._calculate_conditional_weight(
                vol_estimate=row[volatility_column],
                regime=row["volatility_regime"],
            ),
            axis=1,
        )
        backtest_data["effective_weight"] = np.nan
        backtest_data["applied_weight"] = np.nan
        backtest_data["portfolio_value"] = np.nan
        backtest_data["transaction_cost"] = 0.0

        first_index = backtest_data.index[0]
        first_weight = backtest_data.loc[first_index, "target_weight"]
        backtest_data.loc[first_index, "effective_weight"] = first_weight
        backtest_data.loc[first_index, "portfolio_value"] = 1000.0
        backtest_data.loc[first_index, "applied_weight"] = first_weight

        for current_index, previous_index in zip(
            backtest_data.index[1:],
            backtest_data.index[:-1],
        ):
            previous_weight = backtest_data.loc[previous_index, "effective_weight"]
            target_weight = backtest_data.loc[current_index, "target_weight"]
            relative_change = abs(target_weight / previous_weight - 1)
            if relative_change > self.relative_buffer:
                current_weight = target_weight
            else:
                current_weight = previous_weight

            backtest_data.loc[current_index, "effective_weight"] = current_weight
            applied_weight = previous_weight
            backtest_data.loc[current_index, "applied_weight"] = applied_weight

            weight_change = current_weight - previous_weight
            previous_value = backtest_data.loc[previous_index, "portfolio_value"]

            transaction_cost = (
                abs(weight_change) * previous_value * self.transaction_cost
            )
            backtest_data.loc[current_index, "transaction_cost"] = transaction_cost
            rate_t = backtest_data.loc[previous_index, "rate"]

            calendar_days = (
                backtest_data.loc[current_index, "date"]
                - backtest_data.loc[previous_index, "date"]
            ).days
            risk_free_return = (1 + rate_t) ** (calendar_days / 365) - 1
            market_return = backtest_data.loc[current_index, "returns"]
            backtest_data.loc[current_index, "risk_free_return"] = risk_free_return

            portfolio_return = (
                applied_weight * (1 + market_return)
                + (1 - applied_weight) * (1 + risk_free_return)
                - 1
            )
            current_value = previous_value * (1 + portfolio_return) - transaction_cost
            backtest_data.loc[current_index, "portfolio_value"] = current_value

        return backtest_data


if __name__ == "__main__":
    volatility_target = ConditionalVolTarget(
        # index_data_source="^SP500TR",
        index_data_source=r"/Users/nicola/Downloads/ftse100.csv",
        risk_free_rate_source=r"/Users/nicola/Downloads/uk_rate.csv",
        start_date="2006-01-01",
        end_date="2025-12-31",
        target_volatility=0.15,
        upper_quantile=0.80,
        lower_quantile=0.20,
        min_estimation_window=1000,
    )
    backtest = volatility_target.backtest("estimated", 502)
    print(compute_stats(backtest))
    plot_backtest(backtest)
