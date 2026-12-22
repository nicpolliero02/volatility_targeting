import numpy as np
import pandas as pd
import time

from src.helpers import get_index_and_rates, compute_stats, plot_backtest
from arch import arch_model
from loguru import logger


class VolatilityTarget:
    """
    Class implementing a volatility-targeting strategy.

    Args:
        index_data_source (str): Path to the CSV file containing index levels
            or ticker of the index in Yahoo Finance.
        risk_free_rate_source (str): Source of the risk-free rate data.
        start_date (str): Start date of the backtest.
        end_date (str): End date of the backtest.
        target_volatility (float): Target annualized volatility.
        max_leverage (float): Maximum allowed leverage. Defaults to 1.5.
        transaction_cost (float): Transaction cost per trade. Defaults to 0.0005.
        relative_buffer (float): Relative buffer used to limit rebalancing.
            Defaults to 0.05.
        winsorized (bool): Whether to apply winsorization. Defaults to False.

    Attributes:
        index_data (pd.DataFrame): Index and risk-free rate data filtered
            up to the end date.
        start_date (str): Start date of the backtest.
        end_date (pd.Timestamp): End date of the backtest.
        target_volatility (float): Target annualized volatility.
        max_leverage (float): Maximum allowed leverage.
        transaction_cost (float): Transaction cost per trade.
        relative_buffer (float): Relative buffer used to limit rebalancing.
        winsorized (bool): Whether winsorization is enabled.
    """

    def __init__(
        self,
        index_data_source: str,
        risk_free_rate_source: str,
        start_date: str,
        end_date: str,
        target_volatility: float,
        max_leverage: float = 1.5,
        transaction_cost: float = 0.0005,
        relative_buffer: float = 0.05,
        winsorized: bool = False,
    ):
        self.index_data = get_index_and_rates(index_data_source, risk_free_rate_source)
        self.start_date = start_date
        self.end_date = end_date
        end_date = pd.to_datetime(end_date)
        self.index_data = self.index_data[self.index_data["date"] <= end_date]
        if max_leverage > 0:
            self.max_leverage = max_leverage
        else:
            raise ValueError("Maximum Leverage cannot be negative")
        self.target_volatility = self._convert_rate(
            target_volatility, "Target Volatility"
        )
        self.relative_buffer = self._convert_rate(relative_buffer, "Relative Buffer")
        self.transaction_cost = self._convert_rate(transaction_cost, "Transaction Cost")
        self.winsorized = winsorized

    @staticmethod
    def _convert_rate(value: float, value_name: str) -> float:
        """
        Helper function for converting percentages into decimals,
        after having checked that the values are not negative.
        :param value: value of the field
        :param value_name: name of the field to check and eventually convert
        :return: value of the field, eventually rescaled to a decimal
        """
        if value < 0:
            raise ValueError(f"Value {value_name} has to be positive")
        if value > 1:
            value /= 100
        return value

    def _create_returns(self) -> None:
        """
        Calculates daily index returns and stores them in index_data.
        """
        self.index_data["returns"] = self.index_data["index_levels"].pct_change()

    def _estimate_rolling_volatility(self) -> None:
        """
        Estimates annualized volatility using the maximum between
        rolling 20-day and 60-day standard deviations of daily returns,
        provided both are available.
        If winsorization is enabled, daily returns are clipped
        to the interval [-0.04, 0.04].
        """
        if "returns" not in self.index_data.columns:
            self._create_returns()

        daily_returns = self.index_data["returns"]
        if self.winsorized:
            daily_returns = daily_returns.clip(upper=0.04, lower=-0.04)
        volatility_20d = daily_returns.rolling(20).std() * np.sqrt(252)
        volatility_60d = daily_returns.rolling(60).std() * np.sqrt(252)

        self.index_data["vol_20d"] = volatility_20d
        self.index_data["vol_60d"] = volatility_60d

        volatilities = pd.concat([volatility_20d, volatility_60d], axis=1)
        self.index_data["estimated_volatility"] = volatilities.max(axis=1).where(
            volatilities.notna().all(axis=1)
        )

    def _estimate_garch_volatility(
        self, observations: int, start_position: int
    ) -> None:
        """
        Estimates annualized volatility using a rolling GARCH(1,1) model
        fitted to historical daily returns and stores it in index_data.
        If winsorization is enabled, returns are clipped to the interval [-0.04, 0.04].
        :param observations: number of valid returns used for the parameter estimation
        :param start_position: pd.DataFrame position at which forecasting begins.
        :return: None
        """
        if "returns" not in self.index_data.columns:
            self._create_returns()
        daily_returns = self.index_data["returns"]
        if self.winsorized:
            daily_returns = daily_returns.clip(lower=-0.04, upper=0.04)
        self.index_data["garch_volatility"] = np.nan
        for i in range(start_position, len(self.index_data)):
            returns_window = daily_returns.iloc[:i].dropna()
            if len(returns_window) < observations:
                continue
            model = arch_model(
                returns_window * 100,
                mean="Zero",
                vol="GARCH",
                p=1,
                q=1,
                dist="normal",
                rescale=False,
            )
            fitted_model = model.fit(disp="off")
            forecast = fitted_model.forecast(horizon=1)
            variance_forecast = forecast.variance.iloc[-1, 0]
            self.index_data.iloc[
                i, self.index_data.columns.get_loc("garch_volatility")
            ] = np.sqrt(variance_forecast) / 100 * np.sqrt(252)

    def _calculate_risky_weight(self, vol_estimate: float) -> float:
        """
        Calculates the theoretical weight to allocate to the risky asset based on
        the estimated volatility for the following day and the target volatility.
        :param vol_estimate: estimated annualized volatility for the following day
        :return: theoretical weight, capped at the maximum allowed leverage.
        """
        weight = self.target_volatility / vol_estimate
        return min(weight, self.max_leverage)

    def _run_backtest(
        self, backtest_data: pd.DataFrame, volatility_column: str
    ) -> pd.DataFrame:
        """
        Helper function to run the volatility-targeting backtest, applying the
        target weights, rebalancing buffer, risk-free returns and transaction costs.
        :param backtest_data: DataFrame containing the historical data used
        :param volatility_column: Name of the column containing the volatility estimates
        :return: DataFrame containing the backtest results, including portfolio
            values, weights, returns, and transaction costs time series.
        """
        backtest_data["target_weight"] = backtest_data[volatility_column].apply(
            self._calculate_risky_weight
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

    def backtest(self, method: str, observations: int | None = None) -> pd.DataFrame:
        """
        Runs the volatility-targeting backtest using either rolling volatility
        estimates or GARCH volatility forecasts.
        :param method: volatility estimation method, either 'estimated' or 'forecasted'.
        :param observations: minimum number of observations required to fit
            the GARCH model. Not required when using rolling volatility estimates.
        :return: pd.DataFrame containing the historical data and backtest results.
        """
        self._create_returns()
        if method.strip().lower() == "estimated":
            observations = 60
            volatility_column = "estimated_volatility"
        elif method.strip().lower() == "forecasted":
            if observations is None:
                raise ValueError("observations is required for forecasted method")
            volatility_column = "garch_volatility"
        else:
            raise ValueError("method must be either 'estimated' or 'forecasted'")

        requested_start_date = pd.to_datetime(self.start_date)
        valid_start_dates = self.index_data[
            self.index_data["date"] >= requested_start_date
        ]
        requested_start_position = valid_start_dates.index[0]
        if requested_start_position < observations:
            start_position = observations
            effective_start_date = self.index_data.loc[start_position, "date"]
            logger.warning(
                f"The requested start date {requested_start_date.date()} is too early for {observations} observations. "
                f"The backtest will start on {effective_start_date.date()} instead.",
            )
        else:
            start_position = requested_start_position

        start_time = time.perf_counter()
        logger.info(f"Starting volatility-targeting backtest using '{method}' method.")

        if method == "estimated":
            self._estimate_rolling_volatility()
        else:
            self._estimate_garch_volatility(observations, start_position)

        backtest_data = self.index_data.loc[start_position:]
        backtest_data["index_levels"] = (
            backtest_data["index_levels"] / backtest_data["index_levels"].iloc[0] * 1000
        )

        backtest = self._run_backtest(
            backtest_data=backtest_data,
            volatility_column=volatility_column,
        )
        elapsed_time = time.perf_counter() - start_time
        logger.info(
            f"Volatility-targeting backtest completed in {elapsed_time:.2f} seconds using '{method}' method."
        )
        return backtest

    def volatility_mse(self, backtest: pd.DataFrame, window: int = 20) -> float:
        """
        Computes the mean squared deviation between the rolling realised
        volatility of the portfolio and the target volatility.

        :param backtest: DataFrame returned by the backtest method.
        :param window: Rolling window, in trading days, used to compute
            realised volatility.
        :return: Mean squared deviation from the target volatility.
        """
        portfolio_returns = backtest["portfolio_value"].pct_change()

        realised_volatility = (
                portfolio_returns
                .rolling(window)
                .std()
                * np.sqrt(252)
        )
        volatility_deviation = realised_volatility - self.target_volatility
        return (volatility_deviation ** 2).mean()


if __name__ == "__main__":
    start_date = "2015-01-01"
    end_date = "2024-12-31"
    target_volatility = 0.15
    index_source = r"/Users/nicola/Downloads/msciw.csv"
    index_source = "^SP500TR"
    risk_free_source = r"/Users/nicola/Downloads/us_rate.csv"
    relative_buffer = 0.00

    garch_target = VolatilityTarget(
        index_data_source=index_source,
        risk_free_rate_source=risk_free_source,
        start_date=start_date,
        end_date=end_date,
        target_volatility=target_volatility,
        relative_buffer=relative_buffer,
        max_leverage=1.5,
        transaction_cost=0.00
    )
    garch_bt = garch_target.backtest(method="forecasted", observations=504)

    estimated_target = VolatilityTarget(
        index_data_source=index_source,
        risk_free_rate_source=risk_free_source,
        start_date=start_date,
        end_date=end_date,
        target_volatility=target_volatility,
        relative_buffer=relative_buffer,
        max_leverage=1.5,
        transaction_cost=0.00
    )
    estimated_bt=estimated_target.backtest(method="estimated")


    print("GARCH Volatility Estimate")
    print(compute_stats(garch_bt))
    plot_backtest(garch_bt)
    print("Rolling Volatility Backtest")
    print(compute_stats(estimated_bt))

    # mse_20d_garch = garch_target.volatility_mse(garch_bt, 20)
    # mse_20d_estim = estimated_target.volatility_mse(estimated_bt, 20)
    # print(f"20 day Volatility MSE \n GARCH: {mse_20d_garch}, Estimated: {mse_20d_estim} \n Reduction: {1 - mse_20d_garch/mse_20d_estim}")
    mse_40d_garch = garch_target.volatility_mse(garch_bt, 40)
    mse_40d_estim = estimated_target.volatility_mse(estimated_bt, 40)
    print(f"40 day Volatility MSE \n GARCH: {mse_40d_garch}, Estimated: {mse_40d_estim} \n Reduction: {1 - mse_40d_garch/mse_40d_estim}")
    mse_126d_garch = garch_target.volatility_mse(garch_bt, 126)
    mse_126d_estim = estimated_target.volatility_mse(estimated_bt, 126)
    print(f"126 day Volatility MSE \n GARCH: {mse_126d_garch}, Estimated: {mse_126d_estim} \n Reduction: {1 - mse_126d_garch/mse_126d_estim}")
    print("DONE")