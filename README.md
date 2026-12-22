# Volatility Targeting Portfolio Simulator

Python framework to backtest volatility-targeted strategies on an equity index plus a cash component. 
It implements the MSCI Risk Control methodology and an extension that applies the target only in extreme-volatility regimes.

## Overview

A volatility-targeted portfolio sets the weight of the risky asset each day as the ratio between a target volatility and a volatility forecast. The remainder goes to cash:

    w_t = min( sigma_target / sigma_hat_t , L_max )
    r_t^portfolio = w_t * r_t^index + (1 - w_t) * r_t^cash - c* |w_t - w_{t-1}|

When forecast volatility is above the target, the portfolio de-risks into cash. When it is below, the portfolio levers up, up to a cap.

## Features

- **MSCI-style targeting** (`src/volatility_target.py`)
  - Volatility estimate as the max of a short-window (20d) and a long-window (60d) realized volatility, as in MSCI Risk Control.
  - Leverage cap (150% by default), cash accrued at a short-term rate.
  - Execution lag between signal and rebalance.
  - Optional turnover buffer.
- **Volatility estimators**
  - Rolling (equal-weighted) realized volatility.
  - GARCH(1,1) conditional volatility forecast .
- **Conditional / regime-based targeting** (`src/conditional_voltarget.py`)
  - Subclass of the base strategy.
  - Targeting is activated only in extreme-volatility regimes, otherwise the portfolio stays at full exposure.

## Installation

```bash
git clone https://github.com/nicpolliero02/volatility_targeting.git
cd volatility_targeting
pip install -r requirements.txt
```

## Usage

See [`main.py`](main.py) for a complete example of how to run the framework: data loading, strategy configuration (rolling or GARCH volatility, standard or regime-conditional targeting), backtest and performance output.
