import yfinance as yf
import numpy as np

def calibrate_heston_fallback(ticker="^STOXX50E", lookback="2y"):
    """
    If the ticker has no option chains, the Heston parameters are estimated using historical volatility series.
    """
    data = yf.download(ticker, period=lookback, interval="1d", progress=False)
    prices = data["Close"].dropna()
    logret = np.log(prices/prices.shift(1)).dropna()

    # history
    var_series = logret**2
    v0 = var_series.iloc[-1].item()
    theta = var_series.mean().item()

    #  kappa
    var_lag = var_series.shift(1).dropna()
    var_now = var_series.iloc[1:]
    if len(var_now) > 1:
        rho_var = np.corrcoef(var_now, var_lag)[0,1]
        kappa = max(0.01, -np.log(max(rho_var,1e-6)))  # prevent from 0
    else:
        kappa = 1.0  # fallback

    # # xi = volatility of volatility
    xi = np.std(var_series - theta).item()

    # Correlation between Return and Variance Change
    dv = np.diff(var_series)
    lr = logret.iloc[1:len(dv)+1]
    if len(lr) == len(dv) and len(lr)>1:
        rho = np.corrcoef(lr, dv)[0,1]
    else:
        rho = -0.5  # fallback value

    return (kappa, theta, xi, rho, v0)

if __name__ == "__main__":
    params = calibrate_heston_fallback("^STOXX50E")
    print("Fallback Heston params:", params)
