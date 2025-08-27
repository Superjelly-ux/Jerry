from cir_calibration import calibrate_cir
from heston_calibration import calibrate_heston_fallback
from heston_cir_mc import european_call_mc
from black_scholes import bs_call
from data_loader import load_ecb_curve

import yfinance as yf
import numpy as np

if __name__ == "__main__":
    # 1) CIR par
    cir_params = calibrate_cir("ecb_zero_curve.csv")
    print("CIR params:", cir_params)

    # 2) Heston par（用 fallback 历史波动率）
    heston_params = calibrate_heston_fallback("^STOXX50E")
    print("Heston params:", heston_params)

    # 3) take 1Y zero rate
    curve = load_ecb_curve("ecb_zero_curve.csv")
    r_1y = curve.loc[curve["maturity_years"] == 1, "zero_rate"].iloc[0]
    print(f"1Y zero rate (cont.): {r_1y:.4%}")

    # 4) 市场现价
    ticker="^STOXX50E"
    data=yf.download(ticker,period="6mo",interval="1d",progress=False)
    S0 = data["Close"].iloc[-1].item()
    K=S0
    T=1.0

    # 5) Black–Scholes
    logret = np.log(data["Close"]/data["Close"].shift(1)).dropna()
    sigma_hist = float(logret.std() * np.sqrt(252))  # ✅ 转换成纯 float
    bs_price = bs_call(S0,K,T,r_1y,sigma_hist)
    print(f"BS Call Price: {bs_price:.4f} (σ_hist={sigma_hist:.2%})")

    # 6) Heston + CIR
    price, ci = european_call_mc(S0,K,T,cir_params,heston_params,N=252,n_paths=5000)
    print(f"Heston + CIR Call Price: {price:.4f} ± {ci:.4f} (95% CI)")
