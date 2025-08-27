import pandas as pd
import numpy as np

def calibrate_cir(csv_path: str):
    """
    Extract interest rate series below 1Y from ECB curve CSV and fit CIR parameters
    """
    df = pd.read_csv(csv_path)
    df = df[df["DATA_TYPE_FM"].str.contains("SR_3M|SR_6M|SR_1Y")]
    df = df[["TIME_PERIOD","OBS_VALUE"]].copy()
    df["TIME_PERIOD"] = pd.to_datetime(df["TIME_PERIOD"])
    df = df.sort_values("TIME_PERIOD")
    rates = df.groupby("TIME_PERIOD").mean()["OBS_VALUE"]/100

    dt = 1/252  # stepsize
    r = rates.values
    dr = np.diff(r)
    r_t = r[:-1]

    # (OLS)
    X = r_t
    Y = dr/dt
    kappa_theta, _, _, _ = np.linalg.lstsq(np.vstack([X, np.ones_like(X)]).T, Y, rcond=None)
    kappa = -kappa_theta[0]
    theta = kappa_theta[1]/kappa

    sigma = np.sqrt(np.mean((dr - kappa*(theta-r_t)*dt)**2 / (r_t*dt)))
    r0 = r[-1]

    return (kappa, theta, sigma, r0)

if __name__ == "__main__":
    cir_params = calibrate_cir("ecb_zero_curve.csv")
    print("Calibrated CIR params:", cir_params)
