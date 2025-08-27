import pandas as pd


def load_ecb_curve(csv_path: str):
    df = pd.read_csv(csv_path)
    # only have Spot Rate
    df_curve = df[df["DATA_TYPE_FM"].str.contains("SR_")]
    df_curve = df_curve[["TIME_PERIOD", "DATA_TYPE_FM", "OBS_VALUE"]]

    # latest date
    latest_date = df_curve["TIME_PERIOD"].max()
    latest_df = df_curve[df_curve["TIME_PERIOD"] == latest_date].copy()

    # Withdrawal Expiration (maturity)
    extracted = latest_df["DATA_TYPE_FM"].str.extract(r"SR_(\d+)([MY])")
    latest_df["maturity_years"] = extracted.apply(
        lambda x: int(x[0]) / 12 if x[1] == "M" else int(x[0]), axis=1
    )

    result = latest_df[["maturity_years", "OBS_VALUE"]].rename(columns={"OBS_VALUE": "zero_rate"})
    result["zero_rate"] = result["zero_rate"] / 100.0  # 转换成小数
    return result.sort_values("maturity_years")


if __name__ == "__main__":
    curve = load_ecb_curve("ecb_zero_curve.csv")
    print(curve)
