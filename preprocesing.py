# ==============================================================================
# TAHAP 1: IMPORT DATA, EDA AWAL, FEATURE ENGINEERING & SPLIT DATA
# ==============================================================================
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split


def buat_fitur_tambahan(data: pd.DataFrame) -> pd.DataFrame:
    data = data.copy()
    # Selisih ketidaksesuaian saldo pengirim dan penerima (indikator kuat anomali fraud)
    data["errorBalanceOrig"] = data["newbalanceOrig"] + data["amount"] - data["oldbalanceOrg"]
    data["errorBalanceDest"] = data["oldbalanceDest"] + data["amount"] - data["newbalanceDest"]
    return data


def main():
    # Unduh dataset PaySim dari Kaggle dan sesuaikan nama filenya
    df_raw = pd.read_csv("PS_20174392719_1491204439457_log.csv")

    # Fokus pada jenis transaksi di mana fraud terjadi pada dataset PaySim (TRANSFER & CASH_OUT)
    df_filtered = df_raw[df_raw["type"].isin(["TRANSFER", "CASH_OUT"])].copy()

    # Stratified sampling 50.000 data agar komputasi tuning efisien
    df, _ = train_test_split(
        df_filtered, train_size=50000, stratify=df_filtered["isFraud"], random_state=42
    )

    print("Ukuran dataset setelah sampling:", df.shape)
    print("\nDistribusi Kelas Target (isFraud):")
    print(df["isFraud"].value_counts())
    print("\nCek Missing Values:\n", df.isnull().sum())

    # Feature engineering
    df = buat_fitur_tambahan(df)

    fitur_kategorikal = ["type"]
    fitur_numerik = [
        "amount", "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest",
        "errorBalanceOrig", "errorBalanceDest"
    ]

    X = df[fitur_kategorikal + fitur_numerik]
    y = df["isFraud"]

    # Split Data (80% Train, 20% Test) dengan Stratified Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    joblib.dump(
        {
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "fitur_kategorikal": fitur_kategorikal,
            "fitur_numerik": fitur_numerik,
        },
        "data_split.pkl"
    )
    print("\nData hasil split berhasil disimpan ke 'data_split.pkl'.")


if __name__ == "__main__":
    main()