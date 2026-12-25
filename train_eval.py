# ==============================================================================
# TAHAP 2: PREPROCESSING PIPELINE, TUNING 3 MODEL, EVALUASI & SIMPAN MODEL
# ==============================================================================
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, f1_score,
    precision_score, recall_score, roc_auc_score
)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


def main():
    # Muat data hasil split dari tahap 1
    data = joblib.load("data_split.pkl")
    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]
    fitur_kategorikal = data["fitur_kategorikal"]
    fitur_numerik = data["fitur_numerik"]

    # Preprocessing Pipeline (ColumnTransformer)
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, fitur_numerik),
        ("cat", categorical_transformer, fitur_kategorikal)
    ])

    # Komparasi 3 algoritma
    model_configs = {
        "Logistic Regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {"model__C": [0.1, 1.0, 10.0]}
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=42),
            {"model__n_estimators": [100, 200], "model__max_depth": [5, 10, None]}
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=42),
            {"model__n_estimators": [100, 150], "model__learning_rate": [0.05, 0.1], "model__max_depth": [3, 5]}
        )
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    hasil_terbaik = {}
    ringkasan_evaluasi = []

    for nama, (clf, params) in model_configs.items():
        print(f"\nSedang melatih & tuning: {nama}...")
        # SMOTE hanya diterapkan pada fold training saat cross-validation
        pipe = ImbPipeline(steps=[
            ("preprocessing", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", clf)
        ])

        search = RandomizedSearchCV(
            pipe, param_distributions=params, n_iter=4,
            cv=skf, scoring="f1", random_state=42, n_jobs=-1
        )
        search.fit(X_train, y_train)

        best_model = search.best_estimator_
        hasil_terbaik[nama] = best_model

        # Evaluasi pada Data Uji (Test Set)
        y_pred = best_model.predict(X_test)
        y_proba = best_model.predict_proba(X_test)[:, 1]

        ringkasan_evaluasi.append({
            "Model": nama,
            "F1 CV (Mean)": round(search.best_score_, 4),
            "F1 Test": round(f1_score(y_test, y_pred), 4),
            "Precision Test": round(precision_score(y_test, y_pred), 4),
            "Recall Test": round(recall_score(y_test, y_pred), 4),
            "ROC-AUC Test": round(roc_auc_score(y_test, y_proba), 4)
        })
        print(f"Best Params {nama}: {search.best_params_}")

    # Tabel perbandingan & visualisasi evaluasi
    df_hasil = pd.DataFrame(ringkasan_evaluasi)
    print("\n=== TABEL PERBANDINGAN PERFORMA MODEL ===")
    print(df_hasil.to_string(index=False))

    plt.figure(figsize=(8, 4))
    sns.barplot(data=df_hasil, x="Model", y="F1 Test", palette="viridis")
    plt.title("Perbandingan F1-Score pada Data Uji (Deteksi Fraud Bank)")
    plt.ylim(0, 1.05)
    plt.ylabel("F1-Score")
    plt.tight_layout()
    plt.savefig("perbandingan_model.png", dpi=150)
    plt.show()

    # Pemilihan model terbaik & serialisasi
    nama_terbaik = df_hasil.sort_values(by="F1 Test", ascending=False).iloc[0]["Model"]
    model_terpilih = hasil_terbaik[nama_terbaik]

    print(f"\nModel terbaik terpilih: {nama_terbaik}")
    print("\nClassification Report Model Terbaik:")
    print(classification_report(y_test, model_terpilih.predict(X_test)))

    joblib.dump(model_terpilih, "model_fraud_terbaik.pkl")
    print("Pipeline model berhasil disimpan sebagai 'model_fraud_terbaik.pkl'")


if __name__ == "__main__":
    main()