# ==============================================================================
# TAHAP 3: APLIKASI WEB DEPLOYMENT (STREAMLIT)
# ==============================================================================
import streamlit as st
import joblib
import pandas as pd

st.set_page_config(page_title="Sistem Deteksi Fraud Bank", page_icon="🛡️", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model_fraud_terbaik.pkl")


model = load_model()

st.title("🛡️ Sistem Deteksi Fraud Transaksi Bank")
st.markdown("Masukkan detail transaksi perbankan di bawah ini untuk memprediksi risiko penipuan (*fraud*) secara *real-time*.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    jenis_transaksi = st.selectbox("Jenis Transaksi", ["TRANSFER", "CASH_OUT"])
    nominal = st.number_input("Nominal Transaksi (Rp / USD)", min_value=0.0, value=250000.0, step=10000.0)
    saldo_awal_pengirim = st.number_input("Saldo Awal Pengirim", min_value=0.0, value=250000.0, step=10000.0)

with col2:
    saldo_akhir_pengirim = st.number_input("Saldo Akhir Pengirim", min_value=0.0, value=0.0, step=10000.0)
    saldo_awal_penerima = st.number_input("Saldo Awal Penerima", min_value=0.0, value=0.0, step=10000.0)
    saldo_akhir_penerima = st.number_input("Saldo Akhir Penerima", min_value=0.0, value=0.0, step=10000.0)

if st.button("🔍 Analisis Transaksi", type="primary", use_container_width=True):
    error_orig = saldo_akhir_pengirim + nominal - saldo_awal_pengirim
    error_dest = saldo_awal_penerima + nominal - saldo_akhir_penerima

    data_baru = pd.DataFrame([{
        "type": jenis_transaksi,
        "amount": nominal,
        "oldbalanceOrg": saldo_awal_pengirim,
        "newbalanceOrig": saldo_akhir_pengirim,
        "oldbalanceDest": saldo_awal_penerima,
        "newbalanceDest": saldo_akhir_penerima,
        "errorBalanceOrig": error_orig,
        "errorBalanceDest": error_dest
    }])

    prediksi = model.predict(data_baru)[0]
    probabilitas = model.predict_proba(data_baru)[0][1]

    st.subheader("Hasil Analisis Risiko:")
    if prediksi == 1:
        st.error(f"🚨 **PERINGATAN: TRANSAKSI TERINDIKASI FRAUD** (Probabilitas Fraud: **{probabilitas:.2%}**)")
        st.warning("**Rekomendasi Sistem:** Tahan transaksi sementara dan kirimkan verifikasi OTP / konfirmasi panggilan ke nasabah pemilik rekening.")
    else:
        st.success(f"✅ **TRANSAKSI AMAN / SAH** (Probabilitas Fraud: **{probabilitas:.2%}**)")
        st.info("**Rekomendasi Sistem:** Transaksi dapat langsung diproses secara normal.")