import streamlit as st
import pandas as pd
import joblib
import os

# 1. Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Harga Mobil",
    page_icon="🚗",
    layout="centered"
)

# 2. Memuat model dengan caching
@st.cache_resource
def load_model():
    return joblib.load("model_mobil.pkl")


# 3. Judul aplikasi
st.title("🚗 Prediksi Harga Mobil Bekas")

st.write(
    "Aplikasi ini digunakan untuk memperkirakan harga "
    "jual mobil berdasarkan karakteristik mobil."
)

st.divider()

# 4. Memeriksa keberadaan model
try:
    if not os.path.exists("model_mobil.pkl"):
        st.error("File model_mobil.pkl tidak ditemukan!")
        st.info("Pastikan file model berada dalam folder aplikasi.")
        st.stop()

    model = load_model()

except Exception as e:
    st.error("Terjadi kesalahan saat memuat model.")
    st.code(str(e))
    st.stop()


# 5. Form input
st.subheader("Masukkan Data Mobil")

tahun = st.number_input(
    "Tahun Mobil",
    min_value=1980,
    max_value=2026,
    value=2018,
    step=1
)

km = st.number_input(
    "Jarak Tempuh (KM)",
    min_value=0,
    max_value=1000000,
    value=50000,
    step=1000
)

fuel = st.selectbox(
    "Jenis Bahan Bakar",
    ["Petrol", "Diesel", "CNG", "LPG", "Electric"]
)

seller = st.selectbox(
    "Jenis Penjual",
    ["Individual", "Dealer", "Trustmark Dealer"]
)

transmission = st.selectbox(
    "Transmisi",
    ["Manual", "Automatic"]
)

owner = st.selectbox(
    "Kepemilikan",
    [
        "First Owner",
        "Second Owner",
        "Third Owner",
        "Fourth & Above Owner",
        "Test Drive Car"
    ]
)

# 6. Validasi dan prediksi
if st.button("Prediksi Harga Mobil"):

    if tahun < 1980 or tahun > 2026:
        st.warning("Tahun mobil tidak valid.")

    elif km < 0:
        st.warning("Jarak tempuh tidak boleh negatif.")

    else:
        data_baru = pd.DataFrame([{
            "year": tahun,
            "km_driven": km,
            "fuel": fuel,
            "seller_type": seller,
            "transmission": transmission,
            "owner": owner
        }])

        try:
            hasil = model.predict(data_baru)[0]

            st.success("Prediksi berhasil dilakukan!")

            st.subheader("Hasil Prediksi Harga")

            st.markdown(f"## {hasil:,.2f}")

            st.caption(
                "Hasil merupakan estimasi berdasarkan model "
                "dan data historis, bukan harga jual pasti."
            )

        except Exception as e:
            st.error("Terjadi kegagalan saat melakukan prediksi.")
            st.code(str(e))


# 7. Informasi model
st.divider()

st.subheader("Informasi Model")

st.write("**Algoritma:** Random Forest Regressor")
st.write("**Dataset:** CAR DETAILS FROM CAR DEKHO")
st.write("**Jumlah data:** 4.340 data")
st.write("**Target prediksi:** Selling Price")
st.write("**Jumlah atribut input:** 6")

st.markdown("**Hasil Evaluasi Model:**")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", "168.199,96")
col2.metric("RMSE", "391.144,80")
col3.metric("R²", "0,4987")

st.caption(
    "Model dilatih menggunakan 80% data training "
    "dan 20% data testing."
)
