# Prediksi Harga Mobil Bekas

## Deskripsi
Aplikasi ini digunakan untuk memprediksi harga jual mobil bekas
berdasarkan karakteristik mobil menggunakan algoritma
Random Forest Regressor.

## Dataset
CAR DETAILS FROM CAR DEKHO

Jumlah data: 4.340 baris.

## Atribut Input
1. Tahun mobil
2. Jarak tempuh
3. Jenis bahan bakar
4. Jenis penjual
5. Transmisi
6. Kepemilikan

## Target Prediksi
Selling Price

## Algoritma
Random Forest Regressor

## Evaluasi Model
- MAE: 168199.96
- RMSE: 391144.80
- R2: 0.4987

## Preprocessing
One-Hot Encoding untuk atribut kategorikal
dan Pipeline untuk menggabungkan preprocessing
dengan model regresi.

## Cara Menjalankan

1. Install library:

   pip install -r requirements.txt

2. Jalankan aplikasi:

   streamlit run app.py

## File Proyek
- train_model.py: kode pelatihan model.
- app.py: aplikasi Streamlit.
- model_mobil.pkl: model hasil pelatihan.
- requirements.txt: daftar library.
- CAR DETAILS FROM CAR DEKHO.csv: dataset.
