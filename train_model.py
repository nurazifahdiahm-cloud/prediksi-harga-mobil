import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Membaca dataset
df = pd.read_csv("CAR DETAILS FROM CAR DEKHO.csv")

print("Jumlah data:", df.shape)
print("\nInformasi dataset:")
print(df.info())

# 2. Menentukan atribut dan target
fitur = [
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

X = df[fitur]
y = df["selling_price"]

# 3. Membagi data training dan testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 4. Preprocessing data kategorikal
kolom_kategori = [
    "fuel",
    "seller_type",
    "transmission",
    "owner"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("kategori", OneHotEncoder(handle_unknown="ignore"),
         kolom_kategori)
    ],
    remainder="passthrough"
)

# 5. Membuat model Random Forest
model = Pipeline([
    ("preprocessing", preprocessor),
    ("regresi", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# 6. Melatih model
print("\nMemulai training model...")
model.fit(X_train, y_train)

# 7. Melakukan prediksi
y_pred = model.predict(X_test)

# 8. Evaluasi model
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n===== HASIL EVALUASI MODEL =====")
print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2  :", round(r2, 4))

# 9. Menyimpan model
joblib.dump(model, "model_mobil.pkl")

print("\nModel berhasil disimpan!")
