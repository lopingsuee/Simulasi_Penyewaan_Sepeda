# Bike Sharing Demand Prediction (Hourly)

## Deskripsi Project

Project ini bertujuan untuk membangun **model machine learning** yang dapat **memprediksi jumlah penyewaan sepeda per jam (`cnt`)** berdasarkan:

* waktu (jam, bulan, musim),
* kondisi cuaca,
* karakteristik hari (hari kerja/libur),
* serta pola historis penyewaan sebelumnya.

Dataset yang digunakan adalah **Bike Sharing Dataset (hourly)** yang merepresentasikan data nyata penyewaan sepeda di sistem bike sharing.

Model ini juga dapat digunakan untuk **simulasi skenario (what-if analysis)**, seperti:

* bagaimana perubahan cuaca memengaruhi permintaan,
* bagaimana pola jam sibuk berbeda pada hari kerja,
* dan bagaimana permintaan dipengaruhi oleh tren sebelumnya.

---

## Model yang Digunakan

Tiga model regresi digunakan dan dibandingkan:

1. **Linear Regression**
   Model linear sederhana sebagai baseline.

2. **Ridge Regression**
   Model linear dengan regularisasi untuk mengurangi efek multikolinearitas.

3. **Random Forest Regressor**
   Model non-linear berbasis ensemble tree untuk menangkap pola kompleks dan interaksi antar fitur.

---

## Hasil Evaluasi Model

| Model             | RMSE  | MAE   |
| ----------------- | ----- | ----- |
| Linear Regression | 84.19 | 55.71 |
| Ridge Regression  | 84.20 | 55.72 |
| Random Forest     | 92.96 | 52.30 |

### Cara Membaca Hasil

* **MAE (Mean Absolute Error)**
  Menunjukkan rata-rata kesalahan prediksi.
  Contoh: MAE ≈ 52 berarti model rata-rata meleset sekitar **52 sepeda per jam**.

* **RMSE (Root Mean Squared Error)**
  Lebih sensitif terhadap kesalahan besar, terutama pada jam sibuk.

### Interpretasi Singkat

* Model linear dan Ridge menunjukkan performa yang **stabil dan konsisten**.
* Random Forest memiliki **kesalahan rata-rata paling kecil (MAE)**, namun lebih sensitif terhadap lonjakan permintaan (RMSE lebih besar).
* Secara keseluruhan, semua model mampu menangkap pola utama permintaan sepeda per jam dengan baik.

---

## Fitur yang Digunakan dalam Model

Model **tidak menggunakan data mentah saja**, tetapi fitur hasil preprocessing dan feature engineering.

### 1. Fitur Waktu & Kalender

| Fitur        | Penjelasan                 |
| ------------ | -------------------------- |
| `season`     | Musim dalam setahun        |
| `yr`         | Tahun (0 = 2011, 1 = 2012) |
| `mnth`       | Bulan                      |
| `hr`         | Jam (0–23)                 |
| `weekday`    | Hari dalam minggu          |
| `workingday` | Indikator hari kerja       |
| `holiday`    | Indikator hari libur       |

Fitur ini menangkap **pola aktivitas manusia** dan rutinitas harian.

---

### 2. Fitur Cuaca

| Fitur        | Penjelasan          |
| ------------ | ------------------- |
| `weathersit` | Kondisi cuaca       |
| `temp`       | Suhu ternormalisasi |
| `atemp`      | Suhu terasa         |
| `hum`        | Kelembapan          |
| `windspeed`  | Kecepatan angin     |

Cuaca berperan sebagai **faktor eksternal** yang memengaruhi keputusan pengguna untuk menyewa sepeda.

---

### 3. Encoding Siklik (Waktu Berulang)

| Fitur                  | Penjelasan                |
| ---------------------- | ------------------------- |
| `hr_sin`, `hr_cos`     | Representasi siklik jam   |
| `mnth_sin`, `mnth_cos` | Representasi siklik bulan |

Digunakan karena jam dan bulan bersifat **berulang**, bukan linier.

---

### 4. Fitur Historis (Time-Series)

| Fitur         | Penjelasan                           |
| ------------- | ------------------------------------ |
| `cnt_lag_1`   | Jumlah penyewaan 1 jam sebelumnya    |
| `cnt_lag_24`  | Jumlah penyewaan 24 jam sebelumnya   |
| `cnt_lag_168` | Jumlah penyewaan 1 minggu sebelumnya |

Fitur ini menangkap **ketergantungan waktu**, yang terbukti menjadi faktor paling dominan.

---

### 5. Rolling Statistics

| Fitur               | Penjelasan                           |
| ------------------- | ------------------------------------ |
| `cnt_roll_mean_24`  | Rata-rata permintaan 24 jam terakhir |
| `cnt_roll_mean_168` | Rata-rata permintaan 7 hari terakhir |

Digunakan untuk menangkap **tren lokal** dan mengurangi noise.

---

### 6. Interaksi Fitur

| Fitur           | Penjelasan                   |
| --------------- | ---------------------------- |
| `hr_workingday` | Interaksi jam dan hari kerja |

Fitur ini membedakan **jam sibuk hari kerja** dan jam pada hari libur.

---

## Contoh Input Data Baru ke Model

Model menerima **fitur hasil preprocessing**, bukan input mentah dari manusia.

Contoh input untuk satu jam tertentu:

```python
new_data = {
    "season": 2,
    "yr": 1,
    "mnth": 7,
    "hr": 8,
    "holiday": 0,
    "weekday": 2,
    "workingday": 1,
    "weathersit": 1,
    "temp": 0.65,
    "atemp": 0.63,
    "hum": 0.60,
    "windspeed": 0.15,

    "hr_sin": np.sin(2 * np.pi * 8 / 24),
    "hr_cos": np.cos(2 * np.pi * 8 / 24),
    "mnth_sin": np.sin(2 * np.pi * 7 / 12),
    "mnth_cos": np.cos(2 * np.pi * 7 / 12),

    "cnt_lag_1": 320,
    "cnt_lag_24": 300,
    "cnt_lag_168": 280,

    "cnt_roll_mean_24": 290,
    "cnt_roll_mean_168": 270,

    "hr_workingday": 8
}
```

Catatan:
Dalam implementasi nyata, fitur-fitur ini **dihitung otomatis oleh sistem**, bukan diisi manual oleh pengguna.

---

## Struktur Folder Project

```
bike_sharing_ml/
│
├── data/
│   ├── raw/
│   │   └── hour.csv
│   └── processed/
│       ├── hour_clean.csv
│       └── hour_features.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_engineering.ipynb
│   ├── 04_modeling.ipynb
│   ├── 05_evaluation.ipynb
│   └── 06_simulation.ipynb
│
└── README.md
```

---

## Kesimpulan

Project ini menunjukkan bahwa:

* Permintaan penyewaan sepeda sangat dipengaruhi oleh **pola waktu dan histori penggunaan**
* Model machine learning mampu mempelajari pola tersebut secara efektif
* Model dapat digunakan untuk **prediksi dan simulasi skenario operasional**

Pipeline yang dibangun sudah mencerminkan **alur machine learning yang benar**, mulai dari data understanding hingga pemanfaatan model untuk prediksi.

# Simulasi_Penyewaan_Sepeda
