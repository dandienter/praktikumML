# Bab 4: Feature Engineering: Konstruksi, Seleksi Fitur, dan Pipeline Scikit-Learn

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-04-feature-engineering-pipeline/praktikum-bab-04.ipynb) [![Modul PDF](https://img.shields.io/badge/Modul-PDF-red?style=flat-square)](Modul_Bab4_Implementasi_Python.pdf) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** R2 uji 0,9114 pada pipeline Random Forest. Data: Breast Cancer, Titanic, properti sintetis.


## Tujuan
Latihan Praktikum Bab 4: membandingkan tiga pendekatan feature selection (filter, wrapper, embedded) dan membangun pipeline lengkap dengan ColumnTransformer (dataset Breast Cancer + Titanic).

## Isi
- `praktikum-bab-04.ipynb` - notebook praktikum (sudah dieksekusi, lengkap dengan output & visualisasi)
- `[Modul_Bab4_Implementasi_Python.pdf](Modul_Bab4_Implementasi_Python.pdf)` - modul PDF format buku (cover + penjelasan lengkap tiap kode dan hasil + interpretasi), isi sinkron dengan notebook di folder ini
- `data/` - dataset yang dipakai notebook (format CSV, bisa dipakai offline)

## Implementasi Python
Menjalankan feature engineering secara end-to-end (Modul 4.10-4.15): dataset properti sintetis 500 data, fitur konstruksi `luas_per_kamar` dan `kategori_umur`, lalu ColumnTransformer (imputasi, scaling, one-hot) dibungkus Pipeline dengan Random Forest Regressor. Hasil: R2 data latih 0,9893 dan R2 data uji 0,9114.

## Latihan Praktikum
- **Praktikum 1 - Membandingkan tiga pendekatan feature selection (dataset Breast Cancer):** filter (`SelectKBest` chi-square), wrapper (`RFE` + LogisticRegression), embedded (L1 LogisticRegression via `SelectFromModel`). Masing-masing memilih 10 fitur terbaik; hasilnya dibandingkan dalam satu tabel plus grafik 10 fitur dengan skor chi-square tertinggi.
- **Praktikum 2 - Membangun pipeline lengkap (dataset Titanic):** `ColumnTransformer` (numerik: median + StandardScaler; kategorikal: most_frequent + OneHotEncoder) + `LogisticRegression`, dievaluasi dengan akurasi di data uji plus confusion matrix.

## Percobaan Mandiri
Tiga percobaan mandiri di dataset sintetis properti (500 baris, setup datanya ditulis ulang tiap cell): (A) `pipeline.predict` vs preprocessing manual yang benar vs manual yang salah (lupa fitur konstruksi), (B) dengan vs tanpa feature construction `rasio_kamar_per_luas` (R2 sama-sama 0,987), (C) trade-off `n_estimators` 50 vs 200 (R2 sama, 200 pohon 6x lebih lambat).

## Sumber Data
- `breast_cancer.csv` - diekspor dari `sklearn.datasets.load_breast_cancer`; dipakai di latihan perbandingan feature selection (modul: "dataset klasifikasi pilihan Anda").
- `titanic.csv` - diekspor dari `seaborn.load_dataset('titanic')` (891 penumpang); dipakai di latihan pipeline.

## Cara Menjalankan
1. Buka `praktikum-bab-04.ipynb` di Google Colab (klik badge di README utama) atau Jupyter Notebook lokal.
2. Jalankan cell berurutan dari atas ke bawah (Run All). **Sel 0** otomatis mengunduh file `data/` yang dibutuhkan dari GitHub saat dibuka di Colab.

---
<sub>← <a href="../README.md">Kembali ke daftar bab</a></sub>

---

Navigasi: [Bab 3](../bab-03-data-preparation/README.md) | [Daftar Bab](../README.md#daftar-bab) | [Bab 5](../bab-05-decision-tree-pruning/README.md)
