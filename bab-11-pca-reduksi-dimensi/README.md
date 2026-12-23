# Bab 11: PCA dan Reduksi Dimensi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-11-pca-reduksi-dimensi/praktikum-bab-11.ipynb) [![Modul PDF](https://img.shields.io/badge/Modul-PDF-red?style=flat-square)](Modul_Bab11_Implementasi_Python.pdf) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** 5 komponen 80,16 persen varians, akurasi KNN 0,9778. Data: Wine, Breast Cancer.


## Tujuan
Mengerjakan Latihan Praktikum Modul Bab 11 bagian 11.12: menentukan jumlah komponen PCA optimal lewat variance threshold dan membandingkan visualisasi PCA, t-SNE, dan LDA pada dataset yang sama. Dilengkapi tiga Percobaan Mandiri: analisis varians PCA lewat scree plot, pengaruh PCA terhadap akurasi dan waktu prediksi KNN, serta perbandingan visualisasi 2D antara fitur mentah dan komponen PCA.

## Isi
- `praktikum-bab-11.ipynb` - notebook praktikum (sudah dieksekusi, lengkap dengan output & visualisasi)
- `[Modul_Bab11_Implementasi_Python.pdf](Modul_Bab11_Implementasi_Python.pdf)` - modul PDF format buku (cover + penjelasan lengkap tiap kode dan hasil + interpretasi), isi sinkron dengan notebook di folder ini

## Implementasi Python
Menjalankan reduksi dimensi secara end-to-end (Modul 11.11) pada dataset Wine: 5 komponen utama PCA mewakili 80,16% varians dan akurasi KNN justru naik dari 0,9333 (13 fitur asli) menjadi 0,9778 (5 komponen). Dilengkapi visualisasi PCA 2D, t-SNE, dan LDA.

## Sumber Data
`sklearn.datasets.load_breast_cancer` (569 baris, 30 fitur) untuk Praktikum 1 dan `sklearn.datasets.load_wine` (178 baris, 13 fitur, 3 kelas) untuk Praktikum 2. Tidak ada file yang perlu diunduh.

## Cara Menjalankan
1. Buka `praktikum-bab-11.ipynb` di Google Colab atau Jupyter Notebook lokal.
2. Jalankan cell berurutan dari atas ke bawah (Run All).
3. Dataset dimuat langsung dari `sklearn.datasets` - tidak perlu mengunduh apa pun.

---
<sub>← <a href="../README.md">Kembali ke daftar bab</a></sub>

---

Navigasi: [Bab 10](../bab-10-clustering/README.md) | [Daftar Bab](../README.md#daftar-bab) | [Bab 12](../bab-12-neural-networks/README.md)
