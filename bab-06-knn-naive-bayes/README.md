# Bab 6: K-Nearest Neighbors dan Naive Bayes

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-06-knn-naive-bayes/praktikum-bab-06.ipynb) [![Modul PDF](https://img.shields.io/badge/Modul-PDF-red?style=flat-square)](Modul_Bab6_Implementasi_Python.pdf) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** Wine KNN dan Naive Bayes sama 0,972. Data: Wine, Breast Cancer, teks spam.


## Tujuan
Mengikuti modul Bab 6 bagian 6.16 (Praktikum 6.1-6.7): membandingkan KNN dan Naive Bayes pada dataset Wine (akurasi, pengaruh nilai k, klasifikasi teks spam), lalu mengerjakan Latihan Praktikum 6.17: perbandingan KNN vs Naive Bayes pada dataset Breast Cancer (akurasi, waktu pelatihan, waktu prediksi) dan klasifikasi teks MultinomialNB dengan evaluasi train-test split.

## Isi
- `praktikum-bab-06.ipynb` - notebook praktikum (sudah dieksekusi, lengkap dengan output & visualisasi)
- `[Modul_Bab6_Implementasi_Python.pdf](Modul_Bab6_Implementasi_Python.pdf)` - modul PDF format Bab 5 (cover full + daftar isi bisa diklik + penjelasan lengkap tiap kode dan hasil), isi sinkron dengan notebook di folder ini

## Sumber Data
- `sklearn.datasets.load_wine` (dataset publik Wine Recognition: 178 baris, 13 fitur).
- `sklearn.datasets.load_breast_cancer` (dataset publik Breast Cancer Wisconsin: 569 baris, 30 fitur). Tidak ada file yang perlu diunduh.
- Data teks kecil buatan sendiri (6 kalimat latih untuk contoh 6.7, 16 kalimat untuk Latihan 2) untuk klasifikasi spam Bahasa Indonesia, ditulis langsung di notebook.

## Cara Menjalankan
1. Buka `praktikum-bab-06.ipynb` di Google Colab atau Jupyter Notebook lokal.
2. Jalankan cell berurutan dari atas ke bawah (Run All).
3. Dataset dimuat langsung dari `sklearn.datasets` - tidak perlu mengunduh apa pun.

---
<sub>← <a href="../README.md">Kembali ke daftar bab</a></sub>

---

Navigasi: [Bab 5](../bab-05-decision-tree-pruning/README.md) | [Daftar Bab](../README.md#daftar-bab) | [Bab 7](../bab-07-evaluasi-model/README.md)
