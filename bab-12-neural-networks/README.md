# Bab 12: Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-12-neural-networks/praktikum-bab-12.ipynb) [![Modul PDF](https://img.shields.io/badge/Modul-PDF-red?style=flat-square)](Modul_Bab12_Implementasi_Python.pdf) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** Akurasi uji 0,9778. Data: Digits, MLP Keras.


## Tujuan
Memahami cara membangun dan melatih MLP dengan Keras melalui dua latihan modul (eksperimen arsitektur hidden layer dan early stopping untuk mencegah overfitting) plus tiga Percobaan Mandiri: banding jumlah hidden layer, banding fungsi aktivasi (relu/tanh/sigmoid), dan banding learning rate/optimizer (dataset Digits).

## Isi
- `praktikum-bab-12.ipynb` - notebook praktikum (sudah dieksekusi, lengkap dengan output & visualisasi)
- `[Modul_Bab12_Implementasi_Python.pdf](Modul_Bab12_Implementasi_Python.pdf)` - modul PDF format buku (cover + penjelasan lengkap tiap kode dan hasil + interpretasi), isi sinkron dengan notebook di folder ini

## Implementasi Python
Menjalankan Multi-Layer Perceptron dengan Keras secara end-to-end (Modul 12.13) pada dataset Digits: arsitektur Dense 128, Dense 64, dan Softmax 10 dengan optimizer Adam selama 30 epoch. Hasil: akurasi data uji 0,9778, dilengkapi kurva akurasi dan loss pelatihan.

## Sumber Data
`sklearn.datasets.load_digits` (dataset publik Digits: 1797 baris, 64 fitur piksel, 10 kelas angka tulisan tangan). Tidak ada file yang perlu diunduh.

## Cara Menjalankan
1. Buka `praktikum-bab-12.ipynb` di Google Colab atau Jupyter Notebook lokal.
2. Jalankan cell berurutan dari atas ke bawah (Run All).
3. Dataset dimuat langsung dari `sklearn.datasets.load_digits` - tidak perlu mengunduh apa pun. Cell Sel 0 otomatis mengecek/menginstall `tensorflow` bila belum ada.

---
<sub>← <a href="../README.md">Kembali ke daftar bab</a></sub>

---

Navigasi: [Bab 11](../bab-11-pca-reduksi-dimensi/README.md) | [Daftar Bab](../README.md#daftar-bab) | [Bab 13](../bab-13-convolutional-neural-networks/README.md)
