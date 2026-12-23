# Bab 13: Convolutional Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-13-convolutional-neural-networks/praktikum-bab-13.ipynb) [![Modul PDF](https://img.shields.io/badge/Modul-PDF-red?style=flat-square)](Modul_Bab13_Implementasi_Python.pdf) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** Akurasi uji CNN 0,509, validasi 0,536 sesudah fine-tuning. Data: Subset CIFAR-10, MobileNetV2.


## Tujuan
Membangun CNN sederhana dari nol pada subset CIFAR-10 lalu membandingkannya dengan transfer learning memakai MobileNetV2 (bobot ImageNet), sesuai Latihan Praktikum Modul Bab 13 bagian 13.12. Dilengkapi tiga Percobaan Mandiri pada CNN mini (subset 2.000 train / 500 val): data augmentation vs tanpa, jumlah filter 16 vs 32, dan dropout 0 vs 0.5.

## Isi
- `praktikum-bab-13.ipynb` - notebook praktikum (sudah dieksekusi, lengkap dengan output & visualisasi)
- `[Modul_Bab13_Implementasi_Python.pdf](Modul_Bab13_Implementasi_Python.pdf)` - modul PDF format buku (cover + penjelasan lengkap tiap kode dan hasil + interpretasi), isi sinkron dengan notebook di folder ini

## Implementasi Python
Menjalankan CNN secara end-to-end (Modul 13.11) pada subset CIFAR-10 (500 citra per kelas latih, 100 per kelas uji): dua blok Conv2D + MaxPooling, Dense 64, Dropout 0.5, Softmax 10, dilatih 10 epoch lalu fine-tuning 5 epoch dengan learning rate 1e-4. Hasil: akurasi data uji 0,509 (akurasi validasi naik dari 0,532 menjadi 0,536 sesudah fine-tuning), dilengkapi visualisasi feature map lapisan konvolusi pertama.

## Sumber Data
`keras.datasets.cifar10` (otomatis diunduh saat notebook dijalankan). Karena training di CPU, dipakai subset stratified: 500 citra per kelas untuk train (5.000 total) dan 100 citra per kelas untuk test (1.000 total). Tidak ada file yang perlu diunduh manual.

## Cara Menjalankan
1. Buka `praktikum-bab-13.ipynb` di Google Colab atau Jupyter Notebook lokal.
2. Jalankan cell berurutan dari atas ke bawah (Run All).
3. Di Colab, jalankan Sel 0 dulu untuk memastikan `tensorflow` terinstall. Bobot MobileNetV2 (~14 MB) ikut terunduh otomatis saat cell transfer learning dijalankan.

---
<sub>← <a href="../README.md">Kembali ke daftar bab</a></sub>

---

Navigasi: [Bab 12](../bab-12-neural-networks/README.md) | [Daftar Bab](../README.md#daftar-bab) | [Bab 14](../bab-14-mini-project-end-to-end/README.md)
