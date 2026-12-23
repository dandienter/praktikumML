# Bab 5: Decision Tree dan Teknik Pruning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-05-decision-tree-pruning/praktikum-bab-05.ipynb) [![Modul PDF](https://img.shields.io/badge/Modul-PDF-red?style=flat-square)](Modul_Bab5_Implementasi_Python.pdf) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** Akurasi uji terbaik 0,9474, alpha optimal 0,002866. Data: Breast Cancer.


## Tujuan
Memahami teknik pruning untuk mengatasi overfitting pada decision tree lewat Latihan Praktikum: pre-pruning (grid manual `max_depth` x `min_samples_leaf`) dan post-pruning (cost complexity pruning path).

## Isi
- `praktikum-bab-05.ipynb` - notebook Latihan Praktikum (sudah dieksekusi, lengkap dengan output & visualisasi)
- `[Modul_Bab5_Implementasi_Python.pdf](Modul_Bab5_Implementasi_Python.pdf)` - modul PDF format Bab 5 (cover full + daftar isi bisa diklik + penjelasan lengkap tiap kode dan hasil), isi sinkron dengan notebook di folder ini

## Latihan Praktikum
1. **Latihan 1 - Grid manual pre-pruning.** Grid search manual atas 12 kombinasi `max_depth` {2, 4, 6, None} x `min_samples_leaf` {1, 5, 10} pada Breast Cancer. Hasil terbaik: akurasi test 0,9474 (`max_depth=4`, `min_samples_leaf=10`). Dilengkapi heatmap akurasi per kombinasi.
2. **Latihan 2 - Cost complexity pruning path.** Untuk tiap `alpha` di `ccp_alphas`, latih decision tree dan catat akurasi test serta jumlah daun. Alpha optimal 0,002866 memangkas pohon dari 19 jadi 12 daun sambil menaikkan akurasi test dari 0,9123 ke 0,9386. Dilengkapi plot `ccp_alpha` vs akurasi test.

## Percobaan Mandiri
Tiga percobaan mandiri di dataset Breast Cancer (setup datanya ditulis ulang tiap cell): (1) pengaruh `max_depth` 1-10 lewat kurva validasi manual (akurasi train vs test) untuk melihat titik overfitting, (2) `min_samples_leaf=1` vs `20` pada pohon tanpa batas (tabel akurasi, gap, jumlah daun, kedalaman), (3) Decision Tree `max_depth=4` vs Random Forest 50 pohon (test 0,9561 vs 0,9386).

## Sumber Data
`sklearn.datasets.load_breast_cancer` (dataset publik Breast Cancer Wisconsin: 569 baris, 30 fitur). Tidak ada file yang perlu diunduh.

## Cara Menjalankan
1. Buka `praktikum-bab-05.ipynb` di Google Colab atau Jupyter Notebook lokal.
2. Jalankan cell berurutan dari atas ke bawah (Run All).
3. Dataset dimuat langsung dari `sklearn.datasets` - tidak perlu mengunduh apa pun.

---
<sub>← <a href="../README.md">Kembali ke daftar bab</a></sub>

---

Navigasi: [Bab 4](../bab-04-feature-engineering-pipeline/README.md) | [Daftar Bab](../README.md#daftar-bab) | [Bab 6](../bab-06-knn-naive-bayes/README.md)
