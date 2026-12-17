# Bab 14 - Mini Project End-to-End: Prediksi Penyakit Jantung

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/praktikum-bab-14.ipynb)
[![PDF](https://img.shields.io/badge/PDF-Modul-blue)](Modul_Bab14_Implementasi_Python.pdf)

Proyek utama praktikum (Modul Bab 14, bagian 14.16): menyelesaikan proyek Machine Learning
end-to-end mengikuti seluruh tahapan **CRISP-DM** - dari pemilihan dataset sampai deployment.

> 🚀 **Aplikasi deployment** (web Flask + bot Telegram) ada di repo terpisah:
> **[dandienter/heart-disease-predictor](https://github.com/dandienter/heart-disease-predictor)**
>
> 🌐 **Web live:** https://hdpredictor.koyeb.app (rencana custom domain: hdpredictor.unindra.web.id)

## 📁 Isi Bab

| File | Keterangan |
|---|---|
| [`praktikum-bab-14.ipynb`](praktikum-bab-14.ipynb) | Notebook lengkap (40 cell, sudah dieksekusi) |
| [`Modul_Bab14_Implementasi_Python.pdf`](Modul_Bab14_Implementasi_Python.pdf) | Modul PDF format buku (16 halaman) |
| [`data/heart.csv`](data/heart.csv) | Dataset Heart Disease UCI Cleveland (297 baris) |
| `model_heart.pkl` | Model terbaik tersimpan (dipakai aplikasi deployment) |
| `fitur_heart.pkl` | Daftar 15 nama fitur |

## 🧪 Eksperimen yang Dilakukan

1. **Business Understanding** - tujuan: deteksi dini penyakit jantung; kriteria sukses: recall tinggi
2. **EDA** - distribusi umur per target, sebaran kelas (164 sehat vs 139 sakit), heatmap korelasi
3. **Data Preparation** - split 80/20 stratified, scaling via Pipeline (anti data leakage)
4. **Feature Engineering** - `age_group` (kelompok umur) + `bp_chol_ratio` (rasio TD/kolesterol)
5. **Modeling** - 3 algoritma + `GridSearchCV` 5-fold: Logistic Regression, Random Forest, SVM (RBF)
6. **Evaluation** - akurasi, precision, recall, F1, ROC-AUC + confusion matrix & kurva ROC
7. **Pemilihan model** - SVM-RBF (akurasi 86,7% · recall 78,6% · F1 84,6% · ROC-AUC 95,7%),
   dipilih berdasarkan **recall tertinggi** karena false negative berbahaya pada kasus medis
8. **Deployment** - model disimpan `.pkl`, dipakai web Flask & bot Telegram
9. **Percobaan mandiri** - (1) pentingnya scaling per algoritma, (2) model ke-4 Gradient Boosting,
   (3) pengaruh feature engineering

## 📊 Hasil Utama

| Model | Akurasi | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 83,3% | 84,6% | 78,6% | 81,5% | 94,4% |
| Random Forest | 81,7% | 87,0% | 71,4% | 78,4% | 94,6% |
| **SVM (RBF) ✅** | **86,7%** | **91,7%** | **78,6%** | **84,6%** | **95,7%** |

## 🌐 Deployment

> **Catatan:** aplikasi web ini **bukan Streamlit**, melainkan web Flask custom
> dengan desain ala situs kesehatan (tanpa emot), mobile-first, dan berbahasa Indonesia.

| Antarmuka | Repo | Cara pakai |
|---|---|---|
| Web (Flask) | [live di Koyeb](https://hdpredictor.koyeb.app) · [`heart-disease-predictor`](https://github.com/dandienter/heart-disease-predictor) | buka web → baca Cara Pakai & Data → isi 13 fitur → klik Prediksi Sekarang → baca hasil |
| Bot Telegram ([@hdpredictor_bot](https://t.me/hdpredictor_bot)) | [`heart-disease-predictor`](https://github.com/dandienter/heart-disease-predictor) | `/start` → jawab 13 pertanyaan via tombol (umur dkk. boleh diketik) → terima hasil |

### Cara menggunakan aplikasi web
1. Buka https://hdpredictor.koyeb.app.
2. Baca bagian **Cara Pakai** (4 langkah) dan **Data** (info dataset UCI Cleveland).
3. Isi formulir **Cek Risiko Anda** dengan 13 indikator klinis (Data Diri, Pemeriksaan Jantung, Hasil Lab).
4. Klik **Prediksi Sekarang** - hasil muncul sebagai Risiko Tinggi/Rendah + persentase probabilitas.
5. Hasil hanya untuk edukasi, bukan diagnosis medis.

### Cara menggunakan bot Telegram
1. Buka [@hdpredictor_bot](https://t.me/hdpredictor_bot), kirim `/start`.
2. Jawab 13 pertanyaan cukup dengan menekan tombol; untuk umur/tekanan darah/kolesterol/detak jantung/oldpeak boleh juga mengetik angka sendiri bila tidak ada di tombol.
3. Terima hasil prediksi + probabilitas. Kirim `/batal` untuk berhenti kapan saja.

## SIAGA - Prediksi Risiko Dropout Mahasiswa (Paket Final Bab 14)

SIAGA adalah aplikasi web prediksi risiko dropout mahasiswa dengan model
Random Forest dari dataset UCI Predict Students Dropout and Academic Success
(4.424 mahasiswa, kelas Dropout, Enrolled, dan Graduate).

- Aplikasi live: https://siaga.unindra.web.id
- Akurasi data uji: 76,4 persen
- F1 macro: 0,7159
- Folder paket lengkap (laporan, presentasi 14 slide, panduan demo, video demo,
  notebook, aplikasi, dan model 23 MB):
  https://drive.google.com/drive/folders/1DR8g9ZwzQfWFM06yLWQ4oxYGu5atWFuP

### Berkas SIAGA di folder ini

| File | Keterangan |
|---|---|
| `Notebook Bab 14 SIAGA.ipynb` | Notebook pelatihan dan evaluasi model SIAGA |
| `app.py` | Kode aplikasi web Streamlit SIAGA |
| `fitur_default.json` | Nilai default fitur untuk aplikasi |

Laporan Bab 14 SIAGA (pdf dan docx), Presentasi Bab 14 SIAGA (pptx dan pdf),
Panduan Demo SIAGA (pdf dan docx), Video Demo SIAGA.mp4, dan model_dropout.pkl
tersedia di folder Drive di atas.

### Cara demo aplikasi live

1. Buka https://siaga.unindra.web.id
2. Isi profil mahasiswa: nilai semester 1 dan 2 (skala 0 sampai 20), mata
   kuliah diambil dan lulus tiap semester, tunggakan, kelancaran biaya kuliah,
   beasiswa, dan umur saat masuk kuliah.
3. Klik tombol Prediksi, lalu baca hasil kelas dan probabilitas tiap kelas.

### Cara menjalankan secara lokal

1. Unduh `model_dropout.pkl` dari folder Drive di atas, lalu letakkan dalam
   satu folder bersama `app.py` dan `fitur_default.json`.
2. Pasang dependensi: `pip install streamlit pandas numpy joblib scikit-learn`
3. Jalankan: `streamlit run app.py`
4. Buka alamat lokal yang ditampilkan Streamlit di peramban.

Hasil prediksi adalah alat bantu peringatan dini, bukan keputusan akhir.

## 🔙 Kembali

← [README Utama](../README.md)
