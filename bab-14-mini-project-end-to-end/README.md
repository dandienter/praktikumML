# Bab 14 - Mini Project End-to-End

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/Notebook%20Bab%2014%20SIAGA.ipynb) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** Random Forest akurasi 76,4 persen, F1 macro 0,7159. Data: UCI Dropout 4.424 mahasiswa.

## SIAGA, Proyek Akhir

**Laporan Mini Project SIAGA: Sistem Informasi Akademik untuk Prediksi Risiko Gagal Studi Mahasiswa Menggunakan Machine Learning**

- Creator: Ahmad Dandi Subhani, NPM 202343500126, Teknik Informatika UNINDRA kelas R7B
- Dosen pengampu: Nurfidah Dwitiyanti
- Web live: https://siaga.unindra.web.id
- Notebook: [buka di Colab](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/Notebook%20Bab%2014%20SIAGA.ipynb)
- Data: [data/Data SIAGA.csv](data/Data%20SIAGA.csv)
- Paket laporan, presentasi, panduan demo, dan video: https://drive.google.com/drive/folders/1DR8g9ZwzQfWFM06yLWQ4oxYGu5atWFuP
- Sumber dataset: UCI Predict Students Dropout and Academic Success, https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

SIAGA membandingkan Logistic Regression, SVM, Random Forest, dan Gradient Boosting pada 4.424 data mahasiswa dengan target Dropout, Enrolled, dan Graduate. Random Forest menjadi model final dengan akurasi 76,4 persen dan F1 macro 0,7159. Tuning GridSearchCV menghasilkan F1 macro 0,7074 sehingga model dasar tetap dipilih.

## Menjalankan Notebook di Colab

Klik tombol Open In Colab di atas, lalu Runtime, Run all. Sel data otomatis mencari berkas data lokal, dan bila tidak ada, mengunduh `Data SIAGA.csv` dari repo ini, jadi tidak perlu unggah manual. Notebook melatih ulang model dari data dan menyimpan `model_dropout.pkl` hasil latihan di sesi Colab.

## Berkas SIAGA

| Berkas | Keterangan |
| --- | --- |
| `Notebook Bab 14 SIAGA.ipynb` | Pelatihan, komparasi model, tuning, dan evaluasi |
| `app.py` | Aplikasi web Streamlit SIAGA |
| `fitur_default.json` | Nilai awal fitur aplikasi |
| `requirements-siaga.txt` | Dependensi aplikasi SIAGA |
| `model_dropout.pkl.b64` | Model final Random Forest terkompresi xz lalu base64, sekitar 3,1 MB |
| `data/Data SIAGA.csv` | Dataset 4.424 baris dan 37 kolom |

Model final disimpan di repo ini sebagai `model_dropout.pkl.b64`. Berkas aslinya `model_dropout.pkl` sekitar 23 MB, dikompresi xz menjadi sekitar 2,4 MB lalu di-encode base64 supaya bisa disimpan sebagai teks di GitHub. `app.py` otomatis men-decode berkas itu menjadi `model_dropout.pkl` saat pertama dijalankan, dan hasil decode bisa langsung dimuat `joblib.load`.

## Menjalankan SIAGA Lokal

Clone repo ini, masuk folder ini, lalu jalankan perintah di bawah. Model sudah ada di folder ini sebagai `model_dropout.pkl.b64` dan `app.py` men-decode-nya otomatis. Decode manual bila perlu:

```bash
python -c "import base64; open('model_dropout.pkl','wb').write(base64.b64decode(open('model_dropout.pkl.b64','rb').read()))"
```

```bash
pip install -r requirements-siaga.txt
streamlit run app.py
```

Isi nilai semester 1 dan 2 skala 0 sampai 20, mata kuliah diambil dan lulus, tunggakan, beasiswa, kelancaran biaya, dan umur masuk kuliah, lalu klik Prediksi.

## Batasan

Hasil prediksi SIAGA adalah alat bantu peringatan dini, bukan keputusan akhir, dan model perlu dilatih atau divalidasi ulang dengan data lokal bila dipakai nyata di Indonesia. Dataset latihnya dari Portugal dengan skala nilai 0 sampai 20, jadi pola dan skalanya perlu disesuaikan sebelum dipakai untuk mahasiswa Indonesia.

---

[Kembali ke daftar bab](../README.md)

---

Navigasi: [Bab 13](../bab-13-convolutional-neural-networks/README.md) | [Daftar Bab](../README.md#daftar-bab)
