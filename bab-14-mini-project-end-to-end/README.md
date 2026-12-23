# Bab 14 - Mini Project End-to-End

Folder ini berisi dua jalur yang sengaja dipisahkan keterangannya agar tidak membingungkan:

1. **SIAGA**, proyek akhir yang dikumpulkan.
2. **Prediksi Penyakit Jantung**, materi dan latihan mini project Bab 14.

## 1. SIAGA, Proyek Akhir

**Laporan Mini Project SIAGA: Sistem Informasi Akademik untuk Prediksi Risiko Gagal Studi Mahasiswa Menggunakan Machine Learning**

- Creator: Ahmad Dandi Subhani, NPM 202343500126, Teknik Informatika UNINDRA kelas R7B
- Dosen pengampu: Nurfidah Dwitiyanti
- Web live: https://siaga.unindra.web.id
- Notebook: [buka di Colab](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/Notebook%20Bab%2014%20SIAGA.ipynb)
- Data: [data/Data SIAGA.csv](data/Data%20SIAGA.csv)
- Paket laporan, presentasi, panduan demo, video, dan model: https://drive.google.com/drive/folders/1DR8g9ZwzQfWFM06yLWQ4oxYGu5atWFuP
- Sumber dataset: UCI Predict Students Dropout and Academic Success, https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

SIAGA membandingkan Logistic Regression, SVM, Random Forest, dan Gradient Boosting pada 4.424 data mahasiswa dengan target Dropout, Enrolled, dan Graduate. Random Forest menjadi model final dengan akurasi 76,4 persen dan F1 macro 0,7159. Tuning GridSearchCV menghasilkan F1 macro 0,7074 sehingga model dasar tetap dipilih.

### Berkas SIAGA

| Berkas | Keterangan |
| --- | --- |
| `Notebook Bab 14 SIAGA.ipynb` | Pelatihan, komparasi model, tuning, dan evaluasi |
| `app.py` | Aplikasi web Streamlit SIAGA |
| `fitur_default.json` | Nilai awal fitur aplikasi |
| `requirements-siaga.txt` | Dependensi aplikasi SIAGA |
| `data/Data SIAGA.csv` | Dataset 4.424 baris dan 37 kolom |
| `Modul_Bab14_Implementasi_Python.pdf` | Modul materi Bab 14 |

Model `model_dropout.pkl` berukuran sekitar 23 MB berada di folder Drive paket lengkap, tidak disimpan di GitHub.

### Menjalankan SIAGA Lokal

Unduh `model_dropout.pkl` dari folder Drive, lalu letakkan di folder ini bersama `app.py` dan `fitur_default.json`.

```bash
pip install -r requirements-siaga.txt
streamlit run app.py
```

Isi nilai semester 1 dan 2 skala 0 sampai 20, mata kuliah diambil dan lulus, tunggakan, beasiswa, kelancaran biaya, dan umur masuk kuliah, lalu klik Prediksi. Hasilnya alat bantu peringatan dini, bukan keputusan akhir.

## 2. Materi Mini Project Penyakit Jantung

Jalur ini adalah latihan materi Bab 14 mengikuti CRISP-DM dengan dataset Heart Disease UCI. Ini bukan proyek akhir SIAGA.

- Notebook: [buka di Colab](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/praktikum-bab-14.ipynb)
- Data: [data/heart.csv](data/heart.csv)
- Modul: [Modul_Bab14_Implementasi_Python.pdf](Modul_Bab14_Implementasi_Python.pdf)
- Berkas pendukung: `model_heart.pkl` dan `fitur_heart.pkl`
- Deployment latihan terpisah: https://github.com/dandienter/heart-disease-predictor

Hasil latihan: SVM-RBF akurasi 86,7 persen, recall 78,6 persen, F1 84,6 persen, dan ROC-AUC 95,7 persen.

---

[Kembali ke daftar bab](../README.md)
