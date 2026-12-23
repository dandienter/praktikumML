# Praktikum Machine Learning

[![Bab](https://img.shields.io/badge/Bab-1_sampai_14-1E7A46?style=for-the-badge)](#daftar-bab)
[![Notebook](https://img.shields.io/badge/Notebook-14_terlaksana-F59E0B?style=for-the-badge)](#daftar-bab)
[![SIAGA Live](https://img.shields.io/badge/SIAGA-Web_Live-FF4D00?style=for-the-badge)](https://siaga.unindra.web.id)
[![Colab](https://img.shields.io/badge/Google-Colab-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](#cara-menjalankan)

Repositori praktikum **Machine Learning Bab 1 sampai 14** oleh **Ahmad Dandi Subhani**, NPM 202343500126, Teknik Informatika Universitas Indraprasta PGRI (UNINDRA), kelas R7B. Dosen pengampu: **Nurfidah Dwitiyanti**.

Setiap bab berisi notebook yang sudah dieksekusi lengkap dengan output dan visualisasi, modul PDF format buku, README bab berisi tujuan, isi, data, hasil, dan cara menjalankan. Klik tombol **Colab** untuk menjalankan notebook langsung, atau **Modul PDF** untuk membaca materinya.

## Tombol Cepat

| Akses | Tombol |
| --- | --- |
| Proyek akhir SIAGA, web live | [![SIAGA Live](https://img.shields.io/badge/Buka-siaga.unindra.web.id-FF4D00?style=flat-square)](https://siaga.unindra.web.id) |
| Notebook SIAGA | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/Notebook%20Bab%2014%20SIAGA.ipynb) |
| Modul Bab 14 SIAGA | [Modul PDF](bab-14-mini-project-end-to-end/Modul_Bab14_Implementasi_Python.pdf) |
| Data SIAGA | [Data SIAGA.csv](bab-14-mini-project-end-to-end/data/Data%20SIAGA.csv) |
| Paket lengkap SIAGA di Drive | [Laporan, presentasi, panduan, video, model](https://drive.google.com/drive/folders/1DR8g9ZwzQfWFM06yLWQ4oxYGu5atWFuP) |
| Dataset UCI sumber SIAGA | [UCI Predict Students Dropout](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) |
| Glosarium istilah | [GLOSARIUM.md](GLOSARIUM.md) dan [GLOSARIUM.pdf](GLOSARIUM.pdf) |

## Statistik Repositori

| Statistik | Jumlah |
| --- | ---: |
| Bab praktikum | 14 bab |
| Notebook bab, sudah dieksekusi | 14 notebook |
| Total sel notebook Bab 1 sampai 14 | 511 sel |
| Sel kode | 189 sel |
| Modul PDF | 14 modul, Bab 1 sampai 14 |
| Dataset lokal di repositori | Telco Churn, Breast Cancer, Titanic, Data SIAGA |
| Data SIAGA | 4.424 baris, 37 kolom, 3 kelas target |
| Model yang dibandingkan di SIAGA | 4 model |
| Akurasi model final SIAGA | 76,4 persen |
| F1 macro model final SIAGA | 0,7159 |

## Daftar Isi

- [Tombol Cepat](#tombol-cepat)
- [Statistik Repositori](#statistik-repositori)
- [Daftar Bab](#daftar-bab)
- [Hasil Utama Tiap Bab](#hasil-utama-tiap-bab)
- [Proyek Akhir SIAGA](#proyek-akhir-siaga)
- [Proyek Alternatif FloodSense](#proyek-alternatif-floodsense)
- [Struktur Repositori](#struktur-repositori)
- [Cara Menjalankan](#cara-menjalankan)
- [Glosarium](#glosarium)

## Daftar Bab

| Bab | Materi | Data | Hasil utama | Notebook | Modul | Folder |
| ---: | --- | --- | --- | --- | --- | --- |
| 1 | [Konsep Dasar Machine Learning](bab-01-konsep-dasar-machine-learning/README.md) | Iris, KNN | Akurasi uji 100,00 persen (k=3 dan k=5) | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-01-konsep-dasar-machine-learning/praktikum-bab-01.ipynb) | [Modul PDF](bab-01-konsep-dasar-machine-learning/Modul_Bab1_Implementasi_Python.pdf) | [Folder](bab-01-konsep-dasar-machine-learning/) |
| 2 | [Workflow CRISP-DM, Bias dan Variance](bab-02-workflow-crisp-dm-bias-variance/README.md) | Telco Churn, data sintetis | Akurasi uji 0,835, validasi 0,836, model seimbang | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-02-workflow-crisp-dm-bias-variance/praktikum-bab-02.ipynb) | [Modul PDF](bab-02-workflow-crisp-dm-bias-variance/Modul_Bab2_Implementasi_Python.pdf) | [Folder](bab-02-workflow-crisp-dm-bias-variance/) |
| 3 | [Data Preparation](bab-03-data-preparation/README.md) | Data sintetis imbalanced | SMOTE F1 0,367 terbaik, KNN Imputer F1 0,308 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-03-data-preparation/praktikum-bab-03.ipynb) | [Modul PDF](bab-03-data-preparation/Modul_Bab3_Implementasi_Python.pdf) | [Folder](bab-03-data-preparation/) |
| 4 | [Feature Engineering dan Pipeline](bab-04-feature-engineering-pipeline/README.md) | Breast Cancer, Titanic, properti sintetis | R2 uji 0,9114 pada pipeline Random Forest | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-04-feature-engineering-pipeline/praktikum-bab-04.ipynb) | [Modul PDF](bab-04-feature-engineering-pipeline/Modul_Bab4_Implementasi_Python.pdf) | [Folder](bab-04-feature-engineering-pipeline/) |
| 5 | [Decision Tree dan Pruning](bab-05-decision-tree-pruning/README.md) | Breast Cancer | Akurasi uji terbaik 0,9474, alpha optimal 0,002866 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-05-decision-tree-pruning/praktikum-bab-05.ipynb) | [Modul PDF](bab-05-decision-tree-pruning/Modul_Bab5_Implementasi_Python.pdf) | [Folder](bab-05-decision-tree-pruning/) |
| 6 | [KNN dan Naive Bayes](bab-06-knn-naive-bayes/README.md) | Wine, Breast Cancer, teks spam | Wine KNN dan Naive Bayes sama 0,972 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-06-knn-naive-bayes/praktikum-bab-06.ipynb) | [Modul PDF](bab-06-knn-naive-bayes/Modul_Bab6_Implementasi_Python.pdf) | [Folder](bab-06-knn-naive-bayes/) |
| 7 | [Evaluasi Model](bab-07-evaluasi-model/README.md) | Breast Cancer | Akurasi 0,9825, F1 0,9861, CV F1 0,9794 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-07-evaluasi-model/praktikum-bab-07.ipynb) | [Modul PDF](bab-07-evaluasi-model/Modul_Bab7_Implementasi_Python.pdf) | [Folder](bab-07-evaluasi-model/) |
| 8 | [Support Vector Machine](bab-08-support-vector-machine/README.md) | Breast Cancer | Akurasi uji 0,9825, C=10, gamma=0,01 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-08-support-vector-machine/praktikum-bab-08.ipynb) | [Modul PDF](bab-08-support-vector-machine/Modul_Bab8_Implementasi_Python.pdf) | [Folder](bab-08-support-vector-machine/) |
| 9 | [Ensemble Methods](bab-09-ensemble-methods/README.md) | Wine, Breast Cancer | Random Forest 1,0000, OOB 0,9699 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-09-ensemble-methods/praktikum-bab-09.ipynb) | [Modul PDF](bab-09-ensemble-methods/Modul_Bab9_Implementasi_Python.pdf) | [Folder](bab-09-ensemble-methods/) |
| 10 | [Clustering](bab-10-clustering/README.md) | Pelanggan sintetis | Silhouette DBSCAN 0,7298, K-Means 0,7185 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-10-clustering/praktikum-bab-10.ipynb) | [Modul PDF](bab-10-clustering/Modul_Bab10_Implementasi_Python.pdf) | [Folder](bab-10-clustering/) |
| 11 | [PCA dan Reduksi Dimensi](bab-11-pca-reduksi-dimensi/README.md) | Wine, Breast Cancer | 5 komponen 80,16 persen varians, akurasi KNN 0,9778 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-11-pca-reduksi-dimensi/praktikum-bab-11.ipynb) | [Modul PDF](bab-11-pca-reduksi-dimensi/Modul_Bab11_Implementasi_Python.pdf) | [Folder](bab-11-pca-reduksi-dimensi/) |
| 12 | [Neural Networks](bab-12-neural-networks/README.md) | Digits, MLP Keras | Akurasi uji 0,9778 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-12-neural-networks/praktikum-bab-12.ipynb) | [Modul PDF](bab-12-neural-networks/Modul_Bab12_Implementasi_Python.pdf) | [Folder](bab-12-neural-networks/) |
| 13 | [Convolutional Neural Networks](bab-13-convolutional-neural-networks/README.md) | Subset CIFAR-10, MobileNetV2 | Akurasi uji CNN 0,509, validasi 0,536 sesudah fine-tuning | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-13-convolutional-neural-networks/praktikum-bab-13.ipynb) | [Modul PDF](bab-13-convolutional-neural-networks/Modul_Bab13_Implementasi_Python.pdf) | [Folder](bab-13-convolutional-neural-networks/) |
| 14 | [Mini Project End-to-End, SIAGA](bab-14-mini-project-end-to-end/README.md) | UCI Dropout 4.424 mahasiswa | Random Forest akurasi 76,4 persen, F1 macro 0,7159 | [![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/Notebook%20Bab%2014%20SIAGA.ipynb) | [Modul PDF](bab-14-mini-project-end-to-end/Modul_Bab14_Implementasi_Python.pdf) | [Folder](bab-14-mini-project-end-to-end/) |

## Hasil Utama Tiap Bab

| Bab | Result |
| ---: | --- |
| 1 | Akurasi uji 100,00 persen (k=3 dan k=5) |
| 2 | Akurasi uji 0,835, validasi 0,836, model seimbang |
| 3 | SMOTE F1 0,367 terbaik, KNN Imputer F1 0,308 |
| 4 | R2 uji 0,9114 pada pipeline Random Forest |
| 5 | Akurasi uji terbaik 0,9474, alpha optimal 0,002866 |
| 6 | Wine KNN dan Naive Bayes sama 0,972 |
| 7 | Akurasi 0,9825, F1 0,9861, CV F1 0,9794 |
| 8 | Akurasi uji 0,9825, C=10, gamma=0,01 |
| 9 | Random Forest 1,0000, OOB 0,9699 |
| 10 | Silhouette DBSCAN 0,7298, K-Means 0,7185 |
| 11 | 5 komponen 80,16 persen varians, akurasi KNN 0,9778 |
| 12 | Akurasi uji 0,9778 |
| 13 | Akurasi uji CNN 0,509, validasi 0,536 sesudah fine-tuning |
| 14 | Random Forest akurasi 76,4 persen, F1 macro 0,7159 |

Hasil lengkap, grafik, confusion matrix, dan interpretasinya ada di notebook dan modul tiap bab. Angka di tabel ini ringkasan hasil utama, bukan pengganti evaluasi lengkapnya.

## Proyek Akhir SIAGA

### Laporan Mini Project SIAGA: Sistem Informasi Akademik untuk Prediksi Risiko Gagal Studi Mahasiswa Menggunakan Machine Learning

SIAGA memprediksi risiko mahasiswa **Dropout**, **Enrolled** (masih kuliah), atau **Graduate** (lulus) dari nilai dan mata kuliah lulus semester 1 dan 2, tunggakan, beasiswa, kelancaran biaya, dan umur masuk kuliah.

| Bagian | Isi |
| --- | --- |
| Dataset | UCI Predict Students Dropout and Academic Success, 4.424 mahasiswa, 37 kolom |
| Target | Dropout 1.421, Enrolled 794, Graduate 2.209 |
| Model dibandingkan | Logistic Regression, SVM, Random Forest, Gradient Boosting |
| Tuning | GridSearchCV dengan cross-validation, F1 macro hasil tuning 0,7074 |
| Model final | Random Forest dasar |
| Akurasi data uji | **76,4 persen** |
| F1 macro | **0,7159** |
| Demo profil berisiko | **Dropout 88,0 persen**, Enrolled 12,0 persen, Graduate 0,0 persen |
| Demo profil aman | **Graduate 92,0 persen**, Dropout 4,5 persen, Enrolled 3,5 persen |
| Fitur paling berpengaruh | Rasio mata kuliah lulus, mata kuliah lulus semester 2, total mata kuliah lulus |
| Deployment | Streamlit di https://siaga.unindra.web.id |

- Web live: https://siaga.unindra.web.id
- Folder proyek: [bab-14-mini-project-end-to-end](bab-14-mini-project-end-to-end/README.md)
- Notebook: [buka di Colab](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/bab-14-mini-project-end-to-end/Notebook%20Bab%2014%20SIAGA.ipynb)
- Modul: [Modul Bab 14 PDF](bab-14-mini-project-end-to-end/Modul_Bab14_Implementasi_Python.pdf)
- Data: [Data SIAGA.csv](bab-14-mini-project-end-to-end/data/Data%20SIAGA.csv)
- Paket laporan, presentasi, panduan demo, video, dan model: https://drive.google.com/drive/folders/1DR8g9ZwzQfWFM06yLWQ4oxYGu5atWFuP
- Sumber dataset: https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success

Model `model_dropout.pkl` sekitar 23 MB berada di folder Drive paket lengkap, tidak disimpan di GitHub. Hasil prediksi SIAGA adalah alat bantu peringatan dini, bukan keputusan akhir, dan model perlu dilatih atau divalidasi ulang dengan data lokal bila dipakai nyata di Indonesia.

## Proyek Alternatif FloodSense

Proyek alternatif prediksi kategori risiko banjir Rendah, Sedang, dan Tinggi.

| Bagian | Isi |
| --- | --- |
| Dataset latih | Kaggle Flood Prediction Dataset, 50.000 baris, 21 kolom, lisensi CC0 |
| Konteks historis | Portal Satu Data Bencana Indonesia BNPB, kejadian banjir 2010 sampai 2024, bukan data latih model |
| Model final | XGBoost hasil tuning RandomizedSearchCV |
| Akurasi | 0,9329 |
| F1 macro | 0,9005 |

- Folder: [proyek-floodsense](proyek-floodsense/README.md)
- Notebook: [buka di Colab](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/proyek-floodsense/notebook_pelatihan_floodsense.ipynb)
- Paket lengkap: https://drive.google.com/drive/folders/161gaWsn8OnvgRvnb6q0dVRc9Av0HWa5_
- Subdomain floodsense.unindra.web.id disiapkan, deploy belum live

## Struktur Repositori

```text
praktikumML/
  README.md                         daftar bab, statistik, hasil, tombol akses
  GLOSARIUM.md dan GLOSARIUM.pdf    ringkasan istilah seluruh bab
  bab-01-.../ sampai bab-13-.../
    praktikum-bab-NN.ipynb          notebook praktikum sudah dieksekusi
    Modul_BabN_Implementasi_Python.pdf
    README.md                       tujuan, isi, data, hasil, cara menjalankan
    data/                           dataset lokal bila bab membutuhkannya
  bab-14-mini-project-end-to-end/
    Notebook Bab 14 SIAGA.ipynb     pelatihan, komparasi, tuning, evaluasi
    Modul_Bab14_Implementasi_Python.pdf
    app.py                          aplikasi web Streamlit SIAGA
    fitur_default.json              nilai awal fitur aplikasi
    requirements-siaga.txt          dependensi aplikasi SIAGA
    data/Data SIAGA.csv             dataset 4.424 baris, 37 kolom
    README.md                       ringkasan proyek akhir SIAGA
  proyek-floodsense/                proyek alternatif FloodSense
  tools/                            pembangun modul PDF dan glosarium
```

## Cara Menjalankan

### Di Google Colab

1. Klik tombol **Colab** pada bab yang dipilih di [Daftar Bab](#daftar-bab).
2. Pilih **Runtime**, lalu **Run all**.
3. Notebook yang membutuhkan berkas data mengambilnya dari repositori ini pada sel persiapan awal.

### Lokal

```bash
git clone https://github.com/dandienter/praktikumML.git
cd praktikumML
python -m venv .venv
source .venv/bin/activate
pip install jupyter pandas numpy matplotlib seaborn scikit-learn imbalanced-learn tensorflow
jupyter notebook
```

### Aplikasi SIAGA Lokal

Unduh `model_dropout.pkl` dari folder Drive paket lengkap, letakkan di folder Bab 14 bersama `app.py` dan `fitur_default.json`, lalu:

```bash
cd bab-14-mini-project-end-to-end
pip install -r requirements-siaga.txt
streamlit run app.py
```

## Glosarium

- [GLOSARIUM.md](GLOSARIUM.md)
- [GLOSARIUM.pdf](GLOSARIUM.pdf)

---

Dibuat oleh **Ahmad Dandi Subhani**, NPM 202343500126, Teknik Informatika UNINDRA kelas R7B. Dosen pengampu **Nurfidah Dwitiyanti**.
