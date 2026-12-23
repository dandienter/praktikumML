# FloodSense - Prediksi Risiko Banjir
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/proyek-floodsense/notebook_pelatihan_floodsense.ipynb) [![Paket Drive](https://img.shields.io/badge/Paket_Lengkap-Google_Drive-blue?style=flat-square)](https://drive.google.com/drive/folders/161gaWsn8OnvgRvnb6q0dVRc9Av0HWa5_) [![Daftar Bab](https://img.shields.io/badge/Kembali-Daftar_Bab-1E7A46?style=flat-square)](../README.md#daftar-bab)

> **Hasil utama:** XGBoost tuning akurasi 0,9329, F1 macro 0,9005.

Proyek alternatif Machine Learning untuk prediksi kategori risiko banjir Rendah, Sedang, dan Tinggi.

- Creator: Ahmad Dandi Subhani, NPM 202343500126, Teknik Informatika UNINDRA kelas R7B
- Dosen pengampu: Nurfidah Dwitiyanti
- Notebook: [buka di Colab](https://colab.research.google.com/github/dandienter/praktikumML/blob/main/proyek-floodsense/notebook_pelatihan_floodsense.ipynb)
- Paket laporan, presentasi, panduan, video, data, dan model: https://drive.google.com/drive/folders/161gaWsn8OnvgRvnb6q0dVRc9Av0HWa5_
- Subdomain floodsense.unindra.web.id disiapkan, deploy belum live

## Dataset

- Pelatihan: Kaggle Flood Prediction Dataset oleh Naiya Khalid, 50.000 baris dan 21 kolom, lisensi CC0, https://www.kaggle.com/datasets/naiyakhalid/flood-prediction-dataset
- Konteks historis: Portal Satu Data Bencana Indonesia BNPB, kejadian banjir 2010 sampai 2024, https://data.bnpb.go.id/dataset/data-bencana-indonesia

Data BNPB dipakai untuk konteks historis dan peta, bukan untuk melatih model. Fitur pelatihan berupa skor lingkungan dari dataset Kaggle, keterbatasan ini dijelaskan di laporan paket lengkap.

## Hasil

XGBoost hasil tuning RandomizedSearchCV menjadi model final dengan akurasi 0,9329 dan F1 macro 0,9005.

## Berkas

| Berkas | Keterangan |
| --- | --- |
| `notebook_pelatihan_floodsense.ipynb` | Notebook pelatihan dan evaluasi |
| `train.py` | Script pelatihan model |
| `app.py` | Aplikasi web Streamlit |
| `requirements.txt` | Dependensi proyek |

Data `flood.csv` dan model hasil pelatihan berada di folder Drive paket lengkap.

## Menjalankan Lokal

```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

---

[Kembali ke daftar bab](../README.md)