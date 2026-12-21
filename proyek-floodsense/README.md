# FloodSense - Prediksi Risiko Banjir

Tugas Machine Learning

- Creator: Ahmad Dandi Subhani (NPM 202343500126)
- Dosen pengampu: Nurfidah Dwitiyanti
- Link GitHub: https://github.com/dandienter/praktikumML/tree/main/proyek-floodsense
- Link Google Drive: https://drive.google.com/drive/folders/161gaWsn8OnvgRvnb6q0dVRc9Av0HWa5_
- Subdomain web disiapkan: https://floodsense.unindra.web.id (deploy belum jalan, menunggu persetujuan eksplisit, belum live)

## Dataset
- Pelatihan: Kaggle Flood Prediction Dataset (Naiya Khalid), berkas flood.csv,
  50.000 baris x 21 kolom (20 fitur skor lingkungan + FloodProbability), lisensi CC0.
  URL: https://www.kaggle.com/datasets/naiyakhalid/flood-prediction-dataset
  Diunduh tanpa login lewat endpoint publik Kaggle API. Skema sama dengan dataset
  50.000 baris 21 fitur jurnal JAIC 2025 (Hybrid PSO-XGBoost).
- Historis: BNPB Portal Satu Data Bencana Indonesia, Kompilasi Data Kejadian dan
  Dampak Bencana, kejadian banjir 2010-2024 dan per provinsi 2024.
  URL: https://data.bnpb.go.id/dataset/data-bencana-indonesia
  Lisensi Open Data Commons Attribution. Unduhan XLSX langsung terhalang tantangan
  Cloudflare dari VM pengembangan, data diambil lewat CKAN datastore API resmi.

Target kategori dari FloodProbability: Rendah <0,45; Sedang 0,45-0,55; Tinggi >0,55.

## Cara menjalankan
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```
Notebook pelatihan: notebook_pelatihan_floodsense.ipynb

## Struktur
- app.py: web Streamlit
- train.py: EDA, pelatihan Decision Tree, Random Forest, XGBoost, tuning, evaluasi
- data/: dataset Kaggle dan data BNPB hasil ekstrak
- model/floodsense_model.joblib: model final
- output/: ringkasan metrik JSON/TXT dan grafik EDA, confusion matrix, feature importance

## Keterbatasan
Fitur dataset berupa skor lingkungan sintetis, bukan pengukuran cuaca atau ketinggian
air asli Indonesia. Prediksi bersifat demonstrasi tugas, bukan peringatan dini resmi.
Data BNPB hanya konteks historis dan peta, tidak dipakai melatih model.
