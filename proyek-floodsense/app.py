"""FloodSense - Web Prediksi Risiko Banjir (Streamlit).
Tugas Machine Learning - Ahmad Dandi Subhani (202343500126)
Dosen pengampu: Nurfidah Dwitiyanti
Jalankan: streamlit run app.py
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent
LABELS = ["Rendah", "Sedang", "Tinggi"]
WARNA = {"Rendah": "#2e9e5b", "Sedang": "#e8a13a", "Tinggi": "#d64545"}

# Label Indonesia untuk 20 fitur skor lingkungan dataset
FITUR_ID = {
    "MonsoonIntensity": "Intensitas musim hujan (curah hujan)",
    "TopographyDrainage": "Topografi dan drainase wilayah",
    "RiverManagement": "Pengelolaan sungai",
    "Deforestation": "Deforestasi / penggundulan hutan",
    "Urbanization": "Urbanisasi / kepadatan perkotaan",
    "ClimateChange": "Dampak perubahan iklim",
    "DamsQuality": "Kualitas bendungan",
    "Siltation": "Pendangkalan / sedimentasi",
    "AgriculturalPractices": "Praktik pertanian",
    "Encroachments": "Perambahan / alih fungsi lahan",
    "IneffectiveDisasterPreparedness": "Kesiapsiagaan bencana yang lemah",
    "DrainageSystems": "Kondisi sistem drainase",
    "CoastalVulnerability": "Kerentanan wilayah pesisir",
    "Landslides": "Risiko tanah longsor",
    "Watersheds": "Kondisi daerah aliran sungai (DAS)",
    "DeterioratingInfrastructure": "Kerusakan infrastruktur",
    "PopulationScore": "Kepadatan penduduk",
    "WetlandLoss": "Kehilangan lahan basah / rawa",
    "InadequatePlanning": "Perencanaan wilayah yang kurang memadai",
    "PoliticalFactors": "Faktor kebijakan / politik",
}

st.set_page_config(page_title="FloodSense - Prediksi Risiko Banjir", page_icon="🌊", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load(BASE / "model" / "floodsense_model.joblib")


@st.cache_data
def muat_bnpb():
    tahunan = pd.read_csv(BASE / "data" / "bnpb_banjir_tahunan_2010_2024.csv")
    provinsi = pd.read_csv(BASE / "data" / "bnpb_banjir_provinsi_2024.csv")
    return tahunan, provinsi


@st.cache_data
def muat_ringkasan():
    p = BASE / "output" / "ringkasan_metrik.json"
    return json.loads(p.read_text()) if p.exists() else {}


paket = muat_model()
model, fitur, nama_model = paket["model"], paket["fitur"], paket["nama_model"]
ringkasan = muat_ringkasan()

st.title("🌊 FloodSense - Prediksi Risiko Banjir")
st.caption(
    "Tugas Machine Learning | Creator: Ahmad Dandi Subhani (NPM 202343500126) | "
    "Dosen pengampu: Nurfidah Dwitiyanti"
)
st.markdown(
    "FloodSense memprediksi kategori risiko banjir **Rendah / Sedang / Tinggi** dari faktor "
    "lingkungan wilayah memakai model **" + nama_model + "** yang dilatih pada dataset banjir "
    "publik Kaggle (50.000 baris, 21 kolom). Grafik historis memakai data resmi BNPB."
)
st.markdown(
    "Link GitHub: _(menyusul)_ &nbsp;|&nbsp; Link Google Drive: _(menyusul)_"
)

tab_prediksi, tab_historis, tab_model = st.tabs(
    ["Prediksi Risiko", "Data Historis BNPB", "Tentang Model dan Data"])

with tab_prediksi:
    st.subheader("Input Kondisi Wilayah")
    st.info(
        "Dataset pelatihan memakai skor faktor lingkungan 0-10 (makin tinggi makin berisiko). "
        "Curah hujan dan kelembapan di bawah ini dipetakan ke skor intensitas musim hujan "
        "(MonsoonIntensity) sebagai pendekatan tampilan: skor = curah hujan/30 + (kelembapan-50)/25, "
        "dibatasi 0-10. Faktor lain diisi langsung sebagai skor wilayah."
    )
    c1, c2 = st.columns(2)
    with c1:
        curah_hujan = st.slider("Curah hujan (mm/hari)", 0, 300, 80)
    with c2:
        kelembapan = st.slider("Kelembapan udara (%)", 30, 100, 75)
    skor_monsun = max(0.0, min(10.0, curah_hujan / 30 + (kelembapan - 50) / 25))
    st.write(f"Skor intensitas musim hujan hasil pemetaan: **{skor_monsun:.1f}**")

    preset = st.radio("Preset kondisi wilayah", ["Isi manual", "Contoh risiko rendah", "Contoh risiko tinggi"],
                      horizontal=True)
    nilai_preset = {"Isi manual": 5, "Contoh risiko rendah": 1, "Contoh risiko tinggi": 9}[preset]

    nilai = {}
    kolom = st.columns(2)
    for i, f in enumerate(fitur):
        if f == "MonsoonIntensity":
            nilai[f] = skor_monsun
            continue
        with kolom[i % 2]:
            nilai[f] = st.slider(FITUR_ID.get(f, f), 0, 10, nilai_preset, key=f"slider_{f}_{preset}")

    if st.button("Prediksi Risiko Banjir", type="primary"):
        X = pd.DataFrame([[nilai[f] for f in fitur]], columns=fitur)
        proba = model.predict_proba(X)[0]
        idx = int(proba.argmax())
        kategori = LABELS[idx]
        st.markdown(
            f"<div style='background:{WARNA[kategori]};color:white;padding:18px;border-radius:10px;"
            f"font-size:22px;font-weight:bold;text-align:center'>Kategori Risiko: {kategori} "
            f"({proba[idx]*100:.1f}%)</div>",
            unsafe_allow_html=True)
        df_proba = pd.DataFrame({"Kategori": LABELS, "Probabilitas": proba})
        fig = px.bar(df_proba, x="Kategori", y="Probabilitas", color="Kategori",
                     color_discrete_map=WARNA, range_y=[0, 1],
                     title="Probabilitas Tiap Kategori Risiko")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df_proba.assign(Probabilitas=(df_proba["Probabilitas"] * 100).round(2).astype(str) + "%"),
                     hide_index=True)
        st.caption("Input skor fitur: " + json.dumps({k: round(float(v), 2) for k, v in nilai.items()}))

with tab_historis:
    st.subheader("Kejadian Banjir Indonesia 2010-2024 (BNPB)")
    try:
        tahunan, provinsi = muat_bnpb()
        fig = px.bar(tahunan, x="tahun", y="kejadian_banjir",
                     title="Jumlah Kejadian Banjir per Tahun (BNPB)",
                     labels={"tahun": "Tahun", "kejadian_banjir": "Kejadian banjir"})
        fig.update_traces(marker_color="#0e7c86")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(tahunan, hide_index=True)

        st.subheader("Peta Kejadian Banjir per Provinsi 2024 (BNPB)")
        fig_map = px.scatter_mapbox(
            provinsi, lat="latitude", lon="longitude", size="banjir_2024",
            color="banjir_2024", hover_name="provinsi",
            hover_data={"banjir_2024": True, "latitude": False, "longitude": False},
            color_continuous_scale="YlOrRd", size_max=28, zoom=3.6,
            center={"lat": -2.5, "lon": 118},
            title="Kejadian Banjir 2024 per Provinsi")
        fig_map.update_layout(mapbox_style="open-street-map", height=560)
        st.plotly_chart(fig_map, use_container_width=True)
        st.dataframe(provinsi.head(10), hide_index=True)
    except Exception as e:
        st.warning(f"Data BNPB belum tersedia: {e}")
    st.caption(
        "Sumber: Portal Satu Data Bencana Indonesia BNPB, Kompilasi Data Kejadian dan Dampak "
        "Bencana (data.bnpb.go.id/dataset/data-bencana-indonesia), lisensi Open Data Commons "
        "Attribution. Diambil lewat CKAN datastore API resmi karena unduhan XLSX langsung "
        "terhalang tantangan Cloudflare dari lingkungan pengembangan.")

with tab_model:
    st.subheader("Dataset Pelatihan")
    st.markdown(
        "- Sumber: Kaggle, Flood Prediction Dataset oleh Naiya Khalid, berkas flood.csv\n"
        "- URL: https://www.kaggle.com/datasets/naiyakhalid/flood-prediction-dataset\n"
        "- Lisensi: CC0 Public Domain, diunduh tanpa login lewat endpoint publik Kaggle API\n"
        "- Ukuran: 50.000 baris, 21 kolom (20 fitur skor lingkungan + FloodProbability)\n"
        "- Skema sama dengan dataset 50.000 baris 21 fitur pada jurnal JAIC 2025 "
        "(Hybrid PSO-XGBoost Model for Accurate Flood Risk Assessment)\n"
        "- Target kategori: Rendah bila FloodProbability < 0,45; Sedang 0,45-0,55; Tinggi > 0,55"
    )
    if ringkasan.get("metrik"):
        st.subheader("Perbandingan Model (data uji 20%)")
        baris = [{"Model": nama, "Akurasi": round(m["accuracy"], 4),
                  "Precision macro": round(m["precision_macro"], 4),
                  "Recall macro": round(m["recall_macro"], 4),
                  "F1 macro": round(m["f1_macro"], 4)}
                 for nama, m in ringkasan["metrik"].items()]
        st.dataframe(pd.DataFrame(baris), hide_index=True)
        st.write("Model final:", ringkasan.get("model_final"))
        st.write("Tuning:", ringkasan.get("tuning"))
        imp = ringkasan.get("feature_importance", {})
        if imp:
            df_imp = pd.DataFrame({"Fitur": list(imp.keys()), "Importance": list(imp.values())}).head(10)
            fig = px.bar(df_imp, x="Importance", y="Fitur", orientation="h",
                         title="10 Feature Importance Teratas")
            fig.update_layout(yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)
    st.subheader("Keterbatasan")
    st.markdown(
        "- Fitur dataset berupa skor lingkungan sintetis, bukan pengukuran curah hujan, "
        "kelembapan, atau ketinggian air asli di Indonesia, jadi hasil prediksi bersifat "
        "demonstrasi tugas, bukan peringatan dini resmi.\n"
        "- Semua fitur berkorelasi positif dan mirip besar terhadap FloodProbability, "
        "sehingga feature importance tersebar rata.\n"
        "- Data BNPB hanya untuk konteks historis dan peta provinsi, tidak dipakai melatih model."
    )
    st.markdown(
        "**Creator:** Ahmad Dandi Subhani, NPM 202343500126  \n"
        "**Dosen pengampu:** Nurfidah Dwitiyanti  \n"
        "**Mata kuliah:** Machine Learning  \n"
        "**Link GitHub:** menyusul  \n"
        "**Link Google Drive:** menyusul"
    )
