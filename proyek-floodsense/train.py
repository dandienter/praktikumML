"""FloodSense - pelatihan model prediksi risiko banjir.
Dataset: Kaggle naiyakhalid/flood-prediction-dataset (flood.csv, 50.000 baris, 21 kolom, CC0).
Target kategori dari FloodProbability: Rendah <0,45; Sedang 0,45-0,55; Tinggi >0,55.
Jalankan: python train.py
"""
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "flood.csv"
OUT = BASE / "output"
MODEL_DIR = BASE / "model"
OUT.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)
LABELS = ["Rendah", "Sedang", "Tinggi"]
RANDOM_STATE = 42


def kategori(p):
    return np.where(p < 0.45, 0, np.where(p <= 0.55, 1, 2))


def evaluasi(nama, model, X_test, y_test):
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    hasil = {
        "model": nama,
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision_macro": float(precision_score(y_test, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_test, pred, target_names=LABELS, output_dict=True, zero_division=0),
    }
    print(f"\n=== {nama} ===")
    print(classification_report(y_test, pred, target_names=LABELS, zero_division=0))
    print("Confusion matrix:\n", cm)
    return hasil, pred


def main():
    df = pd.read_csv(DATA)
    bentuk_awal = df.shape
    fitur = [c for c in df.columns if c != "FloodProbability"]
    print(f"Dataset: {df.shape[0]} baris, {df.shape[1]} kolom")
    print("Fitur:", fitur)
    print("Missing value total:", int(df.isna().sum().sum()))
    print("Baris duplikat:", int(df.duplicated().sum()))
    print(df.describe().T.to_string())

    # EDA: distribusi target dan korelasi
    df["Risiko"] = kategori(df["FloodProbability"].values)
    print("\nDistribusi kelas:\n", df["Risiko"].value_counts().sort_index())
    korelasi = df[fitur + ["FloodProbability"]].corr()["FloodProbability"].drop("FloodProbability")
    print("\nKorelasi fitur dengan FloodProbability:\n", korelasi.sort_values(ascending=False))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.histplot(df["FloodProbability"], bins=40, kde=True, ax=axes[0], color="#0e7c86")
    axes[0].axvline(0.45, color="orange", linestyle="--", label="Batas Rendah/Sedang 0,45")
    axes[0].axvline(0.55, color="red", linestyle="--", label="Batas Sedang/Tinggi 0,55")
    axes[0].set_title("Distribusi FloodProbability")
    axes[0].legend()
    sns.countplot(x="Risiko", data=df, ax=axes[1], hue="Risiko", palette=["#2e9e5b", "#e8a13a", "#d64545"], legend=False)
    axes[1].set_xticklabels(LABELS)
    axes[1].set_title("Distribusi Kategori Risiko")
    plt.tight_layout()
    plt.savefig(OUT / "eda_distribusi_target.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 6))
    korelasi.sort_values().plot(kind="barh", color="#0e7c86")
    plt.title("Korelasi Fitur dengan FloodProbability")
    plt.tight_layout()
    plt.savefig(OUT / "eda_korelasi_fitur.png", dpi=150)
    plt.close()

    # Preprocessing: semua fitur numerik skor, tidak ada missing value.
    # Model pohon tidak butuh scaling, jadi fitur dipakai apa adanya.
    X = df[fitur]
    y = df["Risiko"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    print(f"\nSplit konsisten: train {len(X_train)}, test {len(X_test)} (80:20, stratify, seed {RANDOM_STATE})")

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.08,
                                 subsample=0.9, colsample_bytree=0.9,
                                 objective="multi:softprob", num_class=3,
                                 eval_metric="mlogloss", random_state=RANDOM_STATE, n_jobs=-1),
    }
    semua = {}
    for nama, model in models.items():
        model.fit(X_train, y_train)
        semua[nama], _ = evaluasi(nama, model, X_test, y_test)

    terbaik_awal = max(semua, key=lambda k: semua[k]["f1_macro"])
    print(f"\nModel terbaik sebelum tuning (F1 macro): {terbaik_awal}")

    # Tuning model terbaik
    if terbaik_awal == "XGBoost":
        param_dist = {
            "n_estimators": [200, 300, 400, 600],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.03, 0.05, 0.08, 0.1],
            "subsample": [0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.7, 0.8, 0.9, 1.0],
            "reg_alpha": [0, 0.1, 0.5],
            "reg_lambda": [1, 2, 5],
        }
        base = XGBClassifier(objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                             random_state=RANDOM_STATE, n_jobs=-1)
    elif terbaik_awal == "Random Forest":
        param_dist = {
            "n_estimators": [200, 300, 500],
            "max_depth": [None, 8, 12, 16, 24],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", None],
        }
        base = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
    else:
        param_dist = {
            "max_depth": [None, 5, 8, 12, 16],
            "min_samples_split": [2, 5, 10, 20],
            "min_samples_leaf": [1, 2, 4, 8],
            "criterion": ["gini", "entropy"],
        }
        base = DecisionTreeClassifier(random_state=RANDOM_STATE)

    search = RandomizedSearchCV(base, param_dist, n_iter=20, cv=3, scoring="f1_macro",
                                random_state=RANDOM_STATE, n_jobs=-1, verbose=1)
    search.fit(X_train, y_train)
    print("Parameter terbaik:", search.best_params_)
    print("CV F1 macro terbaik:", search.best_score_)
    nama_tuned = terbaik_awal + " (tuned)"
    semua[nama_tuned], _ = evaluasi(nama_tuned, search.best_estimator_, X_test, y_test)

    # Model final: yang F1 macro test tertinggi di antara semua kandidat
    nama_final = max(semua, key=lambda k: semua[k]["f1_macro"])
    model_final = search.best_estimator_ if nama_final == nama_tuned else models[nama_final]
    print(f"\nModel final: {nama_final}")

    # Feature importance model final (atau Random Forest bila final tidak punya)
    sumber_imp = model_final if hasattr(model_final, "feature_importances_") else models["Random Forest"]
    importance = pd.Series(sumber_imp.feature_importances_, index=fitur).sort_values(ascending=False)
    print("\nFeature importance:\n", importance)
    plt.figure(figsize=(9, 6))
    importance.sort_values().plot(kind="barh", color="#0e7c86")
    plt.title(f"Feature Importance - {nama_final}")
    plt.tight_layout()
    plt.savefig(OUT / "feature_importance.png", dpi=150)
    plt.close()

    # Confusion matrix model final
    pred_final = model_final.predict(X_test)
    cm = confusion_matrix(y_test, pred_final, labels=[0, 1, 2])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=LABELS, yticklabels=LABELS)
    plt.xlabel("Prediksi")
    plt.ylabel("Aktual")
    plt.title(f"Confusion Matrix - {nama_final}")
    plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix_final.png", dpi=150)
    plt.close()

    # BNPB: ekstrak deret tahunan banjir + per provinsi 2024 dari datastore resmi
    bnpb = {}
    try:
        jenis = json.loads((BASE / "data" / "bnpb_jenis_datastore.json").read_text())
        rec = [r for r in jenis["result"]["records"] if r["JENIS BENCANA"] == "BANJIR"][0]
        deret = {int(float(k)): int(v) for k, v in rec.items()
                 if k not in ("_id", "JENIS BENCANA") and v is not None}
        pd.DataFrame(sorted(deret.items()), columns=["tahun", "kejadian_banjir"]).to_csv(
            BASE / "data" / "bnpb_banjir_tahunan_2010_2024.csv", index=False)
        bnpb["deret_tahunan"] = {str(k): v for k, v in sorted(deret.items())}
        prov = json.loads((BASE / "data" / "bnpb_provinsi2024_datastore.json").read_text())
        rows = [{"provinsi": r["Provinsi"], "latitude": r["Latitude"],
                 "longitude": r["Longitude"], "banjir_2024": int(r["BANJIR"])}
                for r in prov["result"]["records"] if r["Provinsi"] != "INDONESIA" and r["Latitude"] is not None]
        pd.DataFrame(rows).sort_values("banjir_2024", ascending=False).to_csv(
            BASE / "data" / "bnpb_banjir_provinsi_2024.csv", index=False)
        bnpb["provinsi_2024_total"] = int(sum(r["banjir_2024"] for r in rows))
        bnpb["provinsi_2024_jumlah_provinsi"] = len(rows)
        print("\nBNPB deret banjir:", deret)
    except Exception as e:
        bnpb["error"] = str(e)
        print("BNPB gagal diekstrak:", e)

    # Serialisasi + ringkasan
    joblib.dump({"model": model_final, "fitur": fitur, "label": LABELS,
                 "nama_model": nama_final}, MODEL_DIR / "floodsense_model.joblib")

    ringkasan = {
        "proyek": "FloodSense - Prediksi Risiko Banjir",
        "creator": "Ahmad Dandi Subhani",
        "npm": "202343500126",
        "dosen": "Nurfidah Dwitiyanti",
        "mata_kuliah": "Machine Learning",
        "dataset": {
            "sumber": "Kaggle - Flood Prediction Dataset (Naiya Khalid), berkas flood.csv",
            "url": "https://www.kaggle.com/datasets/naiyakhalid/flood-prediction-dataset",
            "lisensi": "CC0: Public Domain (metadata Kaggle)",
            "akses": "Diunduh tanpa login lewat endpoint publik Kaggle API datasets/download",
            "baris": int(bentuk_awal[0]), "kolom": int(bentuk_awal[1]),
            "fitur": fitur, "target_asli": "FloodProbability",
            "target_kategori": "Rendah <0,45; Sedang 0,45-0,55; Tinggi >0,55",
            "distribusi_kelas": {LABELS[i]: int((y == i).sum()) for i in range(3)},
            "missing_value": int(df.isna().sum().sum()),
            "duplikat": int(df.duplicated().sum()),
            "catatan": "Skema 20 fitur skor lingkungan + FloodProbability sama dengan dataset 50.000 baris 21 fitur jurnal JAIC 2025 (Hybrid PSO-XGBoost). Berkas flood.csv persis 50.000 x 21.",
        },
        "bnpb": {
            "sumber": "Portal Satu Data Bencana Indonesia BNPB - Kompilasi Data Kejadian dan Dampak Bencana (data-bencana-indonesia)",
            "url": "https://data.bnpb.go.id/dataset/data-bencana-indonesia",
            "lisensi": "Open Data Commons Attribution License (odc-by)",
            "akses": "Unduhan XLSX langsung terhalang tantangan Cloudflare dari VM ini; data yang sama diambil lewat CKAN datastore API resmi data.bnpb.go.id untuk resource Jumlah Kejadian Bencana Menurut Jenis Bencana Tahun 2010-2024 dan Menurut Provinsi 2024.",
            **bnpb,
        },
        "split": {"train": int(len(X_train)), "test": int(len(X_test)),
                  "rasio": "80:20", "stratify": True, "random_state": RANDOM_STATE},
        "metrik": semua,
        "tuning": {"model": terbaik_awal, "metode": "RandomizedSearchCV n_iter=20 cv=3 scoring=f1_macro",
                   "parameter_terbaik": {k: (str(v) if not isinstance(v, (int, float, str)) else v)
                                         for k, v in search.best_params_.items()},
                   "cv_f1_macro_terbaik": float(search.best_score_)},
        "model_final": nama_final,
        "feature_importance": {k: float(v) for k, v in importance.items()},
    }
    (OUT / "ringkasan_metrik.json").write_text(json.dumps(ringkasan, indent=2, ensure_ascii=False))

    baris = ["FloodSense - Ringkasan Metrik", "=" * 40,
             f"Dataset: {bentuk_awal[0]} baris x {bentuk_awal[1]} kolom (Kaggle naiyakhalid/flood-prediction-dataset, flood.csv, CC0)",
             f"Split: train {len(X_train)} / test {len(X_test)} (80:20 stratify seed {RANDOM_STATE})", ""]
    for nama, m in semua.items():
        baris.append(f"{nama}: accuracy={m['accuracy']:.4f} precision_macro={m['precision_macro']:.4f} "
                     f"recall_macro={m['recall_macro']:.4f} f1_macro={m['f1_macro']:.4f}")
        baris.append(f"  confusion_matrix={m['confusion_matrix']}")
    baris += ["", f"Tuning: RandomizedSearchCV pada {terbaik_awal}, parameter terbaik {search.best_params_}, "
              f"CV F1 macro {search.best_score_:.4f}",
              f"Model final: {nama_final}", "", "Feature importance teratas:"]
    baris += [f"- {k}: {v:.4f}" for k, v in importance.head(10).items()]
    (OUT / "ringkasan_metrik.txt").write_text("\n".join(baris))
    print("\nSelesai. Model dan ringkasan tersimpan.")


if __name__ == "__main__":
    main()
