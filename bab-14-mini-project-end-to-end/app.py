# SIAGA - Aplikasi Web Prediksi Risiko Dropout Mahasiswa
# Cara menjalankan: streamlit run app.py
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

KELAS = ['Dropout', 'Enrolled', 'Graduate']

st.set_page_config(page_title='SIAGA - Prediksi Dropout', page_icon='🎓')
st.title('SIAGA - Prediksi Risiko Dropout Mahasiswa')
st.write('Isi profil mahasiswa di bawah ini, lalu klik tombol Prediksi. '
         'Nilai memakai skala 0-20 sesuai dataset UCI.')


@st.cache_resource
def muat_model():
    model = joblib.load('model_dropout.pkl')
    default = json.load(open('fitur_default.json'))
    return model, default


model, default = muat_model()


def tambah_fitur(d):
    d = d.copy()
    d['Rata-rata Nilai'] = (d['Curricular units 1st sem (grade)'] + d['Curricular units 2nd sem (grade)']) / 2
    diambil = d['Curricular units 1st sem (enrolled)'] + d['Curricular units 2nd sem (enrolled)']
    lulus = d['Curricular units 1st sem (approved)'] + d['Curricular units 2nd sem (approved)']
    d['Rasio Lulus'] = np.where(diambil > 0, lulus / diambil, 0)
    d['Total MK Lulus'] = lulus
    return d


kol1, kol2 = st.columns(2)
with kol1:
    nilai1 = st.slider('Nilai Semester 1 (0-20)', 0.0, 20.0, 12.0, 0.1)
    diambil1 = st.number_input('MK Diambil Semester 1', 0, 15, 6)
    lulus1 = st.number_input('MK Lulus Semester 1', 0, 15, 5)
    tunggakan = st.selectbox('Punya Tunggakan?', ['Tidak', 'Ya'])
    beasiswa = st.selectbox('Pemegang Beasiswa?', ['Tidak', 'Ya'])
with kol2:
    nilai2 = st.slider('Nilai Semester 2 (0-20)', 0.0, 20.0, 12.0, 0.1)
    diambil2 = st.number_input('MK Diambil Semester 2', 0, 15, 6)
    lulus2 = st.number_input('MK Lulus Semester 2', 0, 15, 5)
    lancar = st.selectbox('Biaya Kuliah Lancar?', ['Ya', 'Tidak'])
    umur = st.number_input('Umur Saat Masuk Kuliah', 16, 45, 19)

if st.button('Prediksi', type='primary'):
    data = dict(default)
    data.update({
        'Curricular units 1st sem (grade)': nilai1,
        'Curricular units 2nd sem (grade)': nilai2,
        'Curricular units 1st sem (enrolled)': diambil1,
        'Curricular units 2nd sem (enrolled)': diambil2,
        'Curricular units 1st sem (approved)': lulus1,
        'Curricular units 2nd sem (approved)': lulus2,
        'Debtor': 1 if tunggakan == 'Ya' else 0,
        'Tuition fees up to date': 1 if lancar == 'Ya' else 0,
        'Scholarship holder': 1 if beasiswa == 'Ya' else 0,
        'Age at enrollment': umur,
    })
    baris = tambah_fitur(pd.DataFrame([data]))[list(default.keys())]
    proba = model.predict_proba(baris)[0]
    prediksi = KELAS[int(np.argmax(proba))]

    st.subheader('Hasil Prediksi: ' + prediksi)
    for nama_kelas, p in zip(KELAS, proba):
        st.write(f'{nama_kelas}: {p * 100:.1f}%')
        st.progress(float(p))

    if prediksi == 'Dropout':
        st.error('Risiko tinggi. Segera jadwalkan bimbingan dengan dosen wali '
                 'dan cek kendala akademik maupun keuangannya.')
    elif prediksi == 'Enrolled':
        st.warning('Masih dalam masa pemantauan. Pantau nilai dan kelulusan '
                   'mata kuliah di semester berjalan.')
    else:
        st.success('Berada di jalur lulus. Pertahankan performa akademiknya.')

st.caption('Model: Random Forest, dilatih dari dataset UCI Predict Students Dropout '
           'and Academic Success (4.424 mahasiswa). Akurasi data uji 76,4 persen. '
           'Hasil prediksi adalah alat bantu peringatan dini, bukan keputusan akhir.')
