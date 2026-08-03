"""
==================================================================
APLIKASI PREDIKSI KATEGORI OBESITAS
Model: Random Forest + GridSearchCV (class_weight="balanced")
Dataset: Obesity_prediction.csv (UCI "Obesity or CVD risk" - 2111 baris,
         17 kolom, target 'Obesity' dengan 7 kelas)
Disesuaikan dengan notebook: obesity_rf_pipeline_gridsearch.ipynb
==================================================================
Cara menjalankan:
    streamlit run app.py

Pastikan file 'Obesity_prediction.csv' berada di folder yang sama
dengan app.py ini.
==================================================================
"""

import pandas as pd
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import warnings
warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# KONFIGURASI HALAMAN
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Prediksi Kategori Obesitas",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSV_PATH = "Obesity_prediction.csv"

# Kolom sesuai dataset asli (Obesity_prediction.csv) — bukan versi sintetis
# yang punya korupsi nama kolom seperti pada Kaggle Playground S4E2.
FITUR = [
    "Gender", "Age", "Height", "Weight", "family_history",
    "FAVC", "FCVC", "NCP", "CAEC", "SMOKE", "CH2O", "SCC", "FAF", "TUE",
    "CALC", "MTRANS",
]
# Semua kolom biner (yes/no) & kategorikal teks di-one-hot-encode,
# sesuai preprocessor pada notebook (all_categorical_cols = binary_num_cols + onehot_cat_cols).
# Urutan disamakan persis dengan notebook agar RandomForest (max_features="sqrt")
# memilih subset fitur pada indeks kolom yang sama -> hasil lebih konsisten.
FITUR_KATEGORIKAL = ["family_history", "FAVC", "SMOKE", "SCC",
                     "Gender", "CAEC", "CALC", "MTRANS"]
FITUR_NUMERIK = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
TARGET_COL = "Obesity"

# Kolom numerik yang dibersihkan dari outlier (IQR, fallback persentil 1-99%)
# sesuai notebook.
KOLOM_OUTLIER = ["Age", "Height", "FCVC", "NCP", "CH2O", "FAF", "TUE"]

# Label kelas mentah -> label tampilan (Bahasa Indonesia) + warna badge
LABEL_MAP = {
    "Insufficient_Weight": ("Berat Badan Kurang", "#4FC3F7"),
    "Normal_Weight":       ("Berat Badan Normal", "#00E5A0"),
    "Overweight_Level_I":  ("Kelebihan Berat Badan Tingkat I", "#FFD54F"),
    "Overweight_Level_II": ("Kelebihan Berat Badan Tingkat II", "#FFB74D"),
    "Obesity_Type_I":      ("Obesitas Tipe I", "#FF8A65"),
    "Obesity_Type_II":     ("Obesitas Tipe II", "#FF5252"),
    "Obesity_Type_III":    ("Obesitas Tipe III", "#D50000"),
}

# Urutan kategori dari ringan -> berat, untuk pengurutan chart
URUTAN_KELAS = list(LABEL_MAP.keys())

# Rekomendasi pola hidup berdasarkan kategori hasil prediksi
REKOMENDASI_MAP = {
    "Insufficient_Weight": [
        "Tingkatkan asupan kalori harian dengan porsi makan yang lebih sering (5-6 kali/hari) namun tetap bergizi seimbang.",
        "Perbanyak sumber protein (telur, ikan, daging tanpa lemak, kacang-kacangan) dan karbohidrat kompleks untuk menambah massa otot.",
        "Lakukan latihan kekuatan (strength training) 2-3 kali seminggu untuk membangun massa otot, bukan hanya lemak.",
        "Konsultasikan ke ahli gizi atau dokter untuk mengetahui penyebab berat badan kurang (misalnya gangguan penyerapan nutrisi).",
        "Pastikan waktu tidur cukup (7-9 jam) karena tidur berperan penting dalam pemulihan dan pertumbuhan tubuh.",
    ],
    "Normal_Weight": [
        "Pertahankan pola makan seimbang dengan porsi sayur dan buah yang cukup setiap hari.",
        "Lanjutkan aktivitas fisik rutin minimal 150 menit per minggu (misalnya jalan cepat, bersepeda, atau berenang).",
        "Jaga konsumsi air putih minimal 2 liter per hari dan batasi makanan/minuman tinggi gula serta lemak jenuh.",
        "Lakukan pemeriksaan kesehatan berkala (medical check-up) untuk memantau kondisi tubuh meski berat badan sudah ideal.",
        "Kelola stres dan jaga waktu tidur yang cukup agar berat badan tetap stabil dalam jangka panjang.",
    ],
    "Overweight_Level_I": [
        "Mulai kurangi porsi makan secara bertahap, terutama makanan tinggi kalori, gorengan, dan minuman manis.",
        "Tingkatkan aktivitas fisik menjadi minimal 150-250 menit per minggu dengan intensitas sedang (jalan cepat, bersepeda).",
        "Perbanyak konsumsi serat dari sayur dan buah untuk membantu rasa kenyang lebih lama dan menjaga pencernaan.",
        "Kurangi kebiasaan ngemil di luar jam makan; ganti camilan dengan pilihan yang lebih sehat seperti buah potong.",
        "Pantau berat badan secara berkala (mingguan) untuk melihat progres dan menyesuaikan pola makan bila diperlukan.",
    ],
    "Overweight_Level_II": [
        "Terapkan defisit kalori terkontrol dengan bantuan ahli gizi agar penurunan berat badan dilakukan secara aman.",
        "Tingkatkan frekuensi olahraga menjadi 4-5 kali seminggu, kombinasikan kardio (jalan/lari/bersepeda) dan latihan kekuatan ringan.",
        "Hindari konsumsi makanan cepat saji, minuman bersoda, dan makanan tinggi lemak jenuh secara rutin.",
        "Perbaiki pola tidur dan kelola stres, karena keduanya dapat memengaruhi hormon nafsu makan dan penambahan berat badan.",
        "Lakukan pemeriksaan kesehatan (gula darah, kolesterol, tekanan darah) untuk mendeteksi risiko dini penyakit metabolik.",
    ],
    "Obesity_Type_I": [
        "Konsultasikan ke dokter atau ahli gizi untuk menyusun program penurunan berat badan yang terstruktur dan aman.",
        "Mulai olahraga dengan intensitas rendah-sedang secara bertahap (misalnya jalan kaki 30 menit) untuk menghindari cedera sendi.",
        "Kurangi signifikan konsumsi gula, garam, dan makanan olahan tinggi kalori; perbanyak sayur, buah, dan protein tanpa lemak.",
        "Pantau tekanan darah, gula darah, dan kadar kolesterol secara rutin karena obesitas tipe I meningkatkan risiko penyakit metabolik.",
        "Bangun dukungan sosial (keluarga/komunitas) untuk menjaga konsistensi perubahan gaya hidup dalam jangka panjang.",
    ],
    "Obesity_Type_II": [
        "Segera konsultasikan kondisi ke dokter untuk evaluasi medis menyeluruh, termasuk kemungkinan kondisi penyerta (komorbid).",
        "Ikuti program penurunan berat badan yang diawasi tenaga medis/ahli gizi, termasuk pengaturan kalori dan nutrisi secara ketat.",
        "Lakukan aktivitas fisik ringan yang aman untuk sendi (berenang, bersepeda statis, jalan kaki) sebelum meningkatkan intensitas.",
        "Periksa dan kelola faktor risiko penyerta seperti hipertensi, diabetes tipe 2, dan gangguan kolesterol secara berkala.",
        "Pertimbangkan dukungan psikologis (konseling) bila diperlukan untuk mengatasi pola makan emosional atau kebiasaan makan berlebih.",
    ],
    "Obesity_Type_III": [
        "Segera cari penanganan medis komprehensif; kondisi ini berisiko tinggi terhadap penyakit jantung, diabetes, dan gangguan pernapasan.",
        "Ikuti program penurunan berat badan intensif di bawah pengawasan dokter, yang mungkin mencakup terapi medis atau evaluasi bedah bariatrik.",
        "Mulai dengan aktivitas fisik sangat ringan dan aman (misalnya latihan pernapasan, gerakan ringan di air) sesuai anjuran dokter.",
        "Lakukan pemeriksaan menyeluruh terhadap fungsi jantung, paru-paru, gula darah, dan hati karena risiko komplikasi cukup tinggi.",
        "Libatkan tim multidisiplin (dokter, ahli gizi, psikolog) untuk pendampingan perubahan gaya hidup yang berkelanjutan dan aman.",
    ],
}


def rekomendasi_pola_hidup(raw):
    return REKOMENDASI_MAP.get(raw, [
        "Jaga pola makan seimbang, rutin berolahraga, dan konsultasikan ke tenaga kesehatan profesional untuk saran lebih lanjut."
    ])


def label_tampilan(raw):
    return LABEL_MAP.get(raw, (raw, "#9E9E9E"))[0]


def warna_label(raw):
    return LABEL_MAP.get(raw, (raw, "#9E9E9E"))[1]


# ------------------------------------------------------------------
# CSS KUSTOM — TEMA GELAP, TIDAK POLOS
# ------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"]  {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: radial-gradient(circle at 15% 0%, #14141c 0%, #0B0B0F 45%, #08080a 100%);
}

/* Header hero */
.hero {
    background: linear-gradient(135deg, rgba(0,229,160,0.15), rgba(0,120,255,0.08));
    border: 1px solid rgba(0,229,160,0.25);
    border-radius: 18px;
    padding: 28px 32px;
    margin-bottom: 26px;
    box-shadow: 0 8px 30px rgba(0,0,0,0.35);
}
.hero h1 {
    font-family: 'Poppins', sans-serif;
    font-weight: 800;
    font-size: 2.1rem;
    margin: 0 0 6px 0;
    background: linear-gradient(90deg, #00E5A0, #4FC3F7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hero p {
    color: #B8B8C2;
    font-size: 0.98rem;
    margin: 0;
}

/* Section card */
.card {
    background: linear-gradient(160deg, #15151c 0%, #101014 100%);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 16px;
    padding: 22px 24px;
    margin-bottom: 20px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.3);
}
.card h3 {
    font-family: 'Poppins', sans-serif;
    font-size: 1.05rem;
    color: #00E5A0;
    margin-top: 0;
    margin-bottom: 14px;
    letter-spacing: 0.3px;
}

/* Result badge */
.result-badge {
    display: inline-block;
    padding: 10px 22px;
    border-radius: 999px;
    font-family: 'Poppins', sans-serif;
    font-weight: 700;
    font-size: 1.25rem;
    color: #0B0B0F;
    margin-bottom: 6px;
}

/* Metric mini cards */
.mini-metric {
    background: #131318;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px;
    padding: 14px 16px;
    text-align: center;
}
.mini-metric .val {
    font-family: 'Poppins', sans-serif;
    font-size: 1.4rem;
    font-weight: 700;
    color: #00E5A0;
}
.mini-metric .lbl {
    color: #9A9AA5;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}

hr {
    border-color: rgba(255,255,255,0.08);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101014 0%, #0B0B0F 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}

.stButton>button {
    background: linear-gradient(90deg, #00E5A0, #00B888);
    color: #05130C;
    font-weight: 700;
    border-radius: 10px;
    border: none;
    padding: 0.6rem 1.4rem;
    transition: 0.2s;
}
.stButton>button:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 16px rgba(0,229,160,0.35);
}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------
# MEMUAT DATA & MELATIH MODEL (di-cache agar tidak dilatih berulang)
# ------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv(CSV_PATH)
    data = df[FITUR + [TARGET_COL]].copy()

    # Hapus baris duplikat, sesuai notebook (cell EDA)
    data = data.drop_duplicates().reset_index(drop=True)

    for col in FITUR_KATEGORIKAL:
        data[col] = data[col].fillna("Unknown")

    # Deteksi & penanganan outlier: IQR standar, dengan fallback capping
    # persentil 1%-99% bila IQR=0 (kolom sangat terpusat, misalnya NCP),
    # persis seperti pada notebook.
    for col in KOLOM_OUTLIER:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            lower = data[col].quantile(0.01)
            upper = data[col].quantile(0.99)
        else:
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
        data[col] = np.clip(data[col], lower, upper)

    return data


@st.cache_resource(show_spinner=True)
def train_model():
    data = load_data()
    X = data[FITUR]
    y = data[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Preprocessing sesuai notebook: StandardScaler untuk fitur numerik,
    # OneHotEncoder untuk seluruh fitur kategorikal (termasuk kolom
    # biner yes/no seperti family_history, FAVC, SMOKE, SCC).
    preprocess = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), FITUR_NUMERIK),
            ("cat", OneHotEncoder(handle_unknown="ignore"), FITUR_KATEGORIKAL),
        ]
    )

    pipeline = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            class_weight="balanced",
        )),
    ])

    # GridSearchCV + StratifiedKFold, persis seperti pada notebook
    param_grid = {
        "model__n_estimators": [200, 300],
        "model__max_depth": [15, 20],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
        "model__max_features": ["sqrt"],
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    pipeline = search.best_estimator_

    y_pred = pipeline.predict(X_test)
    akurasi = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    labels_sorted = sorted(y_test.unique())
    cm = confusion_matrix(y_test, y_pred, labels=labels_sorted)

    # Feature importance — urutan mengikuti urutan transformer di ColumnTransformer:
    # numerik dulu (StandardScaler), lalu kategorikal (OneHotEncoder).
    ohe = pipeline.named_steps["preprocess"].named_transformers_["cat"]
    nama_fitur_kat = list(ohe.get_feature_names_out(FITUR_KATEGORIKAL))
    nama_fitur_num = FITUR_NUMERIK
    semua_nama_fitur = nama_fitur_num + nama_fitur_kat
    importances = pipeline.named_steps["model"].feature_importances_
    imp_df = pd.DataFrame({"Fitur": semua_nama_fitur, "Importance": importances})
    imp_df = imp_df.sort_values("Importance", ascending=False).reset_index(drop=True)

    return {
        "pipeline": pipeline,
        "akurasi": akurasi,
        "best_params": search.best_params_,
        "report": report,
        "cm": cm,
        "cm_labels": labels_sorted,
        "importance": imp_df,
        "n_train": len(X_train),
        "n_test": len(X_test),
    }


# ------------------------------------------------------------------
# HERO HEADER
# ------------------------------------------------------------------
st.markdown("""
<div class="hero">
    <h1>🩺 Prediksi Kategori Obesitas</h1>
    <p>Aplikasi berbasis Machine Learning (Random Forest) untuk memprediksi kategori berat badan
    berdasarkan data diri, kebiasaan makan, dan gaya hidup.</p>
</div>
""", unsafe_allow_html=True)

with st.spinner("Menyiapkan model Random Forest, mohon tunggu sebentar..."):
    hasil_model = train_model()

pipeline_rf = hasil_model["pipeline"]

# ------------------------------------------------------------------
# SIDEBAR NAVIGASI
# ------------------------------------------------------------------
st.sidebar.markdown("## 📌 Navigasi")
menu = st.sidebar.radio(
    "Pilih halaman",
    ["🔮 Prediksi", "📊 Eksplorasi Data", "🧠 Tentang Model"],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    f"""
    <div class="mini-metric" style="margin-bottom:10px;">
        <div class="val">{hasil_model['akurasi']*100:.1f}%</div>
        <div class="lbl">Akurasi Model</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown(
    f"""
    <div class="mini-metric">
        <div class="val">{hasil_model['n_train'] + hasil_model['n_test']:,}</div>
        <div class="lbl">Total Data</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.sidebar.markdown("---")
st.sidebar.caption("Dibuat dari notebook Random Forest kamu — dataset perilaku & fisik individu (bukan data agregat CDC).")


# ==================================================================
# HALAMAN 1: PREDIKSI
# ==================================================================
if menu == "🔮 Prediksi":

    col_kiri, col_kanan = st.columns([1, 1], gap="large")

    with col_kiri:
        st.markdown('<div class="card"><h3>👤 Data Diri</h3>', unsafe_allow_html=True)
        nama_pasien = st.text_input("Nama Pasien", value="", placeholder="Masukkan nama pasien")
        gender = st.selectbox("Jenis Kelamin", ["Male", "Female"],
                               format_func=lambda x: "Laki-laki" if x == "Male" else "Perempuan")
        age = st.number_input("Usia (tahun)", min_value=10, max_value=80, value=24, step=1)
        height_cm = st.number_input("Tinggi Badan (cm)", min_value=130, max_value=210, value=170, step=1)
        weight = st.number_input("Berat Badan (kg)", min_value=30, max_value=200, value=70, step=1)
        height = height_cm / 100  # dikonversi ke meter untuk perhitungan model & BMI
        family_history = st.selectbox(
            "Riwayat keluarga dengan kelebihan berat badan?", ["yes", "no"],
            format_func=lambda x: "Ya" if x == "yes" else "Tidak",
            help="Apakah ada anggota keluarga inti (orang tua/saudara kandung) yang pernah/sedang mengalami kelebihan berat badan atau obesitas? (kolom: family_history)",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card"><h3>🍽️ Kebiasaan Makan</h3>', unsafe_allow_html=True)
        favc = st.selectbox(
            "Sering mengonsumsi makanan tinggi kalori?", ["yes", "no"],
            format_func=lambda x: "Ya, sering" if x == "yes" else "Tidak/jarang",
            help="Contoh makanan tinggi kalori: gorengan, fast food, makanan/minuman bersantan, cepat saji, atau minuman manis kemasan.",
        )
        fcvc_opsi = {
            "Hampir tidak pernah (jarang ada sayur di piring saya)": 1,
            "Kadang-kadang (sayur hanya di sebagian makanan)": 2,
            "Hampir selalu (sayur ada di hampir setiap makan)": 3,
        }
        fcvc_label = st.selectbox(
            "Seberapa sering Anda makan sayur?", list(fcvc_opsi.keys()), index=1,
            help="Pikirkan kebiasaan makan sehari-hari Anda, bukan hanya hari ini.",
        )
        fcvc = fcvc_opsi[fcvc_label]
        ncp_opsi = {
            "1 kali sehari (misalnya cuma makan malam)": 1,
            "2 kali sehari (misalnya makan siang & malam)": 2,
            "3 kali sehari (sarapan, makan siang, makan malam)": 3,
            "Lebih dari 3 kali sehari": 4,
        }
        ncp_label = st.selectbox(
            "Berapa kali makan besar/utama dalam sehari?", list(ncp_opsi.keys()), index=2,
            help="Hitung makan besar/utama saja (bukan camilan ringan di antara jam makan).",
        )
        ncp = ncp_opsi[ncp_label]
        caec_opsi = {
            "Tidak pernah": "no",
            "Kadang-kadang (1-2 kali seminggu)": "Sometimes",
            "Sering (hampir tiap hari)": "Frequently",
            "Selalu (beberapa kali tiap hari)": "Always",
        }
        caec_label = st.selectbox(
            "Seberapa sering ngemil di antara jam makan?", list(caec_opsi.keys()), index=1,
            help="Contoh camilan: keripik, biskuit, gorengan, atau jajanan lain di luar jam makan utama.",
        )
        caec = caec_opsi[caec_label]
        calc_opsi = {
            "Tidak pernah": "no",
            "Kadang-kadang (1-2 kali seminggu)": "Sometimes",
            "Sering (hampir tiap hari)": "Frequently",
        }
        calc_label = st.selectbox(
            "Seberapa sering minum minuman beralkohol?", list(calc_opsi.keys()), index=1,
            help="Contoh: bir, anggur, atau minuman beralkohol lainnya.",
        )
        calc = calc_opsi[calc_label]
        st.markdown("</div>", unsafe_allow_html=True)

    with col_kanan:
        st.markdown('<div class="card"><h3>🏃 Aktivitas & Gaya Hidup</h3>', unsafe_allow_html=True)
        smoke = st.selectbox(
            "Apakah Anda merokok?", ["yes", "no"], index=1,
            format_func=lambda x: "Ya" if x == "yes" else "Tidak",
            help="Termasuk rokok konvensional maupun kebiasaan merokok rutin lainnya.",
        )
        ch2o_opsi = {
            "Kurang dari 1 liter (kira-kira di bawah 4 gelas)": 1,
            "1-2 liter (kira-kira 4-8 gelas)": 2,
            "Lebih dari 2 liter (kira-kira lebih dari 8 gelas)": 3,
        }
        ch2o_label = st.selectbox(
            "Berapa banyak air putih yang Anda minum per hari?", list(ch2o_opsi.keys()), index=1,
            help="Patokan: 1 gelas ± 250 ml. Hitung total air putih (di luar kopi/teh/soda) dalam sehari.",
        )
        ch2o = ch2o_opsi[ch2o_label]
        scc = st.selectbox(
            "Apakah Anda rutin memantau kalori makanan?", ["yes", "no"], index=1,
            format_func=lambda x: "Ya" if x == "yes" else "Tidak",
            help="Contoh: mencatat/menghitung kalori makanan harian, misalnya lewat aplikasi diet atau food diary.",
        )
        faf_opsi = {
            "Tidak pernah/hampir tidak pernah olahraga": 0,
            "1-2 hari per minggu (olahraga ringan sesekali)": 1,
            "2-4 hari per minggu (olahraga cukup rutin)": 2,
            "4-5 hari per minggu (olahraga hampir tiap hari)": 3,
        }
        faf_label = st.selectbox(
            "Seberapa sering Anda berolahraga/beraktivitas fisik?", list(faf_opsi.keys()), index=1,
            help="Hitung semua bentuk olahraga atau aktivitas fisik yang cukup berkeringat, minimal ± 30 menit per sesi.",
        )
        faf = faf_opsi[faf_label]
        tue_opsi = {
            "0-2 jam sehari (jarang pakai gawai di luar kerja/sekolah)": 0,
            "3-5 jam sehari (pemakaian sedang, misal medsos + nonton)": 1,
            "Lebih dari 5 jam sehari (sering scroll medsos/main game/nonton lama)": 2,
        }
        tue_label = st.selectbox(
            "Berapa lama Anda memakai gawai/teknologi per hari?", list(tue_opsi.keys()), index=1,
            help="Hitung total waktu memakai HP, laptop, TV, atau konsol game di luar keperluan kerja/sekolah.",
        )
        tue = tue_opsi[tue_label]
        mtrans = st.selectbox(
            "Moda transportasi sehari-hari",
            ["Public_Transportation", "Automobile", "Walking", "Motorbike", "Bike"],
            format_func=lambda x: {
                "Public_Transportation": "Transportasi Umum (bus/angkot/kereta)",
                "Automobile": "Mobil Pribadi",
                "Walking": "Jalan Kaki",
                "Motorbike": "Sepeda Motor",
                "Bike": "Sepeda",
            }[x],
            help="Pilih moda transportasi yang paling sering Anda gunakan untuk beraktivitas sehari-hari.",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        bmi = weight / (height ** 2) if height > 0 else 0
        st.markdown(f"""
        <div class="card">
            <h3>📐 Info Cepat</h3>
            <div class="mini-metric">
                <div class="val">{bmi:.1f}</div>
                <div class="lbl">Estimasi BMI (kg/m²)</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    tombol_prediksi = st.button("🔮 Prediksi Kategori Obesitas", use_container_width=True)

    if tombol_prediksi and not nama_pasien.strip():
        st.warning("⚠️ Mohon isi Nama Pasien terlebih dahulu sebelum melakukan prediksi.")

    if tombol_prediksi and nama_pasien.strip():
        # Kolom biner (family_history, FAVC, SMOKE, SCC) tetap berupa string
        # "yes"/"no", persis seperti nilai aslinya di Obesity_prediction.csv,
        # karena OneHotEncoder dilatih pada nilai string tersebut (bukan 0/1).
        input_dict = {
            "Gender": gender,
            "Age": age,
            "Height": height,
            "Weight": weight,
            "family_history": family_history,
            "FAVC": favc,
            "FCVC": fcvc,
            "NCP": ncp,
            "CAEC": caec,
            "SMOKE": smoke,
            "CH2O": ch2o,
            "SCC": scc,
            "FAF": faf,
            "TUE": tue,
            "CALC": calc,
            "MTRANS": mtrans,
        }
        input_df = pd.DataFrame([input_dict])[FITUR]

        pred = pipeline_rf.predict(input_df)[0]
        proba = pipeline_rf.predict_proba(input_df)[0]
        kelas = pipeline_rf.named_steps["model"].classes_

        label_pred = label_tampilan(pred)
        warna_pred = warna_label(pred)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="card" style="text-align:center;">
            <p style="color:#9A9AA5; margin-bottom:6px;">Hasil Prediksi untuk</p>
            <p style="color:#F2F2F7; font-family:'Poppins', sans-serif; font-weight:700; font-size:1.15rem; margin-bottom:14px;">
                {nama_pasien.strip()}
            </p>
            <span class="result-badge" style="background:{warna_pred};">{label_pred}</span>
        </div>
        """, unsafe_allow_html=True)

        # Chart probabilitas
        prob_df = pd.DataFrame({
            "Kategori": [label_tampilan(k) for k in kelas],
            "Kode": list(kelas),
            "Probabilitas": proba * 100,
        })
        prob_df["urutan"] = prob_df["Kode"].apply(lambda k: URUTAN_KELAS.index(k) if k in URUTAN_KELAS else 99)
        prob_df = prob_df.sort_values("urutan")
        warna_bar = [warna_label(k) for k in prob_df["Kode"]]

        fig = go.Figure(go.Bar(
            x=prob_df["Probabilitas"],
            y=prob_df["Kategori"],
            orientation="h",
            marker_color=warna_bar,
            text=[f"{v:.1f}%" for v in prob_df["Probabilitas"]],
            textposition="outside",
        ))
        fig.update_layout(
            title="Probabilitas Tiap Kategori",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#F2F2F7"),
            xaxis_title="Probabilitas (%)",
            yaxis_title="",
            height=420,
            margin=dict(l=10, r=30, t=50, b=30),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Kartu rekomendasi pola hidup sesuai hasil prediksi
        daftar_rekomendasi = rekomendasi_pola_hidup(pred)
        list_html = "".join([f"<li style='margin-bottom:8px; line-height:1.5;'>{item}</li>" for item in daftar_rekomendasi])
        st.markdown(f"""
        <div class="card">
            <h3>💡 Rekomendasi Pola Hidup untuk {nama_pasien.strip()}</h3>
            <p style="color:#9A9AA5; margin-top:-8px; margin-bottom:14px;">
                Berdasarkan hasil prediksi: <b style="color:{warna_pred};">{label_pred}</b>
            </p>
            <ul style="color:#C7C7D1; padding-left:20px; margin:0;">
                {list_html}
            </ul>
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "⚠️ Catatan: prediksi ini berbasis model statistik dari data survei, bukan diagnosis medis. "
            "Konsultasikan dengan tenaga profesional kesehatan untuk penilaian yang akurat."
        )


# ==================================================================
# HALAMAN 2: EKSPLORASI DATA
# ==================================================================
elif menu == "📊 Eksplorasi Data":
    data = load_data()

    st.markdown('<div class="card"><h3>📊 Distribusi Kategori Obesitas</h3>', unsafe_allow_html=True)
    dist = data[TARGET_COL].value_counts().reset_index()
    dist.columns = ["Kategori_raw", "Jumlah"]
    dist["Kategori"] = dist["Kategori_raw"].apply(label_tampilan)
    dist["urutan"] = dist["Kategori_raw"].apply(lambda k: URUTAN_KELAS.index(k) if k in URUTAN_KELAS else 99)
    dist = dist.sort_values("urutan")
    warna_bar = [warna_label(k) for k in dist["Kategori_raw"]]

    fig1 = go.Figure(go.Bar(x=dist["Kategori"], y=dist["Jumlah"], marker_color=warna_bar))
    fig1.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#F2F2F7"), height=420, xaxis_tickangle=-30,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig1, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown('<div class="card"><h3>⚖️ Sebaran Berat Badan</h3>', unsafe_allow_html=True)
        fig2 = px.histogram(data, x="Weight", nbins=40, color_discrete_sequence=["#00E5A0"])
        fig2.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#F2F2F7"), height=350, margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="card"><h3>🎂 Sebaran Usia</h3>', unsafe_allow_html=True)
        fig3 = px.histogram(data, x="Age", nbins=40, color_discrete_sequence=["#4FC3F7"])
        fig3.update_layout(
            template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter", color="#F2F2F7"), height=350, margin=dict(l=10, r=10, t=10, b=10),
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card"><h3>🚻 Kategori Obesitas berdasarkan Jenis Kelamin</h3>', unsafe_allow_html=True)
    cross = data.groupby(["Gender", TARGET_COL]).size().reset_index(name="Jumlah")
    cross["Kategori"] = cross[TARGET_COL].apply(label_tampilan)
    fig4 = px.bar(cross, x="Kategori", y="Jumlah", color="Gender", barmode="group",
                  color_discrete_sequence=["#00E5A0", "#4FC3F7"])
    fig4.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#F2F2F7"), height=420, xaxis_tickangle=-30,
        margin=dict(l=10, r=10, t=20, b=10),
    )
    st.plotly_chart(fig4, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    with st.expander("🔎 Lihat contoh data mentah"):
        st.dataframe(data.head(50), use_container_width=True)


# ==================================================================
# HALAMAN 3: TENTANG MODEL
# ==================================================================
else:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="mini-metric"><div class="val">{hasil_model['akurasi']*100:.2f}%</div>
        <div class="lbl">Akurasi Data Uji</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="mini-metric"><div class="val">{hasil_model['n_train']:,}</div>
        <div class="lbl">Data Latih</div></div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="mini-metric"><div class="val">{hasil_model['n_test']:,}</div>
        <div class="lbl">Data Uji</div></div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown('<div class="card"><h3>🌟 Feature Importance (Top 15)</h3>', unsafe_allow_html=True)
    imp = hasil_model["importance"].head(15).sort_values("Importance")
    fig5 = go.Figure(go.Bar(
        x=imp["Importance"], y=imp["Fitur"], orientation="h",
        marker_color="#00E5A0",
    ))
    fig5.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#F2F2F7"), height=480, margin=dict(l=10, r=20, t=10, b=10),
    )
    st.plotly_chart(fig5, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card"><h3>🧮 Confusion Matrix (Data Uji)</h3>', unsafe_allow_html=True)
    labels_disp = [label_tampilan(l) for l in hasil_model["cm_labels"]]
    fig6 = go.Figure(data=go.Heatmap(
        z=hasil_model["cm"], x=labels_disp, y=labels_disp,
        colorscale="Tealgrn", showscale=True, text=hasil_model["cm"], texttemplate="%{text}",
    ))
    fig6.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter", color="#F2F2F7"), height=520,
        xaxis_title="Prediksi", yaxis_title="Aktual", margin=dict(l=10, r=10, t=10, b=100),
        xaxis_tickangle=-40,
    )
    st.plotly_chart(fig6, use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card"><h3>📋 Classification Report</h3>', unsafe_allow_html=True)
    report_df = pd.DataFrame(hasil_model["report"]).transpose()
    report_df.index = [label_tampilan(i) if i in LABEL_MAP else i for i in report_df.index]
    st.dataframe(report_df.round(3), use_container_width=True)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown(f"""
    <div class="card">
        <h3>ℹ️ Tentang Pipeline</h3>
        <p style="color:#C7C7D1; line-height:1.6;">
        Model ini menggunakan algoritma <b>Random Forest Classifier</b> dengan preprocessing
        <b>StandardScaler</b> untuk fitur numerik (usia, tinggi, berat, FCVC, NCP, CH2O, FAF, TUE)
        dan <b>One-Hot Encoding</b> untuk seluruh fitur kategorikal, termasuk kolom biner
        yes/no (family_history, FAVC, SMOKE, SCC) serta Gender, CAEC, CALC, dan MTRANS.
        Data dibersihkan dari baris duplikat dan outlier (IQR, dengan fallback capping persentil
        1%-99% bila IQR=0), lalu dibagi 80% latih dan 20% uji dengan stratifikasi kelas.
        Hyperparameter dicari otomatis dengan <b>GridSearchCV</b> (validasi silang
        <code>StratifiedKFold k=5</code>, scoring <code>f1_macro</code>) serta
        <code>class_weight='balanced'</code> agar kelas minoritas tetap terprediksi dengan baik.
        </p>
        <p style="color:#9A9AA5; margin-top:10px; margin-bottom:0;">
        <b>Parameter terbaik hasil GridSearchCV:</b> {hasil_model['best_params']}
        </p>
    </div>
    """, unsafe_allow_html=True)
