"""Aplikasi utama: konfigurasi halaman, sidebar, alur training, dan susunan tab.

Struktur proyek:
    app.py        -> file ini (titik masuk, `streamlit run app.py`)
    ml.py         -> dataset, model, evaluasi, clustering, retrain
    db/database.py -> koneksi & operasi MongoDB
    interface.py  -> isi tiap tab (grafik, tabel, form)
    llm.py        -> integrasi Groq (ringkasan & sentimen komentar, penjelasan hasil)
    penjelasan.py -> penjelasan hasil model dengan Groq

Nama dan NIM diisi manual di bagian "IDENTITAS PEMBUAT" di bawah.
"""
from html import escape

import db.database as database

import streamlit as st

st.write("Lokasi file:", database.__file__)

st.write(
    "Fungsi ambil_db:",
    hasattr(database, "ambil_db")
)

st.write(
    "Fungsi simpan_riwayat_eksperimen:",
    hasattr(database, "simpan_riwayat_eksperimen")
)

st.write(
    "Daftar fungsi terkait:",
    [x for x in dir(database) if "riwayat" in x]
)

st.stop()

import streamlit as st


# ============================================================
# IDENTITAS PEMBUAT  -->  ISI MANUAL DI BAWAH INI
# ============================================================
ANGGOTA = [                          # tambah/hapus baris sesuai anggota kelompok (maksimal 3 orang)
    ("Muhammad Reza Rafael", "672023193"),
]
MATA_KULIAH = "Kuliah AI"
DOSEN = "Dr. Suryasatriya Trihandaru, M.Sc.nat"
INSTANSI = "Magister Sains Data · FSM · Universitas Kristen Satya Wacana"
TEKS_ANGGOTA = " · ".join(f"{n} ({nim})" for n, nim in ANGGOTA)

# Gaya tampilan (CSS). Warna dipilih agar nyaman di tema terang maupun gelap.
CSS = """
<style>
.banner {background: linear-gradient(135deg, #1f4e79 0%, #2b7a78 100%); color: #ffffff;
         padding: 1.4rem 1.7rem; border-radius: 16px; margin: 0 0 1.2rem 0;
         box-shadow: 0 4px 14px rgba(0, 0, 0, .18);}
.banner-judul {font-size: 2rem; font-weight: 700; line-height: 1.2;}
.banner-sub {opacity: .92; margin: .35rem 0 .8rem 0;}
.chip {display: inline-block; background: rgba(255, 255, 255, .18);
       border: 1px solid rgba(255, 255, 255, .35); padding: .2rem .75rem; border-radius: 999px;
       margin: 0 .5rem .4rem 0; font-size: .9rem;}
.banner-kecil {font-size: .8rem; opacity: .8;}
div[data-testid="stMetric"] {background: rgba(128, 128, 128, .08);
       border: 1px solid rgba(128, 128, 128, .25); border-radius: 12px; padding: .7rem 1rem;}
button[data-baseweb="tab"] {font-weight: 600;}
</style>
"""

# set_page_config harus menjadi perintah Streamlit pertama
st.set_page_config(
    page_title="ML Regresi, Klasifikasi & Clustering", page_icon="🤖", layout="wide",
    menu_items={"About": f"### Tes Akhir Semester · {MATA_KULIAH}\n{INSTANSI}\n\nDosen: {DOSEN}\n\n"
                         + "\n".join(f"- {n} ({nim})" for n, nim in ANGGOTA)},
)

from ml import (  # noqa: E402
    SUMBER, FEED_GEMPA, DATASET_SKLEARN, DATASET_UCI, MODEL_REGRESI, MODEL_KLASIFIKASI,
    muat_data, latih_dan_evaluasi, jalankan_clustering,
)
from interface import isi_tab1, isi_tab2, isi_tab3, isi_tab4  # noqa: E402
from explanatory_forML import bagian_penjelasan_hasil  # noqa: E402


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.header("⚙️ Pengaturan Model")
    st.caption("Atur parameter di bawah, lalu klik tombol Train.")

    jenis = st.radio("🎯 Pilih Jenis Tugas", ["Regresi", "Klasifikasi", "Clustering"])
    kunci = "Klasifikasi" if jenis == "Clustering" else jenis

    sumber = st.radio("🗂️ Sumber Dataset", SUMBER)
    if sumber == SUMBER[0]:
        nama_dataset = st.selectbox("📊 Pilih Dataset", DATASET_SKLEARN[kunci])
        id_uci = None
    elif sumber == SUMBER[1]:
        nama_dataset = st.selectbox("📊 Pilih Dataset UCI", list(DATASET_UCI[kunci]))
        id_uci = DATASET_UCI[kunci][nama_dataset]
    else:   # real-time: id_uci dipakai untuk membawa kode feed USGS
        nama_dataset = st.selectbox("🌋 Pilih Feed Gempa USGS", list(FEED_GEMPA))
        id_uci = FEED_GEMPA[nama_dataset]
        st.caption("ℹ️ Data real-time di-cache 5 menit. "
                   "Regresi: prediksi magnitudo. Klasifikasi: kategori magnitudo. "
                   "Clustering: zona seismik dari lokasi dan kedalaman.")

    if jenis == "Clustering":
        k = st.slider("🔢 Jumlah Cluster (k)", 2, 10, 3)
        standar = st.checkbox("📏 Standarisasi fitur", value=True,
                              help="Disarankan agar fitur berskala besar tidak mendominasi.")
        label_tombol = "🚀 Jalankan Clustering"
    else:
        nama_model = st.selectbox("🧠 Pilih Model",
                                  MODEL_REGRESI if jenis == "Regresi" else MODEL_KLASIFIKASI)
        test_size = st.slider("📐 Test Size", 0.10, 0.50, 0.20, 0.05,
                              help="Proporsi data yang dipakai untuk pengujian.")
        label_tombol = "🚀 Train Model"

    seed = int(st.number_input("🎲 Random State", 0, 9999, 42, 1))

    st.divider()
    tombol = st.button(label_tombol, type="primary", use_container_width=True)
    st.divider()
    st.caption("💡 Tips: coba berbagai kombinasi dataset & model!")
    st.divider()
    st.markdown("**👤 Dibuat oleh**")
    for n, nim in ANGGOTA:
        st.caption(f"{n} · {nim}")
    st.caption(f"{MATA_KULIAH} · {INSTANSI}")

# ============================================================
# HALAMAN UTAMA
# ============================================================
st.markdown(CSS, unsafe_allow_html=True)
chip = "".join(f'<span class="chip">👤 {escape(n)} · {escape(nim)}</span>' for n, nim in ANGGOTA)
st.markdown(
    '<div class="banner">'
    '<div class="banner-judul">🤖 Regresi, Klasifikasi &amp; Clustering</div>'
    '<div class="banner-sub">Aplikasi demo Machine Learning dengan dataset scikit-learn, '
    'UCI Repository, dan data gempa real-time</div>'
    f'<div>{chip}</div>'
    f'<div class="banner-kecil">{escape(MATA_KULIAH)} · {escape(DOSEN)} · {escape(INSTANSI)}</div>'
    '</div>',
    unsafe_allow_html=True,
)

# Jika tombol ditekan: muat data, latih, simpan hasil ke session_state
if tombol:
    try:
        X, y, kelas = muat_data(sumber, kunci, nama_dataset, id_uci)
    except Exception as e:
        st.error(f"❌ Gagal memuat dataset: {e}")
        st.info("Jika memakai dataset UCI atau real-time, pastikan ada koneksi internet. "
                "Coba dataset sklearn sebagai pembanding.")
    else:
        if jenis == "Clustering" and sumber == SUMBER[2]:
            X, y = X[["longitude", "latitude", "depth"]], None   # klaster zona seismik
        with st.spinner("⏳ Sedang memproses..."):
            if jenis == "Clustering":
                hasil_baru = jalankan_clustering(X, y, k, standar, seed)
            else:
                hasil_baru = latih_dan_evaluasi(X, y, kelas, jenis, nama_model, test_size, seed)
        hasil_baru["dataset"] = nama_dataset
        hasil_baru["sumber"] = sumber
        st.session_state["hasil"] = hasil_baru
        # Siapkan parameter eksperimen
if jenis == "Clustering":
    parameter = {
        "jumlah_cluster": int(k),
        "standarisasi": bool(standar),
        "random_state": int(seed)
    }
else:
    parameter = {
        "test_size": float(test_size),
        "random_state": int(seed)
    }

# Simpan riwayat ke MongoDB
db, err = ambil_db()

if db is not None:
    try:
        simpan_riwayat_eksperimen(
            db,
            hasil_baru,
            parameter
        )
        st.success("✅ Riwayat eksperimen berhasil disimpan ke MongoDB!")

    except Exception as e:
        st.warning(f"⚠️ Model berhasil dilatih, tetapi riwayat gagal disimpan: {e}")
else:
    st.warning(f"⚠️ Model berhasil dilatih, tetapi MongoDB tidak tersedia: {err}")

hasil = st.session_state.get("hasil")

if hasil is None:
    st.info("👈 Atur parameter di sidebar, lalu klik tombol 🚀 untuk memulai. "
            "Tab 🗄️ Database & Retrain dan 💬 Komentar bisa dipakai kapan saja.")
    kartu = [
        ("📈 Regresi", "Memprediksi nilai berupa angka.",
         "Linear, Ridge, Lasso, Decision Tree, Random Forest, Neural Network"),
        ("🧩 Klasifikasi", "Memprediksi kategori atau kelas.",
         "Logistic, KNN, Decision Tree, Random Forest, SVM, Neural Network"),
        ("🎨 Clustering", "Mengelompokkan data tanpa label.",
         "K-Means dengan Elbow, Silhouette, dan visualisasi PCA"),
    ]
    for kolom, (judul, isi, detail) in zip(st.columns(3), kartu):
        with kolom, st.container(border=True):
            st.markdown(f"#### {judul}")
            st.write(isi)
            st.caption(detail)
    with st.expander("📖 Cara memakai aplikasi"):
        st.markdown(
            "1. Pilih **jenis tugas** dan **sumber dataset** (sklearn, UCI, atau data gempa real-time) di sidebar.\n"
            "2. Pilih dataset dan model, lalu klik tombol 🚀.\n"
            "3. Lihat grafik di tab **Training & Visualisasi** dan angka evaluasi di tab **Evaluation Metrics**.\n"
            "4. Di tab **Database & Retrain**, tambahkan data Iris ke MongoDB lalu latih ulang model.\n"
            "5. Di tab **Komentar**, tulis komentar, lalu minta analisis AI.")
else:
    st.success(f"✅ Selesai diproses dalam {hasil['waktu']:.3f} detik!")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🎯 Task", hasil["jenis"])
    k2.metric("📊 Dataset", hasil["dataset"].split(" (")[0])
    k3.metric("🧠 Model", hasil["model"])
    k4.metric("🗂️ Sumber", hasil["sumber"].split(" (")[0])

    with st.expander("🔍 Lihat pratinjau dataset"):
        st.write(f"Jumlah sampel: **{hasil['X'].shape[0]}** | "
                 f"Jumlah fitur: **{hasil['X'].shape[1]}**")
        st.dataframe(hasil["X"].head(10))

st.divider()

# ============================================================
# SUSUNAN TAB
# ============================================================
tab1, tab2, tab3, tab4 = st.tabs(["📊 Training & Visualisasi", "📈 Evaluation Metrics",
                                  "🗄️ Database & Retrain", "💬 Komentar"])

with tab1:
    if hasil is None:
        st.info("Klik tombol 🚀 di sidebar terlebih dahulu.")
    else:
        isi_tab1(hasil)
        bagian_penjelasan_hasil(hasil, "tab1")     # penjelasan AI (semua jenis tugas)

with tab2:
    if hasil is None:
        st.info("Klik tombol 🚀 di sidebar terlebih dahulu.")
    else:
        isi_tab2(hasil)
        bagian_penjelasan_hasil(hasil, "tab2")     # penjelasan AI (semua jenis tugas)

with tab3:
    isi_tab3()

with tab4:
    isi_tab4()


st.divider()
st.caption(f"© 2026 · {TEKS_ANGGOTA} · {MATA_KULIAH} · {INSTANSI}")