"""Penjelasan hasil model dengan bantuan LLM Groq.

Dipanggil dari interface.py setelah visualisasi / metrik tampil:
    from penjelasan import bagian_penjelasan_hasil
    bagian_penjelasan_hasil(hasil, "tab1")

Yang dikirim ke Groq hanya RINGKASAN ANGKA (metrik, confusion matrix, statistik singkat),
bukan data mentah.
"""
import hashlib
import json
import time

import numpy as np
import streamlit as st
from sklearn.metrics import confusion_matrix

from llm import jelaskan_hasil, kunci_groq, model_groq

JEDA_DETIK = 10        # jarak minimal antar permintaan (mencegah klik beruntun)
BATAS_FITUR = 8        # maksimal fitur yang diringkas (dataset UCI bisa punya puluhan fitur)
BATAS_KELAS = 10       # confusion matrix tidak dikirim jika kelas lebih banyak dari ini


def _bulat(x, n=4):
    try:
        return round(float(x), n)
    except (TypeError, ValueError):
        return None


def _ke_python(o):
    """Mengubah tipe numpy menjadi tipe Python biasa saat json.dumps."""
    return o.item() if hasattr(o, "item") else str(o)


def ringkas_hasil(hasil):
    """Membuat ringkasan angka dari `hasil` (dict yang disimpan di session_state)."""
    jenis = hasil["jenis"]
    X = hasil["X"]
    out = {
        "jenis_tugas": jenis,
        "model": str(hasil.get("model", "")),
        "dataset": str(hasil.get("dataset", "")),
        "sumber": str(hasil.get("sumber", "")),
        "jumlah_sampel": int(X.shape[0]),
        "jumlah_fitur": int(X.shape[1]),
        "fitur": [str(c) for c in list(X.columns)[:BATAS_FITUR]],
        "metrik": {str(k): _bulat(v) for k, v in (hasil.get("metrics") or {}).items()},
    }

    konteks = f"{out['dataset']} {out['sumber']}".lower()
    if "gempa" in konteks or "usgs" in konteks:
        out["konteks"] = ("Data gempa bumi real-time dari USGS. Regresi memprediksi magnitudo, "
                          "klasifikasi memprediksi kategori magnitudo, clustering mengelompokkan "
                          "zona seismik dari longitude, latitude, dan kedalaman.")

    if jenis == "Regresi":
        y_t = np.asarray(hasil["y_test"], dtype=float)
        y_p = np.asarray(hasil["y_pred"], dtype=float)
        sisa = y_p - y_t
        n10 = max(1, len(y_t) // 10)
        urut = np.argsort(y_t)
        rendah, tinggi = urut[:n10], urut[-n10:]
        out["data_latih"] = int(hasil["n_train"])
        out["data_uji"] = int(hasil["n_test"])
        out["target_uji"] = {"min": _bulat(y_t.min()), "maks": _bulat(y_t.max()),
                             "rata2": _bulat(y_t.mean()), "simpangan_baku": _bulat(y_t.std())}
        out["pembanding_sederhana"] = ("Menebak rata-rata target selalu memberi R2 sekitar 0 dan "
                                       "RMSE sekitar simpangan baku target uji.")
        out["galat"] = {"bias_rata2_prediksi_minus_aktual": _bulat(sisa.mean()),
                        "galat_absolut_maks": _bulat(np.abs(sisa).max())}
        out["nilai_ekstrem_10persen"] = {
            "rata2_aktual_terendah": _bulat(y_t[rendah].mean()),
            "rata2_prediksi_pada_terendah": _bulat(y_p[rendah].mean()),
            "rata2_aktual_tertinggi": _bulat(y_t[tinggi].mean()),
            "rata2_prediksi_pada_tertinggi": _bulat(y_p[tinggi].mean()),
        }

    elif jenis == "Klasifikasi":
        kelas = [str(k) for k in hasil["kelas"]]
        out["data_latih"] = int(hasil["n_train"])
        out["data_uji"] = int(hasil["n_test"])
        out["kelas"] = kelas
        if len(kelas) <= BATAS_KELAS:
            cm = confusion_matrix(hasil["y_test"], hasil["y_pred"],
                                  labels=list(range(len(kelas))))
            out["confusion_matrix_baris_aktual_kolom_prediksi"] = cm.tolist()
            total = cm.sum()
            if total:
                out["pembanding_sederhana_akurasi_kelas_mayoritas"] = _bulat(
                    cm.sum(axis=1).max() / total)
        lap = {}
        for nama, v in (hasil.get("report_dict") or {}).items():
            if isinstance(v, dict):
                lap[str(nama)] = {str(m): _bulat(x, 3) for m, x in v.items()}
            else:
                lap[str(nama)] = _bulat(v, 3)
        out["laporan_klasifikasi"] = dict(list(lap.items())[:BATAS_KELAS + 3])

    else:   # Clustering
        out["jumlah_cluster"] = int(hasil["k"])
        out["variansi_pca_2_komponen"] = _bulat(hasil["var_pca"])
        df = X.copy()
        df["cluster"] = hasil["label"]
        ringkas = df.groupby("cluster").mean().round(3)
        ringkas.insert(0, "jumlah", df["cluster"].value_counts().sort_index())
        out["rata2_fitur_per_cluster"] = ringkas.iloc[:, :BATAS_FITUR + 1].to_dict("index")
        if hasil.get("ks") is not None and hasil.get("sil") is not None:
            out["silhouette_per_k"] = {int(k): _bulat(s, 3)
                                       for k, s in zip(hasil["ks"], hasil["sil"])}

    kurva = hasil.get("loss_curve")
    if kurva:
        out["kurva_loss_neural_network"] = {"loss_awal": _bulat(kurva[0]),
                                            "loss_akhir": _bulat(kurva[-1]),
                                            "jumlah_iterasi": len(kurva)}
    return out


def _tampilkan(ai):
    st.markdown("#### 📝 Ringkasan")
    with st.container(border=True):
        st.text(ai["ringkasan"])          # st.text: keluaran LLM tidak dirender sebagai markdown
    for judul, kunci in (("🔍 Cara membaca hasil", "interpretasi"),
                         ("⚠️ Keterbatasan", "keterbatasan"),
                         ("💡 Saran langkah berikutnya", "saran")):
        butir = ai.get(kunci) or []
        if butir:
            st.markdown(f"#### {judul}")
            st.text("\n".join(f"• {b}" for b in butir))
    st.caption(f"Model: {ai['model']} • hasil di-cache 10 menit • Penjelasan AI bisa keliru, "
               "cocokkan dengan angka di tab Evaluation Metrics.")


def bagian_penjelasan_hasil(hasil, id_tab):
    """Tombol + tampilan penjelasan AI. `id_tab` membedakan tombol di tiap tab."""
    st.divider()
    st.markdown("### 🤖 Penjelasan Hasil dengan AI (Groq)")
    if not kunci_groq():
        st.info("Fitur ini butuh API key Groq. Isi `GROQ_API_KEY = \"gsk_...\"` di "
                "`.streamlit/secrets.toml` (lokal) dan di Secrets Streamlit Cloud.")
        return

    try:
        teks = json.dumps(ringkas_hasil(hasil), ensure_ascii=False, default=_ke_python)
    except Exception as e:
        st.error(f"❌ Gagal meringkas hasil: {e}")
        return
    tanda = hashlib.md5(teks.encode("utf-8")).hexdigest()      # berubah jika hasil training berubah

    st.caption("Hanya ringkasan angka hasil model (metrik, confusion matrix, statistik singkat) "
               "yang dikirim ke Groq, bukan data mentah.")
    if st.button("✨ Jelaskan Hasil dengan AI", key=f"btn_penjelasan_{id_tab}"):
        sekarang = time.time()
        if sekarang - st.session_state.get("ai_hasil_terakhir", 0) < JEDA_DETIK:
            st.warning("⏳ Tunggu beberapa detik sebelum meminta penjelasan lagi.")
        else:
            st.session_state["ai_hasil_terakhir"] = sekarang
            try:
                with st.spinner("🤖 AI sedang membaca hasil model..."):
                    ai = jelaskan_hasil(teks, model_groq())
                st.session_state["penjelasan_ai"] = {"tanda": tanda, "ai": ai}
            except Exception as e:
                st.error(f"❌ Penjelasan gagal: {e}")

    tersimpan = st.session_state.get("penjelasan_ai")
    if tersimpan and tersimpan["tanda"] == tanda:      # tampilkan hanya jika cocok dengan hasil saat ini
        _tampilkan(tersimpan["ai"])