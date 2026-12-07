# 🤖 Regresi, Klasifikasi & Clustering — Aplikasi Machine Learning dengan Streamlit

Aplikasi web interaktif untuk mencoba **regresi**, **klasifikasi**, dan **clustering** pada dataset scikit-learn, UCI Repository, dan data gempa real-time USGS. Aplikasi ini juga memuat **penyimpanan data dan komentar di MongoDB**, **retraining model**, serta **analisis komentar dengan LLM (Groq)**.

> Dibuat untuk tugas akhir mata kuliah *Kuliah AI* (Magister Sains Data, FSM, Universitas Kristen Satya Wacana).

- **Streamlit online:** `[https://rezakecap.streamlit.app/]`
- **Pembuat:** `[Muhammad Reza Rafael]` · `[672023193]`

---

## ✨ Fitur

| Tab | Isi |
|---|---|
| 📊 **Training & Visualisasi** | Hasil training dan grafik: *Actual vs Predicted* (regresi), *Confusion Matrix* (klasifikasi), sebaran cluster PCA 2D (clustering), kurva loss untuk model neural network, dan peta sebaran gempa per cluster. |
| 📈 **Evaluation Metrics** | Regresi: MAE, MSE, RMSE, R². Klasifikasi: Accuracy, Precision, Recall, F1, dan `classification_report`. Clustering: Inertia, Silhouette, Davies-Bouldin, ARI, kurva Elbow dan Silhouette, serta ringkasan tiap cluster. |
| 🗄️ **Database & Retrain** | CRUD data Iris di MongoDB (tambah, lihat, hapus berdasarkan `_id`) lalu **retrain Random Forest** dengan menggabungkan 150 sampel Iris sklearn dan data MongoDB. |
| 💬 **Komentar** | Komentar publik disimpan dan ditampilkan dari MongoDB, lengkap dengan **analisis AI (Groq)**: ringkasan, sentimen (positif/netral/negatif), dan topik utama. |

**Pilihan di sidebar**

- **Jenis tugas:** Regresi · Klasifikasi · Clustering (K-Means)
- **Sumber dataset:**
  - *Sklearn (Toy)* — Regresi: Diabetes, Linnerud · Klasifikasi/Clustering: Iris, Wine, Breast Cancer, Digits
  - *UCI Repository* (via `ucimlrepo`) — Regresi: Auto MPG, Abalone, Real Estate Valuation, Wine Quality · Klasifikasi/Clustering: Iris, Wine, Breast Cancer Wisconsin, Wine Quality, Heart Disease
  - *Real-time (USGS Gempa)* — feed M2.5+ 7 hari, M4.5+ 30 hari, atau semua gempa 24 jam terakhir
- **Model regresi:** Linear, Ridge, Lasso, Decision Tree, Random Forest, Neural Network (MLP)
- **Model klasifikasi:** Logistic Regression, KNN, Decision Tree, Random Forest, SVM, Neural Network (MLP)
- **Parameter:** test size, random state, jumlah cluster *k* (2–10), standarisasi fitur

---

## 🗂️ Struktur Proyek

```
Streamlit_Project1/
├── app.py              # titik masuk: konfigurasi halaman, sidebar, alur training, susunan tab
├── ml.py               # dataset (sklearn/UCI/USGS), pembuatan model, evaluasi, K-Means, retrain
├── interface.py        # isi tiap tab (grafik, tabel, form)
├── llm.py              # integrasi Groq: ringkasan dan sentimen komentar
├── db/
│   ├── __init__.py     # file kosong (menandai folder sebagai paket Python)
│   └── database.py     # koneksi dan operasi MongoDB
├── .streamlit/
│   └── secrets.toml    # kredensial LOKAL — tidak ada di file public karena berisi (secret key mongoDB dan API groq)
├── requirements.txt    # daftar pustaka
├── .gitignore
├── LICENSE
└── README.md
```

---

## 📦 Kebutuhan Sistem dan Pustaka

- **Python 3.12** (versi yang dipakai saat pengembangan dan di Streamlit Cloud)
- Koneksi internet (untuk dataset UCI, data gempa USGS, MongoDB Atlas, dan Groq)
- Akun **MongoDB Atlas** dan **Groq** *(opsional — tanpa keduanya, tab Training dan Evaluation tetap berfungsi penuh)*

| Pustaka | Fungsi |
|---|---|
| `streamlit` | antarmuka web |
| `pandas`, `numpy` | pengolahan data |
| `scikit-learn` | model ML, clustering, PCA, dataset toy |
| `matplotlib`, `seaborn` | visualisasi |
| `ucimlrepo` | mengunduh dataset UCI |
| `pymongo`, `dnspython` | koneksi MongoDB (`dnspython` untuk URI `mongodb+srv://`) |
| `requests` | memanggil API Groq |

Isi `requirements.txt`:

```text
streamlit
pandas
numpy
scikit-learn
matplotlib
seaborn
ucimlrepo
pymongo
dnspython
requests
```

> Versi tidak dikunci. Contoh versi yang terpasang saat pengembangan: Streamlit 1.66, pandas 3.1, numpy 2.5, scikit-learn 1.9.

---

## 🚀 Menjalankan di Komputer Lokal

### 1. Ambil kode

```bash
git clone https://github.com/<username>/<nama-repo>.git
cd <nama-repo>
```

### 2. Buat dan aktifkan virtual environment

**Windows (PowerShell)**

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Jika muncul pesan *running scripts is disabled*, jalankan sekali:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

Pastikan prompt diawali `(venv)` sebelum lanjut.

### 3. Pasang pustaka

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Opsional) Isi kredensial

Buat file `.streamlit/secrets.toml` (lihat bagian *Konfigurasi*). Lewati langkah ini jika hanya ingin mencoba tab Training dan Evaluation.

### 5. Jalankan aplikasi

```bash
streamlit run app.py
```

Aplikasi terbuka otomatis di **http://localhost:8501**. Hentikan dengan `Ctrl+C`.

> Selalu jalankan perintah dari **folder repo** (tempat `app.py` berada) dan dengan virtual environment aktif.

---

## ⚙️ Konfigurasi (`.streamlit/secrets.toml`)

```toml
# MongoDB Atlas (tab Database & Retrain dan tab Komentar)
MONGODB_URI = "mongodb+srv://USER:PASSWORD@cluster.xxxxx.mongodb.net/?retryWrites=true&w=majority"

# Groq (analisis komentar dengan AI)
GROQ_API_KEY = "gsk_..."

# Opsional: paksa model tertentu. Jika kosong, dipakai openai/gpt-oss-120b
# GROQ_MODEL = "openai/gpt-oss-120b"
```

Nilai harus memakai tanda kutip dua. Jika sebuah kunci tidak diisi, fitur terkait menampilkan petunjuk dan aplikasi tidak error.

### MongoDB Atlas

1. Buat *organization → project → cluster* (tier gratis cukup).
2. Buat *Database User* lalu catat passwordnya (sebaiknya huruf dan angka saja agar tidak perlu *URL-encode*).
3. Di **Network Access**, tambahkan IP `0.0.0.0/0` agar Streamlit Cloud dapat terhubung.
4. Di **Connect → Drivers → Python**, salin *connection string* dan ganti `<db_password>`.
5. Database `test_db` dan collection `iris_db` serta `komentar` **dibuat otomatis** saat dokumen pertama disimpan; tidak perlu dibuat manual.

### Groq

Buat API key di <https://console.groq.com> (menu *API Keys*). Daftar model terbaru ada di <https://console.groq.com/docs/models>. Jika model yang diminta sudah tidak tersedia (error 404), aplikasi otomatis mencari model pengganti; Anda juga dapat mengisi `GROQ_MODEL` secara manual.

---

## ☁️ Deploy ke Streamlit Community Cloud

1. Pastikan `app.py`, `ml.py`, `interface.py`, `llm.py`, `db/` (termasuk `__init__.py`), dan `requirements.txt` sudah di-*push* ke GitHub.
2. Buka <https://share.streamlit.io> → **Create app** → **Deploy a public app from GitHub**.
3. Isi *Repository*, *Branch* (`main`), dan *Main file path* (`app.py`).
4. Buka **Advanced settings**: pilih **Python 3.12** dan tempel isi `secrets.toml` pada kotak **Secrets** (hapus teks contoh bawaannya).
5. Klik **Deploy**. Deploy pertama biasanya beberapa menit; setiap `git push` berikutnya memperbarui aplikasi otomatis.
6. Mengubah Secrets? Buka **Manage app → Settings → Secrets**, simpan, tunggu sekitar satu menit, lalu **Reboot app**.

---

## 🧭 Cara Memakai Aplikasi

1. Di sidebar, pilih **jenis tugas**, **sumber dataset**, dataset, dan model (atau jumlah cluster untuk clustering).
2. Klik **🚀 Train Model** atau **🚀 Jalankan Clustering**.
3. Lihat grafik di tab *Training & Visualisasi* dan angka evaluasi di tab *Evaluation Metrics*.
4. Tab *Database & Retrain*: isi form data Iris → **Simpan ke MongoDB** → **Retrain Sekarang**, lalu bandingkan akurasinya.
5. Tab *Komentar*: tulis komentar (maksimal 500 karakter), lalu klik **Analisis Komentar dengan AI** untuk ringkasan dan sentimen.

---

## 🔒 Keamanan dan Privasi

- **Jangan pernah meng-commit `.streamlit/secrets.toml`.** Pastikan baris `.streamlit/secrets.toml` ada di `.gitignore`, dan cek dengan `git status` sebelum `git add`. Jika password atau API key sempat ter-*push*, ganti keduanya segera (menghapus file di commit berikutnya tidak cukup karena tetap ada di riwayat Git).
- Kode di repo ini aman dibagikan: tidak berisi kredensial, hanya membaca dari `st.secrets`.
- Sebaiknya buat user MongoDB khusus dengan peran **readWrite** pada `test_db`, bukan `atlasAdmin`.
- Aplikasi publik berarti **siapa pun dapat menambah dan menghapus data Iris serta menulis komentar**. Cocok untuk demo, tetapi tambahkan autentikasi jika dipakai lebih serius.
- Isi komentar yang dianalisis dikirim ke layanan pihak ketiga (Groq). Nama penulis tidak ikut dikirim, tetapi jangan menulis data pribadi di kolom komentar.
- Hasil analisis AI dapat keliru; anggap sebagai gambaran umum.

---

## 🛠️ Pemecahan Masalah

| Gejala | Penyebab dan solusi |
|---|---|
| `ModuleNotFoundError: No module named 'streamlit'` | Virtual environment belum aktif atau pustaka belum terpasang. Aktifkan venv, lalu `pip install -r requirements.txt`. |
| `'streamlit' is not recognized` | Jalankan dengan `python -m streamlit run app.py`. |
| `No module named 'ml'` / `'interface'` / `'db'` | Perintah dijalankan dari folder yang salah. Pindah ke folder repo dan pastikan `db/__init__.py` ada. |
| Tab Database/Komentar: "Gagal terhubung ke MongoDB" | Periksa `MONGODB_URI` (password asli, bukan `<db_password>`), **Network Access `0.0.0.0/0`**, dan tanda kutip di `secrets.toml`. Di Streamlit Cloud, isi juga kotak Secrets lalu reboot. |
| Analisis AI: error 401 | `GROQ_API_KEY` salah atau belum diisi. |
| Analisis AI: error 429 | Batas penggunaan Groq tercapai; tunggu beberapa saat. |
| Analisis AI: error 404 / model tidak ada | Model dihentikan Groq. Isi `GROQ_MODEL` dengan nama model terbaru. |
| Dataset UCI: "not available for import" | Tidak semua dataset UCI bisa diimpor lewat `ucimlrepo`. Pilih dataset lain dari daftar di sidebar. |
| Dataset UCI / USGS gagal dimuat | Periksa koneksi internet, lalu klik tombol training lagi. |
| `Port 8501 is already in use` | Jalankan `streamlit run app.py --server.port 8502`. |
| Layar loading tak kunjung selesai di Streamlit Cloud | Segarkan halaman (`Ctrl+F5`), lalu **Manage app → Reboot app**. Jika masih macet, tambahkan `pyarrow<25` ke `requirements.txt` (workaround yang dilaporkan di forum Streamlit untuk crash pyarrow di Community Cloud). |

---

## 📚 Sumber Data

- scikit-learn toy datasets — <https://scikit-learn.org/stable/datasets/toy_dataset.html>
- UCI Machine Learning Repository — <https://archive.ics.uci.edu> (diakses lewat paket `ucimlrepo`)
- USGS Earthquake Hazards Program, feed GeoJSON — <https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php>

## 📄 Lisensi

Lihat berkas [LICENSE](LICENSE).
