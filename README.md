# Aplikasi Prediksi Kategori Obesitas (Streamlit)

Aplikasi ini dibuat berdasarkan pipeline Random Forest dari notebook `obesity_level.ipynb`,
dengan fitur input: Gender, Age, Height, Weight, family_history_with_overweight, FAVC, FCVC,
NCP, CAEC, SMOKE, CH2O, SCC, FAF, TUE, CALC, MTRANS — memprediksi kategori berat badan
(Insufficient Weight, Normal Weight, Overweight I/II, Obesity Type I/II/III).

## Isi Folder
- `app.py` — aplikasi Streamlit utama (tema gelap/hitam).
- `obesity_level.csv` — dataset yang dipakai untuk melatih model.
- `requirements.txt` — daftar library yang dibutuhkan.
- `.streamlit/config.toml` — konfigurasi tema gelap bawaan Streamlit.

## Cara Menjalankan

1. **Buat virtual environment (opsional tapi disarankan):**
   ```bash
   python -m venv venv
   source venv/bin/activate      # Windows: venv\Scripts\activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan aplikasi** (pastikan folder ini jadi working directory, karena `app.py`
   membaca `obesity_level.csv` dari folder yang sama):
   ```bash
   streamlit run app.py
   ```

4. Browser akan otomatis terbuka di `http://localhost:8501`.

## Catatan
- Model dilatih otomatis saat aplikasi pertama kali dijalankan (di-cache dengan
  `st.cache_resource`, jadi tidak dilatih ulang setiap kali kamu mengubah input —
  hanya dilatih ulang jika kode di-restart/`app.py` diubah).
- Ada 3 halaman: **Prediksi** (form input + hasil), **Eksplorasi Data** (grafik distribusi
  dataset), dan **Tentang Model** (akurasi, feature importance, confusion matrix,
  classification report).
- Jika ingin mengganti dataset, cukup timpa file `obesity_level.csv` dengan format kolom
  yang sama.
