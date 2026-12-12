# META·FS — Feature Selection Lab

Dashboard interaktif untuk membandingkan GA, SA, dan Hybrid GA–SA pada seleksi fitur dengan evaluator KNN (WDBC, SPECTF, Leukemia).

## Jalankan lokal
```
pip install -r requirements.txt
streamlit run app.py
```
Folder `results/` (hasil notebook) harus berada di samping `app.py`.

## Publikasi online (Streamlit Community Cloud)
1. Unggah `app.py`, `requirements.txt`, `.streamlit/config.toml`, `results/` (dan `assets/` bila ada) ke repositori GitHub.
2. Buka share.streamlit.io, pilih repositori, set file utama `app.py`, lalu Deploy.
3. Isi `AUTHOR_NAME` dan `COURSE_NAME` di bagian atas `app.py` agar tampil di footer.
