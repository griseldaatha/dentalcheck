# DentalCheck: Deteksi Masalah Kesehatan Gigi

Proyek UAS Kecerdasan Buatan untuk mendeteksi **gigi berlubang**, **karang gigi**, dan **sariawan** dari foto.

## Dataset & Notebook
- Dataset: DelntalCheck (Roboflow Universe, 3 kelas) - https://universe.roboflow.com/berlins-workspace-gdj6y/delntalcheck/dataset/1
- Notebook Colab: https://colab.research.google.com/drive/18E06e48kpbmevTjtoEy1lFl4lrCsxyBM

## Cara Menjalankan
1. Pastikan file `best.pt` ada di folder `model/`.
2. Install library:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan web:
   ```bash
   python app.py
   ```
4. Buka `http://127.0.0.1:8000` di browser.
