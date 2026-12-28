# Threads of Tradition

Website identifikasi 15 motif batik Indonesia untuk UAP Machine Learning.

Program Studi Informatika, Universitas Muhammadiyah Malang

## Fitur

- Unggah foto, gunakan kamera, atau pilih contoh dari katalog.
- Pilih Custom CNN, ResNet50, atau bandingkan keduanya.
- Hasil **Unknown** jika bukti visual atau skor klasifikasi kurang kuat.
- Lima prediksi teratas, confidence dan Grad-CAM hanya untuk prediksi yang diterima.
- Dashboard hasil evaluasi test, confusion matrix dan learning curves.
- Katalog 15 motif dari dataset serta statistik pembagian data.

## Menjalankan di Windows

Ekstrak seluruh ZIP ke folder baru, lalu buka folder `ThreadsOfTradition`. Gunakan Python 3.12 (64-bit) dan koneksi internet untuk instalasi awal. Klik dua kali `start_windows.bat` untuk setup dan menjalankan aplikasi, atau buka folder proyek di VS Code kemudian jalankan perintah ini di Terminal PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka alamat yang ditampilkan oleh Streamlit, biasanya http://localhost:8501. Tidak perlu melakukan training ulang. Model berjalan dengan CPU. Untuk memeriksa model setelah instalasi, jalankan `.\.venv\Scripts\python.exe check_models.py`.

## Demo singkat

1. Dari beranda, klik foto Merak pada bagian **Koleksi motif**. Halaman identifikasi otomatis memuat contohnya.
2. Pilih **Bandingkan keduanya** dan centang **Tampilkan Grad-CAM (XAI)**. Klik **Identifikasi motif**.
3. Bandingkan lima skor teratas dan peta Grad-CAM. Untuk mencoba kain sendiri, pilih **Unggah foto** atau **Kamera** dan izinkan akses kamera bila diminta.
4. Buka **Evaluasi model** untuk membaca hasil eksperimen pada data uji.

Gambar katalog berasal dari cuplikan `artifacts/sample_images.png`. Gunakan untuk demonstrasi saja. Ilustrasi pembatik dan dekorasi galeri dibuat dengan bantuan AI dan hanya digunakan untuk tampilan web.

## Cara kerja Unknown

Kedua model tetap memiliki 15 keluaran. Softmax hanya membandingkan 15 kelas tersebut. Foto yang tidak memuat batik bisa memperoleh skor tinggi. Aplikasi kini dapat menolak tebakan tanpa melatih ulang model.

1. Saat pertama digunakan, ResNet50 menghitung vektor ciri 2.048 dimensi untuk satu gambar per kelas dari `assets/contoh/0.png` hingga `14.png`. Aplikasi menyimpan acuan ini di memori selama sesi server. Tahap awal ini juga diperlukan saat memilih Custom CNN.
2. Aplikasi menghitung kemiripan cosine antara ciri foto masukan dan setiap contoh. Masing-masing model tetap memilih kandidat motifnya sendiri.
3. Aplikasi menampilkan **Unknown** jika kemiripan dengan contoh kandidat kurang dari 0,45, jika contoh lain lebih mirip dengan selisih di atas 0,20, atau jika skor softmax kandidat di bawah 60% untuk ResNet50 atau 50% untuk CNN. Nilai cosine bukan probabilitas.
4. Ketika hasilnya Unknown, aplikasi menyembunyikan daftar prediksi dan Grad-CAM. Coba arahkan kamera lebih dekat ke kain. Dua model dapat menghasilkan keputusan berbeda.

Ambang di `batik_core.py` merupakan nilai awal untuk demo. Satu contoh per motif belum mencakup semua variasi. Batik yang sah bisa ditolak dan pola di luar kelas bisa lolos. Metrik pada halaman Evaluasi tetap berasal dari eksperimen asli 15 kelas sebelum penyaringan. Untuk mengukur performa Unknown, kalibrasikan ambang dengan data validasi terpisah, lalu uji dengan foto baru berisi motif dikenal, motif lain dan objek nonbatik. Jangan menghitung contoh katalog sebagai uji independen.

## Memperbarui versi galeri lama

Jika memakai ZIP pembaruan kecil, hentikan Streamlit dengan Ctrl+C. Cadangkan berkas yang pernah diedit sendiri. Ekstrak isinya langsung ke folder proyek yang berisi `app.py`, gabungkan subfolder dan timpa berkas bernama sama, lalu jalankan ulang `start_windows.bat`. Pertahankan semua isi lain di `assets`, termasuk `contoh`, serta folder `artifacts` dan lingkungan Python yang sudah ada. Jika folder proyek lama sudah memakai .venv, biarkan nama foldernya agar jalur Python tetap berfungsi.

## Struktur

```
ThreadsOfTradition/
  app.py
  art_direction.py
  assets/
    fonts/
    gallery.css
    kawung.svg
    mark.png
    contoh/
    ...
  batik_core.py
  requirements.txt
  start_windows.bat
  check_models.py
  .streamlit/config.toml
  artifacts/
    cnn.keras
    resnet50.keras
    comparison.csv
    class_names.json
    class_mapping.json
    dataset_summary.json
    ...
```

Folder `artifacts` adalah keluaran asli dari eksperimen. Jika folder hilang, ekstrak `Batik15_artifacts.zip` dan tempatkan folder artifacts di samping app.py.

Versi TensorFlow 2.22.0 dan Keras 3.15.1 mengikuti dataset_summary.json hasil training. Jika mengalami kesulitan instalasi, pastikan interpreter Python 3.12 dan periksa dukungan paket untuk platform Windows.

## Eksperimen

- Dataset: [Indonesia Motif Batik Dataset](https://www.kaggle.com/datasets/ravyardiankusuma/indonesia-motif-batik-dataset).
- 15 kelas, 500 citra per kelas dengan total 7.500 citra.
- Train 6.000, validation 750, test 750.
- Proyek tidak menyertakan seluruh dataset foto mentah. Model menyimpan preprocessing internal, jadi input RGB piksel 0–255 berukuran 224 × 224.
- Model yang direkomendasikan dipilih menurut macro F1 validation. Metrik aktual dibaca dari artifacts saat aplikasi berjalan.
- Confidence adalah probabilitas softmax dalam 15 kelas. Grad-CAM membantu interpretasi kontribusi visual, tanpa menjamin hasil benar.

## Tipografi dan tampilan

Halaman memakai Newsreader untuk judul, Source Sans 3 untuk teks dan lambang yang terinspirasi motif Kawung. Kedua font disertakan secara lokal beserta lisensi SIL Open Font License di `assets/fonts`. Sertakan seluruh folder `assets` dan konfigurasi `.streamlit/config.toml` ketika memindahkan aplikasi.

## Deployment

Setelah aplikasi berjalan lokal, unggah isi folder ThreadsOfTradition ke GitHub (sertakan assets, .streamlit dan artifacts, lalu abaikan .venv). Pada Streamlit Community Cloud pilih repo dan main file `app.py`, serta Python 3.12 yang kompatibel. Model dan artefak disimpan lokal, sehingga tidak perlu unduh bobot selama inference.
