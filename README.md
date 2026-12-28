# Threads of Tradition

**Klasifikasi 15 Motif Batik Indonesia Menggunakan Custom CNN dan ResNet50**

Proyek Ujian Akhir Praktikum (UAP) Machine Learning  
Program Studi Informatika — Universitas Muhammadiyah Malang

Maharani Adellia Putri
(202510370110228)

[Repository GitHub](https://github.com/mhraniadellia/ThreadsOf-Tradition)

## 1. Deskripsi Proyek

Threads of Tradition merupakan aplikasi berbasis web untuk mengenali motif batik Indonesia dari citra kain. Beberapa motif batik memiliki persamaan dalam bentuk, warna, dan susunan ornamen sehingga cukup sulit dibedakan dari foto, terutama apabila pengguna belum mengenal karakteristik setiap motif.

Aplikasi ini memanfaatkan deep learning untuk mengklasifikasikan 15 jenis motif batik. Dua model, Custom Convolutional Neural Network (CNN) dan ResNet50, dilatih dan dibandingkan pada dataset yang sama. Model yang direkomendasikan dipilih berdasarkan F1-score makro pada data validasi, sedangkan hasil akhirnya diukur menggunakan data uji yang terpisah.

### Tujuan

- Membangun sistem identifikasi 15 motif batik dari gambar.
- Membandingkan performa Custom CNN dan ResNet50.
- Menilai hasil klasifikasi menggunakan accuracy, precision, recall, F1-score, serta confusion matrix.
- Mengimplementasikan model dalam aplikasi Streamlit dengan fitur unggah gambar, kamera, katalog, dan Grad-CAM.

## 2. Dataset dan Alur Penelitian

Dataset yang digunakan adalah [Indonesia Motif Batik Dataset](https://www.kaggle.com/datasets/ravyardiankusuma/indonesia-motif-batik-dataset) dari Kaggle. Berdasarkan metadata eksperimen, sebanyak 111.685 file diperiksa, 160 duplikat teridentifikasi, dan 5 citra unik dengan konflik label dikeluarkan. Dari kandidat yang dapat digunakan, dipilih 15 kelas dengan 500 citra pada setiap kelas sehingga total data eksperimen adalah 7.500 citra.

| Keterangan | Jumlah |
|---|---:|
| Jumlah kelas | 15 |
| Citra per kelas | 500 |
| Total data eksperimen | 7.500 |
| Data training (80%) | 6.000 |
| Data validasi (10%) | 750 |
| Data pengujian (10%) | 750 |

Kelas yang dikenali: Bali Barong, Bali Merak, Jakarta Ondel-ondel, Jakarta Tumpal, Jawa Barat Megamendung, Jawa Tengah Jlamprang, Kembang Sepatu, Kemukus, Naga, Parang Kusumo, Sido Luhur, Truntum, Lampung Bledheg, Lampung Gajah, dan Yogyakarta Kawung.

![Contoh citra dari 15 kelas batik](artifacts/sample_images.png)

### Tahapan penelitian

```mermaid
flowchart TD
    A[Pengumpulan dataset] --> B[Validasi citra dan penyaringan duplikat]
    B --> C[Sampling 15 kelas: 7.500 citra]
    C --> D[Pembagian train, validation, dan test]
    D --> E[Preprocessing: RGB 224 x 224 piksel]
    E --> F[Training Custom CNN]
    E --> G[Training ResNet50]
    F --> H[Seleksi model berdasarkan F1 makro validasi]
    G --> H
    H --> I[Evaluasi kedua model pada test set]
    I --> J[Implementasi model pada website Streamlit]
```

Data training digunakan untuk mempelajari ciri motif, data validasi digunakan untuk memantau pelatihan dan memilih model, sedangkan data test digunakan untuk mengukur performa akhir. Gambar masukan dikonversi menjadi RGB berukuran 224 × 224 piksel dengan rentang nilai piksel 0–255 karena model sudah menyimpan preprocessing internal.

> Jumlah dan pembagian data bersumber dari `artifacts/dataset_summary.json`. Angka tersebut merupakan data eksperimen, bukan jumlah file mentah yang disertakan dalam repository.

## 3. Instalasi dan Menjalankan Aplikasi

### Prasyarat

- Python 3.12 (64-bit)
- Git
- VS Code atau terminal
- Koneksi internet untuk instalasi dependensi

### Menjalankan secara lokal (Windows)

Clone repository:

```powershell
git clone https://github.com/mhraniadellia/ThreadsOf-Tradition.git
cd ThreadsOf-Tradition
```

Buat virtual environment dan instal dependensi:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install "altair>=5,<6"
```

Periksa kelengkapan model:

```powershell
.\.venv\Scripts\python.exe check_models.py
```

Jalankan aplikasi:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Buka [http://localhost:8501](http://localhost:8501) pada browser. Model sudah dilatih dan tersedia di folder `artifacts`, sehingga tidak perlu melakukan training ulang untuk menjalankan aplikasi. Alternatifnya, jalankan `start_windows.bat` pada Windows.

## 4. Model Deep Learning

| Model | Penjelasan | Peran dalam eksperimen |
|---|---|---|
| Custom CNN | Model konvolusional yang mempelajari pola, bentuk, dan tekstur motif langsung dari data latih. | Baseline untuk pembanding |
| ResNet50 | Model residual menggunakan bobot pralatih ImageNet dengan lapisan klasifikasi yang disesuaikan untuk 15 motif batik. | Transfer learning |

### Konfigurasi eksperimen

| Konfigurasi | Nilai |
|---|---|
| Ukuran input | 224 × 224 piksel RGB |
| Jumlah kelas | 15 |
| Epoch maksimum | 20 |
| Batch size | 32 |
| Learning rate awal | 0,001 |
| Random seed | 42 |

Konfigurasi diambil dari metadata pelatihan. Kedua model dievaluasi pada 750 citra uji yang sama.

## 5. Hasil dan Analisis

### Perbandingan performa model

| Metrik | Custom CNN | ResNet50 |
|---|---:|---:|
| Accuracy (test) | 86,67% | **98,27%** |
| Precision makro (test) | 87,17% | **98,26%** |
| Recall makro (test) | 86,67% | **98,27%** |
| F1-score makro (test) | 86,22% | **98,25%** |
| F1-score makro (validation) | 85,98% | **98,53%** |
| Prediksi benar (test) | 650/750 | **737/750** |
| Epoch dijalankan | 20 | 13 |
| Epoch terbaik | 19 | 9 |
| Jumlah parameter | **393.711** | 23.618.459 |
| Ukuran model | **4,82 MB** | 95,40 MB |
| Waktu training | 10,78 menit | **7,63 menit** |

![Grafik perbandingan model](artifacts/model_comparison.png)

**Analisis:** ResNet50 memperoleh performa yang lebih baik daripada Custom CNN pada keempat metrik utama data uji. Selisih akurasi kedua model mencapai 11,60 poin persentase, sedangkan selisih F1-score makro mencapai 12,03 poin persentase. ResNet50 juga memiliki F1-score makro validasi tertinggi (98,53%), sehingga dipilih sebagai model rekomendasi.

Custom CNN tetap memiliki keunggulan dari sisi ukuran model dan jumlah parameter yang lebih rendah, sehingga dapat menjadi alternatif apabila keterbatasan penyimpanan menjadi pertimbangan. Waktu training yang tercatat hanya menggambarkan eksperimen ini dan tidak selalu sama pada perangkat lain.

### Learning curves

<details>
<summary>Custom CNN dan ResNet50</summary>

**Custom CNN**

![Learning curves Custom CNN](artifacts/cnn_learning_curves.png)

**ResNet50**

![Learning curves ResNet50](artifacts/resnet50_learning_curves.png)

Kurva accuracy dan loss pada data training dan validasi membantu mengamati perkembangan pembelajaran model.

</details>

### Confusion matrix

<details>
<summary>Confusion matrix kedua model</summary>

**Custom CNN**

![Confusion matrix Custom CNN](artifacts/cnn_confusion.png)

**ResNet50**

![Confusion matrix ResNet50](artifacts/resnet50_confusion.png)

Diagonal matriks menunjukkan jumlah prediksi yang benar, sedangkan nilai di luar diagonal menunjukkan kesalahan klasifikasi.

</details>

Hasil lengkap:
- [Model comparison](artifacts/comparison.csv)
- [Classification report Custom CNN](artifacts/cnn_report.csv)
- [Classification report ResNet50](artifacts/resnet50_report.csv)
- [Ringkasan dataset](artifacts/dataset_summary.json)

## 6. Implementasi Website

Website dibangun dengan Streamlit dan menggunakan TensorFlow/Keras untuk inferensi model. Alur penggunaan aplikasi:

1. Pengguna mengunggah foto kain, mengambil gambar melalui kamera, atau memilih contoh katalog.
2. Gambar disiapkan menjadi RGB berukuran 224 × 224 piksel.
3. Pengguna memilih Custom CNN, ResNet50, atau kedua model.
4. Model menghasilkan skor untuk 15 motif, disertai pemeriksaan kemiripan dan confidence.
5. Aplikasi menampilkan nama motif, skor confidence, lima prediksi teratas, dan Grad-CAM apabila prediksi diterima. Jika hasil tidak cukup kuat, aplikasi menampilkan Unknown.

### Fitur utama

- Beranda dan katalog 15 motif batik.
- Identifikasi dari file, kamera, atau contoh katalog.
- Prediksi menggunakan dua model.
- Visualisasi perbandingan performa, learning curves, confusion matrix, dan classification report.
- Halaman Tentang yang menjelaskan dataset, metode, serta alur penelitian.
- Explainable AI dengan Grad-CAM.

### Explainable AI (Grad-CAM)

Grad-CAM menampilkan area gambar yang berkontribusi terhadap prediksi model. Warna hangat menunjukkan area yang lebih berpengaruh pada skor motif terpilih.

![Contoh visualisasi Grad-CAM](artifacts/gradcam_example.png)

### Batasan sistem

Model hanya dilatih untuk mengenali 15 motif batik. Pemeriksaan Unknown menggunakan fitur 2.048 dimensi dari ResNet50, kemiripan cosine dengan contoh acuan, dan ambang confidence. Pada implementasi awal, kandidat ditolak jika kemiripan kurang dari 0,45, terdapat contoh lain yang lebih mirip dengan selisih lebih dari 0,20, atau confidence di bawah 50% (CNN) dan 60% (ResNet50).

Ambang ini merupakan aturan awal untuk demonstrasi, belum dikalibrasi atau dievaluasi dengan set uji open-set yang terpisah. Karena itu, metrik pada tabel hasil adalah performa klasifikasi 15 kelas sebelum penyaringan Unknown. Skor softmax bukan jaminan bahwa sebuah prediksi benar.

## 7. Struktur Repository

```text
ThreadsOf-Tradition/
├── .streamlit/
│   └── config.toml
├── artifacts/
│   ├── cnn.keras
│   ├── resnet50.keras
│   ├── comparison.csv
│   ├── dataset_summary.json
│   ├── class_names.json
│   ├── class_mapping.json
│   └── hasil evaluasi lainnya
├── assets/
│   ├── contoh/
│   ├── fonts/
│   └── gallery.css
├── app.py
├── art_direction.py
├── batik_core.py
├── research_pages.py
├── check_models.py
├── requirements.txt
├── start_windows.bat
└── README.md
```

- `app.py`: entry point dan navigasi aplikasi.
- `batik_core.py`: pemuatan model, preprocessing, prediksi, screening Unknown, serta Grad-CAM.
- `art_direction.py`: tampilan, navigasi dan aset galeri.
- `research_pages.py`: halaman Evaluasi dan Tentang serta visualisasi penelitian.
- `artifacts/`: model terlatih dan hasil eksperimen.

Teknologi: Python, TensorFlow, Keras, Streamlit, pandas, NumPy, Pillow, Matplotlib, Altair.

## 8. Live Demo

**Link website:** `https://threadsof-tradition.streamlit.app/` 

**Repository:** [mhraniadellia/ThreadsOf-Tradition](https://github.com/mhraniadellia/ThreadsOf-Tradition)

Untuk deployment melalui Streamlit Community Cloud, gunakan branch `main`, main file `app.py`, dan Python 3.12. Pastikan folder `assets`, `artifacts`, dan `.streamlit` tersedia di repository. Tambahkan `altair>=5,<6` pada `requirements.txt` jika belum tercantum, agar grafik interaktif dapat dijalankan dengan versi yang kompatibel.

---

Proyek UAP Machine Learning — Program Studi Informatika, Universitas Muhammadiyah Malang.