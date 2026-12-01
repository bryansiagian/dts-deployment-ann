# Cat vs Dog · CNN

Praktikum Kecerdasan Buatan Minggu 13. Aplikasi Flask menerima foto dan
mengklasifikasikannya sebagai Cat (Kucing) atau Dog (Anjing).

## Model

CNN dilatih dari inisialisasi bobot baru menggunakan gambar dari
[Cats and Dogs Filtered](https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip).
Model menerima gambar RGB 128 × 128. Arsitekturnya menggunakan tiga blok
konvolusi, global average pooling, dan keluaran sigmoid.

Kode pelatihan ada di `train_model.py`. Bobot untuk deployment ada di
`catdog_cnn.tflite`. Jumlah data per partisi, akurasi data uji, confusion
matrix, dan hasil pengecekan konversi tercatat di `model_metrics.json`.
Urutan baris dan kolom confusion matrix adalah kucing, anjing.

## Latih ulang di Windows

```cmd
conda create -n train-catdog-cnn python=3.12 -y
conda activate train-catdog-cnn
python -m pip install -r requirements-train.txt
python train_model.py
```

## Jalankan aplikasi

```cmd
conda activate deploy-model-ann
python -m pip install -r requirements.txt
python app.py
```

Buka http://127.0.0.1:5000. Setelah training, contoh foto dari data uji
tersedia di `.training-cache/samples/`.

## Deploy ke Vercel

Impor repo dari GitHub ke Vercel Hobby. Gunakan root `./` dan pengaturan
build bawaan. Pastikan `catdog_cnn.tflite` sudah ikut di-commit.
Aplikasi memakai Flask dan LiteRT.