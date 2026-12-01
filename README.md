# Deploy Model ANN · Cat vs Dog

Praktikum Kecerdasan Buatan Minggu 13. Aplikasi Flask menerima foto dan memberi prediksi **Cat (Kucing)** atau **Dog (Anjing)**.

Model dan bobot berasal dari [alfanme/dts-deployment-ann](https://github.com/alfanme/dts-deployment-ann/tree/a6dd5d0cd621f5faa908d1af17efce6a1d7c3459). Model asli `model.h5` diekspor ke `model.tflite` dengan bobot float32. Saat inferensi, aplikasi menjalankan model dengan LiteRT, mengubah gambar menjadi RGB 256 × 256, dan membagi nilai piksel dengan 255 seperti contoh asli. Gambar diproses di memori.

## Jalankan lokal di Windows

Buka Anaconda Prompt di folder yang berisi `app.py`.

```cmd
conda create -n deploy-model-ann python=3.12 -y
conda activate deploy-model-ann
python -m pip install -r requirements.txt
python app.py
```

Buka [http://127.0.0.1:5000](http://127.0.0.1:5000), lalu unggah [foto kucing](https://github.com/alfanme/dts-deployment-ann/blob/a6dd5d0cd621f5faa908d1af17efce6a1d7c3459/static/uploads/cat.jpeg) dan [foto anjing](https://github.com/alfanme/dts-deployment-ann/blob/a6dd5d0cd621f5faa908d1af17efce6a1d7c3459/static/uploads/dog.jpeg) dari repo sumber, satu per satu. Hasilnya masing-masing **Cat (Kucing)** dan **Dog (Anjing)**.

## Publikasikan ke Vercel Hobby

1. Buat repo kosong bernama `dts-deployment-ann` di akun GitHub kamu. Simpan file proyek di root repo tersebut dengan struktur folder `templates/` yang sama.
2. Commit dan push ke `main`. Contoh commit per file tersedia di bawah.
3. Buka [Vercel New Project](https://vercel.com/new) dan impor repo tersebut dari akun Hobby.
4. Gunakan root directory `./` dan pengaturan build bawaan. Vercel mendeteksi Flask dari `app.py` dan mengambil versi Python dari `.python-version`.
5. Klik **Deploy**. Saat status **Ready**, buka URL produksi `*.vercel.app` dan ulangi kedua pengujian gambar.

Untuk bukti praktikum, ambil tangkapan layar yang memperlihatkan foto, hasil klasifikasi, dan URL produksi. [Dokumentasi Flask di Vercel](https://vercel.com/docs/frameworks/backend/flask).

### Commit per file

```cmd
git init -b main

git add .gitignore
git commit -m "chore: ignore local Python and Vercel files"

git add .python-version
git commit -m "build: set Python 3.12 for deployment"

git add requirements.txt
git commit -m "build: declare Flask and LiteRT dependencies"

git add model.tflite
git commit -m "feat: add pretrained Cat vs Dog LiteRT model"

git add templates/index.html
git commit -m "feat: add image upload and classification result page"

git add app.py
git commit -m "feat: classify uploaded images with LiteRT"

git add README.md
git commit -m "docs: explain local setup and Vercel deployment"
```

Tambahkan URL repo GitHub milikmu sebagai remote `origin`, lalu jalankan `git push -u origin main`.
