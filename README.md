# Klasifikasi Baju atau Celana · ANN

Model klasifikasi biner yang dilatih dari bobot awal baru. Baju mencakup Shirts dan Tshirts. Celana mencakup Jeans, Trousers, dan Track Pants. Dataset terdiri dari foto katalog [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small), dengan [salinan Parquet](https://huggingface.co/datasets/hgjun/fashion-product-images-small) untuk training.

Arsitektur memproses foto RGB 32 × 32 dengan dua hidden layer Dense 64 dan 32, lalu satu neuron sigmoid. Input berupa satu item pakaian dalam foto. Angka evaluasi mengukur foto katalog dan kondisi foto berbeda dapat mengubah hasil prediksi.

| Berkas | Isi |
|---|---|
| `clothing_ann.keras` | Bobot dan arsitektur Keras |
| `clothing_ann.tflite` | Model inferensi LiteRT yang dibaca aplikasi Flask |
| `train_model.py` | Pelatihan, pembagian data, evaluasi, dan ekspor |
| `model_metrics.json` | Akurasi, jumlah data, dan confusion matrix |

Urutan kelas pada confusion matrix adalah **Baju, Celana**. Baris menunjukkan label aktual dan kolom menunjukkan hasil prediksi.
