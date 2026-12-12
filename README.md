# Leaf Disease Classification using TLMViT vs VGG19 Baseline

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Dataset-PlantVillage-brightgreen.svg)](https://www.kaggle.com/datasets/emmarex/plantdisease)
[![Paper Reference](https://img.shields.io/badge/Paper-ResearchGate-00CCBB.svg)](https://www.researchgate.net/publication/370565752_A_Deep_Features_extraction_model_based_on_the_Transfer_learning_model_and_vision_transformer_TLMViT_for_Plant_Disease_Classification)

Proyek klasifikasi penyakit daun tanaman berbasis deep learning pada dataset **PlantVillage** (15 kelas: Tomat, Kentang, dan Paprika). 

Repositori ini mereplikasi dan membandingkan arsitektur **Transfer Learning Vision Transformer (TLMViT)** dengan **Baseline CNN (VGG19 Frozen + Dense Classifier)**, serta menyediakan antarmuka web lokal untuk pengujian inferensi model secara langsung.

---

## 📖 Referensi Jurnal Utama

Arsitektur model pada proyek ini mengacu pada penelitian:

> **Judul:** *A Deep Features extraction model based on the Transfer learning model and vision transformer (TLMViT) for Plant Disease Classification*  
> **Link Publikasi:** [ResearchGate Publication (2023)](https://www.researchgate.net/publication/370565752_A_Deep_Features_extraction_model_based_on_the_Transfer_learning_model_and_vision_transformer_TLMViT_for_Plant_Disease_Classification)

Jurnal tersebut mengusulkan integrasi kekuatan ekstraksi fitur lokal dari CNN (*Transfer Learning* via VGG19) dengan kemampuan pemodelan relasi spasial global dari *Vision Transformer* (ViT) untuk klasifikasi penyakit daun tanaman.

---

## 📌 Ringkasan Metode

1. **Feature Extraction (VGG19 Frozen):**  
   Fitur visual representatif dengan ukuran shape `(8, 8, 512)` diekstrak sekali menggunakan backbone VGG19 (pre-trained ImageNet) dan disimpan dalam cache disk (`fitur_cache/`) untuk mempercepat proses training.
2. **Augmentasi Data:**  
   Sesuai prinsip pada jurnal acuan, data latih digandakan (1 salinan asli + 1 salinan hasil augmentasi berupa flip horizontal/vertikal, rotasi, translasi, dan zoom).
3. **Model Baseline:**  
   Fitur VGG19 $\rightarrow$ `Flatten` $\rightarrow$ `Dense (1024, ReLU)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense (512, ReLU)` $\rightarrow$ `Dropout(0.3)` $\rightarrow$ `Dense (15, Softmax)`.
4. **Model TLMViT (Transfer Learning Vision Transformer):**  
   Fitur VGG19 $\rightarrow$ Patch Grid 2×2 (4 patches) $\rightarrow$ Linear Projection (`dim=64`) $\rightarrow$ Learnable CLS Token & Position Embedding $\rightarrow$ 8 Blok Transformer Encoder (Multi-Head Attention 4 heads, GELU MLP `[128, 64]`) $\rightarrow$ Layer Normalization $\rightarrow$ Flatten & Dropout $\rightarrow$ Classifier MLP `[1024, 512]` $\rightarrow$ Softmax (15 kelas).

---

## 📊 Hasil Evaluasi & Perbandingan

Evaluasi pada data uji (*test set* 2.064 gambar, stratified split 80% train, 10% val, 10% test):

| Model | Val Acc (Best) | Test Acc | Test Loss | Parameter Classifier |
|---|:---:|:---:|:---:|:---:|
| **TLMViT (VGG19 + ViT)** | 0.9637 | 0.9559 | 0.3031 | **~2,05 Juta** |
| **Baseline (VGG19)** | 0.9729 | 0.9569 | 0.2081 | ~34,08 Juta |

> **Catatan Analisis & Efisiensi Hardware:**
> - Arsitektur TLMViT menghasilkan akurasi uji yang sangat tinggi dan bersaing (**95.59%**) dengan efisiensi parameter classifier **~16× lebih kecil** dibanding model baseline (2.05M vs 34.08M parameter).
> - Eksperimen ini dilatih secara mandiri pada laptop komersial **Axioo Pongo 725 Gen 1** (Intel Core i7-12650H, GPU NVIDIA RTX 2050 4GB VRAM) di lingkungan WSL2 (Ubuntu).
> - Untuk menyiasati batasan VRAM GPU 4GB agar tidak mengalami *CUDA Out-of-Memory (OOM)*, diterapkan teknik **pre-extracted feature caching** (`float16` dengan `np.load(..., mmap_mode="r")`). Pendekatan rekayasa ini membuktikan bahwa arsitektur hibrida Vision Transformer dapat dilatih secara cepat dan stabil pada perangkat *consumer-grade*, serta sangat prospektif untuk diimplementasikan pada perangkat komputasi tepi (*edge devices*).

Grafik kurva training dan confusion matrix lengkap dapat dilihat pada folder:
- `hasil_fast_tlmvit/`
- `hasil_fast_baseline/`

---

## 🌿 15 Kelas Penyakit (PlantVillage)

1. `Pepper__bell___Bacterial_spot`
2. `Pepper__bell___healthy`
3. `Potato___Early_blight`
4. `Potato___Late_blight`
5. `Potato___healthy`
6. `Tomato_Bacterial_spot`
7. `Tomato_Early_blight`
8. `Tomato_Late_blight`
9. `Tomato_Leaf_Mold`
10. `Tomato_Septoria_leaf_spot`
11. `Tomato_Spider_mites_Two_spotted_spider_mite`
12. `Tomato__Target_Spot`
13. `Tomato__Tomato_YellowLeaf__Curl_Virus`
14. `Tomato__Tomato_mosaic_virus`
15. `Tomato_healthy`

---

## 🚀 Panduan Penggunaan

### 1. Prasyarat & Lingkungan

Disarankan menggunakan Python 3.10 / 3.11 atau lingkungan **WSL (Ubuntu)** jika menggunakan akselerasi GPU.

Clone repositori:
```bash
git clone https://github.com/dariusatera/leaf-disease-tlmvit.git
cd leaf-disease-tlmvit
```

Install dependensi:
```bash
pip install -r requirements.txt
```

---

### 2. Melatih Model (Training)

Jalankan script `tlmvit_fast.py` untuk mengekstrak fitur dan melatih kedua model (TLMViT & Baseline):

```bash
# Melatih penuh 25 epoch
python tlmvit_fast.py --epochs 25

# Opsi tes cepat
python tlmvit_fast.py --epochs 2
```

Argumen tambahan yang tersedia:
- `--data-dir`: Path folder dataset PlantVillage.
- `--cache-dir`: Path penyimpanan cache fitur (default: `fitur_cache`).
- `--batch-size`: Ukuran batch data latih (default: `32`).
- `--lr`: Learning rate optimizer Adam (default: `3e-4`).

---

### 3. Menjalankan Aplikasi Web (Inference)

Aplikasi berbasis web bawaan Python standard library (tanpa perlu framework tambahan):

```bash
python app.py
```

Buka browser dan kunjungi:
```
http://localhost:7860
```

**Fitur Aplikasi:**
- Drag and drop foto daun yang ingin dianalisis.
- Pilihan mode prediksi: **Baseline**, **TLMViT**, atau **Bandingkan kedua model** secara berdampingan.
- Visualisasi persentase probabilitas Top-5 kelas tertinggi.
- **Peringatan keyakinan rendah** bila probabilitas top-1 < 0,60 atau selisih top-1/top-2 < 0,15.
- **Peringatan non-daun (OOD)** bila jarak Mahalanobis fitur VGG19 > 80, sehingga gambar yang tidak cocok dengan sebaran citra daun PlantVillage tidak langsung dipercaya.

---

### 4. Peringatan Gambar Non-Daun (OOD)

Model hanya dilatih pada 15 kelas PlantVillage, sehingga softmax selalu memaksakan
satu kelas bahkan untuk foto non-daun. Karena itu aplikasi memakai dua lapis pemeriksaan:

1. **Ambang keyakinan** pada softmax: `--conf 0.60` dan `--margin 0.15`.
2. **Detektor out-of-distribution**: jarak Mahalanobis fitur *global average pooling*
   VGG19 (512-d) terhadap sebaran fitur latih, dengan ambang `--ood 80`.

Statistik OOD disimpan di `ood_stats.npz` dan dibuat sekali dengan:

```bash
python buat_ood_stats.py
```

Kalibrasi pada data yang tersedia (fitur cache):

| Data | Jarak Mahalanobis |
|---|---|
| Latih (acuan statistik) | 16.510 citra |
| Validasi | median 21,2; p99 43,7; 1 dari 2.064 citra > 80 |
| Uji | median 21,1; maks 57,8; 0 dari 2.064 citra > 80 |
| Non-daun (6 contoh: screenshot, dokumen, foto) | 199,7 - 1.194,8; semua ter-flag |

Ambang ini adalah heuristik, bukan classifier penolakan yang sempurna. Foto non-daun
yang secara visual mirip daun (misalnya permukaan hijau bertekstur) masih berpeluang
lolos, dan satu citra validasi yang tidak lazim ikut ter-flag.

---

## 📁 Struktur Direktori

```
leaf-disease-tlmvit/
├── PlantVillage/                  # Folder dataset (diabaikan dari git)
├── fitur_cache/                   # Cache ekstraksi fitur VGG19 (diabaikan dari git)
├── hasil_fast_baseline/
│   ├── confusion_matrix.png       # Matriks kebingungan model baseline
│   ├── kurva_training.png         # Kurva akurasi & loss baseline
│   └── laporan_klasifikasi.txt    # Precision, recall, f1-score baseline
├── hasil_fast_tlmvit/
│   ├── confusion_matrix.png       # Matriks kebingungan model TLMViT
│   ├── kurva_training.png         # Kurva akurasi & loss TLMViT
│   └── laporan_klasifikasi.txt    # Precision, recall, f1-score TLMViT
├── app.py                         # Aplikasi web inferensi lokal
├── buat_ood_stats.py              # Pembuat statistik detektor OOD (Mahalanobis)
├── ood_stats.npz                  # mean + inverse covariance fitur VGG19
├── tlmvit_fast.py                 # Script ekstraksi fitur, training & evaluasi
├── perbandingan_akhir.txt         # Ringkasan metrik akhir kedua model
├── requirements.txt               # Daftar dependensi Python
├── .gitignore                     # Aturan ignore file besar/cache
└── README.md                      # Dokumentasi proyek
```

---

## 📚 Sitasi / Referensi

```bibtex
@article{tlmvit2023plant,
  title={A Deep Features extraction model based on the Transfer learning model and vision transformer (TLMViT) for Plant Disease Classification},
  author={ResearchGate Publication},
  year={2023},
  url={https://www.researchgate.net/publication/370565752_A_Deep_Features_extraction_model_based_on_the_Transfer_learning_model_and_vision_transformer_TLMViT_for_Plant_Disease_Classification}
}
```

---

## 👤 Penulis

- **dariusatera** - Universitas Negeri Surabaya (UNESA)
