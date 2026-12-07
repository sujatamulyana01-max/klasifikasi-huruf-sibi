# Klasifikasi Huruf SIBI dengan CNN, Crop Tangan, dan Landmark MediaPipe

Proyek akhir (UAS) mata kuliah **IS794 Deep Learning**, kelas B-EN, Universitas Multimedia Nusantara.

Proyek ini mengenali 26 huruf alfabet SIBI (Sistem Isyarat Bahasa Indonesia) dari foto tangan. Pendekatannya ATM (Amati, Tiru, Modifikasi) terhadap jurnal pembanding, memakai dataset yang dikumpulkan sendiri, dan dilengkapi demo webcam lokal.

## Group 1

| Nama | NIM |
|---|---|
| Sujata Mulyana | 116351 |
| Revasya Salma Regina | 115982 |
| William Eka Saputra | 112825 |
| Nichols Liuhoward | 136104 |
| Nikki Tirta Iwan | 112922 |

## Jurnal pembanding

Rebrastya et al. (2025), *Optimization of Convolutional Neural Network Algorithm for Indonesian Sign Language Classification*, IJACSA 16(9).

Jurnal tersebut mendapat akurasi uji 87,1%. Namun pada uji real-time, huruf M hanya dikenali 70% dan N 63%. Masalah huruf yang bentuknya mirip inilah yang kami angkat.

| Tahap | Isi |
|---|---|
| Amati | M dan N hanya berbeda pada jari yang menutupi ibu jari, dan detail ini hilang saat foto diperkecil |
| Tiru | Baseline meniru CNN Test 3 jurnal: Conv 24-48-96, dropout 0,35 dan 0,25, Dense 128, input grayscale 192x192, split 68/17/15 |
| Modifikasi | Crop tangan berdasarkan landmark MediaPipe, ditambah 63 nilai landmark yang dinormalisasi sebagai input kedua |

## Dataset

- Data primer yang difoto sendiri oleh anggota kelompok, terdiri dari 1.472 foto untuk 26 kelas (A sampai Z).
- Setelah cleaning tersisa 1.440 foto. Yang dibuang: 2 duplikat dan 30 foto yang terlalu gelap atau terlalu terang.
- Foto tidak disertakan di repositori ini. Tautan Google Drive ada di sel pertama notebook. Daftar foto yang lolos cleaning ada di `dataset_bersih.csv`.

## Hasil

Model diuji pada 216 foto uji dari satu pembagian stratified.

| | Baseline | Modifikasi terpilih |
|---|---|---|
| Akurasi uji | 61,57% | 96,76% |
| Macro F1 uji | 0,61 | 0,97 |
| Recall M | 2/7 | 7/7 |
| Recall N | 4/7 | 7/7 |

Model terpilih adalah model modifikasi dengan dropout dan Adam 0,001. Kenaikan akurasi ini datang dari dua perubahan sekaligus, yaitu input dan learning rate. Pada learning rate yang sama (0,0001), model modifikasi mencapai 87,96%. Notebook juga membandingkan regularisasi L1, L2, dan dropout.

## Struktur repositori

```
SIBI_CNN_Final.ipynb    Notebook lengkap beserta output (CRISP-DM)
dataset_bersih.csv      Daftar foto setelah cleaning
models/                 Urutan label
deployment/             Demo webcam lokal (Python dan web)
hasil_uji_webcam/       Tangkapan layar uji webcam per huruf
```

## Menjalankan demo webcam

1. Unduh `sibi_deployment.keras` dari halaman **Releases** repositori ini, lalu taruh di `deployment/models/`. File ini sekitar 108 MiB, jadi melebihi batas 100 MiB per file di repositori GitHub.
2. Siapkan Python 3.10 64-bit di Windows, lalu jalankan dari folder `deployment`:
   ```powershell
   py -3.10 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Klik dua kali `Jalankan_Demo.bat`, buka http://127.0.0.1:8766, lalu klik **Nyalakan webcam**.

Di demo webcam, keluaran CNN digabung dengan pengklasifikasi kecil berbasis posisi titik tangan, ditambah aturan untuk pasangan D/L, C/O, U/D/R, dan T/X. Penjelasannya ada di `deployment/README.md`.

## Menjalankan ulang notebook

1. Unduh dataset dari tautan Google Drive di notebook, lalu ekstrak sebagai folder `dataset/` (satu subfolder per huruf) di samping notebook.
2. Jalankan semua sel. File MediaPipe `hand_landmarker.task` akan diunduh otomatis ke `models/`.

## Keterbatasan

- Hasil berasal dari satu pembagian data dan satu seed.
- Data uji per huruf hanya 7 sampai 10 foto, jadi satu kesalahan bisa mengubah recall cukup besar.
- Ada 33 kelompok foto yang hampir sama yang muncul di data latih sekaligus data uji.
- Uji webcam belum diukur sebagai akurasi berlabel, dan model belum diuji pada peraga baru.

## Kredit

- Ilustrasi abjad SIBI pada demo: Maharsi (2018), dikutip pada Gambar 2.1 repositori Universitas Dinamika.
- Deteksi titik tangan: MediaPipe Hand Landmarker (Google).
