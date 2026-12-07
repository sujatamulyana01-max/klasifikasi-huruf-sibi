# Klasifikasi Huruf SIBI

Kami membuat model untuk mengenali huruf A sampai Z dalam SIBI (Sistem Isyarat Bahasa Indonesia) dari foto tangan. Modelnya CNN yang ditambah crop tangan dan landmark dari MediaPipe. Ada juga demo webcam sederhana yang bisa dijalankan di laptop.

## Group 1

| Nama | NIM |
|---|---|
| Sujata Mulyana | 116351 |
| Revasya Salma Regina | 115982 |
| William Eka Saputra | 112825 |
| Nichols Liuhoward | 136104 |
| Nikki Tirta Iwan | 112922 |

## Latar belakang

Jurnal acuan kami adalah Rebrastya et al. (2025), *Optimization of Convolutional Neural Network Algorithm for Indonesian Sign Language Classification* (IJACSA 16(9)). Akurasi ujinya 87,1%. Tetapi saat dites real-time, huruf M cuma benar 70% dan N 63%. Kedua huruf ini memang mirip, bedanya hanya di jari yang menutupi ibu jari.

Kami pakai pendekatan ATM:

- **Amati:** detail jari M dan N hilang waktu foto diperkecil ke 192x192.
- **Tiru:** baseline kami mengikuti CNN di jurnal (3 lapis konvolusi 24-48-96, dropout, Dense 128, input grayscale 192x192, split data 68/17/15).
- **Modifikasi:** tangan di-crop dulu berdasarkan landmark MediaPipe, lalu 21 titik tangan (63 angka) dimasukkan sebagai input kedua.

## Dataset

Foto diambil sendiri oleh anggota kelompok. Jumlahnya 1.472 foto untuk 26 huruf. Setelah dibersihkan tersisa 1.440, karena ada 2 foto duplikat dan 30 foto yang terlalu gelap atau terlalu terang.

Foto-fotonya tidak kami taruh di repo ini. Link Google Drive ada di bagian atas notebook. Daftar foto yang dipakai ada di `dataset_bersih.csv`.

## Hasil

Dites pada 216 foto uji:

| | Baseline | Modifikasi |
|---|---|---|
| Akurasi | 61,57% | 96,76% |
| Macro F1 | 0,61 | 0,97 |
| Recall M | 2 dari 7 | 7 dari 7 |
| Recall N | 4 dari 7 | 7 dari 7 |

Model modifikasi yang dipakai adalah versi dropout dengan Adam learning rate 0,001. Kalau learning rate-nya disamakan dengan baseline (0,0001), akurasinya 87,96%. Jadi kenaikan sampai 96,76% juga dipengaruhi learning rate, bukan cuma crop dan landmark. Perbandingan L1, L2, dan dropout ada di notebook.

## Isi repo

- `SIBI_CNN_Final.ipynb`: notebook lengkap dengan output, dari business understanding sampai deployment
- `dataset_bersih.csv`: daftar foto setelah cleaning
- `models/`: urutan label huruf
- `deployment/`: kode demo webcam
- `hasil_uji_webcam/`: screenshot saat demo dicoba per huruf

## Menjalankan demo webcam

File model (`sibi_deployment.keras`) ukurannya sekitar 108 MB. File sebesar itu tidak bisa masuk repo GitHub biasa, jadi kami taruh di halaman **Releases**.

1. Download `sibi_deployment.keras` dari Releases, lalu simpan di `deployment/models/`.
2. Install library (Windows, Python 3.10):
   ```
   cd deployment
   py -3.10 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   ```
3. Jalankan `Jalankan_Demo.bat`, buka http://127.0.0.1:8766 di browser, lalu klik **Nyalakan webcam**.

Di demo webcam, hasil CNN digabung dengan klasifikasi kecil berdasarkan posisi titik jari. Kami juga menambahkan beberapa aturan untuk huruf yang sering tertukar di kamera (D/L, C/O, U/D/R, T/X). Penjelasannya ada di `deployment/README.md`.

## Menjalankan notebook

Download dataset dari link Drive, ekstrak jadi folder `dataset/` (isinya satu folder per huruf) di sebelah notebook, lalu jalankan semua cell. File `hand_landmarker.task` dari MediaPipe akan terunduh otomatis.

## Keterbatasan

- Data hanya dibagi satu kali dengan satu seed.
- Foto uji per huruf cuma 7 sampai 10, jadi satu salah tebak sudah cukup mengubah recall.
- Masih ada 33 kelompok foto yang mirip sekali yang muncul di data latih dan data uji.
- Demo webcam belum diuji dengan data berlabel, dan model belum dicoba pada orang di luar kelompok.

## Sumber

- Gambar abjad SIBI di demo: Maharsi (2018), dikutip dari Gambar 2.1 repositori Universitas Dinamika.
- Deteksi tangan: MediaPipe Hand Landmarker dari Google.
