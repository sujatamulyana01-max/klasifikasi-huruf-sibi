# Demo pengenalan huruf SIBI

Demo pengenalan huruf A–Z lewat webcam. Model CNN, file label, dan MediaPipe Hand Landmarker sudah disertakan. Demo memuat model yang sudah dilatih.

## Menjalankan di Windows

1. Ekstrak ZIP ke satu folder.
2. Klik dua kali `Jalankan_Demo.bat`. Launcher memakai lingkungan `.venv` jika tersedia atau environment Anaconda `Data` yang dipakai pada proyek.
3. Setelah terminal menampilkan **Demo siap**, buka [http://127.0.0.1:8766](http://127.0.0.1:8766) di browser.
4. Klik **Nyalakan webcam**, lalu pilih **Izinkan** saat Chrome atau Edge meminta akses kamera. Tampilkan satu tangan di depan kamera. Prediksi diperbarui otomatis selama kamera menyala. Klik **Matikan webcam** untuk menghentikan kamera.
5. Gunakan bagan **Abjad SIBI** di bawah hasil prediksi untuk melihat isyarat sambil mencoba webcam. Tekan **Ctrl+C** di terminal untuk menutup aplikasi.

Bagan **Abjad SIBI** memuat ilustrasi A–Z yang disertakan dalam paket. Kredit ilustrasi mengikuti [Gambar 2.1 pada repositori Universitas Dinamika](https://repository.dinamika.ac.id/id/eprint/6259/13/18410200050-2022-UNIVERSTIAS%20DINAMIKA.pdf#page=20), yang mencantumkan Maharsi (2018). Untuk petunjuk membaca bentuk dan arah gerak, lihat [Kamus SIBI Kemendikdasmen](https://pkplk.kemendikdasmen.go.id/sibi/petunjuk).

Jika dependensi belum terpasang, jalankan dua perintah ini dari folder hasil ekstrak menggunakan Windows dengan Python 3.10 64-bit.

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jalankan lagi `Jalankan_Demo.bat`. Jika port 8766 sedang dipakai, jalankan dengan port lain.

```powershell
.\Jalankan_Demo.bat --port 8767
```

## Cara kerja

Pada webcam, model CNN digabung dengan pengklasifikasi kecil yang membaca posisi 21 titik tangan. Pengklasifikasi tambahan dilatih dari bagian latih dataset proyek, dengan variasi rotasi dan orientasi balik. Penggabungan ini membantu saat bentuk jari lebih jelas daripada latar atau tekstur pada gambar. Hasil uji foto CNN di notebook menggunakan prosedur aslinya.

Jika CNN memilih D sementara model posisi jari memberi L dengan skor minimal 98%, aplikasi memberi bobot lebih besar pada posisi jari. Aturan ini menangani isyarat L yang memiliki telunjuk tegak dan ibu jari terbuka ke samping.

Untuk membedakan C dan O pada webcam, aplikasi juga memeriksa jarak ujung ibu jari dan telunjuk. Jika C mendapat skor tertinggi, model posisi jari mendukung O, dan kedua ujung jari berdekatan, skor O mendapat porsi lebih besar.

Saat hasil teratas webcam adalah D atau R dan model posisi jari juga mendukung U, aplikasi memeriksa apakah telunjuk dan jari tengah lurus, berdekatan, dan tidak bersilang. Jika kondisi itu terpenuhi, skor U mendapat bobot tambahan.

Untuk membedakan X dan T di webcam, aplikasi memakai tekukan telunjuk dan jarak ujung telunjuk dari ibu jari. Saat posisi jari mendukung salah satu huruf, aplikasi dapat memberi bobot lebih besar pada pembaca posisi jari.

MediaPipe mendeteksi 21 titik tangan dari setiap gambar. Aplikasi memotong area tangan, mengubah gambar menjadi grayscale 192 × 192, dan menormalisasi koordinatnya terhadap pergelangan. Pada webcam, hasil disembunyikan saat tangan tidak terdeteksi. Aplikasi menampilkan tiga huruf dengan skor tertinggi.
