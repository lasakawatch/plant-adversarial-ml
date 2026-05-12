# Validation Report

Tanggal validasi: 2026-05-12

## Status Akhir

- Eksperimen final GPU selesai di `outputs/sinta2_full_mobilenet_wsl_gpu`.
- Dataset final memakai PlantVillage penuh: 54.305 citra, 38 kelas.
- Split stratified: 38.013 train, 8.146 validation, 8.146 test.
- Model utama: MobileNetV2, TensorFlow 2.16.1, WSL2, NVIDIA RTX 3050 Laptop GPU.
- Paket Overleaf siap unggah: `overleaf_upload.zip`, ukuran 3,81 MB.

## Hasil Utama

- MobileNetV2 baseline clean accuracy: 96,35%.
- MobileNetV2 baseline macro-F1: 95,62%.
- FGSM baseline adversarial accuracy: 49,95% sampai 50,85%.
- PGD baseline adversarial accuracy: 46,56% sampai 46,64%.
- FGSM defense clean accuracy: 96,32%.
- FGSM defense belum meningkatkan robustness terhadap PGD; pada epsilon 8/255, PGD adversarial accuracy turun dari 46,64% menjadi 43,52%.

## File Hasil yang Dipakai

- `outputs/sinta2_full_mobilenet_wsl_gpu/metrics.csv`
- `outputs/sinta2_full_mobilenet_wsl_gpu/defense_comparison.csv`
- `outputs/sinta2_full_mobilenet_wsl_gpu/final_experiment_summary.json`
- `outputs/sinta2_full_mobilenet_wsl_gpu/class_vulnerability_MobileNetV2_PGD_8_255.csv`
- `outputs/figures/*.png`

## Validasi Overleaf

- Semua file gambar yang dirujuk oleh `overleaf_upload/main.tex` tersedia di `overleaf_upload/figures`.
- Tidak ditemukan sisa placeholder `Nama Pembimbing`.
- Tidak ditemukan sisa hasil subset lama seperti `62,28%`, `57,89%`, atau `760 citra` di `overleaf_upload/main.tex`.
- Tool kompilasi lokal (`pdflatex`, `latexmk`, `tectonic`) tidak tersedia di mesin ini, sehingga validasi compile penuh dilakukan melalui pemeriksaan struktur file dan asset. Overleaf tetap menjadi tempat kompilasi final.

## Catatan Akademik

- Draf sekarang tidak lagi mengandalkan eksperimen subset 1 epoch sebagai hasil utama.
- Keterbatasan yang tersisa: analisis utama baru pada MobileNetV2 dan PlantVillage masih dataset terkontrol, sehingga generalisasi ke citra lapangan perlu diuji pada penelitian lanjutan.
