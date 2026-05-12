# GPU Experiment Package

Paket ini disiapkan untuk memperbaiki kelemahan eksperimen awal: model hanya 1 epoch, subset kecil, dan TensorFlow Windows tidak memakai CUDA. Eksperimen final sudah berhasil dijalankan di WSL2 dengan RTX 3050 Laptop GPU.

## Target Sinta 2

- Gunakan full PlantVillage, bukan subset.
- Latih baseline sampai konvergen dengan early stopping.
- Pastikan baseline accuracy minimal mendekati atau melewati 90% sebelum membahas serangan.
- Jalankan FGSM dan PGD pada model baseline.
- Jalankan adversarial training pada MobileNetV2 sebagai metode pertahanan.
- Gunakan output `class_vulnerability_*.csv` untuk analisis kelas yang paling mudah tertipu.

## Hasil Final Lokal WSL

Output final berada di:

```bash
outputs/sinta2_full_mobilenet_wsl_gpu
```

Ringkasan:

- Dataset: PlantVillage penuh, 54.305 citra, 38 kelas.
- Split: 38.013 train, 8.146 validation, 8.146 test.
- Baseline MobileNetV2 clean accuracy: 96,35%.
- Baseline MobileNetV2 macro-F1: 95,62%.
- PGD epsilon 8/255: adversarial accuracy 46,64%, ASR 51,60%.
- FGSM defense clean accuracy: 96,32%, tetapi belum meningkatkan robustness terhadap PGD.

## WSL GPU

Environment yang dipakai pada eksperimen final:

```bash
conda create -n plantadv python=3.11 pip
conda activate plantadv
pip install "tensorflow[and-cuda]==2.16.1" pandas matplotlib scikit-learn tensorflow-datasets
```

Tes GPU:

```bash
bash scripts/test_wsl_tensorflow_gpu.sh
```

Jalankan eksperimen utama:

```bash
DATA_ROOT=/home/naufal/plant_adv_data \
BATCH_SIZE=16 \
HEAD_EPOCHS=10 \
FINE_TUNE_EPOCHS=40 \
ATTACK_SAMPLES=0 \
PGD_STEPS=10 \
RUN_DEFENSE=1 \
bash scripts/run_wsl_gpu_experiment.sh outputs/sinta2_full_mobilenet_wsl_gpu
```

## Google Colab

1. Upload folder `cloud_experiment` ke Colab, atau upload zip project lalu ekstrak.
2. Aktifkan GPU: `Runtime > Change runtime type > T4/A100 GPU`.
3. Jalankan:

```bash
!pip install -q -r cloud_experiment/requirements.txt
!python cloud_experiment/run_full_gpu_experiment.py \
  --output-dir /content/plant_adv_outputs \
  --models MobileNetV2 \
  --head-epochs 10 \
  --fine-tune-epochs 40 \
  --batch-size 16 \
  --attack-methods FGSM PGD \
  --attack-samples 0 \
  --run-defense
```

## Kaggle Notebook

1. Set accelerator ke GPU.
2. Upload folder `cloud_experiment`.
3. Jalankan command yang sama. Jika memakai Kaggle dataset PlantVillage, berikan `--data-root` ke folder dataset yang berisi `Plant_leave_diseases_dataset_without_augmentation`.

## Output Penting

- `metrics.csv`: performa clean dan adversarial.
- `class_vulnerability_*.csv`: kelas yang paling rentan terhadap serangan.
- `defense_comparison.csv`: perbandingan MobileNetV2 baseline vs adversarial training.
- `figures/`: chart final untuk mengganti chart di Overleaf.
- `dataset_summary.json`: bukti jumlah data, split, GPU, epoch, dan konfigurasi.

## Setelah Selesai

Jalankan ringkasan tabel:

```bash
!python cloud_experiment/summarize_cloud_results.py \
  --output-dir /content/plant_adv_outputs \
  --epsilon-label 8/255
```

Salin semua PNG dari `plant_adv_outputs/figures/` ke `overleaf_upload/figures/`, lalu update tabel angka pada `main.tex` sesuai `metrics.csv`, `defense_comparison.csv`, dan file `latex_tables/*.tex`.
