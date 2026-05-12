# Plant Disease Adversarial ML

This repository contains an experiment package for evaluating the robustness of a plant disease image-classification model against adversarial attacks.

The main experiment uses MobileNetV2 transfer learning on the full PlantVillage dataset and evaluates white-box FGSM and PGD attacks.

## Highlights

- Dataset: PlantVillage full dataset, 54,305 leaf images, 38 classes.
- Split: 38,013 train, 8,146 validation, 8,146 test.
- Baseline model: MobileNetV2 with TensorFlow 2.16.1.
- Hardware: WSL2 with NVIDIA RTX 3050 Laptop GPU.
- Clean baseline accuracy: 96.35%.
- Clean baseline macro-F1: 95.62%.
- FGSM adversarial accuracy: around 49.95-50.85%.
- PGD adversarial accuracy: around 46.56-46.64%.
- FGSM adversarial training preserved clean accuracy at 96.32%, but did not improve PGD robustness in the final run.

## Repository Structure

```text
.
├── scripts/                    # local/WSL experiment scripts
├── cloud_experiment/           # Colab/Kaggle-ready experiment runner
├── paper/                      # Overleaf-ready paper draft and figures
├── results/                    # selected final metrics and summaries
├── paper_draft.tex             # paper draft source
├── sumber.bib                  # bibliography
└── VALIDATION_REPORT.md        # final validation summary
```

## Reproduce on WSL GPU

```bash
conda create -n plantadv python=3.11 pip
conda activate plantadv
pip install "tensorflow[and-cuda]==2.16.1" pandas matplotlib scikit-learn tensorflow-datasets

DATA_ROOT=/path/to/PlantVillage \
BATCH_SIZE=16 \
HEAD_EPOCHS=10 \
FINE_TUNE_EPOCHS=40 \
ATTACK_SAMPLES=0 \
PGD_STEPS=10 \
RUN_DEFENSE=1 \
bash scripts/run_wsl_gpu_experiment.sh outputs/sinta2_full_mobilenet_wsl_gpu
```

## Reproduce on Colab or Kaggle

```bash
pip install -q -r cloud_experiment/requirements.txt
python cloud_experiment/run_full_gpu_experiment.py \
  --output-dir /content/plant_adv_outputs \
  --models MobileNetV2 \
  --head-epochs 10 \
  --fine-tune-epochs 40 \
  --batch-size 16 \
  --attack-methods FGSM PGD \
  --attack-samples 0 \
  --run-defense
```

## What Is Not Included

The raw PlantVillage dataset, trained `.keras` models, TensorFlow dataset cache, and large intermediate outputs are intentionally excluded. The repository includes scripts, paper source, selected figures, and summarized metrics so the work is reviewable without pushing large binary assets.
