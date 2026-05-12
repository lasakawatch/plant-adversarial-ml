Overleaf package for the PlantVillage adversarial research draft.

Main file: main.tex
Figures: figures/
Traceable experiment outputs: results/

Final experiment summary:
- Dataset: PlantVillage full, 54,305 images, 38 classes.
- Split: 38,013 train, 8,146 validation, 8,146 test.
- Model: MobileNetV2, TensorFlow 2.16.1, WSL2 GPU RTX 3050.
- Attacks: FGSM and PGD, epsilon 1/255, 2/255, 4/255, 8/255.
- Defense: FGSM adversarial training initialized from the baseline checkpoint.
