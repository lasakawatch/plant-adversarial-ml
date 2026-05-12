from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split


SEED = 42
EPSILONS = [1 / 255, 2 / 255, 4 / 255, 8 / 255]
AUTOTUNE = tf.data.AUTOTUNE


@dataclass(frozen=True)
class ModelSpec:
    name: str
    constructor: object
    preprocess_mode: str


MODEL_SPECS = {
    "MobileNetV2": ModelSpec(
        "MobileNetV2", tf.keras.applications.MobileNetV2, "mobilenet_v2"
    ),
    "EfficientNetB0": ModelSpec(
        "EfficientNetB0", tf.keras.applications.EfficientNetB0, "efficientnet"
    ),
    "ResNet50": ModelSpec("ResNet50", tf.keras.applications.ResNet50, "resnet"),
    "DenseNet121": ModelSpec(
        "DenseNet121", tf.keras.applications.DenseNet121, "densenet"
    ),
}


def set_reproducibility() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def find_dataset_dir(root: Path) -> Path:
    direct = root / "Plant_leave_diseases_dataset_without_augmentation"
    if direct.exists():
        return direct
    matches = list(root.rglob("Plant_leave_diseases_dataset_without_augmentation"))
    if not matches:
        raise FileNotFoundError(
            "PlantVillage directory not found. Expected "
            "'Plant_leave_diseases_dataset_without_augmentation'."
        )
    return matches[0]


def scan_dataset(dataset_dir: Path, max_per_class: int | None) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    class_dirs = sorted(
        p for p in dataset_dir.iterdir() if p.is_dir() and p.name != "Background_without_leaves"
    )
    for label_id, class_dir in enumerate(class_dirs):
        files = sorted(
            p
            for p in class_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if max_per_class:
            rng = random.Random(SEED + label_id)
            files = rng.sample(files, min(max_per_class, len(files)))
        for file_path in files:
            rows.append(
                {
                    "path": str(file_path),
                    "class_name": class_dir.name,
                    "label": label_id,
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found in {dataset_dir}")
    return df


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["label"],
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        random_state=SEED,
        stratify=temp_df["label"],
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def decode_image(path: tf.Tensor, label: tf.Tensor, image_size: int) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (image_size, image_size), method="bilinear")
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def make_dataset(
    df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    shuffle: bool,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: decode_image(p, y, image_size), num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def preprocessing_layer(mode: str) -> tf.keras.layers.Layer:
    if mode == "mobilenet_v2":
        return tf.keras.layers.Lambda(
            lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(x * 255.0),
            name="mobilenetv2_preprocess",
        )
    if mode == "resnet":
        return tf.keras.layers.Lambda(
            lambda x: tf.keras.applications.resnet50.preprocess_input(x * 255.0),
            name="resnet50_preprocess",
        )
    if mode == "densenet":
        return tf.keras.layers.Lambda(
            lambda x: tf.keras.applications.densenet.preprocess_input(x * 255.0),
            name="densenet121_preprocess",
        )
    if mode == "efficientnet":
        # Keras EfficientNet includes normalization internally and expects 0..255 pixels.
        return tf.keras.layers.Lambda(lambda x: x * 255.0, name="efficientnet_preprocess")
    raise ValueError(f"Unknown preprocessing mode: {mode}")


def build_model(
    spec: ModelSpec,
    num_classes: int,
    image_size: int,
    learning_rate: float,
) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image_0_1")
    x = preprocessing_layer(spec.preprocess_mode)(inputs)
    try:
        base = spec.constructor(
            include_top=False,
            weights="imagenet",
            input_tensor=x,
            pooling="avg",
        )
    except Exception as exc:
        print(f"{spec.name}: ImageNet weights unavailable ({exc}); using random weights.")
        base = spec.constructor(
            include_top=False,
            weights=None,
            input_tensor=x,
            pooling="avg",
        )
    base.trainable = False
    x = tf.keras.layers.Dropout(0.25, seed=SEED)(base.output)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    model = tf.keras.Model(inputs, outputs, name=f"{spec.name}_plantvillage")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return model


def evaluate_clean(
    model: tf.keras.Model,
    ds: tf.data.Dataset,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in ds:
        probs = model(images, training=False)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(tf.argmax(probs, axis=1).numpy().tolist())
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    return (
        float(accuracy_score(y_true_arr, y_pred_arr)),
        float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        y_true_arr,
        y_pred_arr,
    )


@tf.function(reduce_retracing=True)
def fgsm_attack(
    model: tf.keras.Model,
    images: tf.Tensor,
    labels: tf.Tensor,
    epsilon: float,
) -> tf.Tensor:
    with tf.GradientTape() as tape:
        tape.watch(images)
        predictions = model(images, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(labels, predictions)
    gradient = tape.gradient(loss, images)
    signed_gradient = tf.sign(gradient)
    return tf.clip_by_value(images + epsilon * signed_gradient, 0.0, 1.0)


@tf.function(reduce_retracing=True)
def pgd_attack(
    model: tf.keras.Model,
    images: tf.Tensor,
    labels: tf.Tensor,
    epsilon: float,
    steps: int,
) -> tf.Tensor:
    alpha = epsilon / 4.0
    adv = tf.identity(images)
    for _ in range(steps):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            predictions = model(adv, training=False)
            loss = tf.keras.losses.sparse_categorical_crossentropy(labels, predictions)
        gradient = tape.gradient(loss, adv)
        adv = adv + alpha * tf.sign(gradient)
        adv = tf.clip_by_value(adv, images - epsilon, images + epsilon)
        adv = tf.clip_by_value(adv, 0.0, 1.0)
    return adv


def evaluate_attack(
    model: tf.keras.Model,
    ds: tf.data.Dataset,
    epsilon: float,
    method: str,
    pgd_steps: int,
) -> dict[str, float]:
    clean_correct = 0
    attack_success = 0
    total = 0
    y_true: list[int] = []
    y_adv: list[int] = []
    for images, labels in ds:
        clean_probs = model(images, training=False)
        clean_pred = tf.argmax(clean_probs, axis=1)
        if method == "FGSM":
            adv_images = fgsm_attack(model, images, labels, epsilon)
        elif method == "PGD":
            adv_images = pgd_attack(model, images, labels, epsilon, pgd_steps)
        else:
            raise ValueError(method)
        adv_probs = model(adv_images, training=False)
        adv_pred = tf.argmax(adv_probs, axis=1)
        labels_np = labels.numpy()
        clean_np = clean_pred.numpy()
        adv_np = adv_pred.numpy()
        correct_mask = clean_np == labels_np
        clean_correct += int(correct_mask.sum())
        attack_success += int(np.logical_and(correct_mask, adv_np != labels_np).sum())
        total += len(labels_np)
        y_true.extend(labels_np.tolist())
        y_adv.extend(adv_np.tolist())
    adv_acc = float(accuracy_score(np.array(y_true), np.array(y_adv)))
    asr = float(attack_success / clean_correct) if clean_correct else 0.0
    return {
        "epsilon": float(epsilon),
        "epsilon_label": f"{round(epsilon * 255)}/255",
        "method": method,
        "adversarial_accuracy": adv_acc,
        "attack_success_rate": asr,
        "clean_correct": clean_correct,
        "samples": total,
    }


def limited_attack_dataset(
    test_df: pd.DataFrame,
    attack_samples: int | None,
    image_size: int,
    batch_size: int,
) -> tf.data.Dataset:
    if attack_samples and attack_samples < len(test_df):
        per_class = max(1, attack_samples // test_df["label"].nunique())
        sampled_with_original_index = (
            test_df.groupby("label", group_keys=False)
            .apply(
                lambda x: x.sample(min(len(x), per_class), random_state=SEED),
                include_groups=True,
            )
        )
        sampled = sampled_with_original_index.reset_index(drop=True)
        remainder = attack_samples - len(sampled)
        if remainder > 0:
            extra = test_df.drop(sampled_with_original_index.index, errors="ignore").sample(
                min(remainder, max(0, len(test_df) - len(sampled))),
                random_state=SEED,
            )
            sampled = pd.concat([sampled, extra], ignore_index=True)
        test_df = sampled.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return make_dataset(test_df, image_size, batch_size, shuffle=False)


def save_distribution_plot(class_counts: pd.DataFrame, output_path: Path) -> None:
    fig_height = max(8, len(class_counts) * 0.24)
    plt.figure(figsize=(12, fig_height))
    ordered = class_counts.sort_values("count", ascending=True)
    plt.barh(ordered["class_name"], ordered["count"], color="#2f6f5e")
    plt.title("Distribusi Kelas PlantVillage")
    plt.xlabel("Jumlah citra")
    plt.ylabel("Kelas")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_metric_plots(metrics_df: pd.DataFrame, output_dir: Path) -> None:
    clean = metrics_df[metrics_df["method"] == "Clean"].copy()
    if not clean.empty:
        plt.figure(figsize=(8, 5))
        plt.bar(clean["model"], clean["accuracy"], color="#315c8a")
        plt.ylim(0, 1)
        plt.title("Akurasi Clean per Model")
        plt.ylabel("Akurasi")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / "clean_accuracy_by_model.png", dpi=220)
        plt.close()

    attack = metrics_df[metrics_df["method"].isin(["FGSM", "PGD"])].copy()
    if attack.empty:
        return
    for value, ylabel, filename in [
        ("adversarial_accuracy", "Akurasi adversarial", "adversarial_accuracy_by_epsilon.png"),
        ("attack_success_rate", "Attack Success Rate", "attack_success_rate_by_epsilon.png"),
    ]:
        plt.figure(figsize=(10, 6))
        for (model, method), group in attack.groupby(["model", "method"]):
            group = group.sort_values("epsilon")
            plt.plot(
                group["epsilon_label"],
                group[value],
                marker="o",
                linewidth=2,
                label=f"{model} - {method}",
            )
        plt.ylim(0, 1)
        plt.title(ylabel + " terhadap tingkat perturbasi")
        plt.xlabel("Epsilon")
        plt.ylabel(ylabel)
        plt.grid(alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=220)
        plt.close()


def save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    output_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    plt.figure(figsize=(14, 12))
    plt.imshow(cm_norm, interpolation="nearest", cmap="YlGnBu")
    plt.title("Confusion Matrix Ternormalisasi - Model Terbaik")
    plt.colorbar(fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=6)
    plt.yticks(ticks, class_names, fontsize=6)
    plt.xlabel("Prediksi")
    plt.ylabel("Label aktual")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def save_adversarial_examples(
    model: tf.keras.Model,
    ds: tf.data.Dataset,
    class_names: list[str],
    output_path: Path,
) -> None:
    images, labels = next(iter(ds))
    images = images[:4]
    labels = labels[:4]
    adv = fgsm_attack(model, images, labels, 8 / 255)
    clean_pred = tf.argmax(model(images, training=False), axis=1).numpy()
    adv_pred = tf.argmax(model(adv, training=False), axis=1).numpy()
    plt.figure(figsize=(12, 8))
    for idx in range(len(images)):
        clean = images[idx].numpy()
        perturbed = adv[idx].numpy()
        diff = np.abs(perturbed - clean)
        for col, img, title in [
            (0, clean, f"Clean\n{class_names[clean_pred[idx]]}"),
            (1, perturbed, f"FGSM 8/255\n{class_names[adv_pred[idx]]}"),
            (2, diff / max(diff.max(), 1e-8), "Magnified diff"),
        ]:
            ax = plt.subplot(len(images), 3, idx * 3 + col + 1)
            ax.imshow(img)
            ax.set_title(title, fontsize=8)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/tfds/downloads/extracted")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--models", nargs="+", default=["MobileNetV2", "EfficientNetB0", "ResNet50", "DenseNet121"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-per-class", type=int, default=0)
    parser.add_argument("--attack-samples", type=int, default=760)
    parser.add_argument("--attack-methods", nargs="+", default=["FGSM", "PGD"], choices=["FGSM", "PGD"])
    parser.add_argument("--pgd-steps", type=int, default=10)
    args = parser.parse_args()

    set_reproducibility()
    output_dir = Path(args.output_dir)
    figures_dir = output_dir / "figures"
    models_dir = output_dir / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    dataset_dir = find_dataset_dir(Path(args.data_root))
    max_per_class = args.max_per_class if args.max_per_class > 0 else None
    df = scan_dataset(dataset_dir, max_per_class=max_per_class)
    class_names = sorted(df["class_name"].unique().tolist())
    class_counts = (
        df.groupby(["label", "class_name"]).size().reset_index(name="count").sort_values("label")
    )
    class_counts.to_csv(output_dir / "class_distribution.csv", index=False)
    save_distribution_plot(class_counts, figures_dir / "class_distribution.png")

    train_df, val_df, test_df = stratified_split(df)
    for name, split_df in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        split_df.to_csv(output_dir / f"{name}_split.csv", index=False)

    summary = {
        "dataset_dir": str(dataset_dir),
        "classes": len(class_names),
        "images": int(len(df)),
        "split": {"train": len(train_df), "validation": len(val_df), "test": len(test_df)},
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "max_per_class": max_per_class,
        "attack_samples": args.attack_samples,
        "seed": SEED,
        "tensorflow_version": tf.__version__,
        "gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    metrics: list[dict[str, object]] = []
    best_model: tf.keras.Model | None = None
    best_clean_acc = -1.0
    best_y_true: np.ndarray | None = None
    best_y_pred: np.ndarray | None = None

    train_ds = make_dataset(train_df, args.image_size, args.batch_size, shuffle=True)
    val_ds = make_dataset(val_df, args.image_size, args.batch_size, shuffle=False)
    test_ds = make_dataset(test_df, args.image_size, args.batch_size, shuffle=False)
    attack_ds = limited_attack_dataset(
        test_df, args.attack_samples, args.image_size, args.batch_size
    )

    for model_name in args.models:
        if model_name not in MODEL_SPECS:
            raise ValueError(f"Unknown model: {model_name}")
        print(f"\n=== Training {model_name} ===", flush=True)
        start = time.time()
        model = build_model(
            MODEL_SPECS[model_name],
            num_classes=len(class_names),
            image_size=args.image_size,
            learning_rate=args.learning_rate,
        )
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_accuracy",
                patience=2,
                restore_best_weights=True,
            )
        ]
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=args.epochs,
            callbacks=callbacks,
            verbose=2,
        )
        hist_df = pd.DataFrame(history.history)
        hist_df.to_csv(output_dir / f"history_{model_name}.csv", index=False)
        clean_acc, macro_f1, y_true, y_pred = evaluate_clean(model, test_ds)
        elapsed = time.time() - start
        metrics.append(
            {
                "model": model_name,
                "method": "Clean",
                "epsilon": 0.0,
                "epsilon_label": "0",
                "accuracy": clean_acc,
                "macro_f1": macro_f1,
                "adversarial_accuracy": clean_acc,
                "attack_success_rate": 0.0,
                "samples": len(test_df),
                "training_seconds": elapsed,
            }
        )
        metrics_df = pd.DataFrame(metrics)
        metrics_df.to_csv(output_dir / "metrics.csv", index=False)
        save_metric_plots(metrics_df, figures_dir)
        print(f"{model_name} clean accuracy={clean_acc:.4f}, macro_f1={macro_f1:.4f}", flush=True)
        for method in args.attack_methods:
            for epsilon in EPSILONS:
                result = evaluate_attack(model, attack_ds, epsilon, method, args.pgd_steps)
                result.update(
                    {
                        "model": model_name,
                        "accuracy": clean_acc,
                        "macro_f1": macro_f1,
                        "training_seconds": elapsed,
                    }
                )
                metrics.append(result)
                print(
                    f"{model_name} {method} eps={result['epsilon_label']} "
                    f"adv_acc={result['adversarial_accuracy']:.4f} "
                    f"ASR={result['attack_success_rate']:.4f}",
                    flush=True,
                )
                metrics_df = pd.DataFrame(metrics)
                metrics_df.to_csv(output_dir / "metrics.csv", index=False)
                save_metric_plots(metrics_df, figures_dir)

        model.save(models_dir / f"{model_name}.keras")
        if clean_acc > best_clean_acc:
            best_clean_acc = clean_acc
            best_model = model
            best_y_true = y_true
            best_y_pred = y_pred

        metrics_df = pd.DataFrame(metrics)
        metrics_df.to_csv(output_dir / "metrics.csv", index=False)
        save_metric_plots(metrics_df, figures_dir)

    if best_model is not None and best_y_true is not None and best_y_pred is not None:
        save_confusion_matrix(
            best_y_true, best_y_pred, class_names, figures_dir / "confusion_matrix_best_model.png"
        )
        save_adversarial_examples(
            best_model,
            attack_ds,
            class_names,
            figures_dir / "adversarial_examples_fgsm.png",
        )

    print("\nExperiment complete.", flush=True)
    print((output_dir / "metrics.csv").resolve(), flush=True)


if __name__ == "__main__":
    main()
