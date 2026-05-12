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


def configure_tensorflow(mixed_precision: bool) -> None:
    """Keep GPU memory allocation friendly on 4 GB laptop GPUs."""
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:
            print(f"Could not set memory growth for {gpu.name}: {exc}", flush=True)
    if mixed_precision and gpus:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        print("Mixed precision enabled.", flush=True)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    constructor: object
    preprocess_mode: str


MODEL_SPECS = {
    "MobileNetV2": ModelSpec("MobileNetV2", tf.keras.applications.MobileNetV2, "mobilenet_v2"),
    "EfficientNetB0": ModelSpec("EfficientNetB0", tf.keras.applications.EfficientNetB0, "efficientnet"),
    "ResNet50": ModelSpec("ResNet50", tf.keras.applications.ResNet50, "resnet"),
    "DenseNet121": ModelSpec("DenseNet121", tf.keras.applications.DenseNet121, "densenet"),
}


def set_reproducibility() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    tf.keras.utils.set_random_seed(SEED)


def ensure_plantvillage(data_root: Path) -> Path:
    found = find_dataset_dir(data_root, raise_on_missing=False)
    if found:
        return found
    try:
        import tensorflow_datasets as tfds
    except ImportError as exc:
        raise RuntimeError("Install tensorflow-datasets or provide --data-root manually.") from exc

    tfds_root = data_root / "tfds"
    builder = tfds.builder("plant_village", data_dir=str(tfds_root))
    try:
        builder.download_and_prepare()
    except Exception as exc:
        print(f"TFDS prepare stopped with {type(exc).__name__}: {exc}")
        print("Checking whether the extracted image directory is already available.")
    found = find_dataset_dir(data_root, raise_on_missing=False)
    if found:
        return found
    raise FileNotFoundError("PlantVillage images were not found after TFDS download.")


def find_dataset_dir(root: Path, raise_on_missing: bool = True) -> Path | None:
    direct = root / "Plant_leave_diseases_dataset_without_augmentation"
    if direct.exists():
        return direct
    matches = list(root.rglob("Plant_leave_diseases_dataset_without_augmentation"))
    if matches:
        return matches[0]
    if raise_on_missing:
        raise FileNotFoundError("Could not find Plant_leave_diseases_dataset_without_augmentation.")
    return None


def scan_dataset(dataset_dir: Path, max_per_class: int | None) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    class_dirs = sorted(
        p for p in dataset_dir.iterdir() if p.is_dir() and p.name != "Background_without_leaves"
    )
    for label_id, class_dir in enumerate(class_dirs):
        files = sorted(
            p for p in class_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if max_per_class:
            rng = random.Random(SEED + label_id)
            files = rng.sample(files, min(max_per_class, len(files)))
        for path in files:
            rows.append({"path": str(path), "class_name": class_dir.name, "label": label_id})
    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError(f"No images found in {dataset_dir}")
    return df


def stratified_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["label"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label"]
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)


def decode_image(path: tf.Tensor, label: tf.Tensor, image_size: int) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, (image_size, image_size), method="bilinear")
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


def augment_image(image: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
    image = tf.image.random_flip_left_right(image, seed=SEED)
    image = tf.image.random_brightness(image, max_delta=0.08, seed=SEED)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1, seed=SEED)
    image = tf.clip_by_value(image, 0.0, 1.0)
    return image, label


def make_dataset(
    df: pd.DataFrame,
    image_size: int,
    batch_size: int,
    shuffle: bool,
    augment: bool = False,
) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df["label"].values))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(df), 10000), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: decode_image(p, y, image_size), num_parallel_calls=AUTOTUNE)
    if augment:
        ds = ds.map(augment_image, num_parallel_calls=AUTOTUNE)
    return ds.batch(batch_size).prefetch(AUTOTUNE)


def preprocessing_layer(mode: str) -> tf.keras.layers.Layer:
    if mode == "mobilenet_v2":
        return tf.keras.layers.Lambda(
            lambda x: tf.keras.applications.mobilenet_v2.preprocess_input(x * 255.0),
            name="mobilenetv2_preprocess",
            output_shape=lambda shape: shape,
        )
    if mode == "resnet":
        return tf.keras.layers.Lambda(
            lambda x: tf.keras.applications.resnet50.preprocess_input(x * 255.0),
            name="resnet50_preprocess",
            output_shape=lambda shape: shape,
        )
    if mode == "densenet":
        return tf.keras.layers.Lambda(
            lambda x: tf.keras.applications.densenet.preprocess_input(x * 255.0),
            name="densenet121_preprocess",
            output_shape=lambda shape: shape,
        )
    if mode == "efficientnet":
        return tf.keras.layers.Lambda(
            lambda x: x * 255.0,
            name="efficientnet_preprocess",
            output_shape=lambda shape: shape,
        )
    raise ValueError(mode)


def build_model(spec: ModelSpec, num_classes: int, image_size: int, learning_rate: float) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3), name="image_0_1")
    x = preprocessing_layer(spec.preprocess_mode)(inputs)
    base = spec.constructor(include_top=False, weights="imagenet", input_tensor=x, pooling="avg")
    base.trainable = False
    x = tf.keras.layers.Dropout(0.30, seed=SEED)(base.output)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", dtype="float32")(x)
    model = tf.keras.Model(inputs, outputs, name=f"{spec.name}_plantvillage")
    compile_model(model, learning_rate)
    return model


def compile_model(model: tf.keras.Model, learning_rate: float) -> None:
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )


def unfreeze_top_layers(model: tf.keras.Model, fine_tune_layers: int, learning_rate: float) -> None:
    backbone = next((layer for layer in model.layers if isinstance(layer, tf.keras.Model)), None)
    if backbone is None:
        return
    backbone.trainable = True
    for layer in backbone.layers[:-fine_tune_layers]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    compile_model(model, learning_rate)


def evaluate_clean(model: tf.keras.Model, ds: tf.data.Dataset) -> tuple[float, float, np.ndarray, np.ndarray]:
    y_true, y_pred = [], []
    for images, labels in ds:
        pred = tf.argmax(model(images, training=False), axis=1)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(pred.numpy().tolist())
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    return (
        float(accuracy_score(y_true_arr, y_pred_arr)),
        float(f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0)),
        y_true_arr,
        y_pred_arr,
    )


@tf.function(reduce_retracing=True)
def fgsm_attack(model: tf.keras.Model, images: tf.Tensor, labels: tf.Tensor, epsilon: float) -> tf.Tensor:
    with tf.GradientTape() as tape:
        tape.watch(images)
        probs = model(images, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(labels, probs)
    grad = tape.gradient(loss, images)
    return tf.clip_by_value(images + epsilon * tf.sign(grad), 0.0, 1.0)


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
    for _ in tf.range(steps):
        with tf.GradientTape() as tape:
            tape.watch(adv)
            probs = model(adv, training=False)
            loss = tf.keras.losses.sparse_categorical_crossentropy(labels, probs)
        grad = tape.gradient(loss, adv)
        adv = adv + alpha * tf.sign(grad)
        adv = tf.clip_by_value(adv, images - epsilon, images + epsilon)
        adv = tf.clip_by_value(adv, 0.0, 1.0)
    return adv


def sample_attack_df(test_df: pd.DataFrame, attack_samples: int) -> pd.DataFrame:
    if attack_samples <= 0 or attack_samples >= len(test_df):
        return test_df.reset_index(drop=True)
    per_class = max(1, attack_samples // test_df["label"].nunique())
    sampled = pd.concat(
        [
            group.sample(min(len(group), per_class), random_state=SEED)
            for _, group in test_df.groupby("label", sort=False)
        ],
        ignore_index=True,
    )
    return sampled.sample(frac=1.0, random_state=SEED).reset_index(drop=True)


def evaluate_attack(
    model: tf.keras.Model,
    ds: tf.data.Dataset,
    epsilon: float,
    method: str,
    pgd_steps: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    total = 0
    clean_correct = 0
    attack_success = 0
    y_true, y_clean, y_adv = [], [], []
    for images, labels in ds:
        clean_pred = tf.argmax(model(images, training=False), axis=1)
        if method == "FGSM":
            adv_images = fgsm_attack(model, images, labels, epsilon)
        elif method == "PGD":
            adv_images = pgd_attack(model, images, labels, epsilon, pgd_steps)
        else:
            raise ValueError(method)
        adv_pred = tf.argmax(model(adv_images, training=False), axis=1)
        labels_np = labels.numpy()
        clean_np = clean_pred.numpy()
        adv_np = adv_pred.numpy()
        correct = clean_np == labels_np
        clean_correct += int(correct.sum())
        attack_success += int(np.logical_and(correct, adv_np != labels_np).sum())
        total += len(labels_np)
        y_true.extend(labels_np.tolist())
        y_clean.extend(clean_np.tolist())
        y_adv.extend(adv_np.tolist())

    y_true_arr = np.array(y_true)
    y_clean_arr = np.array(y_clean)
    y_adv_arr = np.array(y_adv)
    adv_acc = float(accuracy_score(y_true_arr, y_adv_arr))
    asr = float(attack_success / clean_correct) if clean_correct else 0.0
    result = {
        "method": method,
        "epsilon": float(epsilon),
        "epsilon_label": f"{round(epsilon * 255)}/255",
        "adversarial_accuracy": adv_acc,
        "attack_success_rate": asr,
        "clean_correct": clean_correct,
        "samples": total,
    }
    vuln = pd.DataFrame({"label": y_true_arr, "clean_pred": y_clean_arr, "adv_pred": y_adv_arr})
    vuln["clean_correct"] = vuln["clean_pred"] == vuln["label"]
    vuln["attack_success"] = vuln["clean_correct"] & (vuln["adv_pred"] != vuln["label"])
    per_class = (
        vuln.groupby("label")
        .agg(samples=("label", "size"), clean_correct=("clean_correct", "sum"), attack_success=("attack_success", "sum"))
        .reset_index()
    )
    per_class["class_asr"] = per_class["attack_success"] / per_class["clean_correct"].replace(0, np.nan)
    per_class["class_asr"] = per_class["class_asr"].fillna(0.0)
    return result, per_class


def train_clean_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    output_dir: Path,
    model_name: str,
    head_epochs: int,
    fine_tune_epochs: int,
    fine_tune_layers: int,
) -> pd.DataFrame:
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=6, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(output_dir / "models" / f"{model_name}.keras"),
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]
    history_parts = []
    if head_epochs > 0:
        h = model.fit(train_ds, validation_data=val_ds, epochs=head_epochs, callbacks=callbacks, verbose=2)
        part = pd.DataFrame(h.history)
        part["stage"] = "head"
        history_parts.append(part)
    if fine_tune_epochs > 0:
        unfreeze_top_layers(model, fine_tune_layers=fine_tune_layers, learning_rate=1e-5)
        h = model.fit(train_ds, validation_data=val_ds, epochs=fine_tune_epochs, callbacks=callbacks, verbose=2)
        part = pd.DataFrame(h.history)
        part["stage"] = "fine_tune"
        history_parts.append(part)
    return pd.concat(history_parts, ignore_index=True) if history_parts else pd.DataFrame()


def train_adversarial_model(
    model: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    epochs: int,
    epsilon: float,
    output_path: Path,
) -> pd.DataFrame:
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()
    optimizer = tf.keras.optimizers.Adam(1e-4)
    train_acc = tf.keras.metrics.SparseCategoricalAccuracy()
    trainable_vars = model.trainable_variables

    @tf.function(reduce_retracing=True)
    def train_step(images: tf.Tensor, labels: tf.Tensor) -> None:
        adv = fgsm_attack(model, images, labels, epsilon)
        with tf.GradientTape() as tape:
            clean_probs = model(images, training=True)
            clean_loss = loss_fn(labels, clean_probs)
        clean_grads = tape.gradient(clean_loss, trainable_vars)

        with tf.GradientTape() as tape:
            adv_probs = model(adv, training=True)
            adv_loss = loss_fn(labels, adv_probs)
        adv_grads = tape.gradient(adv_loss, trainable_vars)

        grads = [
            None if clean_grad is None and adv_grad is None
            else clean_grad if adv_grad is None
            else adv_grad if clean_grad is None
            else (clean_grad + adv_grad) / 2.0
            for clean_grad, adv_grad in zip(clean_grads, adv_grads)
        ]
        optimizer.apply_gradients(
            [(grad, var) for grad, var in zip(grads, trainable_vars) if grad is not None]
        )
        train_acc.update_state(labels, clean_probs)
        train_acc.update_state(labels, adv_probs)

    best_val = -1.0
    wait = 0
    rows = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_acc.reset_state()
        for images, labels in train_ds:
            train_step(images, labels)
        val_loss, val_acc = model.evaluate(val_ds, verbose=0)
        rows.append(
            {
                "epoch": epoch,
                "train_accuracy": float(train_acc.result().numpy()),
                "val_accuracy": float(val_acc),
                "val_loss": float(val_loss),
                "seconds": time.time() - start,
            }
        )
        print(f"adv_train epoch={epoch} val_accuracy={val_acc:.4f}", flush=True)
        if val_acc > best_val:
            best_val = float(val_acc)
            wait = 0
            model.save(output_path)
        else:
            wait += 1
            if wait >= 6:
                break
    return pd.DataFrame(rows)


def save_basic_plots(metrics: pd.DataFrame, output_dir: Path) -> None:
    if metrics.empty or "method" not in metrics.columns:
        return
    fig_dir = output_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    clean = metrics[metrics["method"] == "Clean"]
    if not clean.empty:
        plt.figure(figsize=(8, 5))
        plt.bar(clean["model"], clean["accuracy"], color="#315c8a")
        plt.ylim(0, 1)
        plt.ylabel("Accuracy")
        plt.title("Clean Accuracy by Model")
        plt.xticks(rotation=20, ha="right")
        plt.tight_layout()
        plt.savefig(fig_dir / "clean_accuracy_by_model.png", dpi=220)
        plt.close()
    attacks = metrics[metrics["method"].isin(["FGSM", "PGD"])]
    for col, ylabel, file_name in [
        ("adversarial_accuracy", "Adversarial Accuracy", "adversarial_accuracy_by_epsilon.png"),
        ("attack_success_rate", "Attack Success Rate", "attack_success_rate_by_epsilon.png"),
    ]:
        if attacks.empty:
            continue
        plt.figure(figsize=(10, 6))
        for (model, method), group in attacks.groupby(["model", "method"]):
            group = group.sort_values("epsilon")
            plt.plot(group["epsilon_label"], group[col], marker="o", label=f"{model}-{method}")
        plt.ylim(0, 1)
        plt.ylabel(ylabel)
        plt.xlabel("Epsilon")
        plt.grid(alpha=0.25)
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(fig_dir / file_name, dpi=220)
        plt.close()


def save_confusion(y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str], output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    plt.figure(figsize=(14, 12))
    plt.imshow(cm_norm, cmap="YlGnBu")
    plt.colorbar(fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    plt.xticks(ticks, class_names, rotation=90, fontsize=6)
    plt.yticks(ticks, class_names, fontsize=6)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Normalized Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="/content/data")
    parser.add_argument("--output-dir", default="/content/plant_adv_outputs")
    parser.add_argument("--models", nargs="+", default=["MobileNetV2", "EfficientNetB0", "ResNet50", "DenseNet121"])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=40)
    parser.add_argument("--fine-tune-layers", type=int, default=40)
    parser.add_argument("--max-per-class", type=int, default=0)
    parser.add_argument("--attack-methods", nargs="+", default=["FGSM", "PGD"], choices=["FGSM", "PGD"])
    parser.add_argument("--attack-samples", type=int, default=0, help="0 means full test split.")
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument("--run-defense", action="store_true")
    parser.add_argument("--defense-model", default="MobileNetV2")
    parser.add_argument("--defense-epochs", type=int, default=20)
    parser.add_argument("--defense-epsilon", type=float, default=2 / 255)
    parser.add_argument("--mixed-precision", action="store_true")
    parser.add_argument("--defense-only", action="store_true")
    parser.add_argument("--defense-from-scratch", action="store_true")
    parser.add_argument("--skip-defense-training", action="store_true")
    args = parser.parse_args()

    configure_tensorflow(args.mixed_precision)
    set_reproducibility()
    output_dir = Path(args.output_dir)
    (output_dir / "models").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    dataset_dir = ensure_plantvillage(Path(args.data_root))
    max_per_class = args.max_per_class if args.max_per_class > 0 else None
    df = scan_dataset(dataset_dir, max_per_class)
    class_names = sorted(df["class_name"].unique().tolist())
    df.groupby(["label", "class_name"]).size().reset_index(name="count").to_csv(
        output_dir / "class_distribution.csv", index=False
    )
    train_df, val_df, test_df = stratified_split(df)
    attack_df = sample_attack_df(test_df, args.attack_samples)
    for name, split in [("train", train_df), ("validation", val_df), ("test", test_df), ("attack", attack_df)]:
        split.to_csv(output_dir / f"{name}_split.csv", index=False)

    summary = {
        "dataset_dir": str(dataset_dir),
        "images": int(len(df)),
        "classes": int(len(class_names)),
        "split": {"train": len(train_df), "validation": len(val_df), "test": len(test_df), "attack": len(attack_df)},
        "max_per_class": max_per_class,
        "head_epochs": args.head_epochs,
        "fine_tune_epochs": args.fine_tune_epochs,
        "attack_methods": args.attack_methods,
        "pgd_steps": args.pgd_steps,
        "tensorflow_version": tf.__version__,
        "gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "seed": SEED,
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    train_ds = make_dataset(train_df, args.image_size, args.batch_size, shuffle=True, augment=True)
    val_ds = make_dataset(val_df, args.image_size, args.batch_size, shuffle=False)
    test_ds = make_dataset(test_df, args.image_size, args.batch_size, shuffle=False)
    attack_ds = make_dataset(attack_df, args.image_size, args.batch_size, shuffle=False)

    metrics_rows: list[dict[str, object]] = []
    best = {"accuracy": -1.0, "model": "", "y_true": None, "y_pred": None}

    if not args.defense_only:
        for model_name in args.models:
            print(f"\n=== Training clean baseline: {model_name} ===", flush=True)
            model = build_model(MODEL_SPECS[model_name], len(class_names), args.image_size, 1e-3)
            start = time.time()
            history = train_clean_model(
                model,
                train_ds,
                val_ds,
                output_dir,
                model_name,
                args.head_epochs,
                args.fine_tune_epochs,
                args.fine_tune_layers,
            )
            history.to_csv(output_dir / f"history_{model_name}.csv", index=False)
            clean_acc, macro_f1, y_true, y_pred = evaluate_clean(model, test_ds)
            row = {
                "model": model_name,
                "method": "Clean",
                "epsilon": 0.0,
                "epsilon_label": "0",
                "accuracy": clean_acc,
                "macro_f1": macro_f1,
                "adversarial_accuracy": clean_acc,
                "attack_success_rate": 0.0,
                "samples": len(test_df),
                "training_seconds": time.time() - start,
            }
            metrics_rows.append(row)
            pd.DataFrame(metrics_rows).to_csv(output_dir / "metrics.csv", index=False)
            if clean_acc > best["accuracy"]:
                best = {"accuracy": clean_acc, "model": model_name, "y_true": y_true, "y_pred": y_pred}

            for method in args.attack_methods:
                for epsilon in EPSILONS:
                    result, per_class = evaluate_attack(model, attack_ds, epsilon, method, args.pgd_steps)
                    result.update({"model": model_name, "accuracy": clean_acc, "macro_f1": macro_f1})
                    metrics_rows.append(result)
                    tag = f"{model_name}_{method}_{result['epsilon_label'].replace('/', '_')}"
                    per_class["class_name"] = per_class["label"].map(lambda i: class_names[int(i)])
                    per_class.to_csv(output_dir / f"class_vulnerability_{tag}.csv", index=False)
                    pd.DataFrame(metrics_rows).to_csv(output_dir / "metrics.csv", index=False)
                    print(
                        f"{model_name} {method} eps={result['epsilon_label']} "
                        f"adv_acc={result['adversarial_accuracy']:.4f} "
                        f"ASR={result['attack_success_rate']:.4f}",
                        flush=True,
                    )
            save_basic_plots(pd.DataFrame(metrics_rows), output_dir)

    if best["y_true"] is not None:
        save_confusion(
            best["y_true"],
            best["y_pred"],
            class_names,
            output_dir / "figures" / f"confusion_matrix_{best['model']}.png",
        )

    if args.run_defense:
        print(f"\n=== Adversarial training defense: {args.defense_model} ===", flush=True)
        defense = build_model(MODEL_SPECS[args.defense_model], len(class_names), args.image_size, 1e-4)
        baseline_path = output_dir / "models" / f"{args.defense_model}.keras"
        defense_path = output_dir / "models" / f"{args.defense_model}_fgsm_defense.keras"
        if not args.defense_from_scratch and baseline_path.exists():
            defense.load_weights(baseline_path)
            print(f"Loaded baseline weights for defense: {baseline_path}", flush=True)
        if args.skip_defense_training:
            if not defense_path.exists():
                raise FileNotFoundError(f"Defense weights not found: {defense_path}")
            defense.load_weights(defense_path)
            print(f"Loaded existing defense weights: {defense_path}", flush=True)
        else:
            defense_history = train_adversarial_model(
                defense,
                train_ds,
                val_ds,
                epochs=args.defense_epochs,
                epsilon=args.defense_epsilon,
                output_path=defense_path,
            )
            defense_history.to_csv(output_dir / f"history_{args.defense_model}_fgsm_defense.csv", index=False)
            if defense_path.exists():
                defense.load_weights(defense_path)
                print(f"Restored best defense weights: {defense_path}", flush=True)
        clean_acc, macro_f1, _, _ = evaluate_clean(defense, test_ds)
        defense_rows = [
            {
                "model": f"{args.defense_model}_FGSMDefense",
                "method": "Clean",
                "epsilon_label": "0",
                "accuracy": clean_acc,
                "macro_f1": macro_f1,
                "adversarial_accuracy": clean_acc,
                "attack_success_rate": 0.0,
            }
        ]
        for method in args.attack_methods:
            for epsilon in EPSILONS:
                result, per_class = evaluate_attack(defense, attack_ds, epsilon, method, args.pgd_steps)
                result.update({"model": f"{args.defense_model}_FGSMDefense", "accuracy": clean_acc, "macro_f1": macro_f1})
                defense_rows.append(result)
                tag = f"{args.defense_model}_FGSMDefense_{method}_{result['epsilon_label'].replace('/', '_')}"
                per_class["class_name"] = per_class["label"].map(lambda i: class_names[int(i)])
                per_class.to_csv(output_dir / f"class_vulnerability_{tag}.csv", index=False)
        pd.DataFrame(defense_rows).to_csv(output_dir / "defense_comparison.csv", index=False)

    save_basic_plots(pd.DataFrame(metrics_rows), output_dir)
    print("\nExperiment complete.", flush=True)
    print(output_dir.resolve(), flush=True)


if __name__ == "__main__":
    main()
