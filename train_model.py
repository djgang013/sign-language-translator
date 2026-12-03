import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator


DEFAULT_LABELS = np.array([*range(9), *range(10, 25)])
IMAGE_SIZE = 28
NUM_PIXELS = IMAGE_SIZE * IMAGE_SIZE
NUM_CLASSES = len(DEFAULT_LABELS)


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != NUM_PIXELS + 1:
        raise ValueError(
            f"Expected a label column and {NUM_PIXELS} pixel columns in {path}; "
            f"got shape {data.shape}"
        )

    labels = data[:, 0].astype(np.int64)
    if not np.array_equal(data[:, 0], labels):
        raise ValueError(f"Labels in {path} must be integers")

    images = data[:, 1:]
    if np.any(images < 0) or np.any(images > 255):
        raise ValueError(f"Pixel values in {path} must be between 0 and 255")

    return (images / 255.0).reshape(-1, IMAGE_SIZE, IMAGE_SIZE, 1), labels


def map_labels(labels: np.ndarray, known_labels: np.ndarray, path: Path) -> np.ndarray:
    if not np.isin(labels, known_labels).all():
        raise ValueError(f"Dataset contains labels not present in the training data: {path}")
    return np.searchsorted(known_labels, labels).astype(np.int64)


def stratified_split(
    labels: np.ndarray, validation_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices = []
    validation_indices = []

    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        validation_count = max(1, int(round(len(indices) * validation_fraction)))
        validation_indices.extend(indices[:validation_count])
        train_indices.extend(indices[validation_count:])

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.asarray(train_indices), np.asarray(validation_indices)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune the saved ASL classifier using the Sign Language MNIST CSVs."
    )
    parser.add_argument("--train-csv", type=Path, default=Path("sign_mnist_train.csv"))
    parser.add_argument("--test-csv", type=Path, default=Path("sign_mnist_test.csv"))
    parser.add_argument(
        "--initial-model", type=Path, default=Path("cnn_sign_language_model.h5")
    )
    parser.add_argument(
        "--output-model",
        type=Path,
        default=Path("cnn_sign_language_model_finetuned.keras"),
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive integers")
    if args.output_model.resolve() == args.initial_model.resolve():
        raise ValueError("Output model must differ from the initial model")

    train_images, raw_train_labels = load_dataset(args.train_csv)
    known_labels = np.unique(raw_train_labels)
    if not np.array_equal(known_labels, DEFAULT_LABELS):
        raise ValueError(
            "Training CSV must contain the 24 Sign Language MNIST labels "
            "(0-8 and 10-24; label 9 is excluded)"
        )
    train_labels = map_labels(raw_train_labels, known_labels, args.train_csv)

    test_images, raw_test_labels = load_dataset(args.test_csv)
    test_labels = map_labels(raw_test_labels, known_labels, args.test_csv)
    train_indices, validation_indices = stratified_split(
        train_labels, validation_fraction=0.15, seed=args.seed
    )

    model = tf.keras.models.load_model(args.initial_model, compile=False)
    if model.input_shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 1):
        raise ValueError(f"Unexpected model input shape: {model.input_shape}")
    if model.output_shape[-1] != NUM_CLASSES:
        raise ValueError(f"Expected {NUM_CLASSES} model outputs, got {model.output_shape}")

    model.compile(
        optimizer=Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    baseline_loss, baseline_accuracy = model.evaluate(
        test_images, test_labels, batch_size=args.batch_size, verbose=0
    )
    print(f"Initial test accuracy: {baseline_accuracy:.4%}")
    print(
        f"Fine-tuning on {len(train_indices)} images; "
        f"validating on {len(validation_indices)} images."
    )

    augmentation = ImageDataGenerator(
        rotation_range=10,
        zoom_range=0.1,
        width_shift_range=0.1,
        height_shift_range=0.1,
    )
    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        ModelCheckpoint(
            filepath=args.output_model,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    model.fit(
        augmentation.flow(
            train_images[train_indices],
            train_labels[train_indices],
            batch_size=args.batch_size,
            seed=args.seed,
        ),
        epochs=args.epochs,
        validation_data=(
            train_images[validation_indices],
            train_labels[validation_indices],
        ),
        callbacks=callbacks,
        verbose=1,
    )

    best_model = tf.keras.models.load_model(args.output_model, compile=False)
    best_model.compile(
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    test_loss, test_accuracy = best_model.evaluate(
        test_images, test_labels, batch_size=args.batch_size, verbose=0
    )
    print(f"Initial test loss: {baseline_loss:.4f}")
    print(f"Fine-tuned test loss: {test_loss:.4f}")
    print(f"Fine-tuned test accuracy: {test_accuracy:.4%}")
    print(f"Candidate model saved to: {args.output_model}")


if __name__ == "__main__":
    main()
