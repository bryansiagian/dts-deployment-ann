import argparse
import hashlib
import json
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

from image_input import IMAGE_SIZE, prepare_image

ROOT = Path(__file__).resolve().parent
SEED = 42
CATEGORIES = {"Shirts": 0, "Tshirts": 0, "Jeans": 1, "Trousers": 1, "Track Pants": 1}
LABELS = ["Baju", "Celana"]
SOURCE = "https://huggingface.co/datasets/hgjun/fashion-product-images-small"


def load_products(directory):
    paths = sorted(directory.glob("train-*-of-*.parquet"))
    if not paths:
        raise ValueError(f"Tidak menemukan shard parquet di {directory}.")

    # Group all matching thumbnails before splitting to keep duplicates together.
    products = defaultdict(list)
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=512, columns=["articleType", "image"],
        ):
            for row in batch.to_pylist():
                category = row["articleType"]
                if category not in CATEGORIES:
                    continue
                with Image.open(BytesIO(row["image"]["bytes"])) as image:
                    pixels = prepare_image(image)
                digest = hashlib.sha256(pixels.tobytes()).digest()
                products[digest].append((category, pixels))

    counts = sorted({category for rows in products.values() for category, _ in rows})
    if set(counts) != set(CATEGORIES):
        raise ValueError(f"Kategori dataset tidak lengkap: {counts}.")
    by_category = defaultdict(list)
    duplicates, ambiguous = 0, 0
    for rows in products.values():
        if len({CATEGORIES[category] for category, _ in rows}) > 1:
            ambiguous += len(rows)
            continue
        category, pixels = rows[0]
        by_category[category].append(pixels)
        duplicates += len(rows) - 1
    return by_category, duplicates, ambiguous


def split_products(groups):
    rng = np.random.default_rng(SEED)
    partitions = [[], [], []]
    for category, products in sorted(groups.items()):
        order = rng.permutation(len(products))
        boundaries = (int(len(order) * 0.70), int(len(order) * 0.85))
        for partition, indexes in zip(partitions, np.split(order, boundaries)):
            partition.extend((products[index], CATEGORIES[category]) for index in indexes)
    if any(set(label for _, label in rows) != {0, 1} for rows in partitions):
        raise ValueError("Setiap partisi harus mencakup baju dan celana.")
    return [(np.stack(images), np.asarray(labels)) for images, labels in map(lambda p: tuple(zip(*p)), partitions)]


def build_model():
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3), name="rgb")
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.Flatten()(x)
    x = layers.Dense(64, activation="relu", name="hidden_1")(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation="relu", name="hidden_2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="trouser_score")(x)
    model = keras.Model(inputs, outputs, name="clothing_ann")
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def export_model(model, samples, target):
    expected = model(samples.astype(np.float32), training=False).numpy().ravel()
    with TemporaryDirectory() as temp:
        saved = str(Path(temp) / "saved")
        model.export(saved, verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved)
        contents = converter.convert()
    interpreter = tf.lite.Interpreter(model_content=contents, num_threads=1)
    interpreter.allocate_tensors()
    source = interpreter.get_input_details()[0]
    output = interpreter.get_output_details()[0]
    actual = []
    for sample in samples:
        interpreter.set_tensor(source["index"], sample.astype(np.float32)[None, ...])
        interpreter.invoke()
        actual.append(float(interpreter.get_tensor(output["index"])[0, 0]))
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(np.asarray(actual) >= 0.5, expected >= 0.5)
    target.write_bytes(contents)
    return float(np.max(np.abs(actual - expected)))


def save_browser_weights(model, target):
    dense = [layer for layer in model.layers if isinstance(layer, layers.Dense)]
    dimensions = [int(layer.kernel.shape[0]) for layer in dense] + [int(dense[-1].units)]
    header = np.asarray(dimensions, dtype="<u4").tobytes()
    weights = [
        np.asarray(array, dtype="<f4").tobytes()
        for layer in dense for array in layer.get_weights()
    ]
    target.write_bytes(header + b"".join(weights))


def main():
    parser = argparse.ArgumentParser(description="Train the Baju/Celana classifier.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    keras.utils.set_random_seed(SEED)
    groups, duplicates, ambiguous = load_products(args.data)
    (train_x, train_y), (val_x, val_y), (test_x, test_y) = split_products(groups)
    print({key: len(value) for key, value in groups.items()}, flush=True)
    class_counts = Counter(train_y)
    model = build_model()
    history = model.fit(
        train_x, train_y, validation_data=(val_x, val_y),
        batch_size=64, epochs=args.epochs,
        class_weight={label: len(train_y) / (2 * count) for label, count in class_counts.items()},
        callbacks=[keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True,
        )],
        verbose=2,
    )
    scores = model.predict(test_x, verbose=0).ravel()
    predicted = (scores >= 0.5).astype(int)
    confusion = tf.math.confusion_matrix(test_y, predicted, num_classes=2).numpy()
    examples = [int(np.flatnonzero((test_y == label) & (predicted == label))[0]) for label in (0, 1)]
    samples = test_x[examples + list(range(0, len(test_x), 30))]
    max_diff = export_model(model, samples, ROOT / "clothing_ann.tflite")
    save_browser_weights(model, ROOT / "clothing_ann.weights")
    keras_path = ROOT / "clothing_ann.keras"
    model.save(keras_path)
    report = {
        "dataset": SOURCE,
        "seed": SEED,
        "labels": LABELS,
        "parameters": model.count_params(),
        "subcategory_counts": {key: len(value) for key, value in sorted(groups.items())},
        "duplicates_removed": duplicates,
        "ambiguous_images_removed": ambiguous,
        "train": len(train_y), "validation": len(val_y), "test": len(test_y),
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "accuracy": float(np.mean(predicted == test_y)),
        "confusion_matrix": confusion.tolist(),
        "tflite_max_score_difference": max_diff,
    }
    (ROOT / "model_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    np.savez(ROOT / ".training-cache" / "holdout.npz", images=test_x, labels=test_y, scores=scores)
    for label, index in enumerate(examples):
        Image.fromarray(test_x[index]).save(ROOT / ".training-cache" / f"test-{label}.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    (ROOT / ".training-cache").mkdir(exist_ok=True)
    main()
