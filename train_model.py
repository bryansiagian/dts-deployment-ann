import hashlib
import json
from io import BytesIO
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow import keras
from tensorflow.keras import layers

from image_input import IMAGE_SIZE, prepare_image

ROOT = Path(__file__).resolve().parent
DATA_URL = "https://storage.googleapis.com/mledu-datasets/cats_and_dogs_filtered.zip"
LABELS = {"cats": 0, "dogs": 1}
SEED = 42
BATCH_SIZE = 32
EPOCHS = 25


def load_splits(archive_path):
    training = []
    held_out = {label: [] for label in LABELS.values()}
    seen = {}

    with ZipFile(archive_path) as archive:
        paths = []
        for name in archive.namelist():
            path = PurePosixPath(name)
            if (
                len(path.parts) == 4
                and path.parts[0] == "cats_and_dogs_filtered"
                and path.parts[1] in ("train", "validation")
                and path.parts[2] in LABELS
                and path.suffix.lower() in (".jpg", ".jpeg")
            ):
                paths.append(path)

        # Prioritaskan partisi train saat membuang salinan yang identik.
        paths.sort(key=lambda path: (path.parts[1] != "train", str(path)))
        for path in paths:
            _, split, class_name, _ = path.parts
            label = LABELS[class_name]
            raw = archive.read(str(path))
            digest = hashlib.sha256(raw).digest()

            if digest in seen:
                if seen[digest] != label:
                    raise ValueError(f"Gambar identik punya label berbeda: {path}")
                continue
            seen[digest] = label

            with Image.open(BytesIO(raw)) as image:
                item = (prepare_image(image), label)

            if split == "train":
                training.append(item)
            else:
                held_out[label].append(item)

    if {label for _, label in training} != set(LABELS.values()):
        raise ValueError("Kelas train tidak lengkap. Periksa arsip dataset.")

    validation, test = [], []
    rng = np.random.default_rng(SEED)
    for rows in held_out.values():
        if len(rows) < 2:
            raise ValueError("Data validasi dan uji tidak cukup untuk setiap kelas.")
        order = rng.permutation(len(rows))
        midpoint = len(rows) // 2
        validation.extend(rows[index] for index in order[:midpoint])
        test.extend(rows[index] for index in order[midpoint:])

    return training, validation, test


def make_dataset(rows, shuffle=False):
    images, labels = zip(*rows)
    dataset = tf.data.Dataset.from_tensor_slices(
        (np.stack(images), np.asarray(labels, dtype=np.float32).reshape(-1, 1))
    )
    if shuffle:
        dataset = dataset.shuffle(len(rows), seed=SEED)
    return dataset.batch(BATCH_SIZE).prefetch(1)


def build_model():
    inputs = keras.Input((IMAGE_SIZE, IMAGE_SIZE, 3), name="rgb")
    x = layers.Rescaling(1.0 / 255)(inputs)
    x = layers.RandomFlip("horizontal", seed=SEED)(x)

    for filters in (24, 48, 96):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(48, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="dog_score")(x)

    model = keras.Model(inputs, outputs, name="catdog_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy")],
    )
    return model


def export_and_check(model, samples):
    with TemporaryDirectory() as temp:
        saved_model = str(Path(temp) / "saved_model")
        model.export(saved_model)
        converter = tf.lite.TFLiteConverter.from_saved_model(saved_model)
        artifact = converter.convert()

    interpreter = tf.lite.Interpreter(model_content=artifact, num_threads=1)
    interpreter.allocate_tensors()
    model_input = interpreter.get_input_details()[0]
    model_output = interpreter.get_output_details()[0]

    if tuple(model_input["shape"]) != (1, IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f"Bentuk input TFLite tidak cocok: {model_input['shape']}")
    if model_input["dtype"] != np.float32:
        raise ValueError(f"Tipe input TFLite tidak cocok: {model_input['dtype']}")

    inputs = np.stack(samples).astype(np.float32)
    expected = model(inputs, training=False).numpy().reshape(-1)
    actual = []
    for image in inputs:
        interpreter.set_tensor(model_input["index"], image[None, ...])
        interpreter.invoke()
        actual.append(float(interpreter.get_tensor(model_output["index"])[0, 0]))

    actual = np.asarray(actual)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(actual > 0.5, expected > 0.5)
    return artifact, float(np.max(np.abs(actual - expected)))


def main():
    keras.utils.set_random_seed(SEED)
    archive = keras.utils.get_file(
        fname="cats_and_dogs_filtered.zip",
        origin=DATA_URL,
        cache_dir=str(ROOT),
        cache_subdir=".training-cache",
    )
    training, validation, test = load_splits(archive)

    model = build_model()
    model.summary()
    history = model.fit(
        make_dataset(training, shuffle=True),
        validation_data=make_dataset(validation),
        epochs=EPOCHS,
        callbacks=[
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=5, restore_best_weights=True,
            )
        ],
    )

    test_data = make_dataset(test)
    scores = model.predict(test_data, verbose=0).reshape(-1)
    truth = np.asarray([label for _, label in test])
    predictions = (scores > 0.5).astype(int)

    samples = [
        next(image for image, label in test if label == target)
        for target in LABELS.values()
    ]
    parity_samples = samples + [image for image, _ in test[::max(1, len(test) // 10)]]
    artifact, max_diff = export_and_check(model, parity_samples)

    metrics = {
        "dataset": DATA_URL,
        "seed": SEED,
        "labels": {"0": "cat", "1": "dog"},
        "train_images": len(training),
        "validation_images": len(validation),
        "test_images": len(test),
        "epochs_run": len(history.history["loss"]),
        "best_epoch": int(np.argmin(history.history["val_loss"])) + 1,
        "test_accuracy": float(np.mean(predictions == truth)),
        "test_confusion_matrix": tf.math.confusion_matrix(
            truth, predictions, num_classes=2,
        ).numpy().tolist(),
        "tflite_max_score_difference": max_diff,
    }

    (ROOT / "catdog_cnn.tflite").write_bytes(artifact)
    (ROOT / "model_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8",
    )

    sample_dir = ROOT / ".training-cache" / "samples"
    sample_dir.mkdir(parents=True, exist_ok=True)
    for name, image in zip(("cat-test.png", "dog-test.png"), samples):
        Image.fromarray(image).save(sample_dir / name)

    print(json.dumps(metrics, indent=2))
    print(f"Model siap diuji: {ROOT / 'catdog_cnn.tflite'}")


if __name__ == "__main__":
    main()