"""Train MobileNetV2 to spot flakes, scaling and oiliness in close-up scalp images."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
from tensorflow.keras import layers

DATA, MODELS, REPORTS = Path("data/processed_big"), Path("models"), Path("reports")
CLASSES = ["flakes", "scaling", "oiliness"]
SIZE, BATCH = 224, 16
MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)
tf.keras.utils.set_random_seed(42)


def read_split(split):
    with open(DATA / split / "labels.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    paths = [str(DATA / split / r["filename"]) for r in rows]
    labels = np.array([[float(r[c]) for c in CLASSES] for r in rows], dtype="float32")
    return paths, labels


def load(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    return tf.image.resize(img, (SIZE, SIZE)), label  # RGB, values 0-255


def augment(img, label):
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, 25)
    img = tf.image.random_contrast(img, 0.8, 1.2)
    return tf.clip_by_value(img, 0, 255), label


def make_dataset(split, training=False):
    paths, labels = read_split(split)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels)).map(load).cache()
    if training:
        ds = ds.shuffle(len(paths)).map(augment)
    return ds.batch(BATCH), labels


train, y_train = make_dataset("train", training=True)
val, y_val = make_dataset("val")
test, y_test = make_dataset("test")

# Rarer signs count for more, so the model cannot simply ignore them
positives = y_train.sum(axis=0)
pos_weight = tf.constant((len(y_train) - positives) / np.maximum(positives, 1), tf.float32)


def weighted_loss(y_true, y_pred):
    y_pred = tf.clip_by_value(y_pred, 1e-7, 1 - 1e-7)
    loss = -(pos_weight * y_true * tf.math.log(y_pred)
             + (1 - y_true) * tf.math.log(1 - y_pred))
    return tf.reduce_mean(loss, axis=-1)


base = tf.keras.applications.MobileNetV2(
    input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet")
base.trainable = False

inputs = layers.Input((SIZE, SIZE, 3))
x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # preprocessing is saved in the model
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(len(CLASSES), activation="sigmoid")(x)
model = tf.keras.Model(inputs, outputs)

best_file = MODELS / "scalp_closeup.keras"
save_best = tf.keras.callbacks.ModelCheckpoint(best_file, save_best_only=True)
history = {"loss": [], "val_loss": []}


def fit(rate, epochs):
    model.compile(optimizer=tf.keras.optimizers.Adam(rate), loss=weighted_loss)
    stop = tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    h = model.fit(train, validation_data=val, epochs=epochs,
                  callbacks=[save_best, stop])
    for key in history:
        history[key] += h.history[key]


print("\nStage 1: train the new output layer")
fit(1e-3, 30)
print("\nStage 2: fine-tune the last 30 layers")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
fit(1e-5, 20)

model = tf.keras.models.load_model(best_file, compile=False)

# Choose each threshold on validation data, never on test data
val_scores = model.predict(val, verbose=0)
grid = np.arange(0.2, 0.81, 0.05)
thresholds = []
for i in range(len(CLASSES)):
    f1 = [precision_recall_fscore_support(
        y_val[:, i], val_scores[:, i] >= t, average="binary", zero_division=0)[2]
        for t in grid]
    thresholds.append(round(float(grid[int(np.argmax(f1))]), 2))

scores = model.predict(test, verbose=0)
report = {"classes": CLASSES, "thresholds": thresholds, "test_images": len(y_test),
          "results": {}}
print(f"\nTEST RESULTS ({len(y_test)} images)")
fig, axes = plt.subplots(1, len(CLASSES), figsize=(12, 3.5))
for i, name in enumerate(CLASSES):
    truth, pred = y_test[:, i].astype(int), (scores[:, i] >= thresholds[i]).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(
        truth, pred, average="binary", zero_division=0)
    result = {
        "positives": int(truth.sum()),
        "accuracy": float((truth == pred).mean()),
        "always_guess_majority": float(max(truth.mean(), 1 - truth.mean())),
        "precision": float(p), "recall": float(r), "f1": float(f1),
        "roc_auc": float(roc_auc_score(truth, scores[:, i]))
        if 0 < truth.sum() < len(truth) else None,
    }
    report["results"][name] = result
    print(name, {k: round(v, 2) if isinstance(v, float) else v for k, v in result.items()})

    cm = confusion_matrix(truth, pred, labels=[0, 1])
    axes[i].imshow(cm, cmap="Blues")
    axes[i].set(title=name, xlabel="Predicted", ylabel="Actual",
                xticks=[0, 1], yticks=[0, 1],
                xticklabels=["no", "yes"], yticklabels=["no", "yes"])
    for row in range(2):
        for col in range(2):
            axes[i].text(col, row, cm[row, col], ha="center", va="center", color="black",
                         bbox={"facecolor": "white", "edgecolor": "none"})
fig.tight_layout()
fig.savefig(REPORTS / "confusion_matrices.png", dpi=120)

plt.figure(figsize=(7, 4))
plt.plot(history["loss"], label="training")
plt.plot(history["val_loss"], label="validation")
plt.xlabel("Epoch")
plt.ylabel("Weighted loss")
plt.legend()
plt.tight_layout()
plt.savefig(REPORTS / "training_curves.png", dpi=120)

(MODELS / "scalp_closeup.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print("\nSaved the model in models/ and charts in reports/")
