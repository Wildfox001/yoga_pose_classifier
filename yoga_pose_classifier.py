import os
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np

# Reduce oneDNN / MKL memory pressure on some Windows CPU setups.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tensorflow as tf
from tensorflow.keras import layers, models


# ============================================================
# Yoga Pose Image Classification using CNN and TensorFlow/Keras
# ============================================================
# This script is written for a dataset folder named "Dataset"
# based on the structure found in your notebook.
#
# Expected dataset structure:
# Dataset/
#   Bridge-Pose/
#   Child-Pose/
#   Cobra-Pose/
#   Downward-Dog-Pose/
#   Pigeon-Pose/
#   Seated-Twist-Pose/
#   Standing-Mountain-Pose/
#   Tree-Pose/
#   Triangle-Pose/
#   Warrior-Pose/
#
# Each folder should contain images of that yoga pose.


DATASET_CANDIDATES = [
    Path("Dataset"),
    Path("dataset"),
    Path("yoga-pose-classifire"),
    Path("yoga-pose-classifier"),
]
PREPARED_DATASET_DIR = Path("prepared_dataset")
MODEL_PATH = "yoga_model.keras"
CLASS_NAMES_PATH = "class_names.npy"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 8
EPOCHS = 15
SEED = 42
VALIDATION_SPLIT = 0.2
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def find_dataset_dir():
    """
    Find the dataset folder automatically.
    The script checks a few common folder names first.
    """
    for candidate in DATASET_CANDIDATES:
        if candidate.exists() and candidate.is_dir():
            return candidate

    available_directories = [item.name for item in Path(".").iterdir() if item.is_dir()]
    raise FileNotFoundError(
        "Dataset folder not found.\n"
        f"Tried these folder names: {[str(path) for path in DATASET_CANDIDATES]}\n"
        f"Directories currently available in this folder: {available_directories}\n"
        "Please place your yoga pose dataset inside one of these folders:\n"
        "- Dataset\n"
        "- dataset\n"
        "- yoga-pose-classifire\n"
        "- yoga-pose-classifier"
    )


def check_dataset(dataset_dir):
    """Check whether the dataset folder exists and has class subfolders."""
    class_folders = [folder for folder in dataset_dir.iterdir() if folder.is_dir()]
    if len(class_folders) < 2:
        raise ValueError(
            f"The dataset folder '{dataset_dir}' must contain at least 2 class folders.\n"
            "Example: Dataset/Bridge-Pose, Dataset/Tree-Pose"
        )


def directory_contains_images(folder_path):
    """Return True if a folder contains at least one image file."""
    for file_path in folder_path.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
            return True
    return False


def prepare_dataset_structure(dataset_dir):
    """
    Convert nested extracted folders into a clean dataset layout:
    prepared_dataset/
      Class-1/
      Class-2/
      ...

    This handles datasets where each class is inside an extra wrapper folder.
    """
    if PREPARED_DATASET_DIR.exists():
        shutil.rmtree(PREPARED_DATASET_DIR)
    PREPARED_DATASET_DIR.mkdir(parents=True, exist_ok=True)

    found_class_folders = []

    for item in dataset_dir.iterdir():
        if not item.is_dir():
            continue

        # Skip helper folders that are not class data.
        if item.name.lower() == "sample_images":
            continue

        if directory_contains_images(item):
            found_class_folders.append(item)
            continue

        child_directories = [child for child in item.iterdir() if child.is_dir()]
        for child_directory in child_directories:
            if directory_contains_images(child_directory):
                found_class_folders.append(child_directory)

    if len(found_class_folders) < 2:
        raise ValueError(
            f"No usable class folders were found inside: {dataset_dir.resolve()}\n"
            "Make sure each yoga pose folder contains image files."
        )

    for source_class_dir in found_class_folders:
        target_class_dir = PREPARED_DATASET_DIR / source_class_dir.name
        target_class_dir.mkdir(parents=True, exist_ok=True)

        for image_file in source_class_dir.iterdir():
            if image_file.is_file() and image_file.suffix.lower() in IMAGE_EXTENSIONS:
                shutil.copy2(image_file, target_class_dir / image_file.name)

    print(f"Prepared dataset folder: {PREPARED_DATASET_DIR.resolve()}")
    return PREPARED_DATASET_DIR


def load_datasets(dataset_dir):
    """
    Load images from folders using image_dataset_from_directory.
    We create:
    - training dataset from 80% of the images
    - temporary dataset from 20% of the images
    Then we split the temporary dataset into validation and test datasets.
    """
    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VALIDATION_SPLIT,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=True,
    )

    temp_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=VALIDATION_SPLIT,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int",
        shuffle=False,
    )

    class_names = train_ds.class_names
    print("\nDetected yoga pose classes:")
    for index, class_name in enumerate(class_names):
        print(f"{index}: {class_name}")

    return train_ds, temp_ds, class_names


def split_validation_and_test(temp_ds):
    """
    Split the temporary dataset into validation and test datasets.
    This keeps evaluation separate from training.
    """
    total_batches = tf.data.experimental.cardinality(temp_ds).numpy()

    if total_batches < 2:
        raise ValueError(
            "Not enough validation batches to create separate validation and test datasets.\n"
            "Please add more images to the Dataset folder."
        )

    validation_batches = total_batches // 2
    test_batches = total_batches - validation_batches

    if validation_batches == 0 or test_batches == 0:
        raise ValueError(
            "Validation or test dataset would be empty.\n"
            "Please add more images or reduce the batch size."
        )

    val_ds = temp_ds.take(validation_batches)
    test_ds = temp_ds.skip(validation_batches)
    return val_ds, test_ds


def prepare_datasets(train_ds, val_ds, test_ds):
    """Improve performance using cache and prefetch."""
    autotune = tf.data.AUTOTUNE

    train_ds = train_ds.shuffle(1000).prefetch(buffer_size=autotune)
    val_ds = val_ds.prefetch(buffer_size=autotune)
    test_ds = test_ds.prefetch(buffer_size=autotune)

    return train_ds, val_ds, test_ds


def get_class_counts(dataset, num_classes):
    """Count training samples for each class."""
    class_counts = np.zeros(num_classes, dtype=np.int32)
    for _, labels in dataset.unbatch():
        class_counts[int(labels.numpy())] += 1
    return class_counts


def create_class_weights(train_ds, num_classes, class_names):
    """
    Create class weights so the model does not keep favoring one pose.
    """
    class_counts = get_class_counts(train_ds, num_classes)
    total_samples = int(np.sum(class_counts))

    class_weights = {}
    print("\nTraining class distribution:")
    for class_index, count in enumerate(class_counts):
        if count > 0:
            weight = float(total_samples / (num_classes * count))
            class_weights[class_index] = weight
        else:
            weight = 0.0

        print(
            f"{class_names[class_index]}: {count} images, class_weight={weight:.4f}"
        )

    return class_weights


def build_cnn_model(num_classes):
    """
    Build a stronger CNN classifier using a pretrained Keras CNN backbone.
    This usually performs much better than training a small CNN from scratch.
    """
    data_augmentation = tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.15),
            layers.RandomZoom(0.1),
        ],
        name="data_augmentation",
    )

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = layers.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))
    x = data_augmentation(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(
        inputs=inputs,
        outputs=outputs,
        name="yoga_pose_classifier",
    )

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def plot_training_history(history):
    """Plot accuracy and loss graphs using matplotlib."""
    train_accuracy = history.history["accuracy"]
    val_accuracy = history.history["val_accuracy"]
    train_loss = history.history["loss"]
    val_loss = history.history["val_loss"]
    epochs_range = range(1, len(train_accuracy) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, train_accuracy, marker="o", label="Training Accuracy")
    plt.plot(epochs_range, val_accuracy, marker="o", label="Validation Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, train_loss, marker="o", label="Training Loss")
    plt.plot(epochs_range, val_loss, marker="o", label="Validation Loss")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()


def predict_sample_image(model, test_ds, class_names):
    """Pick one sample image from the test dataset and predict its class."""
    for image_batch, label_batch in test_ds.take(1):
        sample_image = image_batch[0]
        true_label_index = int(label_batch[0].numpy())

        prediction = model.predict(tf.expand_dims(sample_image, axis=0), verbose=0)
        predicted_index = int(np.argmax(prediction[0]))

        predicted_class = class_names[predicted_index]
        true_class = class_names[true_label_index]

        print("\nSample prediction from test dataset")
        print("True class:", true_class)
        print("Predicted class:", predicted_class)

        plt.figure(figsize=(5, 5))
        plt.imshow(sample_image.numpy().astype("uint8"))
        plt.title(f"True: {true_class}\nPredicted: {predicted_class}")
        plt.axis("off")
        plt.show()
        break


def predict_custom_image(model, image_path, class_names):
    """
    Load a custom image, predict the yoga pose,
    and print the predicted class name.
    """
    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(f"Custom image not found: {image_path.resolve()}")

    image = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    image_array = tf.keras.utils.img_to_array(image)
    image_array = tf.expand_dims(image_array, axis=0)

    predictions = model.predict(image_array, verbose=0)
    predicted_index = int(np.argmax(predictions[0]))
    predicted_class = class_names[predicted_index]
    confidence = float(np.max(predictions[0]) * 100)

    print("\nCustom image prediction")
    print("Predicted class name:", predicted_class)
    print(f"Confidence: {confidence:.2f}%")

    plt.figure(figsize=(5, 5))
    plt.imshow(image)
    plt.title(f"Predicted: {predicted_class}")
    plt.axis("off")
    plt.show()

    return predicted_class


def main():
    # Step 1: Check the dataset
    raw_dataset_dir = find_dataset_dir()
    print(f"Found dataset folder: {raw_dataset_dir.resolve()}")

    # Step 2: Convert nested dataset folders into a clean class-folder structure
    dataset_dir = prepare_dataset_structure(raw_dataset_dir)
    check_dataset(dataset_dir)

    # Step 3: Load images from dataset folders
    train_ds, temp_ds, class_names = load_datasets(dataset_dir)

    # Step 4: Create validation and test datasets
    val_ds, test_ds = split_validation_and_test(temp_ds)

    # Step 5: Prepare datasets for faster training
    train_ds, val_ds, test_ds = prepare_datasets(train_ds, val_ds, test_ds)
    class_weights = create_class_weights(train_ds, len(class_names), class_names)

    # Step 6: Build the CNN model
    model = build_cnn_model(num_classes=len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]

    # Step 7: Train the model for at least 10 epochs
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights,
    )

    # Step 8: Evaluate the model on the test dataset
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    print(f"\nTest Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")

    # Step 9: Show accuracy and loss graphs
    plot_training_history(history)

    # Step 10: Predict a sample image from the test dataset
    predict_sample_image(model, test_ds, class_names)

    # Step 11: Save the trained model
    model.save(MODEL_PATH)
    print(f"\nModel saved successfully as: {MODEL_PATH}")

    # Save class names so the web app can decode predictions correctly
    np.save(CLASS_NAMES_PATH, np.array(class_names))
    print(f"Class names saved successfully as: {CLASS_NAMES_PATH}")

    # Step 12: Predict a custom image if the user adds one
    custom_image_path = Path("sample_images/custom_pose.jpg")
    fallback_custom_image_path = raw_dataset_dir / "sample_images" / "custom_pose.jpg"

    if custom_image_path.exists():
        predict_custom_image(model, custom_image_path, class_names)
    elif fallback_custom_image_path.exists():
        predict_custom_image(model, fallback_custom_image_path, class_names)
    else:
        print("\nCustom image prediction skipped.")
        print("If you want to test your own image, add it here:")
        print(custom_image_path.resolve())


if __name__ == "__main__":
    main()
