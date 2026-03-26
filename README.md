# Yoga Pose Image Classification using CNN and TensorFlow/Keras

This project classifies yoga pose images using a Convolutional Neural Network (CNN) built with TensorFlow/Keras.

## Dataset structure

This code is written according to the dataset structure found in your notebook.
It also supports the extracted Kaggle-style nested folders you added, such as:

- `dataset/Bridge-Pose-20221027T035527Z-001/Bridge-Pose`
- `dataset/Child-Pose-20221027T035529Z-001/Child-Pose`

Keep your dataset folder like this:

```text
yoga_pose_classi/
|-- Dataset/
|   |-- Bridge-Pose/
|   |-- Child-Pose/
|   |-- Cobra-Pose/
|   |-- Downward-Dog-Pose/
|   |-- Pigeon-Pose/
|   |-- Seated-Twist-Pose/
|   |-- Standing-Mountain-Pose/
|   |-- Tree-Pose/
|   |-- Triangle-Pose/
|   |-- Warrior-Pose/
|-- sample_images/
|   |-- custom_pose.jpg
|-- yoga_pose_classifier.py
|-- requirements.txt
```

If your dataset is in the nested extracted format, the script will automatically create a clean `prepared_dataset` folder before training.

## Features

- Loads images using `image_dataset_from_directory`
- Resizes images to `224 x 224`
- Normalizes pixel values
- Uses data augmentation:
  - horizontal flip
  - random rotation
- Uses validation split
- Builds a CNN with:
  - Conv2D + ReLU layers
  - MaxPooling layers
  - Flatten layer
  - Dense layers
  - Softmax output layer
- Trains for up to 15 epochs with early stopping
- Evaluates on a test dataset
- Shows training accuracy and loss graphs
- Predicts one sample image
- Includes a custom image prediction function
- Saves the model as `yoga_model.h5`

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python yoga_pose_classifier.py
```

This trains the model and saves:

- `yoga_model.h5`
- `yoga_model.keras`
- `class_names.npy`

The training script also:

- stops early if validation accuracy stops improving
- reduces the learning rate automatically when validation loss plateaus
- saves the best model during training

## Custom image prediction

To test your own yoga image:

1. Create a folder named `sample_images`
2. Add an image named `custom_pose.jpg`
3. Run the script

The script will print the predicted class name and display the image.

## Web app

You can also run a simple local web page and upload an image directly.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the app:

```bash
python app.py
```

Then open this in your browser:

```text
http://127.0.0.1:5000
```

Important:

- Run `python yoga_pose_classifier.py` first so the trained model file `yoga_model.keras` is created.
- The web page uses that saved model to predict the uploaded image.
- If confidence is low, the web page shows a warning and the top 3 predictions.
