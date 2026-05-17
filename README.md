# Gesture Detection System (Mini Project)

A lightweight Convolutional Neural Network (CNN) designed to detect and classify hand gestures in real-time. This project was developed as a mini-project.

## 🚀 Supported Gestures
The model is trained to recognize the following 4 primary hand gestures:
* ✊ **Fist**
* ✌️ **Peace Sign**
* ✋ **Stop Sign**
* 👍 **Thumbs Up**

## 📂 Project Structure
* `gesture_train_cnn.py` - Script used to train the CNN model.
* `gesture_test_cnn.py` - Script to test model performance or run real-time inference.
* `dataset_proj.py` - Dataset preprocessing script.
* `gesture_cnn_model_8class.h5` - Saved trained CNN model weights.
* `mlp_model.npy` - Saved auxiliary model weights.
* `requirements.txt` - List of required Python dependencies.

## 📊 Performance & Visualization
The directory includes key performance metrics visualized during the training phase:
* `training_history.png` - Shows accuracy and loss curves for training and validation.
* `confusion_matrix.png` - Displays the evaluation matrix across the gesture classes.

## 📸 Automated Dataset Generation
This project features an automated dataset creation pipeline, removing the need to download external data:
* **Real-time Capture**: Generates the dataset on-the-fly by capturing frames via webcam.
* **ROI Extraction**: Utilizes a bounding box (Region of Interest) to isolate the hand area.
* **Pre-processing**: Automatically crops, grayscales, and resizes raw images before saving.
