Object Classification using CNN (CIFAR-10)

A Convolutional Neural Network that identifies the main object in an image, built with TensorFlow and Keras.

Objectives
Build a CNN for automatic object classification in images
Train and test it on CIFAR-10
Normalize and prepare image data for training
Learn visual features such as shapes, patterns and colors
Evaluate accuracy and test on unseen images
Scope

This project does image classification, a simplified form of object detection: it names the main object but does not draw bounding boxes. It is limited to low-resolution (32×32) images and 10 fixed classes.

Dataset

CIFAR-10: 60,000 color images (50,000 train, 10,000 test) in 10 classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck. Keras downloads it automatically.

Architecture
Input 32x32x3
Conv2D: 32 filters, 3x3, ReLU
MaxPooling 2x2
Conv2D: 64 filters, 3x3, ReLU
MaxPooling 2x2
Flatten
Dense: 64, ReLU
Output: 10, Softmax
How It Works
Images are loaded and normalized to 0–1.
Convolution layers extract features like edges and patterns.
Pooling layers shrink the feature maps.
Dense layers classify the features into one of 10 classes.
The trained model predicts the object in a new image.
Literature Review

CNNs are widely used for image classification because they learn features automatically. Detectors such as YOLO and Faster R-CNN are more powerful but more complex and data-hungry, so a simple CNN suits a small project.

Tech Stack

Python, TensorFlow, Keras, NumPy, Matplotlib, Jupyter Notebook / Google Colab

Run It
bash
pip install -r requirements.txt
python train.py               # trains, saves the model and training_curves.png
python predict.py image.jpg   # classifies your own image
Results

Test accuracy: add your value after running train.py

Future Scope
Larger datasets and higher-resolution images
Data augmentation, dropout and deeper models
True object detection with bounding boxes
Applications such as surveillance and automated image tagging
Author

Kaveri Dhatrak (@kaveri157)
