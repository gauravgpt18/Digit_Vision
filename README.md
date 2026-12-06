# Handwritten Digit Recognition Web App

A machine learning web application built using **Python**, **Scikit-Learn**, **OpenCV**, and **Streamlit** to classify handwritten digits (0–9) from uploaded images. The application processes real-world photos automatically and predicts the digit using a trained **K-Nearest Neighbors (KNN)** model.

**Live Application:** [Click here to view the deployed app](https://digitvision0.streamlit.app/)

---

## Project Overview

Standard digit classifiers often struggle with real-world camera photos due to uneven lighting, shadows, or off-center writing. This project solves that problem by combining a K-Nearest Neighbors classifier trained on 28x28 grayscale digit images with an automated computer vision preprocessing pipeline.

### Key Features
* **Automated Image Preprocessing:** Converts uploaded images to grayscale, removes paper shadows using Otsu thresholding, and automatically detects light or dark backgrounds.
* **Smart Cropping and Centering:** Extracts the bounding box of the handwritten digit, scales it proportionally to a 20x20 frame, and aligns it to the exact center of mass on a 28x28 canvas.
* **Stroke Enhancement:** Thickens thin pen lines so real-world photos match standard MNIST training data thickness.
* **Confidence Distribution:** Displays the predicted digit along with its confidence score and a probability chart across all ten classes (0–9).

---

## Tech Stack

* **Frontend & Deployment:** Streamlit, Custom CSS
* **Machine Learning:** Scikit-Learn (`KNeighborsClassifier`), Joblib
* **Image Processing:** OpenCV (`opencv-python-headless`), Pillow, NumPy

---

## Project Structure

```text
Digit-Recognition-App/
├── app.py              # Main Streamlit application and image preprocessing pipeline
├── numpredict.pkl      # Trained K-Nearest Neighbors model file
├── requirements.txt    # Required Python dependencies
└── README.md           # Project documentation
