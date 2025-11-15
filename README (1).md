# Deepfake Video Detection API

This project is a **FastAPI-based Deepfake Detection System** that
analyses uploaded videos and predicts whether they are **REAL** or
**FAKE** using a Hugging Face deepfake classifier. It extracts frames,
detects faces, and processes them using a pretrained transformer model.

## 🚀 Features

-   Upload any **video file**
-   Automatically **sample frames**
-   Detect faces using `face_recognition`
-   Run deepfake classification using:
    -   `dima806/deepfake_vs_real_image_detection`
-   Returns **REAL / FAKE** + **confidence**
-   Clean & minimal HTML frontend

## ▶️ Running the App

    uvicorn main:app --reload

Visit:

    http://127.0.0.1:8000

## 📁 Project Structure

    main.py
    model.py
    your_model_weights.pth
    static/index.html
    requirements.txt
