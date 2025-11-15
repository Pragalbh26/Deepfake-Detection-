# main.py
import os
import shutil
import cv2
import torch
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from PIL import Image
import face_recognition
from transformers import AutoImageProcessor, AutoModelForImageClassification

# --- 1. INITIALIZATION ---
app = FastAPI()

# Get the device (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- LOAD MODEL FROM HUGGING FACE ---
model_name = "dima806/deepfake_vs_real_image_detection"
print(f"Loading model '{model_name}' from Hugging Face Hub...")
try:
    image_processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForImageClassification.from_pretrained(model_name).to(device)
    model.eval() # Set model to evaluation mode
    print("Model loaded successfully.")
except Exception as e:
    print(f"Failed to load model. Error: {e}")
    exit()

# --- 2. UPDATED HELPER FUNCTION FOR VIDEO ANALYSIS (WITH PROGRESS LOGGING) ---
def predict_video(video_path: str, frames_to_check: int = 8):
    """
    Samples multiple frames from a video, runs detection on each, 
    and aggregates the results for a final video-level prediction.
    """
    print("\n--- Starting Video Analysis ---")
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video has {total_frames} total frames.")
    
    if total_frames < 1:
        print("Error: Could not read video file or video has no frames.")
        cap.release()
        return None, None

    if total_frames < frames_to_check:
        frame_interval = 1
    else:
        frame_interval = total_frames // frames_to_check

    print(f"Checking up to {frames_to_check} frames at an interval of ~{frame_interval} frames.")

    fake_scores = []
    frames_with_faces = 0
    
    for i in range(frames_to_check):
        frame_num = i * frame_interval
        if frame_num >= total_frames:
            break
        
        print(f"  -> Processing frame {int(frame_num)}...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        if not ret:
            continue

        # Convert BGR (OpenCV) to RGB for face recognition
        rgb_frame = frame[:, :, ::-1]
        
        face_locations = face_recognition.face_locations(rgb_frame)
        
        if face_locations:
            frames_with_faces += 1
            print(f"     ... Face found! Running model...")
            top, right, bottom, left = face_locations[0]
            face_image_rgb = rgb_frame[top:bottom, left:right]
            face_image_pil = Image.fromarray(face_image_rgb)

            with torch.no_grad():
                inputs = image_processor(images=face_image_pil, return_tensors="pt").to(device)
                outputs = model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=1)[0]

                # Get the score for the "FAKE" class.
                # Find the index corresponding to the 'fake' label.
                fake_class_id = -1
                for class_id, label in model.config.id2label.items():
                    if "fake" in label.lower():
                        fake_class_id = class_id
                        break
                
                if fake_class_id != -1:
                    score = probabilities[fake_class_id].item()
                    fake_scores.append(score)
                    print(f"     ... Frame analysis complete. Fake score: {score:.2%}")

    cap.release()
    print("--- Finished Video Analysis ---")

    if not fake_scores:
        print("Result: No faces were detected in any of the sampled frames.")
        return None, None

    # Aggregate the results
    average_fake_score = np.mean(fake_scores)
    
    result = "FAKE" if average_fake_score > 0.5 else "REAL"
    
    # Confidence is the average probability of the predicted class
    confidence = average_fake_score if result == "FAKE" else 1 - average_fake_score
    
    print(f"Result: Found faces in {frames_with_faces} frames. Average fake score: {average_fake_score:.2%}. Final verdict: {result}")
    return result, confidence


# --- 3. API ENDPOINTS ---
@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    # Explicitly open the file with UTF-8 encoding to support all characters
    with open("static/index.html", encoding="utf-8") as f:
        return HTMLResponse(content=f.read(), status_code=200)

@app.post("/detect")
async def detect_fake_video(video: UploadFile = File(...)):
    upload_folder = "Uploaded_Files"
    os.makedirs(upload_folder, exist_ok=True)
    file_path = os.path.join(upload_folder, video.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(video.file, buffer)

        result, confidence = predict_video(file_path)

        if result is None:
            raise HTTPException(status_code=400, detail="Could not detect a face in the video. Please try another one.")

        return {"result": result, "confidence": f"{confidence:.2%}"}

    except Exception as e:
        print(f"An error occurred: {e}")
        raise HTTPException(status_code=500, detail="An internal error occurred during processing.")

    finally:
        if os.path.exists(file_path):
            os.remove(file_path)