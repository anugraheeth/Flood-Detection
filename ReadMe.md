# Flood Detection with Context Validation (YOLOv8)

This project performs flood detection on images using a custom-trained YOLO model.
To reduce false positives (e.g., rivers, beaches, lakes), a second YOLOv8 nano model is used to validate the presence of contextual objects such as people, vehicles, or buildings before confirming a flood event.

# Project Structure
```
Models/
│── Flood_detection_weights.pt
│── yolov8n.pt
│── Test_data/
│     └── sample_images.jpg
│── Detections
      └── run
            └── detection.jpg
│── Training
        └── accident_detection_training.ipynb
│── Flood_detection.py
│── .gitignore
│── ReadMe.md
```

# Environment Creation
## Step 1: Create a Virtual Environment
```
python -m venv Myenv
```
## Step 2: Activate the Environment

Windows
```
Myenv\Scripts\activate

```

Linux / macOS
```
source Myenv/bin/activate
```
## Step 3: Install Dependencies
```
pip install ultralytics opencv-python
```
# Code Explanation

The system uses two models:

Flood Detection Model

Custom-trained YOLO model

Detects flood or water-related regions

Applies a confidence threshold and a stricter final validation (≥ 80%)

Context Detection Model (YOLOv8n)

Detects general objects such as people, vehicles, and buildings

Used to validate whether the detected flood is likely to be in an urban or human-related environment

Context Validation Logic

Flood detection is confirmed only if:

At least one flood region is detected with confidence ≥ 80%

At least one contextual object (person, vehicle, or building) is present

This logic helps eliminate false detections from natural water bodies such as rivers or beaches.

# Code Flow

Load flood detection and context detection models

Read the input image from the Test_data directory

Run flood detection on the image

Run context detection on the same image

Filter flood detections by confidence (≥ 80%)

Check for the presence of valid contextual objects

Confirm or reject flood detection based on combined results

Save annotated output images to the Detections directory

Print detection details to the console

# Code Execution
## Step 1: Place Images

Add input images to the Test_data folder.

## Step 2: Run the Script

python Flood_detection.py

## Step 3: View Results

Annotated images are saved in:

Detections/run/


Console output displays:

Number of high-confidence flood detections

Bounding box details

Final flood decision

## Notes

Confidence threshold for flood confirmation is set to 90%

Context detection improves robustness in real-world scenarios

Relative paths are used for portability across systems