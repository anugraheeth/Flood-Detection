from ultralytics import YOLO
from pathlib import Path

MODEL_PATH = Path("Models") / "Flood_detection_weights.pt"
CONTEXT_MODEL = Path("Models") / "yolov8n.pt"
IMAGE_PATH = Path("Test_data") / "flood2.jpg"
CONFIDENCE_THRESHOLD = 0.25
MIN_FLOOD_CONFIDENCE = 0.90
OUTPUT_DIR = "Detections"

# Load models
flood_model = YOLO(MODEL_PATH)
context_model = YOLO(CONTEXT_MODEL)


print(f"Running detection on: {IMAGE_PATH}")

flood_results = flood_model.predict(
    source=IMAGE_PATH,
    conf=CONFIDENCE_THRESHOLD,
    save=True,
    project=OUTPUT_DIR,
    name="run",
    show_labels=True,
    show_conf=True,
    line_width=2
)

context_results = context_model.predict(
    source=IMAGE_PATH,
    conf=0.3,
    verbose=False
)

VALID_CONTEXT = {
    "person", "car", "bus", "truck",
    "motorcycle", "bicycle", "building", "house"
}

context_found = False
for result in context_results:
    for box in result.boxes:
        if context_model.names[int(box.cls[0])] in VALID_CONTEXT:
            context_found = True
            break

for result in flood_results:
    boxes = [
        box for box in result.boxes
        if float(box.conf[0]) >= MIN_FLOOD_CONFIDENCE
    ]

    print("\nDETECTION RESULTS")
    print(f"High-confidence flood detections: {len(boxes)}")

    if boxes and context_found  :
        print("\nFlood detected")

        for i, box in enumerate(boxes, start=1):
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            name = flood_model.names[cls]
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            print(f"\nDetection {i}:")
            print(f"  Class: {name}")
            print(f"  Confidence: {conf:.2%}")
            print(f"  Bbox: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")

    elif boxes:
        print("\nFlood-like region detected (Please Confirm Manually)")

    else:
        print("\nNo flood detected above 90% confidence")

print(f"\nResults saved to: {OUTPUT_DIR}/run/")
