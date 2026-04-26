# detect.py

from ultralytics import YOLO
import cv2
import numpy as np

# Use better model
model = YOLO("models/yolov8s.pt")


# -------- Lighting Enhancement --------
def enhance_lighting(frame):
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)

    merged = cv2.merge((cl, a, b))
    enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    return enhanced


# -------- Detection Function --------
def detect_objects(frame):

    frame = enhance_lighting(frame)

    results = model.predict(
        frame,
        imgsz=800,
        conf=0.35,
        iou=0.5,
        device="cpu"   # remove if GPU available
    )

    detected_objects = []
    boxes = []
    annotated = frame.copy()

    for r in results:
        for box in r.boxes:

            class_id = int(box.cls[0])
            name = model.names[class_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            detected_objects.append(name)
            boxes.append((name, x1, y1, x2, y2))

            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                name,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    return detected_objects, boxes, annotated
