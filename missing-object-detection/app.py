# app.py

import streamlit as st
import cv2
import numpy as np
import time

from detect import detect_objects
from compare import find_missing
from attention import FrameAttention
from alert import save_missing_crop

st.set_page_config(layout="wide")
st.title("Missing Object Detection System")

FRAME_SKIP = 12
attention = FrameAttention(history=5)

# ---------------- Upload Reference Image ----------------
st.sidebar.header("Upload Reference Image")

uploaded = st.sidebar.file_uploader(
    "Choose Image",
    type=["jpg", "png", "jpeg"]
)

if uploaded is None:
    st.warning("Please upload a reference image")
    st.stop()

file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
reference_image = cv2.imdecode(file_bytes, 1)

reference_objects, reference_boxes, reference_annotated = detect_objects(reference_image)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Reference Image")
    st.image(reference_annotated, channels="BGR")

start = st.sidebar.button("Start Detection")

frame_placeholder = col2.empty()
missing_section = st.empty()

# Dictionary to track missing objects dynamically
missing_objects_display = {}

# ---------------- Start Webcam ----------------
if start:

    cap = cv2.VideoCapture(0)

    frame_count = 0

    while True:

        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        if frame_count % FRAME_SKIP == 0:

            curr_objs, curr_boxes, annotated = detect_objects(frame)

            attention.update(curr_objs)
            stable_objs = attention.get_stable_objects()

            missing = find_missing(reference_objects, stable_objs)

            # Remove objects that reappeared
            for obj in list(missing_objects_display.keys()):
                if obj not in missing:
                    del missing_objects_display[obj]

            # Add newly missing objects
            new_crops = save_missing_crop(
                reference_image,
                reference_boxes,
                missing
            )

            for name, crop in new_crops.items():
                missing_objects_display[name] = crop

            # -------- Display Section --------
            with missing_section.container():

                if missing_objects_display:
                    st.error(
                        f"Missing Objects: {', '.join(missing_objects_display.keys())}"
                    )

                    st.subheader("Missing Object Thumbnails")

                    cols = st.columns(len(missing_objects_display))

                    for i, (name, crop) in enumerate(missing_objects_display.items()):
                        cols[i].image(crop, caption=name, width=150)
                else:
                    st.success("All Objects Present ✅")

            frame_placeholder.image(annotated, channels="BGR")

        time.sleep(0.03)

    cap.release()
