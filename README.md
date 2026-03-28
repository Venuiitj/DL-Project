# Open World Object Detection with Person Re-Identification

This project implements an Open World Object Detection pipeline using YOLOv8 for object detection, DeepSORT for multi-object tracking, and OSNet for person re-identification. The system processes a video, detects known and unknown objects, tracks persons across frames, re-identifies them after occlusion or re-entry, and counts the total number of unique people in the video.


## Overview

The project aims to:

1. Detect objects in each frame using the YOLOv8 model.
2. Classify objects as Known or Unknown.
3. Track detected persons using DeepSORT.
4. Re-identify persons after occlusion using OSNet.
5. Assign a unique ID to each person.
6. Count the total number of unique people.
7. Generate output video with bounding boxes and IDs.


## System Pipeline

Input Video  
→ YOLO Object Detection  
→ Known / Unknown Classification  
→ DeepSORT Tracking  
→ OSNet Re-Identification  
→ Cosine Similarity Matching  
→ Unique ID Assignment  
→ Unique Person Counting  
→ Output Video  


## Requirements

The following Python packages are required:

- numpy
- torch
- ultralytics
- deep-sort-realtime
- opencv-python
- torchreid
- scipy

To install the required dependencies, run:

pip install -r requirements.txt

## Setup

1. Download Market-1501 Dataset  
Download from: https://www.kaggle.com/datasets/pengcw1/market-1501  
Place the dataset inside: dataset/market1501/

2. Train Re-Identification Model  
Run the following command:

python train_reid.py

This will generate the trained model file:
models/osnet_market1501.pth

3. YOLOv8 Model  
The YOLOv8 model (yolov8n.pt) will be automatically downloaded when running the code.


## Code Structure

- YOLOv8 is used for object detection (known and unknown objects).
- DeepSORT is used for tracking persons across frames.
- OSNet is used for person re-identification.
- Cosine Similarity is used to match person features.
- The main program reads video frames, detects objects, tracks persons, re-identifies them, and counts unique people.


## Explanation of Key Components

### YOLOv8 Object Detection
YOLOv8 detects objects in each frame and identifies known and unknown objects.

### DeepSORT Tracking
DeepSORT tracks persons across frames and assigns tracking IDs.

### OSNet Re-Identification
OSNet extracts feature embeddings for each detected person and helps re-identify persons after occlusion.

### Cosine Similarity Matching
Cosine similarity compares feature embeddings and matches the same person across frames.

### Unique Person Counting
Each person is assigned a unique ID and counted only once even if they re-enter the video.

## Running the Code

1. Place your test video inside the input_videos folder.
2. Run the main file:

python main.py

3. The output video will be saved in the output folder.


## Output

The output video includes:
- Known object detection
- Unknown object detection
- Person tracking with ID
- Unique person count display


## Important Parameters

- CONFIDENCE_THRESHOLD → Minimum confidence for YOLO detection
- REID_THRESHOLD → Threshold for person re-identification
- MAX_AGE → Maximum frames to keep lost tracks
- MIN_FRAMES_TO_CONFIRM → Frames required before assigning new ID

These parameters can be adjusted in main.py to improve performance.

## References

YOLOv8: https://github.com/ultralytics/ultralytics  
DeepSORT: https://github.com/levan92/deep_sort_realtime  
OSNet: https://github.com/KaiyangZhou/deep-person-reid  
Market-1501 Dataset: https://www.kaggle.com/datasets/pengcw1/market-1501  
