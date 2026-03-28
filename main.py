import cv2
import os
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import torch
import torchvision.transforms as transforms
from scipy.spatial.distance import cosine
import math
import torchreid
import numpy as np

#  LOAD YOLO 
yolo_model = YOLO("yolov8n.pt")

#  LOAD TRAINED OSNET 
osnet_model = torchreid.models.build_model(
    name='osnet_x0_25',
    num_classes=751,
    pretrained=False
)

torch.serialization.add_safe_globals([np.core.multiarray.scalar])
checkpoint = torch.load("models/osnet_market1501.pth", map_location='cpu', weights_only=False)
osnet_model.load_state_dict(checkpoint['state_dict'])

osnet_model.eval()
osnet_model.to('cpu')

#  TRANSFORMS 
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

KNOWN_CLASSES = [0, 2, 5, 7]  # person, car, bus, truck

CONFIDENCE_THRESHOLD = 0.4
REID_THRESHOLD = 0.45
POSITION_THRESHOLD = 100
MIN_FRAMES_TO_CONFIRM = 5

#  PROCESS ALL VIDEOS 
video_folder = "input_videos"
output_folder = "output"
#video_name = "test4.mp4" 

video_files = os.listdir(video_folder)

# Store final results for all videos
final_results = []

for video_name in video_files:
    print("\nProcessing:", video_name)

    VIDEO_PATH = os.path.join(video_folder, video_name)
    #VIDEO_PATH = os.path.join(video_name)
    OUTPUT_PATH = os.path.join(output_folder, "output_" + video_name)

    tracker = DeepSort(max_age=50)

    cap = cv2.VideoCapture(VIDEO_PATH)

    frame_width = int(cap.get(3))
    frame_height = int(cap.get(4))
    fps = cap.get(cv2.CAP_PROP_FPS)

    out = cv2.VideoWriter(OUTPUT_PATH,
                          cv2.VideoWriter_fourcc(*'mp4v'),
                          fps,
                          (frame_width, frame_height))

    # Database reset per video
    person_database = {}
    person_last_position = {}
    track_frame_count = {}
    counted_tracks = set()

    next_person_id = 1
    total_unique_people = 0

    # Counters per video
    known_count = 0
    unknown_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo_model(frame)[0]

        # Check how many detections YOLO is giving
        print("Detections:", len(results.boxes))

        detections = []
        embeddings = []
        centers = []

        for box in results.boxes:
            class_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if class_id in KNOWN_CLASSES and conf > CONFIDENCE_THRESHOLD:
                known_count += 1
                label = yolo_model.names[class_id]

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, f"Known: {label}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

                if class_id == 0:
                    w = x2 - x1
                    h = y2 - y1
                    detections.append(([float(x1), float(y1), float(w), float(h)], float(conf), 0))

                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)
                    centers.append((cx, cy))

                    person_img = frame[y1:y2, x1:x2]
                    if person_img.size > 0:
                        person_img = transform(person_img).unsqueeze(0)
                        with torch.no_grad():
                            emb = osnet_model(person_img)
                        embeddings.append(emb.squeeze(0).cpu().numpy())

            elif conf > CONFIDENCE_THRESHOLD:
                unknown_count += 1
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, "Unknown", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        tracks = tracker.update_tracks(detections, frame=frame)

        for i, track in enumerate(tracks):
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            l, t, r, b = map(int, track.to_ltrb())

            if i < len(embeddings):
                current_emb = embeddings[i]
                current_center = centers[i]

                if track_id not in track_frame_count:
                    track_frame_count[track_id] = 0
                track_frame_count[track_id] += 1

                matched_id = None
                best_distance = 999

                for person_id, emb_list in person_database.items():
                    for stored_emb in emb_list:
                        dist = cosine(current_emb, stored_emb)

                        prev_center = person_last_position[person_id]
                        pos_dist = math.sqrt(
                            (current_center[0] - prev_center[0])**2 +
                            (current_center[1] - prev_center[1])**2
                        )

                        if dist < REID_THRESHOLD and pos_dist < POSITION_THRESHOLD:
                            if dist < best_distance:
                                best_distance = dist
                                matched_id = person_id

                if matched_id is None:
                    if track_frame_count[track_id] >= MIN_FRAMES_TO_CONFIRM and track_id not in counted_tracks:
                        matched_id = next_person_id
                        person_database[matched_id] = [current_emb]
                        person_last_position[matched_id] = current_center
                        next_person_id += 1
                        total_unique_people += 1
                        counted_tracks.add(track_id)
                else:
                    person_database[matched_id].append(current_emb)
                    person_last_position[matched_id] = current_center

                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                if matched_id is not None:
                    cv2.putText(frame, f"Person ID: {matched_id}", (l, t - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        cv2.putText(frame, f"Total Unique People: {total_unique_people}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

        out.write(frame)
        cv2.imshow("Output", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    out.release()

    # Print per video results

    print("Results for:", video_name)
    print("Known Objects:", known_count)
    print("Unknown Objects:", unknown_count)
    print("Unique People:", total_unique_people)
    print("-----------------------------")

    final_results.append([video_name, known_count, unknown_count, total_unique_people])

cv2.destroyAllWindows()

# Final summary table
print("\nFINAL SUMMARY (ALL VIDEOS)")
print("Video Name | Known Objects | Unknown Objects | Unique People")
print("------------------------------------------------------------")

for result in final_results:
    print(f"{result[0]} | {result[1]} | {result[2]} | {result[3]}")

print("\nAll videos processed.")