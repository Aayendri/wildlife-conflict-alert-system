
import cv2
from pathlib import Path
from ultralytics import YOLO

# 1. Load YOLO model
model = YOLO("yolov8n.pt")

# 2. Video path
video_path = "data/videos/elephhuman.mp4"

# 3. Output directory
OUTPUT_DIR = Path("outputs/video_detection")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 4. Open video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video opening failed!")
    raise SystemExit

print("Video opened successfully!")

frame_count = 0
detection_count = 0
conflict_count = 0
saved_conflict_count = 0

# 5. Process video frame by frame
while True:

    ret, frame = cap.read()

    if not ret:
        break

    # 6. Detect humans and elephants
    results = model(
        frame,
        classes=[0, 20],
        conf=0.25,
        iou=0.45,
        max_det=20,
        verbose=False
    )

    boxes = results[0].boxes
    detected_classes = boxes.cls.cpu().tolist()

    has_person = 0 in detected_classes
    has_elephant = 20 in detected_classes

    # 7. Count frames containing detections
    if len(boxes) > 0:
        detection_count += 1

    # 8. Save only frames containing BOTH classes
    if has_person and has_elephant:

        conflict_count += 1

        annotated_frame = results[0].plot()

        print("WARNING! Human-Elephant Co-detection!")
        print("Frame number:", frame_count)

        # Save first 10 co-detection frames
        if saved_conflict_count < 10:

            output_path = OUTPUT_DIR / (
                f"conflict_frame_{frame_count}.jpg"
            )

            cv2.imwrite(str(output_path), annotated_frame)

            saved_conflict_count += 1

    # 9. Save every 30th frame
    if frame_count % 30 == 0:

        annotated_frame = results[0].plot()

        output_path = OUTPUT_DIR / f"frame_{frame_count}.jpg"

        cv2.imwrite(str(output_path), annotated_frame)

        print("Processed:", output_path.name)

    frame_count += 1

# 10. Release video
cap.release()

# 11. Final summary
print("\n========== DETECTION SUMMARY ==========")
print("Total frames:", frame_count)
print("Frames with detections:", detection_count)
print("Human-Elephant co-detection frames:", conflict_count)
print("Co-detection images saved:", saved_conflict_count)
print("Video processing completed!")
print("Output folder:", OUTPUT_DIR)
