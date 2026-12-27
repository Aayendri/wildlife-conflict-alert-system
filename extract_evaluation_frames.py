
import cv2
from pathlib import Path

video_path = "data/videos/elephhuman.mp4"

output_dir = Path("data/processed/evaluation")
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video opening failed!")
    raise SystemExit

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

print("Total video frames:", total_frames)

frame_number = 0
saved_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % 120 == 0:
        filename = output_dir / f"eval_{frame_number}.jpg"
        cv2.imwrite(str(filename), frame)
        saved_count += 1
        print("Saved:", filename.name)

    frame_number += 1

cap.release()

print("\nFrame extraction completed!")
print("Total images saved:", saved_count)
print("Output folder:", output_dir)
