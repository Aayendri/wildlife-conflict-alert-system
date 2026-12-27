
import cv2
import pandas as pd
from pathlib import Path
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

INPUT_DIR = Path("data/processed/evaluation")
OUTPUT_DIR = Path("outputs/evaluation_predictions")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

image_files = sorted(INPUT_DIR.glob("*.jpg"))
report = []

for image_path in image_files:
    image = cv2.imread(str(image_path))

    if image is None:
        continue

    results = model(
        image,
        classes=[0, 20],
        conf=0.25,
        iou=0.45,
        max_det=20,
        verbose=False
    )

    classes = results[0].boxes.cls.cpu().tolist()

    people = sum(1 for c in classes if int(c) == 0)
    elephants = sum(1 for c in classes if int(c) == 20)

    report.append({
        "Image": image_path.name,
        "People Detected": people,
        "Elephants Detected": elephants
    })

df = pd.DataFrame(report)

df.to_csv("outputs/evaluation_report.csv", index=False)

print(df.to_string(index=False))
print("\nEvaluation report saved!")
print("Total images:", len(df))
print("Report: outputs/evaluation_report.csv")
