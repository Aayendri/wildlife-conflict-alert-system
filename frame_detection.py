
import cv2
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent

FRAME_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs" / "video_detection"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

model = YOLO("yolov8n.pt")

frame_files = sorted(
    FRAME_DIR.glob("*.jpg"),
    key=lambda x: int(x.stem.split("_")[1])
)

for frame_path in frame_files:

    image = cv2.imread(str(frame_path))

    if image is None:
        print("Could not read:", frame_path.name)
        continue

    results = model.predict(
        image,
        conf=0.25,
        verbose=False
    )

    result = results[0]

    annotated = result.plot()

    output_path = OUTPUT_DIR / frame_path.name

    cv2.imwrite(str(output_path), annotated)

    print("Processed:", frame_path.name)

print("YOLO frame detection completed!")
