
import pandas as pd
from pathlib import Path
import shutil

# Load error analysis report
df = pd.read_csv("outputs/error_analysis.csv")

# Create output folders
base_dir = Path("outputs/visual_errors")

categories = [
    "Missed_Elephants",
    "Over_Detected_Elephants",
    "Correct_Elephants"
]

for category in categories:
    (base_dir / category).mkdir(parents=True, exist_ok=True)

# Sort images by elephant detection status
for _, row in df.iterrows():

    image_name = row["Image"]
    status = row["Elephant_Status"]

    source = Path("outputs/evaluation_predictions") / image_name

    if status == "Missed":
        category = "Missed_Elephants"

    elif status == "Over-detected":
        category = "Over_Detected_Elephants"

    else:
        category = "Correct_Elephants"

    if source.exists():
        shutil.copy2(source, base_dir / category / image_name)

    print(image_name, "->", category)

print("\nVisual error analysis completed!")
print("Check folder:", base_dir)
