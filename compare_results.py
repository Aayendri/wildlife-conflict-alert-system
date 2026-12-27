
import pandas as pd
from pathlib import Path

# Load both CSV files
prediction_file = Path("outputs/evaluation_report.csv")
ground_truth_file = Path("outputs/ground_truth.csv")

pred = pd.read_csv(prediction_file)
actual = pd.read_csv(ground_truth_file)

# Merge using image filename
df = pd.merge(actual, pred, on="Image", how="inner")

# Calculate count errors
df["People_Error"] = (
    df["People Detected"] - df["Actual_People"]
).abs()

df["Elephant_Error"] = (
    df["Elephants Detected"] - df["Actual_Elephants"]
).abs()

# Calculate Mean Absolute Error
people_mae = df["People_Error"].mean()
elephant_mae = df["Elephant_Error"].mean()

# Save comparison report
output_file = "outputs/comparison_report.csv"
df.to_csv(output_file, index=False)

print("\n========== MODEL EVALUATION ==========")
print("Images compared:", len(df))
print("People MAE:", round(people_mae, 3))
print("Elephant MAE:", round(elephant_mae, 3))

print("\nComparison report saved:", output_file)
print("\n", df.to_string(index=False))
