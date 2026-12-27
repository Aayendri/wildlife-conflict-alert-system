
import pandas as pd

# Load comparison report
df = pd.read_csv("outputs/comparison_report.csv")

# Identify over-detection and missed counts
df["People_Status"] = df.apply(
    lambda row: "Over-detected" if row["People Detected"] > row["Actual_People"]
    else "Missed" if row["People Detected"] < row["Actual_People"]
    else "Correct", axis=1
)

df["Elephant_Status"] = df.apply(
    lambda row: "Over-detected" if row["Elephants Detected"] > row["Actual_Elephants"]
    else "Missed" if row["Elephants Detected"] < row["Actual_Elephants"]
    else "Correct", axis=1
)

# Count each type of error
print("\n========== ERROR ANALYSIS ==========")

print("\nPEOPLE:")
print(df["People_Status"].value_counts())

print("\nELEPHANTS:")
print(df["Elephant_Status"].value_counts())

# Save detailed error report
df.to_csv("outputs/error_analysis.csv", index=False)

print("\nError analysis saved successfully!")
print("Output: outputs/error_analysis.csv")
