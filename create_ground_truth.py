import pandas as pd

data = []

print("GROUND TRUTH DATA ENTRY")
print("Enter the actual number of people and elephants in each image.")

for i in range(30):
    print(f"\nImage {i + 1}")

    people = int(input("Actual number of people: "))
    elephants = int(input("Actual number of elephants: "))

    data.append({
        "Image": f"eval_{i * 120}.jpg",
        "Actual_People": people,
        "Actual_Elephants": elephants
    })

df = pd.DataFrame(data)

df.to_csv("outputs/ground_truth.csv", index=False)

print("\nGround truth dataset saved successfully!")
print(df)
