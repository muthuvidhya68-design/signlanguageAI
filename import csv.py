import csv

with open("landmark_data/signs.csv", "r") as file:
    rows = list(csv.reader(file))

print("Total rows:", len(rows))

for row in rows[:5]:
    print("Columns:", len(row))
    print("Sample:", row[-1] if row else "Empty")